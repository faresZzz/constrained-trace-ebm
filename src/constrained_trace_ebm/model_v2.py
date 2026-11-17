"""M2: the recursive v2 energy of `_private/plans/cycle3-point-de-depart.md` §11.8, for jalon 1.

Two variants that differ only in how the RespondWithin deadline is written
(decision D3-bis):

- `marks=False` (M2-nombre): the deadline stays the number k / 10 in its property slot, as in M1.
- `marks=True` (M2-marques): the number is removed from the slot and the deadline
  becomes k identical mark tokens attached to their property. Marks carry no
  position, so the model can only read k by counting them: a deadline never seen
  in training is then a count never seen, not an untrained embedding (statement 4).

Frozen specification (docs/jalon1/JOURNAL.md, entry of 16/11): d = 128; tokens
[machine ; 3 properties ; marks ; T trace steps]; a shared block of 2 x
(RMS-norm, 4-head attention, RMS-norm, SwiGLU 512); u <- u + (1 - lam)(f(u + e_x) - u)
+ beta * eps with lam = 0.05, beta = 0.01 in training and 0 otherwise; 4 inner
iterations per outer loop, 8 outer loops in training with deep supervision and
u detached between loops; at evaluation u_0 = 0 and the loop halts when
|dE| < 1e-3 twice in a row, or after 8. Head: E = sum_t sum_p gate * Bilinear(h_t, h_p).
The noise-level embedding of §11.8 belongs to jalon 2 and is left out.
"""

from __future__ import annotations

import torch
from torch import nn

from constrained_trace_ebm.config import N_EVENTS, STATE_SLOTS
from constrained_trace_ebm.features import (
    _K_OFFSET,
    _TYPE_INDEX,
    _TYPE_OFFSET,
    N_ATOMIC_PROPS,
    PROPERTY_SLOT_DIM,
)
from constrained_trace_ebm.fsm import K_MAX, K_MAX_V2, T_MAX
from constrained_trace_ebm.model import EnergyOutput

_DTYPE = torch.float64  # same dtype as M1 (config.MODEL_DTYPE): the comparison changes nothing else
_RESPOND = _TYPE_OFFSET + _TYPE_INDEX["respond_within"]


class _SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False, dtype=_DTYPE)
        self.up = nn.Linear(d, hidden, bias=False, dtype=_DTYPE)
        self.down = nn.Linear(hidden, d, bias=False, dtype=_DTYPE)

    def forward(self, x):
        return self.down(nn.functional.silu(self.gate(x)) * self.up(x))


class _Layer(nn.Module):
    def __init__(self, d: int, heads: int, hidden: int) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d, dtype=_DTYPE)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True, dtype=_DTYPE)
        self.norm2 = nn.RMSNorm(d, dtype=_DTYPE)
        self.ff = _SwiGLU(d, hidden)

    def forward(self, x, pad):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, key_padding_mask=pad, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class RecursiveEnergy(nn.Module):
    def __init__(self, marks: bool, d: int = 128, heads: int = 4, layers: int = 2, hidden: int = 512,
                 n_inner: int = 4, n_outer: int = 8, lam: float = 0.05, beta: float = 0.01) -> None:
        super().__init__()
        self.marks, self.n_inner, self.n_outer, self.lam, self.beta = marks, n_inner, n_outer, lam, beta
        self.W_event = nn.Linear(N_EVENTS, d, bias=False, dtype=_DTYPE)
        self.W_pre = nn.Linear(STATE_SLOTS, d, bias=False, dtype=_DTYPE)
        self.W_post = nn.Linear(STATE_SLOTS, d, bias=False, dtype=_DTYPE)
        self.W_lab = nn.Linear(N_ATOMIC_PROPS, d, bias=False, dtype=_DTYPE)
        self.pos = nn.Parameter(torch.randn(T_MAX, d, dtype=_DTYPE) * 0.02)
        self.slot = nn.Linear(PROPERTY_SLOT_DIM, d, dtype=_DTYPE)
        self.spec_pool = nn.Linear(STATE_SLOTS * N_EVENTS * STATE_SLOTS + STATE_SLOTS * N_ATOMIC_PROPS, d, dtype=_DTYPE)
        self.mark = nn.Parameter(torch.randn(d, dtype=_DTYPE) * 0.02)
        self.block = nn.ModuleList(_Layer(d, heads, hidden) for _ in range(layers))
        # The block keeps its residual path, so without this norm f(u + e_x) ~ u + e_x and the update adds
        # e_x at every iteration: |u| grew from 6 to 209 over 32 iterations and the pilot diverged
        # (journal, 17/11). With it, f is bounded and u settles (|u| = 11.3 from the 5th iteration).
        self.out_norm = nn.RMSNorm(d, dtype=_DTYPE)
        self.head = nn.Bilinear(d, d, 1, dtype=_DTYPE)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _f(self, x, pad):
        for layer in self.block:
            x = layer(x, pad)
        return self.out_norm(x)

    def _tokens(self, event_dist, step_mask, state_marginal, spec_transitions, spec_labels, spec_properties, slot_mask):
        batch, horizon, _ = event_dist.shape
        e_dev = event_dist.device
        pre, post = state_marginal[:, :-1], state_marginal[:, 1:]
        arrival_labels = post @ spec_labels  # expected labels of the arrival state, [B, T, 6]
        trace = (self.W_event(event_dist) + self.W_pre(pre) + self.W_post(post) + self.W_lab(arrival_labels)
                 + self.pos[:horizon])
        machine = self.spec_pool(torch.cat([spec_transitions.reshape(batch, -1), spec_labels.reshape(batch, -1)], -1))
        props = spec_properties
        parts, pads = [machine[:, None], None, trace], [torch.zeros(batch, 1, dtype=torch.bool, device=e_dev), ~slot_mask.bool(), ~step_mask.bool()]
        if self.marks:
            respond = props[:, :, _RESPOND] > 0.5  # [B, P]
            k = torch.round(props[:, :, _K_OFFSET] * K_MAX_V2).long() * respond  # deadlines, 0 where no RespondWithin
            props = props.clone()
            props[:, :, _K_OFFSET] = torch.where(respond, torch.zeros_like(props[:, :, _K_OFFSET]), props[:, :, _K_OFFSET])
            owner = k.argmax(dim=1)  # the one RespondWithin slot of the rule
            count = k.max(dim=1).values  # [B]
            prop_tok = self.slot(props)
            mark_tok = self.mark + prop_tok[torch.arange(batch, device=e_dev), owner]  # [B, d], identical marks, no position
            marks = mark_tok[:, None].expand(batch, K_MAX, -1)
            parts.insert(2, marks)
            pads.insert(2, torch.arange(K_MAX, device=e_dev)[None] >= count[:, None])
        else:
            prop_tok = self.slot(props)
        parts[1] = prop_tok
        return torch.cat(parts, 1), torch.cat(pads, 1), props.shape[1]

    def _energy(self, u, n_props, horizon, slot_mask, step_mask):
        h_p = u[:, 1:1 + n_props]
        h_t = u[:, -horizon:]
        batch, d = u.shape[0], u.shape[2]
        raw = self.head(h_t[:, :, None].expand(-1, -1, n_props, -1).reshape(-1, d),
                        h_p[:, None].expand(-1, horizon, -1, -1).reshape(-1, d)).reshape(batch, horizon, n_props)
        gate = step_mask[:, :, None] * slot_mask[:, None]
        return (raw * gate).sum(dim=(1, 2)), raw

    def forward(self, event_dist, step_mask, state_marginal, spec_transitions, spec_labels, spec_properties, slot_mask):
        cast = [t.to(_DTYPE) for t in (event_dist, step_mask, state_marginal, spec_transitions, spec_labels,
                                       spec_properties, slot_mask)]
        event_dist, step_mask, state_marginal, spec_transitions, spec_labels, spec_properties, slot_mask = cast
        e_x, pad, n_props = self._tokens(event_dist, step_mask, state_marginal, spec_transitions, spec_labels,
                                         spec_properties, slot_mask)
        horizon = event_dist.shape[1]
        u = torch.randn_like(e_x) if self.training else torch.zeros_like(e_x)
        beta = self.beta if self.training else 0.0
        energies, previous, calm = [], None, 0
        for _ in range(self.n_outer):
            if self.training:
                u = u.detach()  # gradients pass through the current outer loop only
            for _ in range(self.n_inner):
                u = u + (1 - self.lam) * (self._f(u + e_x, pad) - u) + beta * torch.randn_like(u)
            energy, raw = self._energy(u, n_props, horizon, slot_mask, step_mask)
            energies.append(energy)
            if not self.training:
                calm = calm + 1 if previous is not None and (energy - previous).abs().max() < 1e-3 else 0
                previous = energy
                if calm >= 2:
                    break
        # In training the energy of every outer loop is returned, [n_outer, B] (deep supervision, train.energies).
        return EnergyOutput(energy=torch.stack(energies) if self.training else energies[-1], step_property_energy=raw)
