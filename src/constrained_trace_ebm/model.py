"""L3's energy network (Rock 3, step R3.2a; `PROTOCOL.md` §4.2, §4.3, §4.4, §4.6).

A non-causal Transformer encoder that scores a (trace, spec) pair with a single
scalar energy `E`, higher meaning **more violating** (§4.4). Three arms share
this one class, differing only in what reaches the encoder and which positions
its attention may see -- never in aggregation, loss, capacity or tuning grid
(§4.2, §4.3):

- `"global"`: the full model -- events, the dynamics-only state marginal, and
  the raw spec.
- `"event_only"`: §4.2's C1 control -- events only, no state, no spec.
  Capacity-matched to `"global"` within +-5% by adjusting `d_ff` alone
  (`EVENT_ONLY_D_FF`, §4.6); no other axis differs.
- `"local_window"`: §4.3's C3 arm -- bit-identical to `"global"` in every
  module, weight shape and parameter count, differing *only* by an attention
  mask restricting each step to `{t-1, t, t+1}`. This is why an attention
  encoder was chosen over a recurrent or convolutional one (§4.6): a local
  window is a mask on an otherwise-identical computation, so C3's "only
  difference" is exact rather than approximate.

**R4, enforced here too, not just in `features.py`.** This module never
imports `monitors`, `soft`, `dataset`, `identity` or `census` --
`tests/test_model.py` parses this file's own AST to check that, the same
pattern `features.py`'s own docstring points to in `test_optim.py`. The
`event_only` arm additionally refuses at *runtime* to accept a state marginal
or spec tensor even if a caller passes one by mistake -- the whole point of a
capacity-matched control is that it cannot see what it is being compared
against for seeing.

**Token construction is linear in the event distribution, on purpose.**

    token_t = event_dist[t] @ W_event + marginal[t] @ W_state_pre
            + marginal[t+1] @ W_state_post + spec_global + pos_emb[t]

`event_dist[t] @ W_event` *is* the expected embedding under `event_dist[t]`
(`PLAN.md`, "Hard/soft consistency") -- not an approximation of one, because a
distribution dotted with an embedding table is literally its own expectation.
A one-hot `event_dist` therefore recovers the exact row of `W_event` for the
event taken, with no separate hard/soft code path to keep in sync and nothing
for a lookup-then-average shortcut to get wrong. `marginal[t]`/`marginal[t+1]`
are the two states adjacent to event `t` -- deliberately the exact triple
§4.3's local window is defined over ("one event plus its two adjacent
states"), so masking is the *only* thing the `"local_window"` arm has to
change.

**The attention mask always keeps a position's own diagonal open, even when
that position is padding.** Excluding a padded key from every query is what
makes padding contribute nothing (the sink-routing convention in
`features.state_marginal`'s analogue: absorbed, never renormalised away); but
a padded *query* whose entire candidate-key set is also padding would
otherwise get an all `-inf` softmax row -- `0/0`, NaN, not zero. And because a
masked-out key's *value* still enters the weighted sum at weight `0.0`,
`0.0 * NaN` is `NaN`, not `0.0` -- that NaN would leak into every later
layer's real positions too, not just the padded one that produced it. Always
keeping the diagonal open makes every row's softmax well-defined (a padded
query attends only to itself, producing a finite value nobody reads), which
stops the propagation at its source instead of mopping up NaNs after the
fact. Real steps never rely on this fallback -- they are never excluded as
keys -- so it changes nothing about what a real step can see;
`tests/test_model.py` measures the effect at machine precision, not just the
declared `1e-6` bound.

**The head is a bilinear form, not an additive one.**
`e_{t,p} = Bilinear(h_t, slot_emb_p)`: an additive head
(`f(h_t) + g(slot_emb_p)`) could not express "this step matters only for this
property", since neither term can let one property's slot embedding change
*which* steps score high relative to another property's. `slot_emb_p` is
`spec.properties[p]` through one shared linear map; `spec_global` pools
`transitions` and `labels` through a second, separate linear map, because the
two carry different information at different granularities (per-property vs.
whole-FSM) and folding them together would leave the property head unable to
attend to one property's own encoding independent of the rest of the spec.

**Pooling is `sum_over_t`, unconditionally** (§4.3: changing pooling too
would confound the comparison C3 rests on). `E` is therefore always the
masked sum of a per-`(t, p)` grid (`"event_only"` has no property axis, so
`P = 1`); this module returns that raw, *unmasked* grid alongside `E` in
`EnergyOutput`, so a test (or a future C2 localisation readout, §4.4) can
recompute `E` from it independently rather than trusting the same masking
arithmetic twice.

*Not here, deliberately*: a training loop, optimiser, checkpointing or CLI
(separate steps); batching *from* a dataset (a future collator's job -- this
module takes already-batched `[B, ...]` tensors and a `step_mask`, matching
`features.py`'s own "not here" for padding); anything computed from a trace
against a spec (verdicts, satisfaction, witness index) -- L1/L2 territory,
exactly what R4 forbids handing to L3 pre-computed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from constrained_trace_ebm.config import (
    MODEL_DTYPE,
    N_EVENTS,
    STATE_SLOTS,
    Architecture,
)
from constrained_trace_ebm.features import N_ATOMIC_PROPS, PROPERTY_SLOT_DIM
from constrained_trace_ebm.validate import ValidationError

Arm = Literal["global", "event_only", "local_window"]
_ARMS: tuple[Arm, ...] = ("global", "event_only", "local_window")

# PROTOCOL.md §4.6: "d_ff is adjusted for that arm alone to land inside §4.2's
# +-5% capacity band". Found by solving the closed-form parameter count for
# `d_ff` against the global arm's count at the frozen `Architecture()`
# defaults (layers=4, d_model=128, heads=4) and picking a round number
# comfortably inside the resulting band -- see tests/test_model.py for the
# three measured numbers this actually produces.
EVENT_ONLY_D_FF = 384


def _default_architecture(arm: Arm) -> Architecture:
    """`"event_only"` gets its own default `d_ff` (§4.6); every other arm gets
    the frozen `Architecture()` unchanged. Only used when a caller does not
    pass an explicit `architecture=`."""
    return Architecture(d_ff=EVENT_ONLY_D_FF) if arm == "event_only" else Architecture()


# PROTOCOL.md-adjacent: the compute dtype is declared in `config.MODEL_DTYPE`, not
# chosen here, so a checkpoint's provenance records it with everything else.
_DTYPE = getattr(torch, MODEL_DTYPE)


def set_compute_dtype(dtype: torch.dtype) -> None:
    """Jalon 1 on a GPU: train in float32 (bf16 autocast on top), then evaluate in float64.
    Both model modules read their dtype at construction and in forward, so it is set before
    building a model; float64, the default, leaves every computation as it was."""
    global _DTYPE
    from constrained_trace_ebm import model_v2

    _DTYPE = model_v2._DTYPE = dtype


@dataclass(frozen=True)
class EnergyOutput:
    """`energy`: `[B]`, the pooled, sign-per-§4.4 scalar (higher = more
    violating). `step_property_energy`: `[B, T, P]`, the raw per-step,
    per-property-slot terms `e_{t,p}` *before* masking (`P = 1` for
    `"event_only"`, which has no property slots -- see module docstring).
    `energy` is exactly the sum of `step_property_energy` over unmasked `t`
    and `p`; nothing else contributes."""

    energy: torch.Tensor
    step_property_energy: torch.Tensor


class EnergyModel(nn.Module):
    """See module docstring for the three arms and the shared design. All
    tensors are float64 (the project's exactness tests rely on it, per
    `features.py` and `soft.py`)."""

    def __init__(self, arm: Arm, architecture: Architecture | None = None) -> None:
        super().__init__()
        if arm not in _ARMS:
            raise ValidationError(f"EnergyModel: arm must be one of {_ARMS}, got {arm!r}")
        arch = architecture if architecture is not None else _default_architecture(arm)
        if arch.pooling != "sum_over_t":
            raise ValidationError(
                f"EnergyModel: only 'sum_over_t' pooling is implemented (§4.3 forbids varying "
                f"pooling across arms), got {arch.pooling!r}"
            )

        self.arm: Arm = arm
        self.architecture = arch
        self._uses_state_and_spec = arm != "event_only"
        d = arch.d_model

        # --- Token construction (module docstring). Raw parameter matrices,
        # not nn.Linear/nn.Embedding, so `event_dist[t] @ W_event` is exactly
        # the notation PROTOCOL.md §4.6 and this module's docstring use --
        # no bias term to reason past when checking the vertex property.
        self.W_event = nn.Parameter(torch.empty(N_EVENTS, d, dtype=_DTYPE))
        self.pos_emb = nn.Parameter(torch.empty(arch.max_positions, d, dtype=_DTYPE))
        nn.init.xavier_uniform_(self.W_event)
        nn.init.xavier_uniform_(self.pos_emb)

        if self._uses_state_and_spec:
            self.W_state_pre = nn.Parameter(torch.empty(STATE_SLOTS, d, dtype=_DTYPE))
            self.W_state_post = nn.Parameter(torch.empty(STATE_SLOTS, d, dtype=_DTYPE))
            nn.init.xavier_uniform_(self.W_state_pre)
            nn.init.xavier_uniform_(self.W_state_post)

            # spec_global: flatten SpecFeatures.transitions [STATE_SLOTS,
            # N_EVENTS, STATE_SLOTS] and .labels [STATE_SLOTS, N_ATOMIC_PROPS],
            # one linear map to d_model, broadcast to every token.
            spec_flat_dim = STATE_SLOTS * N_EVENTS * STATE_SLOTS + STATE_SLOTS * N_ATOMIC_PROPS
            self.spec_pool = nn.Linear(spec_flat_dim, d, dtype=_DTYPE)

            # slot_emb_p: SpecFeatures.properties[p] ([PROPERTY_SLOT_DIM]) to d_model, shared across p.
            self.slot_embed = nn.Linear(PROPERTY_SLOT_DIM, d, dtype=_DTYPE)

            # e_{t,p} = Bilinear(h_t, slot_emb_p) -- see module docstring for why bilinear.
            self.head = nn.Bilinear(d, d, 1, dtype=_DTYPE)
        else:
            # event_only: no property slots, one scalar e_t per step.
            self.head = nn.Linear(d, 1, dtype=_DTYPE)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=arch.heads,
            dim_feedforward=arch.d_ff,
            dropout=arch.dropout,
            batch_first=True,
            norm_first=True,  # pre-LN for stabler gradients through 4 stacked layers; same parameter count as post-LN
            dtype=_DTYPE,
        )
        # enable_nested_tensor=False: we always pass an explicit float mask
        # (padding is handled there, not via a separate key-padding path --
        # see module docstring), so the nested-tensor fast path never
        # applies and would only print a benign warning.
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=arch.layers, enable_nested_tensor=False)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @staticmethod
    def _attention_mask(step_mask: torch.Tensor, *, band: bool, heads: int) -> torch.Tensor:
        """Additive `[B * heads, T, T]` mask for `nn.TransformerEncoder`.

        A key is blocked if it is padding (`step_mask == 0`), and, when
        `band` is set (the `"local_window"` arm), also blocked if
        `abs(t - t') > 1`. A position's own diagonal is *never* blocked,
        regardless of padding -- see the module docstring for why (a padded
        query with an otherwise-fully-masked row would produce NaN, which
        then leaks into real positions through masked-but-still-multiplied
        NaN values at the next layer).
        """
        B, T = step_mask.shape
        device = step_mask.device
        valid = step_mask.bool()  # [B, T], True = real step
        blocked = ~valid.unsqueeze(1).expand(B, T, T).clone()  # block key t' if it is padding
        if band:
            idx = torch.arange(T, device=device)
            far = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() > 1  # [T, T]
            blocked = blocked | far.unsqueeze(0)
        diagonal = torch.eye(T, dtype=torch.bool, device=device).unsqueeze(0)
        blocked = blocked & ~diagonal  # always keep the diagonal open (see above)

        mask = torch.zeros(B, T, T, dtype=_DTYPE, device=device)
        mask.masked_fill_(blocked, float("-inf"))
        return mask.repeat_interleave(heads, dim=0)

    def forward(
        self,
        event_dist: torch.Tensor,
        step_mask: torch.Tensor,
        state_marginal: torch.Tensor | None = None,
        spec_transitions: torch.Tensor | None = None,
        spec_labels: torch.Tensor | None = None,
        spec_properties: torch.Tensor | None = None,
        slot_mask: torch.Tensor | None = None,
    ) -> EnergyOutput:
        """Batched forward. Shapes (`B` = batch, `T` = horizon, `P` =
        property slots):

        - `event_dist`: `[B, T, N_EVENTS]`, a per-step distribution (a hard
          trace's one-hot `encode_events` output is a valid vertex input).
        - `step_mask`: `[B, T]`, `1.0` for a real step, `0.0` for padding.
        - `state_marginal`: `[B, T + 1, STATE_SLOTS]` (`features.state_marginal`
          or `features.hard_state_marginal`). Required unless `arm ==
          "event_only"`, and must be omitted when it is.
        - `spec_transitions`, `spec_labels`, `spec_properties`, `slot_mask`:
          batched `SpecFeatures.transitions` / `.labels` / `.properties` /
          `.slot_mask` (stack the per-example fields `features.encode_spec`
          returns). Same requirement/omission rule as `state_marginal`.

        Returns an `EnergyOutput`; see its docstring and the module
        docstring for the sign convention and the masked-sum relationship.
        """
        if event_dist.ndim != 3 or event_dist.shape[2] != N_EVENTS:
            raise ValidationError(f"event_dist must have shape [B, T, {N_EVENTS}], got {tuple(event_dist.shape)}")
        batch, horizon, _ = event_dist.shape
        if tuple(step_mask.shape) != (batch, horizon):
            raise ValidationError(f"step_mask must have shape [{batch}, {horizon}], got {tuple(step_mask.shape)}")
        if horizon > self.architecture.max_positions:
            raise ValidationError(
                f"horizon {horizon} exceeds architecture.max_positions={self.architecture.max_positions}"
            )

        state_and_spec = (state_marginal, spec_transitions, spec_labels, spec_properties, slot_mask)
        if self._uses_state_and_spec:
            if any(x is None for x in state_and_spec):
                raise ValidationError(
                    f"EnergyModel(arm={self.arm!r}) requires state_marginal, spec_transitions, "
                    f"spec_labels, spec_properties and slot_mask (§4.2: only 'event_only' omits them)"
                )
        elif any(x is not None for x in state_and_spec):
            raise ValidationError(
                "EnergyModel(arm='event_only') must not receive state_marginal or any spec tensor "
                "(PROTOCOL.md §4.2's control has no access to them, enforced here at runtime too)"
            )

        event_dist = event_dist.to(_DTYPE)
        step_mask = step_mask.to(_DTYPE)

        token = event_dist @ self.W_event + self.pos_emb[:horizon].unsqueeze(0)  # [B, T, d]

        if self._uses_state_and_spec:
            expected_marginal_shape = (batch, horizon + 1, STATE_SLOTS)
            if tuple(state_marginal.shape) != expected_marginal_shape:
                raise ValidationError(
                    f"state_marginal must have shape {list(expected_marginal_shape)}, got {tuple(state_marginal.shape)}"
                )
            state_marginal = state_marginal.to(_DTYPE)
            marginal_pre = state_marginal[:, :-1, :]
            marginal_post = state_marginal[:, 1:, :]
            token = token + marginal_pre @ self.W_state_pre + marginal_post @ self.W_state_post

            spec_flat = torch.cat(
                [
                    spec_transitions.to(_DTYPE).reshape(batch, -1),
                    spec_labels.to(_DTYPE).reshape(batch, -1),
                ],
                dim=-1,
            )
            spec_global = self.spec_pool(spec_flat)  # [B, d]
            token = token + spec_global.unsqueeze(1)

        mask = self._attention_mask(step_mask, band=(self.arm == "local_window"), heads=self.architecture.heads)
        hidden = self.encoder(token, mask=mask)  # [B, T, d]

        if self._uses_state_and_spec:
            slot_mask = slot_mask.to(_DTYPE)
            n_slots = spec_properties.shape[1]
            d = hidden.shape[-1]
            slot_emb = self.slot_embed(spec_properties.to(_DTYPE))  # [B, P, d]
            h_expand = hidden.unsqueeze(2).expand(batch, horizon, n_slots, d).reshape(-1, d)
            s_expand = slot_emb.unsqueeze(1).expand(batch, horizon, n_slots, d).reshape(-1, d)
            raw = self.head(h_expand, s_expand).reshape(batch, horizon, n_slots)
            gate = step_mask.unsqueeze(-1) * slot_mask.unsqueeze(1)  # [B, T, P]
        else:
            raw = self.head(hidden)  # [B, T, 1]
            gate = step_mask.unsqueeze(-1)  # [B, T, 1]

        # `E = sum_t sum_p e_{t,p}` is accumulated in **float64** even though the
        # network computes in `_DTYPE`. The network's precision is a throughput
        # choice (`config.MODEL_DTYPE`); the *aggregation*'s precision is a
        # correctness one, and R3.2a's gate is about the aggregation: `E` must
        # equal the explicit sum of its unmasked terms to `1e-6`, and padding
        # must contribute exactly nothing. Summing ~90 float32 terms in float32
        # lands around `2-4e-6` purely from accumulation order -- measured, and
        # over the gate -- while the same terms accumulated in float64 agree to
        # machine epsilon. This costs one cast on a tensor of at most `T * P`
        # entries, which is nothing next to the encoder.
        energy = (raw * gate).to(torch.float64).sum(dim=(1, 2))
        return EnergyOutput(energy=energy, step_property_energy=raw)


@dataclass(frozen=True)
class ClassifierOutput:
    """`logit_valid`: `[B]`. **Frozen sign convention, the mirror image of
    `EnergyOutput.energy`'s** ("higher = more violating"): here **higher
    means more valid** -- `score_valid = logit_valid`, by definition
    (`docs/rock4-registry-schemas.md` §2). The energy-equivalent for a
    future Rock 5 gradient search (`PROTOCOL.md` §6.2) is `-logit_valid`;
    `losses.classifier_energy_equivalent` computes it so no call site
    inlines the sign itself.
    """

    logit_valid: torch.Tensor


class BinaryClassifier(nn.Module):
    """Rock 4's classifier-logit control arm (`PLAN.md` Rock 4, wave 4.1;
    `PROTOCOL.md` §6.2 names its later use as a Rock 5 search cost). Not one
    of `EnergyModel`'s three arms and not added to it -- see the module
    docstring's "three arms share this one class" and the "what changes"
    paragraph below for why a fourth arm does not belong inside
    `EnergyModel`.

    **Same encoder family, same allowed inputs as `"global"`.** Token
    construction is copied verbatim from `EnergyModel.__init__`/`.forward`
    (`W_event`, `pos_emb`, `W_state_pre`, `W_state_post`, `spec_pool`, the
    same `nn.TransformerEncoder` built from the frozen `Architecture()` --
    no new architecture axis) rather than shared by subclassing or
    composition, so that nothing about `EnergyModel`'s three existing arms
    -- in particular the `global`/`local_window` 658 433-parameter equality
    `preflight` enforces -- can be perturbed by a change made here.
    ponytail: ~25 duplicated lines against composing over
    `EnergyModel(arm="global")`; the alternative risks exactly the equality
    this file must not touch, which is worth more than the duplication. If
    `EnergyModel`'s token construction ever changes, this class's
    `__init__`/`forward` need the same edit by hand -- both are short
    enough to diff at a glance. Attention masking reuses
    `EnergyModel._attention_mask` **by calling it** (`band=False`: this arm
    has no receptive-field restriction, like `"global"`), not by copying
    it -- that function's NaN-avoidance trick for an all-padding query is
    exactly the kind of subtle correctness code duplication would risk
    getting wrong a second way.

    **What changes from `"global"` is the head, on purpose** -- replacing
    the energy head with a scalar logit head is this arm's whole
    specification. `"global"`'s bilinear per-`(t, p)` head exists to
    support §4.4's step/property localisation (C2); a whole-trace validity
    judgement never predicts a witness step or property, so it has no use
    for that per-property axis. The head here instead pools the encoder's
    per-step hidden state with this project's own `sum_over_t` convention,
    `step_mask`-gated so padding contributes exactly nothing -- the same
    masked-sum pattern `EnergyModel.forward` already uses for
    `"event_only"`'s single-slot gate (`gate = step_mask.unsqueeze(-1)`) --
    and applies one linear map to a scalar. Because there is no property
    axis, `spec_properties` and `slot_mask` are accepted below, for
    call-signature parity with `EnergyModel` so `train.py`'s
    feature-stacking loader (`train._stack`) needs no arm-specific branch,
    but are not consumed: there is no padded property slot here to gate, so
    the bias-on-the-padded-slot pitfall `config.PROPERTY_SLOTS` creates for
    the bilinear head (this module's own docstring; `EnergyModel.forward`'s
    `gate = step_mask * slot_mask`) cannot arise in a head that never
    reaches the property axis.

    **Sign convention, frozen and stated because getting it backwards is
    silent** (mirroring `losses.py`'s own warning for the energy arms):
    this head's raw scalar output *is* `logit(valid)` by definition, and is
    trained to be so directly by `losses.classifier_bce_loss`'s BCE
    objective -- there is no separate transform to get backwards.
    `score_valid = logit(valid)`, higher meaning more valid; the
    energy-equivalent `-logit(valid)` is computed only where the "higher =
    more violating" convention is actually consumed (`train.py`'s
    `energies()`, and later Rock 5), never inlined at a call site.

    **Not capacity-matched to `"global"` by requirement.** Unlike
    `"local_window"`, C3's paired arm, which must land the exact equality
    `preflight` asserts, this is a Rock 5 control with no matching
    requirement (`PLAN.md` Rock 4: its capacity "doesn't need to be
    equal"). Its parameter count is measured and recorded
    (`tests/test_binary_classifier.py`), not constrained to any band.
    """

    def __init__(self, architecture: Architecture | None = None) -> None:
        super().__init__()
        arch = architecture if architecture is not None else Architecture()
        if arch.pooling != "sum_over_t":
            raise ValidationError(
                f"BinaryClassifier: only 'sum_over_t' pooling is implemented, got {arch.pooling!r}"
            )
        self.architecture = arch
        d = arch.d_model

        # --- Trunk: verbatim copy of EnergyModel's "global"-arm token
        # construction. See class docstring for why this is a copy, not a
        # shared call.
        self.W_event = nn.Parameter(torch.empty(N_EVENTS, d, dtype=_DTYPE))
        self.pos_emb = nn.Parameter(torch.empty(arch.max_positions, d, dtype=_DTYPE))
        nn.init.xavier_uniform_(self.W_event)
        nn.init.xavier_uniform_(self.pos_emb)

        self.W_state_pre = nn.Parameter(torch.empty(STATE_SLOTS, d, dtype=_DTYPE))
        self.W_state_post = nn.Parameter(torch.empty(STATE_SLOTS, d, dtype=_DTYPE))
        nn.init.xavier_uniform_(self.W_state_pre)
        nn.init.xavier_uniform_(self.W_state_post)

        spec_flat_dim = STATE_SLOTS * N_EVENTS * STATE_SLOTS + STATE_SLOTS * N_ATOMIC_PROPS
        self.spec_pool = nn.Linear(spec_flat_dim, d, dtype=_DTYPE)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=arch.heads,
            dim_feedforward=arch.d_ff,
            dropout=arch.dropout,
            batch_first=True,
            norm_first=True,
            dtype=_DTYPE,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=arch.layers, enable_nested_tensor=False)

        # --- Head: the one thing that is NOT a copy of EnergyModel's
        # "global" arm. See class docstring.
        self.head = nn.Linear(d, 1, dtype=_DTYPE)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        event_dist: torch.Tensor,
        step_mask: torch.Tensor,
        state_marginal: torch.Tensor,
        spec_transitions: torch.Tensor,
        spec_labels: torch.Tensor,
        spec_properties: torch.Tensor | None = None,  # accepted, unused -- see class docstring
        slot_mask: torch.Tensor | None = None,  # accepted, unused -- see class docstring
    ) -> ClassifierOutput:
        """Same input contract as `EnergyModel.forward` when `arm="global"`,
        minus the two arguments this head never reads. Returns a
        `ClassifierOutput`; see it and the class docstring for the sign
        convention.
        """
        if event_dist.ndim != 3 or event_dist.shape[2] != N_EVENTS:
            raise ValidationError(
                f"BinaryClassifier: event_dist must have shape [B, T, {N_EVENTS}], got {tuple(event_dist.shape)}"
            )
        batch, horizon, _ = event_dist.shape
        if tuple(step_mask.shape) != (batch, horizon):
            raise ValidationError(
                f"BinaryClassifier: step_mask must have shape [{batch}, {horizon}], got {tuple(step_mask.shape)}"
            )
        if horizon > self.architecture.max_positions:
            raise ValidationError(
                f"BinaryClassifier: horizon {horizon} exceeds architecture.max_positions={self.architecture.max_positions}"
            )
        expected_marginal_shape = (batch, horizon + 1, STATE_SLOTS)
        if tuple(state_marginal.shape) != expected_marginal_shape:
            raise ValidationError(
                f"BinaryClassifier: state_marginal must have shape {list(expected_marginal_shape)}, "
                f"got {tuple(state_marginal.shape)}"
            )

        event_dist = event_dist.to(_DTYPE)
        step_mask_dt = step_mask.to(_DTYPE)
        state_marginal = state_marginal.to(_DTYPE)

        token = event_dist @ self.W_event + self.pos_emb[:horizon].unsqueeze(0)  # [B, T, d]
        marginal_pre = state_marginal[:, :-1, :]
        marginal_post = state_marginal[:, 1:, :]
        token = token + marginal_pre @ self.W_state_pre + marginal_post @ self.W_state_post

        spec_flat = torch.cat(
            [spec_transitions.to(_DTYPE).reshape(batch, -1), spec_labels.to(_DTYPE).reshape(batch, -1)],
            dim=-1,
        )
        token = token + self.spec_pool(spec_flat).unsqueeze(1)

        mask = EnergyModel._attention_mask(step_mask_dt, band=False, heads=self.architecture.heads)
        hidden = self.encoder(token, mask=mask)  # [B, T, d]

        # sum_over_t, step_mask-gated: the same masked-sum pattern
        # EnergyModel.forward uses throughout (module docstring), here with
        # no property axis to also gate (see class docstring).
        gate = step_mask_dt.unsqueeze(-1)  # [B, T, 1]
        pooled = (hidden * gate).sum(dim=1)  # [B, d]
        logit_valid = self.head(pooled).squeeze(-1).to(torch.float64)  # [B]
        return ClassifierOutput(logit_valid=logit_valid)
