"""M3: generic stateful energy, with an exact-name-equality ceiling."""

import torch
from torch import nn

from constrained_trace_ebm import features as F
from constrained_trace_ebm.config import PROPERTY_SLOTS
from constrained_trace_ebm.model import EnergyOutput


def equality_marks(event_dist, state_marginal, spec_labels, spec_properties):
    """The judge's three atomic name tests, shaped [batch, steps, slots, 3]."""
    arrival = state_marginal[:, 1:] @ spec_labels
    p = spec_properties
    trigger = torch.einsum('bte,bpe->btp', event_dist, p[..., F._TRIGGER_OFFSET:F._RESPONSE_OFFSET])
    response = torch.einsum('btl,bpl->btp', arrival, p[..., F._RESPONSE_OFFSET:F._K_OFFSET])
    props = p[..., F._PROPS_OFFSET:F._TRIGGER_OFFSET]
    # A product retains the conjunction on soft marginals; empty slots have mark zero.
    holds = (1 - props[:, None] * (1 - arrival[:, :, None])).prod(-1)
    holds = holds * (props.sum(-1) > 0)[:, None]
    return torch.stack((trigger, response, holds), -1)


class StatefulEnergy(nn.Module):
    """Float64 per-step MLP followed by a GRU; no state IDs or transition input."""

    def __init__(self, size, equality=False):
        super().__init__()
        if size not in ('S', 'L'):
            raise ValueError('size must be S or L')
        self.equality = equality
        d, hidden = (8, 32) if size == 'S' else (16, 64)
        n_in = (PROPERTY_SLOTS * (F._ROLE_OFFSET + 1 + 3 + 1) + 1 if equality else
                F.N_EVENTS + F.N_ATOMIC_PROPS + 1 + PROPERTY_SLOTS * F.PROPERTY_SLOT_DIM)
        self.front = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, d))
        self.rnn = nn.GRU(d + PROPERTY_SLOTS, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        self.double()

    def forward(self, event_dist, step_mask, state_marginal, spec_transitions,
                spec_labels, spec_properties, slot_mask):
        p = spec_properties
        steps = event_dist.shape[1]
        sink = state_marginal[:, 1:, F.SINK_ROW:F.SINK_ROW + 1]
        k = p[..., F._K_OFFSET][:, None].expand(-1, steps, -1)
        if self.equality:
            marks = equality_marks(event_dist, state_marginal, spec_labels, p)
            fields = p[..., :F._ROLE_OFFSET + 1][:, None].expand(-1, steps, -1, -1)
            slots = torch.cat((fields, marks, k[..., None]), -1).flatten(2)
            x = torch.cat((slots, sink), -1)
        else:
            arrival = state_marginal[:, 1:] @ spec_labels
            rule = p.flatten(1)[:, None].expand(-1, steps, -1)
            x = torch.cat((event_dist, arrival, sink, rule), -1)
        h, _ = self.rnn(torch.cat((self.front(x), k), -1))
        raw = self.head(h) * step_mask[..., None]
        return EnergyOutput(energy=raw.sum((1, 2)), step_property_energy=raw)
