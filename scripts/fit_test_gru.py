"""Jalon 1 diagnosis: is the same-delay ranking learnable at all from the rule-relative signal? (exploratory)

    python scripts/fit_test_gru.py [use_k] [steps] [machines] [model] [inputs]   # results in results/jalon1/fit_test/
    model: gru (default) or transformer (M1's way: attention over the steps, learned positions, energy summed);
    inputs: bits (default: trigger, response, k) or raw (the event one-hot, the labels of the state reached,
    the rule's trigger and response one-hots and k: the link between rule and trace is left to learn).

The fit test left M1, M2 and C0 level on other machines, even with canonical names. This asks the question
the other way round: a small recurrent network that reads, at each step, only two bits of the trace written
relative to the rule (did the rule's trigger event just happen? does the state reached carry the rule's
response?) and the deadline k / 10. If it learns the ranking on other machines, the signal is in the data and
a model with a sequential counter learns it; what the transformers lack is that way of computing. With
use_k = 0 the deadline is hidden: the control that shows how much of the score needs k.
Same pairs, same split and same margin loss as scripts/fit_test_jalon1.py.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from torch import nn

from constrained_trace_ebm import option_e, train
from constrained_trace_ebm import features as F
from constrained_trace_ebm.dataset import load_corpus
from constrained_trace_ebm.losses import margin_loss, paired_ranking_accuracy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/jalon1/fit_test"
SEED = 20261118


class Counter(nn.Module):
    def __init__(self, n_in: int = 3, hidden: int = 32) -> None:
        super().__init__()
        self.rnn = nn.GRU(n_in, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):  # x [B, T, 3]: trigger, response, k / 10
        h, _ = self.rnn(x)
        return self.head(h).squeeze(-1).sum(dim=1)  # an energy summed over the steps, as M1 and M2


class Attention(nn.Module):
    """M1's computation on the same inputs: learned absolute positions, full attention, energy summed."""

    def __init__(self, n_in: int, d: int = 64, max_t: int = 32) -> None:
        super().__init__()
        self.inp = nn.Linear(n_in, d)
        self.pos = nn.Parameter(torch.randn(max_t, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.head = nn.Linear(d, 1)

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos[: x.shape[1]])
        return self.head(h).squeeze(-1).sum(dim=1)


def signal(cache, example, side: str, use_k: bool) -> torch.Tensor:
    return (RAW_SIGNAL if RAW else BITS_SIGNAL)(cache, example, side, use_k)


def raw_signal(cache, example, side: str, use_k: bool) -> torch.Tensor:
    spec = cache.spec(example.spec_for(side))
    respond, _ = option_e.split_rule(spec)
    events = example.positive if side == "positive" else example.negative
    marginal = cache.marginal(example.spec_for(side), example.parent_pair_hash, side, events, len(events))
    labels = cache.spec_features(example.spec_for(side)).labels
    t = len(events)
    event = torch.zeros(t, F.N_EVENTS)
    event[torch.arange(t), torch.tensor([F._EVENT_INDEX[e] for e in events])] = 1.0
    trigger = torch.zeros(F.N_EVENTS)
    trigger[F._EVENT_INDEX[respond.trigger]] = 1.0
    response = torch.zeros(F.N_ATOMIC_PROPS)
    response[F._PROP_INDEX[respond.response]] = 1.0
    k = torch.full((t, 1), respond.k / 10.0 if use_k else 0.0)
    arrival = (marginal[1:] @ labels).float()
    if CANON:  # canonical names: the rule's trigger is event 0 and its response proposition 0, everywhere
        pe, pp = _swap(F.N_EVENTS, F._EVENT_INDEX[respond.trigger]), _swap(F.N_ATOMIC_PROPS, F._PROP_INDEX[respond.response])
        event, arrival, trigger, response = event[:, pe], arrival[:, pp], trigger[pe], response[pp]
    return torch.cat([event, arrival, trigger.expand(t, -1), response.expand(t, -1), k], -1)


def _swap(n: int, i: int) -> list[int]:
    perm = list(range(n))
    perm[0], perm[i] = perm[i], perm[0]
    return perm


def bits_signal(cache, example, side: str, use_k: bool) -> torch.Tensor:
    spec = cache.spec(example.spec_for(side))
    respond, _ = option_e.split_rule(spec)
    events = example.positive if side == "positive" else example.negative
    marginal = cache.marginal(example.spec_for(side), example.parent_pair_hash, side, events, len(events))
    labels = cache.spec_features(example.spec_for(side)).labels[:, F._PROP_INDEX[respond.response]]
    trigger = torch.tensor([float(e == respond.trigger) for e in events])
    response = (marginal[1:] @ labels).float()  # the state reached after each event carries the response
    k = torch.full((len(events),), respond.k / 10.0 if use_k else 0.0)
    return torch.stack([trigger, response, k], dim=-1)


def tensors(cache, examples, use_k):
    return [(signal(cache, e, "positive", use_k), signal(cache, e, "negative", use_k)) for e in examples]


def batches(items, size, rng=None):
    by_length: dict[int, list] = {}
    for item in items:
        by_length.setdefault(item[0].shape[0], []).append(item)
    out = [group[i:i + size] for group in by_length.values() for i in range(0, len(group), size)]
    if rng is not None:
        rng.shuffle(out)
    return out


def accuracy(model, items) -> float:
    correct = 0
    with torch.no_grad():
        for chunk in batches(items, 256):
            pos = model(torch.stack([p for p, _ in chunk]))
            neg = model(torch.stack([n for _, n in chunk]))
            correct += paired_ranking_accuracy(pos, neg) * len(chunk)
    return correct / len(items)


RAW = False
CANON = os.environ.get("FIT_CANON") == "1"


def main(use_k: int = 1, steps: int = 2000, n_machines: int = 32, model_name: str = "gru", inputs: str = "bits") -> dict:
    global RAW
    RAW = inputs == "raw"
    torch.manual_seed(0)
    corpus = load_corpus(ROOT / "data/corpus_j1")
    rows = json.loads((ROOT / "data/corpus_j1/option_e.json").read_text())["traces"]
    fit = [r for r in rows if r["registry"] == "fit"]
    machines = sorted({r["fsm_hash"] for r in fit})
    seen, other = set(machines[:n_machines]), set(machines[n_machines:2 * n_machines])
    pairs = option_e.same_delay_pairs(corpus, [r for r in fit if r["fsm_hash"] in seen], random.Random(SEED))
    random.Random(SEED).shuffle(pairs)
    cut = int(0.8 * len(pairs))
    unseen = option_e.same_delay_pairs(corpus, [r for r in fit if r["fsm_hash"] in other], random.Random(SEED))
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    train_items, held, others = (tensors(cache, x, bool(use_k)) for x in (pairs[:cut], pairs[cut:], unseen))
    n_in = train_items[0][0].shape[-1]
    model = Counter(n_in) if model_name == "gru" else Attention(n_in)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng, curve, started, step = random.Random(SEED), [], time.time(), 0
    while step < steps:
        for chunk in batches(train_items, 64, rng):
            pos = model(torch.stack([p for p, _ in chunk]))
            neg = model(torch.stack([n for _, n in chunk]))
            loss = margin_loss(pos.double(), neg.double(), margin=0.5, alpha=1e-2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 250 == 0:
                curve.append((step, round(accuracy(model, train_items), 4)))
            if step >= steps:
                break
    inputs = inputs + ("_canon" if CANON else "")
    report = {"model": model_name, "inputs": inputs, "use_k": bool(use_k), "steps": steps, "machines": n_machines,
              "n_train": len(train_items), "train_curve": curve, "held_out_same_machines": accuracy(model, held),
              "other_machines": accuracy(model, others), "seconds": round(time.time() - started, 1)}
    (OUT / f"{model_name}_{inputs}_k{use_k}_m{n_machines}_{steps}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


RAW_SIGNAL, BITS_SIGNAL = raw_signal, bits_signal

if __name__ == "__main__":
    a = sys.argv[1:]
    main(*(int(x) for x in a[:3]), *a[3:5])
