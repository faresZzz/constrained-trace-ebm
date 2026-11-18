"""Jalon 1 diagnosis, on the real gate: does the small recurrent network of `fit_test_gru.py` pass D2-bis?
(exploratory, not part of the frozen protocol)

    python scripts/gate_test_gru.py [inputs] [steps] [seeds] [model]   # results in results/jalon1/gate_test/
    k_mode (5th argument): real (default), hidden (k = 0 everywhere) or shuffled (k drawn from another example at
    training, true k at evaluation): the two controls must fall to the k-blind level.
    model: gru (default), transformer, or match (raw inputs bound to the rule by a learned product, then a GRU);
    inputs: bits (default: trigger, response, k / 10) or raw (the link between rule and trace left to learn);
    FIT_CANON=1 with raw gives the rule's trigger and response the same names everywhere.

The fit test showed a GRU on the two rule-relative bits ranks the same-delay pairs at 0.999 on unseen machines,
but those pairs do not need k. The gate does: one threshold, frozen on fit, must put the verdict switch exactly
at k* on every trace of dev. Here the same network is trained on the option-E pairs of the fit registry (two
rules on one trace, and same delay: the pairs that teach k), then measured as every arm of the protocol:
threshold on the fit registry at the seen deadlines, energy tables on dev main / extra / end, seeds averaged per
trace, machine bootstrap, `bascule.gate`. The corpus t1/t2 pairs are left out: their faults may come from the
rule's other properties, which the two bits do not see.

Before training, the bits are checked in both directions (rule 31): k* recomputed from the bits alone must equal
the registry's k* on every fit trace, and the same bits read one step late (the state before the event, a
realistic off-by-one) must not.
"""

from __future__ import annotations

import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from constrained_trace_ebm import bascule, jalon1, option_e, train
from constrained_trace_ebm.dataset import DEV, FIT, load_corpus
from constrained_trace_ebm.losses import margin_loss, paired_ranking_accuracy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/jalon1/gate_test"
torch.multiprocessing.set_sharing_strategy("file_system")

_spec = importlib.util.spec_from_file_location("fit_test_gru", ROOT / "scripts/fit_test_gru.py")
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


# ---------------------------------------------------------------------------
# 1. The bits carry k*, and a one-step-late reading does not (both directions).
# ---------------------------------------------------------------------------

def k_star_of_bits(bits: torch.Tensor) -> int:
    """k* as `option_e.k_star` computes it, from the trigger and response bits alone."""
    trig, resp = bits[:, 0] > 0.5, bits[:, 1] > 0.5
    length, best = len(bits), 0
    for i in torch.nonzero(trig).flatten().tolist():
        later = torch.nonzero(resp[i:]).flatten()
        best = max(best, int(later[0]) + 1 if len(later) else length - i + 1)
    return best


def one_step_late(bits: torch.Tensor) -> torch.Tensor:
    late = bits.clone()
    late[1:, 1], late[0, 1] = bits[:-1, 1], 0.0  # the response read on the state before the event
    return late


def check_bits(cache, corpus, rows: list[dict]) -> dict:
    items = bascule.registry_items(corpus, rows, (rows[0]["k_star"],))  # k* does not depend on the deadline
    bits = [G.bits_signal(cache, pair, "positive", True) for _, pair in items]
    right = np.mean([k_star_of_bits(b) == r["k_star"] for b, r in zip(bits, rows)])
    late = np.mean([k_star_of_bits(one_step_late(b)) == r["k_star"] for b, r in zip(bits, rows)])
    if right != 1.0 or late == 1.0:
        raise SystemExit(f"check_bits: true reading {right:.4f} (must be 1), one step late {late:.4f} (must be < 1)")
    return {"true_reading": float(right), "one_step_late": float(late), "n_traces": len(rows)}


# ---------------------------------------------------------------------------
# 2. Train on the option-E pairs of fit; energy tables of a registry.
# ---------------------------------------------------------------------------

class Match(nn.Module):
    """Raw inputs, but the trace reaches the counter only through its match with the rule: a learned projection
    of each step (event, labels reached) times a learned projection of the rule (trigger, response), element by
    element, as the query-key product of attention. Nothing says which slot matches which: the product is generic,
    the projections are learned. The question: is a multiplicative binding layer what the raw GRU lacks?"""

    def __init__(self, n_in: int, d: int = 16, hidden: int = 32) -> None:
        super().__init__()
        self.n = (n_in - 1) // 2  # [trace step | rule | k], see fit_test_gru.raw_signal
        self.trace, self.rule = nn.Linear(self.n, d, bias=False), nn.Linear(self.n, d, bias=False)
        self.rnn = nn.GRU(d + 1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        bound = self.trace(x[..., : self.n]) * self.rule(x[..., self.n: 2 * self.n])
        h, _ = self.rnn(torch.cat([bound, x[..., -1:]], -1))
        return self.head(h).squeeze(-1).sum(dim=1)


def train_pairs(corpus, rows: list[dict]) -> list:
    mine = jalon1.registry_rows(rows, FIT, "fit")
    return option_e.two_rule_pairs(corpus, mine) + option_e.same_delay_pairs(corpus, mine, random.Random(jalon1.SEED))


def shuffle_k(items: list, rng: random.Random) -> list:
    """Control: every training side keeps its trace but takes the deadline of another side drawn at random, so k
    carries no information at training (evaluation reads the true k). A model that reads k must fall to the level
    of a k-blind energy: 0 on the gate, since its verdict cannot switch."""
    ks = [side[0, -1].item() for item in items for side in item]
    rng.shuffle(ks)
    out, it = [], iter(ks)
    for pos, neg in items:
        pos, neg = pos.clone(), neg.clone()
        pos[:, -1], neg[:, -1] = next(it), next(it)
        out.append((pos, neg))
    return out


def fit_model(items: list, steps: int, seed: int, model_name: str):
    torch.manual_seed(seed)
    n_in = items[0][0].shape[-1]
    model = {"gru": G.Counter, "transformer": G.Attention, "match": Match}[model_name](n_in)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng, step, curve = random.Random(seed), 0, []
    while step < steps:
        for chunk in G.batches(items, 64, rng):
            pos = model(torch.stack([p for p, _ in chunk]))
            neg = model(torch.stack([n for _, n in chunk]))
            loss = margin_loss(pos.double(), neg.double(), margin=0.5, alpha=1e-2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step % 1000 == 0:
                curve.append((step, round(loss.item(), 4)))
            if step >= steps:
                break
    return model, curve


def energy_table(model, cache, corpus, rows: list[dict], grid, use_k: bool) -> np.ndarray:
    out = np.full((len(rows), len(grid)), np.nan)
    by_length: dict[int, list] = {}
    for ij, pair in bascule.registry_items(corpus, rows, grid):
        by_length.setdefault(pair.length, []).append((ij, pair))
    model.eval()
    with torch.no_grad():
        for group in by_length.values():
            for start in range(0, len(group), 2048):
                chunk = group[start:start + 2048]
                energy = model(torch.stack([G.signal(cache, p, "positive", use_k) for _, p in chunk]))
                for ((i, j), _), e in zip(chunk, energy.double().tolist()):
                    out[i, j] = e
    model.train()
    return out


def main(inputs: str = "bits", steps: int = 4000, seeds: int = 3, model_name: str = "gru", k_mode: str = "real") -> dict:
    G.RAW = inputs == "raw"
    started = time.time()
    corpus = load_corpus(ROOT / "data/corpus_j1")
    rows = json.loads((ROOT / "data/corpus_j1/option_e.json").read_text())["traces"]
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    pairs = train_pairs(corpus, rows)
    registry = [p for name in ("fit",) for _, p in bascule.registry_items(corpus, jalon1.registry_rows(rows, FIT, name), (4,))]
    registry += [p for name in jalon1.REGISTRIES for _, p in bascule.registry_items(corpus, jalon1.registry_rows(rows, DEV, name), (4,))]
    cache.warm(pairs + registry, processes=6)
    checked = check_bits(cache, corpus, jalon1.registry_rows(rows, FIT, "fit"))
    use_k = k_mode != "hidden"
    items = G.tensors(cache, pairs, use_k)
    if k_mode == "shuffled":
        items = shuffle_k(items, random.Random(jalon1.SEED))
    prepared = time.time() - started
    tag = f"{model_name}_{inputs}{'_canon' if G.CANON else ''}_{steps}" + ("" if k_mode == "real" else f"_k{k_mode}")
    runs, rights = [], {name: [] for name in jalon1.REGISTRIES}
    for seed in range(seeds):
        t0 = time.time()
        model, curve = fit_model(items, steps, seed, model_name)
        with torch.no_grad():
            train_acc = float(np.mean([paired_ranking_accuracy(model(torch.stack([p for p, _ in c])),
                                                                model(torch.stack([n for _, n in c]))) for c in G.batches(items, 4096)]))
        summary, _ = jalon1.evaluate_tables(
            lambda mine, grid: energy_table(model, cache, corpus, mine, grid, use_k), rows, DEV)
        for name in jalon1.REGISTRIES:
            rights[name].append(summary["registries"][name].pop("right_per_trace"))
        runs.append({"seed": seed, "loss_curve": curve, "train_pair_accuracy": train_acc,
                     "seconds": round(time.time() - t0, 1), **summary})
        print(json.dumps({"seed": seed, "theta": summary["theta"], "fit_bal": summary["fit_balanced_accuracy"],
                          "main_right": summary["registries"]["main"]["right"],
                          "pairs": summary["registries"]["main"]["pairs"]}), flush=True)
    combined = {name: bascule.combined(rights[name], jalon1.registry_rows(rows, DEV, name)) for name in jalon1.REGISTRIES}
    report = {"model": model_name, "inputs": inputs, "k_mode": k_mode, "canonical_names": G.CANON, "steps": steps, "n_pairs": len(items),
              "check_bits": checked, "prepare_seconds": round(prepared, 1), "runs": runs, "combined": combined,
              "gate": bascule.gate(combined["main"]), "seconds": round(time.time() - started, 1)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"gate": report["gate"], "combined_main": combined["main"]}, indent=1))
    return report


if __name__ == "__main__":
    a = sys.argv[1:]
    main(*a[:1], *(int(x) for x in a[1:3]), *a[3:5])
