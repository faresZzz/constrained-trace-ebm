"""Independent review of the jalon-1 diagnosis (exploratory, outside the frozen protocol, 2026-11-19).

    python scripts/gate_test_review.py <seeds> <config> [<config> ...]   # results in results/jalon1/gate_test_review/
    config = model:hidden:layers:steps:rename[:k_mode]
      model   gru      the Counter of fit_test_gru on the raw inputs (the journal's "GRU, raw + k")
              mlp_gru  a per-step MLP (generic: it does not know which input column is what) before the same GRU
              tied     one shared code for the step's event and the rule's trigger, one for labels and response,
                       compared by a dot product, then the GRU (piece 1 of the proposed M3)
      rename  0, or 1 = every training example has its event names and its proposition names permuted at random,
              the same permutation on the trace and on the rule (evaluation keeps the corpus names)
      k_mode  real (default) or hidden (k = 0 everywhere: the control that must fall to 0)

The journal reads the raw GRU's failure on the gate (0.178 / 0.224) as "the link between the rule's symbols and
the trace's cannot be learned from these data". Two facts question that reading: the corpus has 6 events and 6
propositions, and all 36 (trigger, response) couples are in fit (the 22 couples of dev too); and that GRU ranks
only 0.87 of its own training pairs after 4 epochs. So the question asked here: is the failure one of fitting
(a 32-unit single-layer GRU must bind and count in the same step), or one of principle?

Everything else is `gate_test_gru.py` unchanged: same option-E pairs of fit, same margin loss, same threshold
frozen on fit, same registries, same machine bootstrap, same gate.

Checks in both directions before training (rule 31): the two rule-relative bits recomputed from the raw inputs
by a dot product equal `bits_signal` on every checked example, also after a random renaming; a renaming applied
to the trace but not to the rule (a realistic slip) does not.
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
from constrained_trace_ebm import features as F
from constrained_trace_ebm.dataset import DEV, FIT, load_corpus
from constrained_trace_ebm.losses import margin_loss, paired_ranking_accuracy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/jalon1/gate_test_review"

_spec = importlib.util.spec_from_file_location("gate_test_gru", ROOT / "scripts/gate_test_gru.py")
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
G = T.G

NE, NP = F.N_EVENTS, F.N_ATOMIC_PROPS
EV, AR, TR, RE, K = slice(0, NE), slice(NE, NE + NP), slice(NE + NP, 2 * NE + NP), slice(2 * NE + NP, 2 * NE + 2 * NP), 2 * NE + 2 * NP


# ---------------------------------------------------------------------------
# 1. Renaming, and its check in both directions.
# ---------------------------------------------------------------------------

def renaming(batch: int, gen: torch.Generator, rule_too: bool = True) -> torch.Tensor:
    """Column index [B, n_in]: one permutation of the events and one of the propositions per example, applied to
    the trace and (unless `rule_too` is False: the slip the check must catch) to the rule."""
    pe = torch.argsort(torch.rand(batch, NE, generator=gen), dim=1)
    pp = torch.argsort(torch.rand(batch, NP, generator=gen), dim=1)
    keep_e, keep_p = torch.arange(NE).expand(batch, -1), torch.arange(NP).expand(batch, -1)
    return torch.cat([pe, NE + pp, NE + NP + (pe if rule_too else keep_e),
                      2 * NE + NP + (pp if rule_too else keep_p), torch.full((batch, 1), K)], dim=1)


def renamed(x: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    return x.gather(2, index[:, None, :].expand(-1, x.shape[1], -1))


def bits_of_raw(x: torch.Tensor) -> torch.Tensor:
    """The two rule-relative bits, as dot products of the raw inputs."""
    return torch.stack([(x[..., EV] * x[..., TR]).sum(-1), (x[..., AR] * x[..., RE]).sum(-1)], dim=-1)


def check_renaming(cache, pairs: list, n: int = 512) -> dict:
    rng, gen = random.Random(0), torch.Generator().manual_seed(0)
    same = kept = slipped = total = 0
    for pair in rng.sample(pairs, n):
        raw = G.raw_signal(cache, pair, "positive", True)[None]
        bits = G.bits_signal(cache, pair, "positive", True)[None, :, :2]
        same += bool(torch.equal(bits_of_raw(raw).round(), bits.round()))
        kept += bool(torch.equal(bits_of_raw(renamed(raw, renaming(1, gen))).round(), bits.round()))
        slipped += bool(torch.equal(bits_of_raw(renamed(raw, renaming(1, gen, rule_too=False))).round(), bits.round()))
        total += 1
    out = {"raw_bits_equal": same / total, "renamed_bits_equal": kept / total, "trace_only_renaming_equal": slipped / total}
    if same != total or kept != total or slipped == total:
        raise SystemExit(f"check_renaming failed: {out}")
    return out


# ---------------------------------------------------------------------------
# 2. Models: all read the raw inputs; none is given the link.
# ---------------------------------------------------------------------------

class Gru(nn.Module):
    def __init__(self, n_in: int, hidden: int, layers: int) -> None:
        super().__init__()
        self.rnn = nn.GRU(n_in, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(x)
        return self.head(h).squeeze(-1).sum(dim=1)


class MlpGru(nn.Module):
    """A per-step MLP on the whole raw step, then the GRU. Generic: no column is singled out."""

    def __init__(self, n_in: int, hidden: int, layers: int, d: int = 8) -> None:
        super().__init__()
        self.front = nn.Sequential(nn.Linear(n_in, 64), nn.ReLU(), nn.Linear(64, d))
        self.rnn = nn.GRU(d + 1, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        h, _ = self.rnn(torch.cat([self.front(x), x[..., K:]], -1))
        return self.head(h).squeeze(-1).sum(dim=1)


class Tied(nn.Module):
    """Piece 1 of the proposed M3: the step's event and the rule's trigger share one learned code, the labels of
    the state reached and the rule's response another; each couple is compared by a dot product."""

    def __init__(self, n_in: int, hidden: int, layers: int, d: int = 8) -> None:
        super().__init__()
        self.phi, self.psi = nn.Linear(NE, d, bias=False), nn.Linear(NP, d, bias=False)
        self.rnn = nn.GRU(3, hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        a = (self.phi(x[..., EV]) * self.phi(x[..., TR])).sum(-1, keepdim=True)
        r = (self.psi(x[..., AR]) * self.psi(x[..., RE])).sum(-1, keepdim=True)
        h, _ = self.rnn(torch.cat([a, r, x[..., K:]], -1))
        return self.head(h).squeeze(-1).sum(dim=1)


class Exact(nn.Module):
    """The link imposed, not learned: the two bits by exact equality (`bits_of_raw`, no parameter), then a
    recurrent cell. `cell` = GRU (the journal's "bits" model, rebuilt from the raw inputs) or LSTM (an additive
    cell state: the counter does not saturate, which is what the delays 10 to 12 ask). `keep_raw` appends the
    bits to the raw step instead of replacing it (the general form: the rule marks the trace, the trace stays)."""

    def __init__(self, n_in: int, hidden: int, layers: int, cell: str = "gru", keep_raw: bool = False) -> None:
        super().__init__()
        self.keep_raw = keep_raw
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = rnn(3 + (n_in - 1 if keep_raw else 0), hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):
        parts = [bits_of_raw(x), x[..., K:]] + ([x[..., :K]] if self.keep_raw else [])
        h, _ = self.rnn(torch.cat(parts, -1))
        return self.head(h).squeeze(-1).sum(dim=1)


MODELS = {"gru": Gru, "mlp_gru": MlpGru, "tied": Tied,
          "exact_gru": lambda n, h, layers: Exact(n, h, layers, "gru"),
          "exact_lstm": lambda n, h, layers: Exact(n, h, layers, "lstm"),
          "marks_gru": lambda n, h, layers: Exact(n, h, layers, "gru", keep_raw=True)}


# ---------------------------------------------------------------------------
# 3. Train on the option-E pairs of fit (as gate_test_gru), measure on the gate.
# ---------------------------------------------------------------------------

def fit_model(items: list, model_name: str, hidden: int, layers: int, steps: int, rename: bool, seed: int):
    torch.manual_seed(seed)
    model = MODELS[model_name](items[0][0].shape[-1], hidden, layers)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng, gen, step = random.Random(seed), torch.Generator().manual_seed(seed), 0
    while step < steps:
        for chunk in G.batches(items, 64, rng):
            pos, neg = torch.stack([p for p, _ in chunk]), torch.stack([n for _, n in chunk])
            if rename:
                index = renaming(len(chunk), gen)
                pos, neg = renamed(pos, index), renamed(neg, index)
            loss = margin_loss(model(pos).double(), model(neg).double(), margin=0.5, alpha=1e-2)
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
            if step >= steps:
                break
    return model


def pair_accuracy(model, items: list) -> float:
    with torch.no_grad():
        return float(np.average(
            [paired_ranking_accuracy(model(torch.stack([p for p, _ in c])), model(torch.stack([n for _, n in c])))
             for c in G.batches(items, 4096)], weights=[len(c) for c in G.batches(items, 4096)]))


def k_star_and_origin(trigger: torch.Tensor, response: torch.Tensor) -> tuple[int, bool]:
    """k* from the two bits (as `gate_test_gru.k_star_of_bits`), and whether an obligation still open at the end
    of the trace reaches it (the main registry keeps only k* reached by an observed response)."""
    length, best, from_end = len(trigger), 0, False
    for i in torch.nonzero(trigger > 0.5).flatten().tolist():
        later = torch.nonzero(response[i:] > 0.5).flatten()
        value, opened = (int(later[0]) + 1, False) if len(later) else (length - i + 1, True)
        if value > best or (value == best and opened):
            best, from_end = value, opened
    return best, from_end


def swapped_rule(model, ctx: dict, theta: float, grid=(4, 5, 6, 7, 8, 9)) -> dict:
    """Does the model read WHICH event triggers? (protocol measure 5, left unreadable on the registries.)
    On every trace of dev main, the rule's trigger is replaced by another event; the trace does not change.
    Kept: the swaps whose new k* is in 5..9, reached by an observed response, and differs from the old k*.
    A model that reads the trigger switches at the new k* (`right_new` high) and no longer at the old one
    (`right_old` low); a model that found k* in the trace alone does the opposite. Both directions in one table."""
    cases: dict[int, list] = {}
    for raw, old in ctx["dev_main_raw"]:
        response = bits_of_raw(raw)[:, 1]
        current = int(raw[0, TR].argmax())
        for event in range(NE):
            if event == current:
                continue
            new, from_end = k_star_and_origin(raw[:, EV][:, event], response)
            if from_end or not 5 <= new <= 9 or new == old:
                continue
            x = raw.clone()
            x[:, TR] = 0.0
            x[:, NE + NP + event] = 1.0
            cases.setdefault(len(raw), []).append((x, new, old))
    right_new, right_old = [], []
    ks = torch.tensor(grid, dtype=torch.float32) / 10.0
    model.eval()
    with torch.no_grad():
        for group in cases.values():
            for start in range(0, len(group), 512):
                chunk = group[start:start + 512]
                x = torch.stack([c[0] for c in chunk])[:, None].repeat(1, len(grid), 1, 1)  # [B, G, T, n_in]
                x[..., K] = ks[None, :, None]
                energy = model(x.flatten(0, 1)).double().reshape(len(chunk), len(grid)).numpy()
                v = bascule.verdicts(energy, theta)
                right_new += (v == bascule.truth([c[1] for c in chunk], grid)).all(axis=1).tolist()
                right_old += (v == bascule.truth([c[2] for c in chunk], grid)).all(axis=1).tolist()
    model.train()
    return {"n_swaps": len(right_new), "right_new": float(np.mean(right_new)), "right_old": float(np.mean(right_old))}


def run(config: str, seeds: int, ctx: dict) -> dict:
    parts = config.split(":")
    model_name, (hidden, layers, steps, rename) = parts[0], (int(x) for x in parts[1:5])
    k_mode = parts[5] if len(parts) > 5 else "real"
    use_k = k_mode != "hidden"
    items = ctx["items"] if use_k else ctx["items_no_k"]
    n_two = ctx["n_two_rule"]
    runs, rights = [], {name: [] for name in jalon1.REGISTRIES}
    for seed in range(seeds):
        t0 = time.time()
        model = fit_model(items, model_name, hidden, layers, steps, bool(rename), seed)
        summary, _ = jalon1.evaluate_tables(
            lambda mine, grid: T.energy_table(model, ctx["cache"], ctx["corpus"], mine, grid, use_k), ctx["rows"], DEV)
        for name in jalon1.REGISTRIES:
            rights[name].append(summary["registries"][name].pop("right_per_trace"))
        line = {"seed": seed, "train_two_rule": pair_accuracy(model, items[:n_two]),
                "train_same_delay": pair_accuracy(model, items[n_two:]),
                "fit_bal": summary["fit_balanced_accuracy"], "main_right": summary["registries"]["main"]["right"]["mean"],
                "dev_same_delay": summary["registries"]["main"]["pairs"]["same_delay"],
                "swapped_rule": swapped_rule(model, ctx, summary["theta"]) if use_k else None,
                "seconds": round(time.time() - t0, 1)}
        runs.append({**line, **summary})
        print(json.dumps({"config": config, **line}), flush=True)
    combined = {name: bascule.combined(rights[name], jalon1.registry_rows(ctx["rows"], DEV, name)) for name in jalon1.REGISTRIES}
    report = {"config": config, "seeds": seeds, "n_pairs": len(items), "n_two_rule": n_two, "runs": runs,
              "combined": combined, "gate": bascule.gate(combined["main"])}
    (OUT / (config.replace(":", "_") + f"_s{seeds}.json")).write_text(json.dumps(report, indent=1))
    print(json.dumps({"config": config, "gate": report["gate"],
                      "extra_low": combined["extra"]["right"]["low"], "end_low": combined["end"]["right"]["low"]}), flush=True)
    return report


def main(seeds: int, configs: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    G.RAW = True
    corpus = load_corpus(ROOT / "data/corpus_j1")
    rows = json.loads((ROOT / "data/corpus_j1/option_e.json").read_text())["traces"]
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    mine = jalon1.registry_rows(rows, FIT, "fit")
    two_rule = option_e.two_rule_pairs(corpus, mine)
    pairs = two_rule + option_e.same_delay_pairs(corpus, mine, random.Random(jalon1.SEED))
    registry = [p for _, p in bascule.registry_items(corpus, mine, (4,))]
    registry += [p for name in jalon1.REGISTRIES for _, p in bascule.registry_items(corpus, jalon1.registry_rows(rows, DEV, name), (4,))]
    cache.warm(pairs + registry, processes=4)
    print(json.dumps({"check_renaming": check_renaming(cache, pairs), "n_pairs": len(pairs), "n_two_rule": len(two_rule)}), flush=True)
    ctx = {"corpus": corpus, "rows": rows, "cache": cache, "n_two_rule": len(two_rule), "items": G.tensors(cache, pairs, True)}
    dev_main = jalon1.registry_rows(rows, DEV, "main")
    ctx["dev_main_raw"] = [(G.raw_signal(cache, pair, "positive", True), dev_main[i]["k_star"])
                           for (i, _), pair in bascule.registry_items(corpus, dev_main, (4,))]
    # Both directions for the swap's own arithmetic: with the rule untouched, k* from the raw bits is the registry's.
    agree = np.mean([k_star_and_origin(*bits_of_raw(raw).unbind(-1))[0] == old for raw, old in ctx["dev_main_raw"]])
    late = np.mean([k_star_and_origin(*T.one_step_late(bits_of_raw(raw)).unbind(-1))[0] == old for raw, old in ctx["dev_main_raw"]])
    print(json.dumps({"check_k_star_dev_main": float(agree), "one_step_late": float(late)}), flush=True)
    if agree != 1.0 or late == 1.0:
        raise SystemExit("check_k_star_dev_main failed")
    if any(c.endswith(":hidden") for c in configs):
        ctx["items_no_k"] = G.tensors(cache, pairs, False)
    for config in configs:
        run(config, seeds, ctx)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2:])
