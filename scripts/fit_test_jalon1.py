"""Jalon 1 diagnosis: can a model even fit the same-delay pairs? (exploratory, not part of the frozen protocol)

    python scripts/fit_test_jalon1.py <arm> [steps] [machines]      # one arm; results in results/jalon1/fit_test/

The full run left every learned arm at the delay-only level, and the threshold-free same-delay test stayed
at 0.57-0.64 even on the training machines. This script asks the smallest question behind that: trained on
nothing but same-delay pairs ("one rule, two traces of the same cell: k* <= d against k* > d") of a few fit
machines, does the model reach about 1.0 on those very pairs? Same model code, grid point 0, float32 on the
CPU, as in the full run. Measured: the pair accuracy on the training pairs along training (the selection
set is the training set, on purpose), then on held-out pairs of the same machines and on other machines.
"""

from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import torch

from constrained_trace_ebm import config, option_e, train
from constrained_trace_ebm import features as F
from constrained_trace_ebm.dataset import FIT, load_corpus
from constrained_trace_ebm.losses import paired_ranking_accuracy

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/jalon1/fit_test"
SEED = 20261118
DEVICE = os.environ.get("FIT_DEVICE", "cpu")  # "cuda" on a rented card


# Four runs side by side on one card each warm their cache with a process pool: the default way torch passes
# tensors between processes (file descriptors) ran out on Vast (18/11, "received 0 items of ancdata").
torch.multiprocessing.set_sharing_strategy("file_system")

_guard = train.assert_no_heldout


def _fit_only(examples, corpus, allowed):
    """Here the selection set is the training set on purpose (we measure the fit, not a selection), so the
    guard of `train_one` that wants dev examples for selection is asked for fit examples instead; every
    example is still checked to come from fit, and nothing from dev or test_structural is read."""
    return _guard(examples, corpus, {FIT})


train.assert_no_heldout = _fit_only


# Canonical names (FIT_CANON=1, 18/11): every example is renamed so that its rule's trigger is event 0 and its
# response is atomic proposition 0, the same swap applied to the trace, the machine and every property slot.
# The automaton and the verdict are unchanged (a renaming); only the symbols the model must link change. If the
# models then generalise to other machines, what blocked them is linking the rule's symbols to the trace's.
CANON = os.environ.get("FIT_CANON") == "1"
_stack = train._stack


def _swap(n: int, i: int) -> list[int]:
    perm = list(range(n))
    perm[0], perm[i] = perm[i], perm[0]
    return perm


def _canonical_stack(cache, batch, side, arm):
    inputs = _stack(cache, batch, side, arm)
    for b, example in enumerate(batch):
        respond, _ = option_e.split_rule(cache.spec(example.spec_for(side)))
        pe = _swap(F.N_EVENTS, F._EVENT_INDEX[respond.trigger])
        pp = _swap(F.N_ATOMIC_PROPS, F._PROP_INDEX[respond.response])
        inputs["event_dist"][b] = inputs["event_dist"][b][:, pe]
        inputs["spec_transitions"][b] = inputs["spec_transitions"][b][:, pe, :]
        inputs["spec_labels"][b] = inputs["spec_labels"][b][:, pp]
        props = inputs["spec_properties"][b]
        for offset, perm in ((F._PROPS_OFFSET, pp), (F._TRIGGER_OFFSET, pe), (F._RESPONSE_OFFSET, pp)):
            props[:, offset:offset + len(perm)] = props[:, offset:offset + len(perm)][:, perm]
    return inputs


if CANON:
    train._stack = _canonical_stack


def pairs_of(corpus, rows: list[dict], machines: list[str]):
    mine = [r for r in rows if r["fsm_hash"] in set(machines)]
    return option_e.same_delay_pairs(corpus, mine, random.Random(SEED))


def accuracy(model, cache, examples, arm: str) -> float:
    model.eval()
    correct = 0
    with torch.no_grad():
        for batch in train.batches(examples, config.BATCH_SIZE, rng=None):
            pos, neg = train.energies(model, cache, batch, arm)
            correct += paired_ranking_accuracy(pos, neg) * len(batch)
    return correct / len(examples)


def main(arm: str, steps: int = 1500, n_machines: int = 4) -> dict:
    corpus = load_corpus(ROOT / "data/corpus_j1")
    rows = json.loads((ROOT / "data/corpus_j1/option_e.json").read_text())["traces"]
    fit = [r for r in rows if r["registry"] == "fit"]
    machines = sorted({r["fsm_hash"] for r in fit})
    seen, other = machines[:n_machines], machines[n_machines:2 * n_machines]
    pairs = pairs_of(corpus, fit, seen)
    random.Random(SEED).shuffle(pairs)
    cut = int(0.8 * len(pairs))
    train_pairs, held_out = pairs[:cut], pairs[cut:]
    unseen = pairs_of(corpus, fit, other)
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    cache.warm(train_pairs + held_out + unseen, processes=2)
    tag = f"{arm}{'_canon' if CANON else ''}_m{n_machines}_{steps}"
    out_dir = OUT / tag
    started = time.time()
    result = train.train_one(
        corpus, arm=arm, grid_index=0, model_seed=0, checkpoint_dir=out_dir, budget=steps,
        frozen=config.FrozenConfig(dev_eval_every_steps=min(250, steps)),
        training_examples=train_pairs, dev_examples=train_pairs, cache=cache, declare_moment=False,
        precision="float32", device=DEVICE)
    payload = torch.load(next(out_dir.glob(f"{arm}_g0_s0.pt")), weights_only=False, map_location="cpu")
    model = train._build_model(arm)
    model.load_state_dict(payload["state_dict"])
    model.to(DEVICE)  # float64, as every measure of the project; on a card it only goes faster
    report = {
        "arm": arm, "steps": steps, "machines": n_machines, "n_train": len(train_pairs), "n_held_out": len(held_out),
        "n_unseen": len(unseen), "train_seconds": round(time.time() - started, 1),
        "train_curve": [(p["step"], round(p["dev_accuracy"], 4)) for p in result.dev_curve],
        "best_train_accuracy": result.best_dev_accuracy, "best_step": result.best_step, "final_loss": result.final_loss,
        "held_out_same_machines": accuracy(model, cache, held_out, arm),
        "other_machines": accuracy(model, cache, unseen, arm) if unseen else None,
    }
    report["canonical_names"] = CANON
    (OUT / f"{tag}.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))
