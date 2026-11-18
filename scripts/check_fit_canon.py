"""Fit test, canonical names, both ways: the renaming keeps trace and rule linked, and a renaming that forgets the trace is caught. Run: .venv/bin/python scripts/check_fit_canon.py"""
import json, os, random, runpy, sys
os.environ["FIT_CANON"] = "1"
from pathlib import Path
ns = runpy.run_path("scripts/fit_test_jalon1.py", run_name="fit")
from constrained_trace_ebm import train, option_e, features as F
from constrained_trace_ebm.dataset import load_corpus
corpus = load_corpus(Path("data/corpus_j1"))
rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
fit = [r for r in rows if r["registry"] == "fit"]
machines = sorted({r["fsm_hash"] for r in fit})[:3]
pairs = ns["pairs_of"](corpus, fit, machines)[:200]
cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))

def check(stack):
    for batch in train.batches(pairs, 32, rng=None):
        for side in ("positive", "negative"):
            x = stack(cache, batch, side, "global")
            for b, e in enumerate(batch):
                respond, _ = option_e.split_rule(cache.spec(e.spec_for(side)))
                props = x["spec_properties"][b]
                slot = [p for p in range(props.shape[0]) if props[p, F._TYPE_OFFSET + F._TYPE_INDEX["respond_within"]] > 0.5][0]
                assert props[slot, F._TRIGGER_OFFSET:F._TRIGGER_OFFSET + F.N_EVENTS].argmax() == 0
                assert props[slot, F._RESPONSE_OFFSET:F._RESPONSE_OFFSET + F.N_ATOMIC_PROPS].argmax() == 0
                events = e.positive if side == "positive" else e.negative
                assert int(x["event_dist"][b][:, 0].sum()) == sum(ev == respond.trigger for ev in events)

check(train._stack); print("real renaming: ok")
def forgets_trace(cache, batch, side, arm):
    x = ns["_stack"](cache, batch, side, arm); y = train._stack(cache, batch, side, arm)
    y["event_dist"] = x["event_dist"]; return y
try:
    check(forgets_trace); print("MUTANT NOT CAUGHT")
except AssertionError:
    print("renaming that forgets the trace: caught")
