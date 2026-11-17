"""Time the step-7 energy table of a pilot M2 checkpoint on 200 fit traces (5 deadlines each)."""
import json, sys, time
from pathlib import Path
import torch
from constrained_trace_ebm import bascule, option_e, train
from constrained_trace_ebm.dataset import load_corpus

corpus = load_corpus(Path("data/corpus_j1"))
rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
payload = torch.load(sys.argv[1], weights_only=False)
model = train._build_model(payload["arm"]); model.load_state_dict(payload["state_dict"])
fit = [r for r in rows if r["registry"] == "fit"][:200]
t = time.time()
bascule.model_table(model, cache, corpus, fit, option_e.SEEN_DELAYS, payload["arm"])
print(payload["arm"], round((time.time() - t) / (len(fit) * 5), 4), "s per (trace, deadline)")
