"""Where a training step goes on the Mac: data stacking vs model, float64 vs float32 (17/11, budget question)."""
import collections, json, random, time
from pathlib import Path
import torch
from constrained_trace_ebm import jalon1, model as m1, model_v2 as m2, option_e, train
from constrained_trace_ebm.dataset import FIT, load_corpus

corpus = load_corpus(Path("data/corpus_j1"))
rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
fit = jalon1.examples(corpus, rows, FIT)
print("fit examples", len(fit), collections.Counter(e.tier for e in fit), "epoch steps", len(fit) // 64)
print("lengths", collections.Counter(e.length for e in fit).most_common(4))
cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
batches = train.batches(fit, 64, random.Random(0))[:6]
for arm in ("global", "m2_number", "m2_marks"):
    for dtype in (torch.float64, torch.float32):
        m1._DTYPE = m2._DTYPE = dtype  # the models cast their inputs to this module constant
        model = train._build_model(arm).to(dtype); model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        t_stack = t_model = 0.0
        for i, b in enumerate(batches):
            t = time.time()
            pos = {k: v.to(dtype) for k, v in train._stack(cache, b, "positive", arm).items()}
            neg = {k: v.to(dtype) for k, v in train._stack(cache, b, "negative", arm).items()}
            t1 = time.time()
            loss = torch.relu(0.5 + model(**pos).energy - model(**neg).energy).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            t2 = time.time()
            if i:  # first batch warms the caches
                t_stack += t1 - t; t_model += t2 - t1
        n = len(batches) - 1
        print(arm, str(dtype)[6:], "stack %.3f s, model %.3f s per step" % (t_stack / n, t_model / n))
