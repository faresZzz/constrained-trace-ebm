"""Does a model learn at all? Training loss and in-batch paired accuracy on fit only (no dev), N steps."""
import json, random, sys, time
from pathlib import Path
import torch
from constrained_trace_ebm import config, jalon1, option_e, train
from constrained_trace_ebm.dataset import FIT, load_corpus
from constrained_trace_ebm.losses import margin_loss, paired_ranking_accuracy
arm, steps = sys.argv[1], int(sys.argv[2])
corpus = load_corpus(Path("data/corpus_j1"))
rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
fit = jalon1.examples(corpus, rows, FIT)
cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
torch.manual_seed(0)
model = train._build_model(arm); model.train()
opt = torch.optim.Adam(model.parameters(), lr=3e-4)
rng = random.Random(0); step = 0; t = time.time(); log = []
while step < steps:
    for batch in train.batches(list(fit), config.BATCH_SIZE, rng):
        pos, neg = train.energies(model, cache, batch, arm)
        loss = margin_loss(pos, neg, margin=0.5, alpha=config.SCALE_REGULARISER_ALPHA)
        opt.zero_grad(); loss.backward(); opt.step(); step += 1
        if step % 10 == 0:
            n = len(batch)
            log.append((step, round(loss.item(), 3), round(paired_ranking_accuracy(pos[-n:], neg[-n:]), 3)))
            print(arm, *log[-1], round((time.time() - t) / step, 2), "s/step", flush=True)
        if step >= steps:
            break
