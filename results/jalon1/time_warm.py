"""Time the parallel warm-up of the marginal cache on the jalon-1 fit and dev examples (17/11)."""
import json, time
from pathlib import Path
from constrained_trace_ebm import jalon1, option_e, train
from constrained_trace_ebm.dataset import DEV, FIT, load_corpus

if __name__ == "__main__":
    corpus = load_corpus(Path("data/corpus_j1"))
    rows = json.loads(Path("data/corpus_j1/option_e.json").read_text())["traces"]
    fit, dev = jalon1.examples(corpus, rows, FIT), jalon1.dev_slice(jalon1.examples(corpus, rows, DEV))
    cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
    for n in (8, 4):
        cache._marginals.clear()
        t = time.time()
        k = cache.warm(fit + dev, processes=n)
        print(n, "processes:", k, "marginals in", round(time.time() - t, 1), "s", flush=True)
    print("MB", round(sum(m.numel() * m.element_size() for m in cache._marginals.values()) / 2**20))
