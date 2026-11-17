"""Time option-E build on corpus v2 (code check only; the jalon-1 corpus uses the 1.a base)."""
import time, json, sys
from constrained_trace_ebm import option_e as E
from constrained_trace_ebm.dataset import load_corpus
c = load_corpus()
t = time.time()
r = E.build(c, 20261116, n_fit=4, n_eval=4)
print(f"{time.time()-t:.0f} s, {len(r['traces'])} traces")
print(json.dumps(r["counts"], indent=1))
