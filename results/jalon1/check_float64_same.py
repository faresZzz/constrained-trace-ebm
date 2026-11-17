"""Float64 path unchanged by the GPU/bf16 changes of 17/11: energies and gradients, old code vs new, bitwise.
Run once on each version: python results/jalon1/check_float64_same.py <out.pt>; then compare the two files."""
import random, sys
import torch
from constrained_trace_ebm import option_e as E, train
from constrained_trace_ebm.dataset import load_corpus
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.pairs import PrefixPair

if len(sys.argv) > 2:  # negative check: a float32 run must NOT compare equal
    from constrained_trace_ebm.model import set_compute_dtype
    set_compute_dtype(getattr(torch, sys.argv[2]))
corpus = load_corpus()
spec_id = min(corpus.specs)
record = corpus.specs[spec_id]
events = E.WalkTable(record.spec, 22).sample(6, False, random.Random(0))
specs = {planning_hash(E.spec_at(record.spec, k)): E.spec_at(record.spec, k) for k in range(4, 13)}
batch = [PrefixPair(f"t{k}", sid, record.fsm_hash, "registry", 22, "matched", 22, events, events, None, None)
         for k, sid in zip(range(4, 13), specs)]
cache = train.FeatureCache(corpus, specs)
out = {}
for arm in ("global", "c2", "m2_number", "m2_marks"):
    torch.manual_seed(0)
    model = train._build_model(arm)
    inputs = train._stack(cache, batch, "positive", arm)
    model.eval()
    with torch.no_grad():
        out[f"{arm}/eval"] = model(**inputs).energy
    model.train()
    torch.manual_seed(1)
    energy = model(**inputs).energy
    energy.sum().backward()
    out[f"{arm}/train"] = energy.detach()
    out[f"{arm}/grad"] = torch.cat([p.grad.reshape(-1) for p in model.parameters() if p.grad is not None])
torch.save(out, sys.argv[1])
print({k: (v.dtype, tuple(v.shape)) for k, v in out.items()})
