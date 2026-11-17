"""Why M2 diverged in the pilot: size of the state u along the iterations, and of the energy, at initialisation."""
import json, random, torch
from constrained_trace_ebm import jalon1, option_e, train
from constrained_trace_ebm.dataset import load_corpus, FIT
from constrained_trace_ebm.model_v2 import RecursiveEnergy
torch.manual_seed(0)
corpus = load_corpus("data/corpus_j1")
rows = [r for r in json.load(open("data/corpus_j1/option_e.json"))["traces"] if r["registry"] == "fit" and r["horizon"] == 22][:64]
batch = option_e.two_rule_pairs(corpus, rows)
cache = train.FeatureCache(corpus, option_e.extra_specs(corpus, rows))
x = train._stack(cache, batch, "positive", "global")
for final_norm in (False, True):
    m = RecursiveEnergy(marks=False); m.eval()
    e_x, pad, n = m._tokens(**{k: v.to(torch.float64) for k, v in x.items()})
    u = torch.zeros_like(e_x); norms = []
    for it in range(32):
        out = m._f(u + e_x, pad)
        if final_norm:
            out = torch.nn.functional.rms_norm(out, (out.shape[-1],))
        u = u + 0.95 * (out - u)
        norms.append(round(u.norm(dim=-1).mean().item(), 1))
    E, _ = m._energy(u, n, 22, x["slot_mask"], x["step_mask"])
    print("final_norm", final_norm, "|e_x|", round(e_x.norm(dim=-1).mean().item(), 2), "|u| by iteration", norms[::4], norms[-1], "|E| mean", round(E.abs().mean().item(), 1))
