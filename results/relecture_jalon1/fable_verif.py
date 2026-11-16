import collections, dataclasses
from pathlib import Path
from constrained_trace_ebm import dataset, oracle, validate, monitors, fsm as F
from constrained_trace_ebm.properties import RespondWithin
from constrained_trace_ebm.fsm import Spec, Trace, derive_states

c = dataset.load_corpus(Path("data/corpus_v2"))
print("roots par split", collections.Counter(r.tuning_split for r in c.roots.values()))
print("specs par split", collections.Counter(c.roots[s.fsm_hash].tuning_split for s in c.specs.values()))
# distinct RespondWithin par machine
d = collections.defaultdict(set)
for s in c.specs.values():
    for p in s.spec.properties:
        if isinstance(p, RespondWithin): d[s.fsm_hash].add((p.trigger, p.response, p.k))
print("nb RW distincts par machine", collections.Counter(len(v) for v in d.values()))
print("nb (trigger,response) distincts par machine", collections.Counter(len({x[:2] for x in v}) for v in d.values()))
print("nb RW par spec", collections.Counter(sum(isinstance(p, RespondWithin) for p in s.spec.properties) for s in c.specs.values()))

def with_k(spec, k):
    props = tuple(dataclasses.replace(p, k=k) if isinstance(p, RespondWithin) else p for p in spec.properties)
    return Spec(fsm=spec.fsm, properties=props, goal=spec.goal)

def rw(spec): return next(p for p in spec.properties if isinstance(p, RespondWithin))

def kstar(spec, events):
    p = rw(spec); st = derive_states(spec.fsm, events); L = len(st) - 1
    best, mech = 0, None
    for i, e in enumerate(events):
        if e != p.trigger: continue
        l = next((j for j in range(1, L - i + 1) if p.response in spec.fsm.labels.get(st[i + j], frozenset())), None)
        v = l if l is not None else L - i + 1
        if v > best: best, mech = v, ("repondu" if l is not None else "tronque")
    return best, mech

# (a) k=11 avec le code actuel
s0 = next(iter(c.specs.values())).spec
p0 = next(iter(c.pairs))
try:
    oracle.check(with_k(p0.spec, 11), Trace(events=p0.positive)); print("k=11: accepte")
except Exception as e: print("k=11 ->", type(e).__name__, str(e)[:90])

# (b) enonce 1 contre oracle.check, k=1..10, sur toutes les traces du corpus
dis = n = 0
W1 = []
for pr in c.pairs:
    for ev in (pr.positive, pr.negative):
        base = Spec(fsm=pr.spec.fsm, properties=tuple(p for p in pr.spec.properties if not isinstance(p, RespondWithin)), goal=pr.spec.goal)
        try: w = oracle.check(base, Trace(events=ev)).valid
        except Exception: w = None
        ks, mech = kstar(pr.spec, ev)
        for k in range(1, 11):
            try: v = oracle.check(with_k(pr.spec, k), Trace(events=ev)).valid
            except Exception as e: continue
            n += 1
            if w is not None and v != (w and k >= ks): dis += 1
        if w: W1.append((pr.tuning_split, pr.horizon, pr.fsm_hash, ks, mech, len(ev)))
print("enonce 1: cas", n, "desaccords", dis)
print("traces W=1:", len(W1))
print("k* (toutes):", sorted(collections.Counter(x[3] for x in W1).items()))
print("k* par horizon:", {h: sorted(collections.Counter(x[3] for x in W1 if x[1] == h).items()) for h in (14, 22, 30)})
print("mecanisme pour k*>=4:", collections.Counter(x[4] for x in W1 if x[3] >= 4))
print("mecanisme par k*:", {k: dict(collections.Counter(x[4] for x in W1 if x[3] == k)) for k in range(4, 14)})
mx = collections.defaultdict(int)
for x in W1: mx[x[2]] = max(mx[x[2]], x[3])
print("k* max observe par machine:", sorted(collections.Counter(mx.values()).items()))

# (c) M_MAX si K_MAX est releve a 12
validate.K_MAX = 12
monitors._CACHE.clear()
for k in (3, 10, 11, 12):
    bad = 0
    for s in c.specs.values():
        for sp in (with_k(s.spec, k), with_k(s.spec, k).planning_spec() if s.spec.goal else None):
            if sp is None: continue
            try: monitors.compile_monitor(sp)
            except monitors.SpecTooLargeError: bad += 1
            except Exception as e: bad += 1; err = type(e).__name__
    print("k =", k, ": compilations refusees (verif + planning) sur", 2 * len(c.specs), "->", bad)
