"""Independent enumerated energy maps for the three-way checks."""

from functools import lru_cache
from itertools import combinations, product
from types import SimpleNamespace

import numpy as np

from tests.exact import bruteforce as BF

BETAS = tuple(np.geomspace(0.1, 10, 41))


def gray(k=3):
    words = [()]
    for _ in range(k):
        words = [(x,) + w for x in range(3) for w in (words if x % 2 == 0 else words[::-1])]
    return [[BF.TOY_EVENTS[x] for x in w] for w in words]


def _walk(i, values, neighbours, valid):
    path = [i]
    while not valid[i]:
        j = min(neighbours[i], key=lambda j: (values[j], neighbours[i].index(j)))
        if values[j] >= values[i]:
            break
        path.append(j)
        i = j
    return path


@lru_cache(None)
def toy_map(betas=BETAS, deadline=2, stop_first=False):
    al = BF.TOY_EVENTS
    traces = BF.all_traces(al, 6)
    index = {a: i for i, a in enumerate(traces)}

    def conf(a):
        busy, age, refused = False, 0, 0
        for e in a:
            bad = (not busy and e == 'ack') or (busy and (e == 'req' or (e == 'tick' and age + 1 >= deadline)))
            if bad:
                refused += 1
                if stop_first:
                    break
            elif e == 'req':
                busy, age = True, 0
            elif e == 'ack':
                busy, age = False, 0
            elif busy:
                age += 1
        return refused

    confs = np.array([conf(a) for a in traces])
    # Validity is independent of the deliberately broken skip-count variant.
    sat = [a for a in traces if (BF.toy_valid(a) if deadline == 2 else _valid_deadline(a, deadline))]
    valid = [a in sat for a in traces]
    distances = np.array([[BF.hamming(a, b) for b in sat] for a in traces])
    ds = distances.min(axis=1)
    counts = (distances == ds[:, None]).sum(axis=1)
    neighbours = [[index[b] for b in BF.neighbours(a, al)] for a in traces]
    eb = np.array([-np.log(np.exp(-b * distances).sum(axis=1)) for b in betas]).T
    rows = []
    for i, a in enumerate(traces):
        r1 = []
        for b in betas:
            weights = np.exp(-b * distances[i])
            alive = np.ones(len(sat), dtype=bool)
            out, path = list(a), [i]
            for t in range(6):
                scores = [sum(weights[j] for j, s in enumerate(sat) if alive[j] and s[t] == e) for e in al]
                tied = [x for x, v in enumerate(scores) if v >= max(scores) * (1 - 1e-12)]
                e = a[t] if al.index(a[t]) in tied else al[tied[0]]
                alive &= np.array([s[t] == e for s in sat])
                if out[t] != e:
                    out[t] = e
                    path.append(index[tuple(out)])
            r1.append(path)
        rows.append(dict(trace=list(a), valid=valid[i], E_conf=int(confs[i]), d_opt=int(ds[i]),
                         N_opt=int(counts[i]), E_beta=eb[i].tolist(), r1=r1,
                         greedy=dict(E_conf=_walk(i, confs, neighbours, valid),
                                     d_opt=_walk(i, ds, neighbours, valid),
                                     E_beta=[_walk(i, eb[:, k], neighbours, valid) for k in range(len(betas))])))
    order = gray()
    return dict(alphabet=list(al), T=6, betas=list(betas), rows=order, cols=order,
                grid=[[index[tuple(r + c)] for c in order] for r in order], traces=rows)


def _valid_deadline(a, deadline):
    busy, ticks = False, 0
    for e in a:
        if (busy and e == 'req') or (not busy and e == 'ack'):
            return False
        if e == 'req':
            busy, ticks = True, 0
        elif e == 'ack':
            busy = False
        elif busy:
            ticks += 1
            if ticks >= deadline:
                return False
    return True


def cube():
    traces = BF.all_traces(('0', '1'), 3)
    sat = [tuple(s) for s in ('100', '010', '001')]
    values = [[BF.e_beta(a, sat, b) for b in (0.5, 2.)] for a in traces]
    return dict(betas=[0.5, 2.], traces=[dict(trace=list(a), valid=a in sat, E_beta=values[i],
                valleys=[a not in sat and all(BF.e_beta(n, sat, b) >= values[i][k] - 1e-12
                         for n in BF.neighbours(a, ('0', '1'))) for k, b in enumerate((0.5, 2.))])
                for i, a in enumerate(traces)])


def cut(A, inst, n=41, mix_both=False):
    """Enumerate Sat and sum product probabilities; small automata only."""
    a0 = tuple(inst.start_events)
    sat = [a for a in BF.all_traces(A.alphabet, len(a0)) if A.accepts(a)]
    d = min(BF.hamming(a0, a) for a in sat)
    repairs = sorted(a for a in sat if BF.hamming(a0, a) == d)
    pair = next((a, b) for a, b in combinations(repairs, 2)
                if {t for t in range(len(a0)) if a[t] != a0[t]} !=
                   {t for t in range(len(a0)) if b[t] != a0[t]})
    r1, r2 = pair
    c1 = {t for t in range(len(a0)) if r1[t] != a0[t]}
    c2 = {t for t in range(len(a0)) if r2[t] != a0[t]}
    t1, t2 = min(c1 - c2), min(c2 - c1)
    us = np.linspace(0, 1, n)
    values = []
    for v in us:
        row = []
        for u in us:
            q = [[float(e == x) for x in A.alphabet] for e in a0]
            for t, r, w in ((t1, r1, u), (t2, r2, u if mix_both else v)):
                q[t][A.alphabet.index(a0[t])] = 1 - w
                q[t][A.alphabet.index(r[t])] = w
            p = BF.prob_sat(q, sat, A.alphabet)
            row.append(float(-np.log(p)) if p else None)
        values.append(row)
    return dict(instance_id=inst.instance_id, d_opt=d, fallback=d == 2, t1=t1, t2=t2,
                a0=list(a0), repair1=list(r1), repair2=list(r2),
                events=[[a0[t1], r1[t1]], [a0[t2], r2[t2]]], u=us.tolist(), energy=values)


carte = SimpleNamespace(toy_map=toy_map, cube=cube, cut=cut)


def pick_cut_instance(instances, specs=None):
    jobs = [(specs[i.spec_id], i) for i in instances] if specs is not None else list(instances)
    for distance in (1, 2):
        for A, inst in sorted(jobs, key=lambda job: job[1].instance_id):
            if inst.d_opt != distance:
                continue
            try:
                cut(A, inst, n=2)
            except StopIteration:
                continue
            return A, inst
    raise ValueError('No eligible instance')


carte.pick_cut_instance = pick_cut_instance
