"""Milestone-0 analysis (protocol task 9; sections "Analyses", "Ce que le jalon 0 tranche").

One method for every head figure: the observed value, a 95 % interval by a
bootstrap over machines (fsm_hash; 10 000 draws, seed 20261115, percentiles
2.5 and 97.5), and a reading fixed in advance. Each drawn machine brings all
its traces, and every arm is read on the same draw (paired comparisons).

Building blocks (tested both ways in tests/exact/test_analysis.py):

    trace_metrics(rows, d_opt)      one arm on one trace: success, optimal, extra,
                                    feu, seconds (means over repetitions)
    ClusterBoot(labels, B, seed)    weights[b, cluster] = times drawn; row 0 = observed
        .mean(v, mask)              [B + 1] weighted means over the masked traces
        .trace_weights()            [B + 1, N] the same weights, per trace
    interval(arr)                   (observed, lo, hi, undefined draws)
    reading(obs, lo, hi, sign)      "confirmed" / "contradicted" / "undecided"
    kept_strata(counts, minimum)    strata whose two groups both reach `minimum`
    stratified_diff(boot, y, group, stratum, strata)
                                    sum_d n_d / n * (mean y | group, d - mean y | not group, d)
    logit_fit(y, X, w)              IRLS for a fractional binomial logistic model
    share(gk, g0, r4)               (gk - g0) / (r4 - g0)
    cost_ratio(target, rates)       smallest budget m whose rate reaches target, else ">16"

    analyse(pass_dir) -> dict       every head figure, every arm x d_opt cell
    python -m constrained_trace_ebm.exact.analysis pilot|confirmation
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

MASTER_SEED = 20261115
B_DRAWS = 10_000
GUARD_MIN = 20  # A1 guard: a d_opt leaves the head figure if a group has fewer traces
ARM_FILES = ("R1", "R1star", "R2", "R3", "R4", "G0", "G1", "G2", "G3", "G4", "G5", "G6", "U0", "U1", "U2",
             "S1_m1", "S1_m4", "S1_m16", "S2_m1", "S2_m4", "S2_m16")
RESULTS = Path(__file__).resolve().parents[3] / "results" / "jalon0"


# ------------------------------------------------------------------ per trace

def trace_metrics(rows, d_opt):
    """rows: the repetitions of one arm on one trace (dicts with valid, hamming, feu, seconds)."""
    valid = np.array([r["valid"] for r in rows], dtype=float)
    ham = np.array([r["hamming"] for r in rows], dtype=float)
    optimal = valid * (ham == d_opt)
    extra = (ham - d_opt)[valid == 1]
    return {"success": valid.mean(), "optimal": optimal.mean(),
            "extra": extra.mean() if extra.size else np.nan,
            "feu": float(np.mean([r["feu"] for r in rows])),
            "seconds": float(np.mean([r["seconds"] for r in rows]))}


# ------------------------------------------------------------------ bootstrap over clusters

class ClusterBoot:
    def __init__(self, labels, B=B_DRAWS, seed=MASTER_SEED):
        self.names, self.index = np.unique(np.asarray(labels), return_inverse=True)
        M = len(self.names)
        draws = np.random.default_rng(seed).integers(0, M, size=(B, M))
        counts = np.zeros((B, M))
        np.add.at(counts, (np.repeat(np.arange(B), M), draws.ravel()), 1.0)
        self.W = np.vstack([np.ones(M), counts])  # row 0: the observed sample

    def mean(self, v, mask=None):
        v = np.asarray(v, dtype=float)
        m = np.ones(v.shape, dtype=float) if mask is None else np.asarray(mask, dtype=float)
        ok = m * ~np.isnan(v)
        M = len(self.names)
        s = np.bincount(self.index, weights=np.where(ok > 0, v, 0.0) * ok, minlength=M)
        c = np.bincount(self.index, weights=ok, minlength=M)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.W @ s) / (self.W @ c)

    def trace_weights(self):
        return self.W[:, self.index]


def interval(arr):
    arr = np.asarray(arr, dtype=float)
    draws = arr[1:][~np.isnan(arr[1:])]
    lo, hi = (np.percentile(draws, [2.5, 97.5]) if draws.size else (np.nan, np.nan))
    return float(arr[0]), float(lo), float(hi), int(np.isnan(arr[1:]).sum())


ZERO = 1e-12  # a bound within float noise of 0 does not exclude 0 (a 3.5e-17 bound once read "confirmed")


def reading(obs, lo, hi, sign):
    """sign = +1 when the prediction is 'positive', -1 when 'negative'."""
    lo, hi = sorted((sign * lo, sign * hi))
    if lo > ZERO:
        return "confirmed"
    if hi < -ZERO:
        return "contradicted"
    return "undecided"


# ------------------------------------------------------------------ A1 estimators

def kept_strata(counts, minimum=GUARD_MIN):
    """counts: {stratum: (n_group, n_other)}; a stratum stays if both reach `minimum`."""
    return [d for d, (a, b) in sorted(counts.items()) if a >= minimum and b >= minimum]


def stratified_diff(boot, y, group, stratum, strata):
    """Weights n_d / n, recomputed on each draw (the drawn machines decide n_d)."""
    y, group, stratum = np.asarray(y, float), np.asarray(group, bool), np.asarray(stratum)
    total = 0.0
    n_all = sum(_wcount(boot, stratum == d) for d in strata)
    for d in strata:
        in_d = stratum == d
        diff = boot.mean(y, in_d & group) - boot.mean(y, in_d & ~group)
        total = total + _wcount(boot, in_d) / n_all * diff
    return total


def _wcount(boot, mask):
    return boot.W @ np.bincount(boot.index, weights=np.asarray(mask, float), minlength=len(boot.names))


def logit_fit(y, X, w, iters=50, tol=1e-10):
    """Weighted IRLS for E[y] = sigmoid(X beta), y in [0, 1]; nan when it does not converge."""
    y, X, w = np.asarray(y, float), np.asarray(X, float), np.asarray(w, float)
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(X @ beta)))
        v = w * p * (1 - p)
        H = X.T @ (v[:, None] * X)
        try:
            step = np.linalg.solve(H, X.T @ (w * (y - p)))
        except np.linalg.LinAlgError:
            return np.full(X.shape[1], np.nan)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            return beta
    return np.full(X.shape[1], np.nan)


def boot_logit(boot, y, X, column, mask):
    """[B + 1] values of one coefficient, refitted on each draw's trace weights."""
    mask = np.asarray(mask, bool)
    Wt = boot.trace_weights()[:, mask]
    y, X = np.asarray(y, float)[mask], np.asarray(X, float)[mask]
    return np.array([logit_fit(y, X, w)[column] if w.sum() > 0 else np.nan for w in Wt])


# ------------------------------------------------------------------ cause of F4, A2

def share(gk, g0, r4):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.asarray(gk) - np.asarray(g0)) / (np.asarray(r4) - np.asarray(g0))


def cost_ratio(target, rates):
    """rates: {m: success rate}; the smallest m reaching target, else '>16' (no extrapolation)."""
    for m in sorted(rates):
        if rates[m] >= target:
            return m
    return f">{max(rates)}"


# ------------------------------------------------------------------ loading

def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def load(pass_dir):
    pass_dir = Path(pass_dir)
    inst = _read(pass_dir / "instances.csv")
    ids = [r["instance_id"] for r in inst]
    pos = {x: k for k, x in enumerate(ids)}
    data = {
        "ids": ids,
        "machine": np.array([r["fsm_hash"] for r in inst]),
        "spec": np.array([r["spec_id"] for r in inst]),
        "d_opt": np.array([int(r["d_opt"]) for r in inst]),
        "n_opt": np.array([int(r["n_opt"]) for r in inst]),
        "log_sat": np.array([float(r["log_sat"]) for r in inst]),
        "horizon": np.array([int(r["horizon"]) for r in inst]),
        "arms": {}, "energies": {},
    }
    for arm in ARM_FILES:
        by = {}
        for r in _read(pass_dir / f"{arm}.csv"):
            by.setdefault(r["instance_id"], []).append({
                "valid": r["valid"] == "True", "hamming": int(r["hamming"]), "feu": float(r["feu"]),
                "seconds": float(r["seconds"]), "u_outcome": r.get("u_outcome"),
                "p_final": float(r["p_final"]) if r.get("p_final") else np.nan,
                "dead": r.get("first_dead_end") not in (None, ""),
            })
        assert set(by) == set(ids), f"{arm}: traces missing or extra"
        cols = {}
        for x, rows in by.items():
            m = trace_metrics(rows, data["d_opt"][pos[x]])
            if arm[0] == "U":
                for o in ("success", "saddle", "slow"):
                    m["u_" + o] = np.mean([r["u_outcome"] == o for r in rows])
                m["p_final"] = float(np.mean([r["p_final"] for r in rows]))
                m["iterations"] = m["feu"] / 3
            m["dead"] = float(any(r["dead"] for r in rows))
            m["reps"] = len(rows)
            for k, v in m.items():
                cols.setdefault(k, np.full(len(ids), np.nan))[pos[x]] = v
        data["arms"][arm] = cols
    for r in _read(pass_dir / "energies.csv"):
        e = data["energies"].setdefault(r["energy"], {o: np.full(len(ids), np.nan)
                                                      for o in ("valley", "out_of_steps", "valid", "steps")})
        k = pos[r["instance_id"]]
        for o in ("valley", "out_of_steps", "valid"):
            e[o][k] = float(r["outcome"] == o)
        e["steps"][k] = float(r["steps"])
    return data


# ------------------------------------------------------------------ the analysis

def _fig(arr, sign=None):
    obs, lo, hi, undefined = interval(arr)
    out = {"observed": obs, "lo": lo, "hi": hi, "undefined_draws": undefined}
    if sign is not None:
        out["reading"] = reading(obs, lo, hi, sign)
    return out


def _a1(boot, data, arm, strata=(2, 3)):
    """A1 head estimator on one arm's failure: stratified difference, or the guard's logistic slope."""
    fail = 1 - data["arms"][arm]["success"]
    multi = data["n_opt"] > 1
    counts = {d: (int((multi & (data["d_opt"] == d)).sum()), int((~multi & (data["d_opt"] == d)).sum()))
              for d in strata}
    kept = kept_strata(counts)
    out = {"group_sizes": {str(d): {"multi": a, "single": b} for d, (a, b) in counts.items()},
           "kept_strata": kept}
    if kept:
        out["estimator"] = "stratified difference, failure(multi) - failure(single)"
        out["head"] = _fig(stratified_diff(boot, fail, multi, data["d_opt"], kept), +1)
    else:
        mask = np.isin(data["d_opt"], strata)
        X = np.column_stack([np.ones(len(fail)), np.log(data["n_opt"]), data["d_opt"] == 3])
        out["estimator"] = "logistic slope of failure on log N_opt, d_opt fixed effect (guard: no stratum kept)"
        out["head"] = _fig(boot_logit(boot, fail, X, 1, mask), +1)
        Xa = np.column_stack([X, data["log_sat"], data["horizon"]])
        out["adjusted_log_sat_horizon"] = _fig(boot_logit(boot, fail, Xa, 1, mask), +1)
    for d, (a, b) in counts.items():  # reported apart, whatever the guard says
        in_d = data["d_opt"] == d
        out[f"diff_d{d}"] = _fig(boot.mean(fail, in_d & multi) - boot.mean(fail, in_d & ~multi))
    return out


def analyse(pass_dir, B=B_DRAWS):
    data = load(pass_dir)
    arms, d = data["arms"], data["d_opt"]
    res = {"pass": Path(pass_dir).name, "n_traces": len(data["ids"]),
           "n_machines": int(len(np.unique(data["machine"]))), "n_specs": int(len(np.unique(data["spec"]))),
           "per_d_opt": {str(k): int((d == k).sum()) for k in (1, 2, 3)}}
    for unit in ("machine", "spec"):
        boot = ClusterBoot(data[unit], B)
        r = res[unit] = {}

        # every arm x d_opt cell, reported whatever happens
        r["cells"] = {arm: {str(k): {
            "n": int((d == k).sum()),
            "success": _fig(boot.mean(arms[arm]["success"], d == k)),
            "optimal": _fig(boot.mean(arms[arm]["optimal"], d == k)),
            "extra_moves": float(np.nanmean(np.where(d == k, arms[arm]["extra"], np.nan))),
            "feu": float(np.mean(arms[arm]["feu"][d == k])),
            "seconds": float(np.mean(arms[arm]["seconds"][d == k])),
        } for k in (1, 2, 3)} for arm in ARM_FILES}

        # A0, the gate (theorems): rates per d_opt, no interval needed for a 100 % gate
        r["A0"] = {str(k): {
            "R1_valid": float(arms["R1"]["success"][d == k].mean()),
            "R1star_optimal": float(arms["R1star"]["optimal"][d == k].mean()),
            "R3_optimal": float(arms["R3"]["optimal"][d == k].mean()),
            "R1_optimal": float(arms["R1"]["optimal"][d == k].mean()),
            "R2_optimal": float(arms["R2"]["optimal"][d == k].mean()),
            "R4_optimal": float(arms["R4"]["optimal"][d == k].mean()),
            "R2_extra_share_positive": float((arms["R2"]["extra"][d == k] > 0).mean()),
            "dopt_descent_valley": float(data["energies"]["d_opt"]["valley"][d == k].mean()),
            "dopt_descent_exact_steps": bool((data["energies"]["d_opt"]["steps"][d == k] == k).all()),
            "first_dead_end_any": float(max(arms[a]["dead"][d == k].max() for a in ("R1", "R1star", "R2", "R3", "R4"))),
        } for k in (1, 2, 3)}

        # A1, head figure on G0 (d_opt = 2, 3), with its guard
        r["A1"] = _a1(boot, data, "G0")

        # cause of F4 at d_opt = 3: share of each corrected choice in the gap R4 - G0
        at3 = d == 3
        g0, r4 = boot.mean(arms["G0"]["success"], at3), boot.mean(arms["R4"]["success"], at3)
        r["F4"] = {"gap_R4_minus_G0": _fig(r4 - g0, +1)}
        for k in range(1, 7):
            gk = boot.mean(arms[f"G{k}"]["success"], at3)
            r["F4"][f"G{k}"] = {"share": _fig(share(gk, g0, r4), +1), "paired_diff": _fig(gk - g0, +1)}
        r["F4"]["mixing_on_G6"] = _a1(boot, data, "G6")
        for k in range(1, 7):  # G0 vs Gk paired, every d_opt (read beside)
            r["F4"][f"G{k}"]["paired_diff_by_d"] = {
                str(j): _fig(boot.mean(arms[f"G{k}"]["success"] - arms["G0"]["success"], d == j)) for j in (1, 2, 3)}
        sad = {u: arms[u]["u_saddle"] for u in ("U0", "U1", "U2")}
        r["F4"]["U0_minus_U2_saddle"] = _fig(boot.mean(sad["U0"] - sad["U2"]), +1)
        r["F4"]["U_outcomes"] = {u: {o: float(arms[u]["u_" + o].mean()) for o in ("success", "saddle", "slow")}
                                 for u in ("U0", "U1", "U2")}
        r["F4"]["U0_minus_U2_not_success"] = _fig(boot.mean(arms["U2"]["u_success"] - arms["U0"]["u_success"]))

        # A2 at each d_opt (head figure at d_opt = 3): R1 minus the best sampler at the same compute
        r["A2"] = {}
        for k in (1, 2, 3):
            m = d == k
            r1 = boot.mean(arms["R1"]["success"], m)
            out = r["A2"][str(k)] = {}
            for budget in (1, 4, 16):
                best = np.fmax(boot.mean(arms[f"S1_m{budget}"]["success"], m),
                               boot.mean(arms[f"S2_m{budget}"]["success"], m))  # chosen on each draw
                out[f"R1_minus_best_m{budget}"] = _fig(r1 - best, +1)
            r1_obs = float(arms["R1"]["success"][m].mean())
            out["cost_ratio_feu"] = {s: cost_ratio(r1_obs, {b: float(arms[f"{s}_m{b}"]["success"][m].mean())
                                                            for b in (1, 4, 16)}) for s in ("S1", "S2")}
            out["seconds_ratio_vs_R1"] = {f"{s}_m{b}": float(arms[f"{s}_m{b}"]["seconds"][m].mean()
                                                             / arms["R1"]["seconds"][m].mean())
                                          for s in ("S1", "S2") for b in (1, 4, 16)}

        # A3: share of greedy descents stopping in a valley, E_conf against d_opt (0 by theorem)
        en = data["energies"]
        r["A3"] = {"E_conf_minus_d_opt_valley": _fig(boot.mean(en["E_conf"]["valley"] - en["d_opt"]["valley"]), +1)}
        r["A3"]["valley_by_energy"] = {name: {str(k): float(en[name]["valley"][d == k].mean()) for k in (1, 2, 3)}
                                       for name in en}
        r["A3"]["out_of_steps_by_energy"] = {name: float(en[name]["out_of_steps"].mean()) for name in en}
        r["A3"]["valley_pooled"] = {name: _fig(boot.mean(en[name]["valley"])) for name in en}
    return res


def main(which):
    res = analyse(RESULTS / which)
    out = RESULTS / which / "analysis.json"
    out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(out)


if __name__ == "__main__":
    main(sys.argv[1])
