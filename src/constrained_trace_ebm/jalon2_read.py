"""Milestone 2, step 5: analysis of the dev read (protocol B, "La porte", "H4 et H5"; journal 26/11).

Every interval follows the R1 precedent (`bascule.machine_bootstrap`): each machine its own value first, the
mean over machines, 2 000 draws of machines with replacement (seed 0), percentiles 2.5 and 97.5; comparisons are
paired (the same draws for every arm, the per-machine difference is drawn). Seeds are averaged per trace.

    g1_scores(values, machines, ks)   machine -> equal-weight mean over the k in 2..5 it has (D16)
    Boot(keys).summary(scores)        {"mean", "low", "high", "machines"} of a {machine: value} mapping
    gate(g1, g2s, required)           G1 and every required G2 have low > 0 (P6 levels: judge 0, blind 0); a missing one fails
    choose(arms)                      the retained arm (largest G1; ties -> cheapest, order COST)
    auroc(pos, neg)                   P(E_fault > E_repair) + 0.5 P(=)
    spearman(x, y)                    rank correlation, average ranks for ties
    h5(units)                         |rho(impasse, success)| - |rho(detection, success)| and - |rho(k, success)|
    optimal_fail_predicted(rec)       statement 1 at budget d0: a non-useful step or a valley in the first d0 rounds
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

N_DRAWS, BOOT_SEED = 2000, 0  # R1 precedent (bascule.machine_bootstrap)
ZERO = 1e-12  # a bound within float noise of 0 does not exclude 0 (exact.analysis.ZERO)
K_FAR = (2, 3, 4, 5)
COST = ("a0", "a1", "a3", "a2", "a2l")  # protocol: A0, then A1, A3, A2; A2-ladder (D20) costs more than A2
SEEN = (4, 5, 6, 8, 9)


class Boot:
    """Machine bootstrap over a fixed sorted key list; every summary on it shares the same draws."""

    def __init__(self, keys, n=N_DRAWS, seed=BOOT_SEED):
        self.keys = sorted(set(keys))
        self.draws = np.random.default_rng(seed).integers(0, len(self.keys), size=(n, len(self.keys)))

    def vector(self, scores):
        missing = [k for k in self.keys if k not in scores]
        if missing:
            raise ValueError(f"{len(missing)} machines without a value")
        return np.array([scores[k] for k in self.keys], dtype=float)

    def summary(self, scores):
        v = self.vector(scores)
        low, high = np.quantile(v[self.draws].mean(axis=1), [0.025, 0.975])
        return {"mean": float(v.mean()), "low": float(low), "high": float(high), "machines": len(self.keys)}


def group_mean(values, machines, ks=None, k_set=None):
    """{(machine, k): mean} or {machine: mean} when ks is None."""
    acc = defaultdict(list)
    for i, (v, m) in enumerate(zip(values, machines)):
        if ks is None:
            acc[m].append(v)
        elif k_set is None or ks[i] in k_set:
            acc[m, ks[i]].append(v)
    return {key: float(np.mean(v)) for key, v in acc.items()}


def g1_scores(values, machines, ks, k_set=K_FAR):
    """D16: a machine's score is the equal-weight mean over the k of k_set it has (each k its trace mean)."""
    cells = group_mean(values, machines, ks, k_set)
    by_machine = defaultdict(list)
    for (m, _), v in cells.items():
        by_machine[m].append(v)
    return {m: float(np.mean(v)) for m, v in by_machine.items()}


def diff(a, b):
    return {m: a[m] - b[m] for m in a if m in b}


def passes(summary):
    return bool(summary["low"] > ZERO)


G2_FIELDS = ("trigger", "response")


def gate(g1, g2s, required):
    """G1 and each G2 field that D15 requires.

    Audit of 30/11: the gate used to loop over the G2 summaries it was given, so a required field with no summary
    was skipped and the gate passed (``gate(up, {}, {})`` -> passes). Now every field of G2_FIELDS needs its D15 flag,
    and a required field without a summary fails the gate.
    """
    unknown = (set(g2s) | set(required)) - set(G2_FIELDS)
    if unknown:
        raise ValueError(f"unknown G2 fields: {sorted(unknown)}")
    missing_flags = [f for f in G2_FIELDS if f not in required]
    if missing_flags:
        raise ValueError(f"no D15 flag for {missing_flags}")
    out = {"G1": passes(g1)}
    for field in G2_FIELDS:
        if not required[field]:
            out[f"G2_{field}"] = None
        else:
            out[f"G2_{field}"] = field in g2s and passes(g2s[field])
    out["passes"] = all(v for v in out.values() if v is not None)
    return out


def choose(arms, boot):
    """arms: {name: {"passes": bool, "scores": {machine: G1 score}}}. Among the arms that pass, the largest G1
    mean; an arm whose paired difference to it has an interval containing 0 ties; among the tied, the cheapest
    in COST order."""
    ok = [a for a in arms if arms[a]["passes"]]
    if not ok:
        return {"retained": None, "best": None, "ties": [], "differences": {}}
    best = max(ok, key=lambda a: np.mean(list(arms[a]["scores"].values())))
    diffs = {a: boot.summary(diff(arms[best]["scores"], arms[a]["scores"])) for a in ok if a != best}
    tied = [best] + [a for a in ok if a != best and diffs[a]["low"] <= ZERO]
    return {"retained": min(tied, key=COST.index), "best": best, "ties": sorted(tied, key=COST.index),
            "differences": diffs}


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not pos.size or not neg.size:
        return np.nan
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def _ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):  # average ranks over ties
        tie = x == v
        r[tie] = r[tie].mean()
    return r


def spearman(x, y):
    """A constant variable ranks nothing: its correlation is 0 (e.g. a detection that is perfect on every unit)."""
    rx, ry = _ranks(x), _ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def h5(units, n_draws=N_DRAWS):
    """units: dicts with machine, k, impasse (X), detection (X), success (Y). Spearman over all units; paired
    machine bootstrap of |rho_impasse| - |rho_detection| and |rho_impasse| - |rho_k| (A: both > 0)."""
    by_m = defaultdict(list)
    for u in units:
        by_m[u["machine"]].append(u)

    def rhos(machines):
        us = [u for m in machines for u in by_m[m]]
        s = [u["success"] for u in us]
        return (spearman([u["impasse"] for u in us], s), spearman([u["detection"] for u in us], s),
                spearman([u["k"] for u in us], s))

    keys = sorted(by_m)
    obs = rhos(keys)
    draws = np.array([rhos([keys[i] for i in row]) for row in
                      np.random.default_rng(BOOT_SEED).integers(0, len(keys), size=(n_draws, len(keys)))])

    def summ(o, d):
        d = d[~np.isnan(d)]
        low, high = np.quantile(d, [0.025, 0.975]) if d.size else (np.nan, np.nan)
        return {"value": float(o), "low": float(low), "high": float(high), "undefined_draws": int(n_draws - d.size)}

    a = np.abs(draws)
    return {"units": len(units), "machines": len(keys),
            "rho_impasse": summ(obs[0], draws[:, 0]), "rho_detection": summ(obs[1], draws[:, 1]),
            "rho_k": summ(obs[2], draws[:, 2]),
            "impasse_minus_detection": summ(abs(obs[0]) - abs(obs[1]), a[:, 0] - a[:, 1]),
            "impasse_minus_k": summ(abs(obs[0]) - abs(obs[2]), a[:, 0] - a[:, 2])}


def optimal_fail_predicted(rec):
    """Statement 1 at budget d0 from the budget-T run: the d0-budget run is the same path up to its first
    non-useful step or valley, and fails optimally iff one occurs in its first d0 rounds."""
    d0, c = rec["d0"], rec["classes"]
    return not (len(c) >= d0 and c[:d0] == "u" * d0)


# ------------------------------------------------------------------ loading and the whole read

def load_parts(folder, prefix):
    """Merge `<prefix>_p*.json` of one checkpoint (or the controls) into one dict of lists."""
    files = sorted(Path(folder).glob(f"{prefix}_p*.json"))
    if not files:
        raise FileNotFoundError(f"{folder}/{prefix}_p*.json")
    parts = [json.loads(f.read_text()) for f in files]
    n = parts[0]["parts"]
    if sorted(p["part"] for p in parts) != list(range(n)):
        raise ValueError(f"{prefix}: parts {sorted(p['part'] for p in parts)} of {n}")
    out = {}
    for p in parts:
        for key, value in p.items():
            if isinstance(value, list) and key != "betas":
                out.setdefault(key, []).extend(value)
            else:
                out.setdefault(key, value)
    return out


def seed_mean(reads, field):
    """{trace id: mean over seeds of field(rec)} with every seed present for every id."""
    acc = defaultdict(list)
    for rows in reads:
        for r in rows:
            acc[r["id"]].append(float(field(r)))
    n = len(reads)
    if any(len(v) != n for v in acc.values()):
        raise ValueError("a trace is missing in one seed")
    return {i: float(np.mean(v)) for i, v in acc.items()}


def stat_g1(per_id, meta, boot, k_set=K_FAR, where=None):
    ids = [i for i in meta if where is None or where(meta[i])]
    scores = g1_scores([per_id[i] for i in ids], [meta[i]["machine"] for i in ids], [meta[i]["k"] for i in ids], k_set)
    sub = Boot(list(scores)) if set(scores) != set(boot.keys) else boot
    return sub.summary(scores), scores


ARMS = ("a0", "a1", "a2", "a2l", "a3")
SEEDS = (0, 1, 2)


def _ci(per_id, meta, boot, **kw):
    return stat_g1(per_id, meta, boot, **kw)[0]


def pick(arms, boot, retained=None):
    """The arm whose gap to the ceiling is reported: the one declared before the read when there is one (sealed
    read), else the arm `choose` retains on this read (dev read)."""
    if retained is None:
        return choose(arms, boot)
    if retained not in arms:
        raise ValueError(f"declared arm {retained!r} not read")
    return {"retained": retained, "declared_before_read": True}


def _quality(rows):
    ok = [r["D"]["hamming"] / r["D"]["d0"] for r in rows if r["D"]["success"]]
    return float(np.mean(ok)) if ok else None


def _cost(rows):
    ok = [r for r in rows if r["D"]["success"]]
    return {"evaluations_per_success": sum(r["D"]["evaluations"] for r in rows) / max(len(ok), 1),
            "seconds_per_success": sum(r["D"]["seconds"] for r in rows) / max(len(ok), 1)}


def _path(rows):
    """Definition 2 on the solver path, budget T (live dead ends / live rounds), valleys, first dead-end round."""
    live = sum(r["D"]["live"] for r in rows)
    first = [r["D"]["first_dead_end"] for r in rows if r["D"]["first_dead_end"] is not None]
    return {"dead_end_rate_T": sum(r["D"]["dead_ends"] for r in rows) / live if live else None,
            "valley_rate_T": sum(r["D"]["valleys"] for r in rows) / live if live else None,
            "first_dead_end_round_mean": float(np.mean(first)) if first else None,
            "rows_failing_at_d0": float(np.mean([optimal_fail_predicted(r["D"]) for r in rows]))}


def analyse(read_dir, required, retained=None):
    """The whole dev read. read_dir holds <arm>_s<seed>_p*.json and controls_p*.json. required = D15 G2 flags.

    retained: the arm declared before this read (the sealed read gives "a0", chosen on dev). When given, no arm is
    chosen on this read and the gap to the ceiling is the retained arm's (audit of 30/11: the sealed analysis had
    re-chosen A1 and reported A1's gap, 0.593, instead of A0's, 0.649)."""
    reads = {(a, s): load_parts(read_dir, f"{a}_s{s}") for a in ARMS for s in SEEDS}
    ctrl = load_parts(read_dir, "controls")
    rows0 = reads["a0", 0]["rows"]
    meta = {r["id"]: {k: r[k] for k in ("machine", "k", "length", "half", "delay", "fault")} for r in rows0}
    boot = Boot([m["machine"] for m in meta.values()])
    out = {"traces": len(meta), "machines": len(boot.keys), "arms": {}, "controls": {}}

    # statement 1 at budget d0, every arm and seed (the original H5, a seeded control: must be 100 %)
    agree = [optimal_fail_predicted(r["D"]) == (not r["D"]["optimal"]) for rd in reads.values() for r in rd["rows"]]
    out["statement1_agreement"] = float(np.mean(agree))

    arms = {}
    for a in ARMS:
        rd = [reads[a, s]["rows"] for s in SEEDS]
        opt = seed_mean(rd, lambda r: r["D"]["optimal"])
        succ = seed_mean(rd, lambda r: r["D"]["success"])
        g1, scores = stat_g1(opt, meta, boot)
        k1 = g1_scores([opt[i] for i in meta], [meta[i]["machine"] for i in meta], [meta[i]["k"] for i in meta], (1,))
        # G2: per pair, the seed mean of (optimal under S and under S'); machines covered by the field
        opt_seed = [{r["id"]: r["D"]["optimal"] for r in x} for x in rd]
        g2 = {}
        for field in G2_FIELDS:
            joint = defaultdict(list)
            for s in SEEDS:
                for p in reads[a, s]["pairs"]:
                    if p["field"] == field:
                        joint[p["trace_id"], p["swapped_rule_id"], p["machine"]].append(
                            bool(opt_seed[s][p["trace_id"]]) and bool(p["optimal_swapped"]))
            if any(len(v) != len(SEEDS) for v in joint.values()):
                raise ValueError("pairs differ across seeds")
            per_m = group_mean([np.mean(v) for v in joint.values()], [key[2] for key in joint])
            g2[field] = Boot(list(per_m)).summary(per_m)
        per_k = {k: _ci(opt, meta, boot, k_set=(k,)) for k in (1, 2, 3, 4, 5)}
        breakdown = {
            "length": {L: _ci(opt, meta, boot, where=lambda m, L=L: m["length"] == L) for L in (22, 30)},
            "delay": {"seen": _ci(opt, meta, boot, where=lambda m: m["delay"] in SEEN),
                      "unseen_7": _ci(opt, meta, boot, where=lambda m: m["delay"] == 7)},
            "fault": {f: _ci(opt, meta, boot, where=lambda m, f=f: m["fault"] == f)
                      for f in sorted({m["fault"] for m in meta.values()})},
        }
        b = {}
        for beta in reads[a, 0]["betas"]:
            key = str(float(beta))
            bopt = seed_mean(rd, lambda r: r["B"][key]["optimal"])
            b[key] = {"G1_like": stat_g1(bopt, meta, boot)[0], "k1": _ci(bopt, meta, boot, k_set=(1,)),
                      "scores": stat_g1(bopt, meta, boot)[1]}
        allrows = [r for x in rd for r in x]
        arms[a] = {"passes": None, "scores": scores, "k1_scores": k1}
        out["arms"][a] = {
            "G1": g1, "G2": g2, "gate": gate(g1, g2, required), "per_k_optimal": per_k,
            "success_T_far": _ci(succ, meta, boot), "per_seed_G1": [
                stat_g1({r["id"]: float(r["D"]["optimal"]) for r in x}, meta, boot)[0]["mean"] for x in rd],
            "quality": _quality(allrows), "cost": _cost(allrows), "path": _path(allrows),
            "breakdown": breakdown, "B": {k: {kk: vv for kk, vv in v.items() if kk != "scores"} for k, v in b.items()},
            "selection": [reads[a, s]["selection"] for s in SEEDS]}
        arms[a]["passes"] = out["arms"][a]["gate"]["passes"]
        arms[a]["B6"] = b["6.0"]["scores"]

    # the rule-blind control (D19), when read: statement 5 puts its J_rep at 0
    if list(Path(read_dir).glob("blind_s0_p*.json")):
        bl = [load_parts(read_dir, f"blind_s{s}") for s in SEEDS]
        bopt = seed_mean([x["rows"] for x in bl], lambda r: r["D"]["optimal"])
        bscores = stat_g1(bopt, meta, boot)[1]
        bj = {f: float(np.mean([bool({r["id"]: r["D"]["optimal"] for r in x["rows"]}[p["trace_id"]])
                                and bool(p["optimal_swapped"]) for x in bl for p in x["pairs"] if p["field"] == f]))
              for f in ("trigger", "response")}
        b6 = seed_mean([x["rows"] for x in bl], lambda r: r["B"]["6.0"]["optimal"])
        out["blind"] = {"G1": boot.summary(bscores), "J_rep": bj, "B6": stat_g1(b6, meta, boot)[0],
                        "a0_minus_blind_far": boot.summary(diff(arms["a0"]["scores"], bscores))}

    # controls (model-free rivals, same rows)
    for name in ("exact", "judge", "e_beta6", "e_conf"):
        per = {r["id"]: float(r["D"]["optimal"]) for r in ctrl[name]}
        out["controls"][name] = {"G1": stat_g1(per, meta, boot)[0], "k1": _ci(per, meta, boot, k_set=(1,))}
    rnd = {r["id"]: r["p_random"] for r in ctrl["random_and_B_exact"]}
    rnd_g1, rnd_scores = stat_g1(rnd, meta, boot)
    out["controls"]["random"] = {"G1": rnd_g1, "k1": _ci(rnd, meta, boot, k_set=(1,))}
    for label in ("beta_S", "6.0"):
        per = {r["id"]: float(r[f"B_exact_{label}"]["optimal"]) for r in ctrl["random_and_B_exact"]}
        out["controls"][f"B_exact_{label}"] = {"G1": stat_g1(per, meta, boot)[0]}
    pe = ctrl["pairs_exact"]
    out["controls"]["J_rep_exact"] = {f: float(np.mean([p["optimal_swapped"] for p in pe if p["field"] == f]))
                                     for f in ("trigger", "response")}

    # the retained arm, and the gap to the ceiling (1)
    out["choice"] = pick(arms, boot, retained)
    ret = out["choice"]["retained"]
    if ret:
        out["gap_to_ceiling"] = boot.summary({m: 1.0 - v for m, v in arms[ret]["scores"].items()})
        out["minus_e_conf"] = boot.summary(diff(arms[ret]["scores"], stat_g1(
            {r["id"]: float(r["D"]["optimal"]) for r in ctrl["e_conf"]}, meta, boot)[1]))

    # H4, true traces (solver D): k = 1 minus the k = 2..5 score; A2 (and A2-ladder) minus A1
    h4 = {f"{a}_k1_minus_far": boot.summary(diff(arms[a]["k1_scores"], arms[a]["scores"])) for a in ARMS}
    for a in ("a2", "a2l"):
        h4[f"{a}_minus_a1_far"] = boot.summary(diff(arms[a]["scores"], arms["a1"]["scores"]))
        h4[f"{a}_minus_a1_k1"] = boot.summary(diff(arms[a]["k1_scores"], arms["a1"]["k1_scores"]))
    # H4, soft (solver B, beta 6): each arm minus random; A3 minus each other arm
    for a in ARMS:
        h4[f"B_{a}_minus_random"] = boot.summary(diff(arms[a]["B6"], rnd_scores))
        if a != "a3":
            h4[f"B_a3_minus_{a}"] = boot.summary(diff(arms["a3"]["B6"], arms[a]["B6"]))
    out["H4"] = h4

    # H5: units (machine, arm, seed, k in 2..5); X gives impasse and detection, Y gives optimal success
    units = []
    for (a, s), rd in reads.items():
        cell = defaultdict(lambda: {"imp": [], "fault": [], "rep": [], "succ": []})
        for r in rd["rows"]:
            if r["k"] not in K_FAR:
                continue
            c = cell[r["machine"], r["k"]]
            if r["half"] == "X":
                c["imp"].append(r["exact_path"]["dead_end_rate"])
                c["fault"].append(r["E_fault"])
                c["rep"].append(r["E_repair"])
            else:
                c["succ"].append(float(r["D"]["optimal"]))
        for (m, k), c in cell.items():
            if c["imp"] and c["succ"]:
                units.append({"machine": m, "arm": a, "seed": s, "k": k, "impasse": float(np.mean(c["imp"])),
                              "detection": auroc(c["fault"], c["rep"]), "success": float(np.mean(c["succ"]))})
    out["H5"] = h5(units)
    return out
