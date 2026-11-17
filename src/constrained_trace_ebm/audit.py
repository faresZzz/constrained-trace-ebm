"""Rock 2's audit gates (PLAN.md "Rock 2", PROTOCOL.md §1, §3, §4, §6.3).

Every downstream feasibility check a claim needs runs **here**, before any
training: a corpus that cannot support a claim must fail now, not after a
training run. Each `audit_*` function is one gate, returning an `AuditResult`
(`failures`: a list of human-readable strings, empty means the gate passed;
`report`: the numbers a reader needs to see, regardless of pass/fail).
`run_all_audits` runs every gate and separates **hard failures** (fail the
`ctebm data --audit` command) from the **descriptive** C3 decoy-balance audit,
which PROTOCOL.md §4.5 explicitly downgrades C3 to descriptive-only on
failure rather than failing the command.

Two different objects feed these gates, because two different generators in
this project answer two different questions:

- `traces.build_dataset` (the three hand-built families) is where the
  counterfactual **pairs** live -- gate 1 and the C3 decoy audit (gate 4) read
  its `Record`s.
- `corpus.build_corpus` (the frozen, split, goal-carrying specification
  corpus) is where **splits**, **held-out specs** and **goals** live -- gates
  2, 3, 5 and 6 read its `Corpus`.

Every gate **re-derives** its verdicts via `oracle.check`/`search.*`; nothing
here trusts a `Record`'s or `SpecRecord`'s own stored label, by design (a
stored label is exactly what a bug in the generator would get wrong).
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from constrained_trace_ebm.canonical import safety_hash
from constrained_trace_ebm.corpus import MIN_HELDOUT_SPECS, Corpus, SpecRecord
from constrained_trace_ebm.dataset import DEV, FIT, tuning_split
from constrained_trace_ebm.fsm import Spec, Trace, derive_states
from constrained_trace_ebm.oracle import all_transitions_legal, check
from constrained_trace_ebm.properties import Never, RespondWithin
from constrained_trace_ebm.search import min_hamming_repair, shortest_goal_plan
from constrained_trace_ebm.traces import (
    DatasetStats,
    Record,
    corrupt_t2,
    sample_positive,
)

# PROTOCOL.md §6.1: the shared Hamming ball radius every repair arm searches.
B_EDIT = 3

# PROTOCOL.md §4.5's four FROZEN decoy tolerances -- never invented, never tuned.
RESPONSE_COUNT_TOLERANCE = 0.50
RESPONSE_TIMING_TV_TOLERANCE = 0.10
EVENT_3GRAM_TV_TOLERANCE = 0.10
STATE_EVENT_NEXT_TV_TOLERANCE = 0.10

_SPLITS: tuple[str, ...] = ("train", "test_structural", "test_family_param")
_TIERS: tuple[str, ...] = ("pos", "t1", "t2", "t3")
# PLAN.md Rock 2 / corpus.py: transfer-only by design, deliberately below MIN_HELDOUT_SPECS.
_EXEMPT_FROM_MIN_HELDOUT: frozenset[str] = frozenset({"test_family_param"})


@dataclass(frozen=True)
class AuditResult:
    failures: list[str] = field(default_factory=list)
    report: dict = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not self.failures


# ---------------------------------------------------------------------------
# Gate 1 -- counterfactual pair coupling contract (traces.build_dataset).
# ---------------------------------------------------------------------------


def audit_pair_coupling(records: list[Record], stats: DatasetStats) -> AuditResult:
    """PLAN.md's coupling contract, re-derived: every matched pair must share
    canonical (safety) spec, horizon, regime, family and `target_property_id`,
    differ at exactly one event, and receive opposite `oracle.check` verdicts
    -- computed fresh here, never read off `Record.verdict`/`.label` alone.
    """
    failures: list[str] = []
    by_pair: dict[int, list[Record]] = {}
    for r in records:
        if r.pair_id is not None:
            by_pair.setdefault(r.pair_id, []).append(r)

    n_bad = 0
    for pair_id, members in by_pair.items():
        if len(members) != 2:
            failures.append(f"pair {pair_id}: expected 2 members, found {len(members)}")
            n_bad += 1
            continue
        a, b = members
        if {a.label, b.label} != {0, 1}:
            failures.append(f"pair {pair_id}: labels are not exactly {{0, 1}}: {(a.label, b.label)}")
            n_bad += 1
            continue

        neg, twin = (a, b) if a.label == 0 else (b, a)
        problems: list[str] = []
        if safety_hash(neg.spec) != safety_hash(twin.spec):
            problems.append("spec (safety_hash) mismatch")
        if len(neg.trace.events) != len(twin.trace.events):
            problems.append("horizon mismatch")
        if neg.regime != twin.regime:
            problems.append(f"regime mismatch ({neg.regime!r} vs {twin.regime!r})")
        if neg.family != twin.family:
            problems.append("family mismatch")
        if neg.target_property_id != twin.target_property_id:
            problems.append(
                f"target_property_id mismatch ({neg.target_property_id!r} vs {twin.target_property_id!r})"
            )
        diffs = [i for i, (x, y) in enumerate(zip(neg.trace.events, twin.trace.events)) if x != y]
        if len(diffs) != 1:
            problems.append(f"event-level Hamming distance {len(diffs)} != 1")
        v_neg = check(neg.spec, neg.trace)
        v_twin = check(twin.spec, twin.trace)
        if v_neg.valid:
            problems.append("negative re-checked as VALID")
        if not v_twin.valid:
            problems.append("twin re-checked as INVALID")

        if problems:
            failures.append(f"pair {pair_id}: " + "; ".join(problems))
            n_bad += 1

    n_pairs = len(by_pair)
    report = {
        "n_pairs": n_pairs,
        "n_pairs_passing": n_pairs - n_bad,
        "pass_rate": (n_pairs - n_bad) / n_pairs if n_pairs else None,
        "unpairable_negatives_by_tier": dict(stats.unpairable),
    }
    return AuditResult(failures, report)


# ---------------------------------------------------------------------------
# Gate 2 -- split x tier completeness, and zero safety_hash overlap.
# ---------------------------------------------------------------------------


def audit_split_completeness(corpus: Corpus) -> AuditResult:
    """Every declared split x tier cell must have a witness (a "label" in the
    "split x tier x label" sense is intrinsic to the tier here: `pos` is
    always the valid label, `t1`/`t2`/`t3` are always the invalid one, so
    there is exactly one cell per (split, tier)); `MIN_HELDOUT_SPECS = 30`
    must hold per headline stratum (`train`, `test_structural`, PROTOCOL.md
    §1/§3); `test_family_param` is **exempt**, by design (transfer-only,
    documented at 15-18 specs -- deliberately below 30, not a shortfall); and
    no `safety_hash` may appear in more than one split.
    """
    failures: list[str] = []
    by_split: dict[str, list[SpecRecord]] = {split: [] for split in _SPLITS}
    for r in corpus.records:
        by_split.setdefault(r.split, []).append(r)

    report: dict = {}
    hashes_by_split: dict[str, set[str]] = {}
    for split, recs in by_split.items():
        hashes_by_split[split] = {r.safety_hash for r in recs}
        missing = [(r.spec_id, tier) for r in recs for tier in _TIERS if tier not in r.tier_witnesses]
        exempt = split in _EXEMPT_FROM_MIN_HELDOUT
        report[split] = {
            "n_specs": len(recs),
            "n_missing_tier_cells": len(missing),
            "exempt_from_min_heldout": exempt,
        }
        if missing:
            failures.append(f"{split}: {len(missing)} missing (spec, tier) witness cells, e.g. {missing[:3]}")
        if not exempt and len(recs) < MIN_HELDOUT_SPECS:
            failures.append(f"{split}: {len(recs)} specs < MIN_HELDOUT_SPECS={MIN_HELDOUT_SPECS}")

    splits = list(hashes_by_split)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            overlap = hashes_by_split[splits[i]] & hashes_by_split[splits[j]]
            if overlap:
                failures.append(
                    f"safety_hash overlap between {splits[i]!r} and {splits[j]!r}: {sorted(overlap)[:5]}"
                )

    return AuditResult(failures, report)


# ---------------------------------------------------------------------------
# Gate 3 -- C1-int quadruple feasibility (PROTOCOL.md §4.1).
# ---------------------------------------------------------------------------


def _shared_fsm_quadruple(
    record: SpecRecord, rng: random.Random, resample_attempts: int = 40
) -> tuple[Spec, Trace, Trace] | None:
    """Attempt to build `spec_B`: the *same* FSM and labelling as
    `record.spec`, differing only in its `Never` property, such that some
    valid trace `x` and invalid (all-legal-transitions) trace `y` of
    `record.spec` swap L1 validity under it. `None` if no swap is found.

    `record`'s own stored `pos`/`t2` witnesses are tried first (cheap); a
    small FSM often revisits the same few labelled states on every walk, so a
    single fixed `(x, y)` pair frequently has no state visited by one and not
    the other -- no `Never` swap can then exist for it, not because the spec
    is infeasible but because that particular pair of walks is a bad draw.
    `resample_attempts` further `(x, y)` pairs are drawn via
    `traces.sample_positive`/`traces.corrupt_t2` (generic over any `Spec`,
    already exercised on this exact FSM by `corpus.py`) before giving up.

    `spec_B`'s label set is always drawn from a *state the FSM already has*,
    never an unconditioned draw over `ATOMIC_PROPS`, for the same reason
    `corpus.sample_candidate_spec` conditions its own draws on the sampled
    FSM: an unconditioned label set would almost never be witnessable by
    either trace.
    """
    spec_a = record.spec
    fsm = spec_a.fsm
    never_a = next((p for p in spec_a.properties if isinstance(p, Never)), None)
    candidate_labels = sorted(
        {fsm.labels.get(s, frozenset()) for s in range(fsm.n_states)},
        key=lambda labels: tuple(sorted(labels)),
    )

    candidates: list[tuple[Trace, Trace]] = []
    pos_w = record.tier_witnesses.get("pos")
    t2_w = record.tier_witnesses.get("t2")
    if pos_w is not None and t2_w is not None:
        candidates.append((Trace(events=pos_w.events), Trace(events=t2_w.events)))
    horizon = len(pos_w.events) if pos_w is not None else None
    if horizon is not None:
        for _ in range(resample_attempts):
            try:
                x = sample_positive(spec_a, horizon, rng)
                base = sample_positive(spec_a, horizon, rng)
                y, _idx = corrupt_t2(spec_a, base, rng)
            except RuntimeError:
                continue
            candidates.append((x, y))

    for x, y in candidates:
        if not check(spec_a, x).valid or check(spec_a, y).valid:
            continue  # re-derived, never trusted from the stored witness
        if not all_transitions_legal(fsm, x) or not all_transitions_legal(fsm, y):
            continue
        for label_set in candidate_labels:
            if not label_set or (never_a is not None and label_set == never_a.props):
                continue
            spec_b = Spec(fsm=fsm, properties=(Never(label_set),))
            if not check(spec_b, x).valid and check(spec_b, y).valid:
                return spec_b, x, y
    return None


def audit_c1_int_feasibility(corpus: Corpus) -> AuditResult:
    """PROTOCOL.md §4.1/§3: can the held-out (`test_structural`) split supply
    `>= MIN_HELDOUT_SPECS` **disjoint shared-FSM clusters**? Each held-out
    spec contributes at most one synthetic quadruple (`_shared_fsm_quadruple`)
    built on its own FSM, so clusters are disjoint by construction -- one
    quadruple, one cluster, one FSM. This is a feasibility check, not the
    frozen quadruple registry itself (Rock 3's job); every swap is
    re-confirmed with `oracle.check` in both directions before counting.
    """
    failures: list[str] = []
    heldout = [r for r in corpus.records if r.split == "test_structural"]
    clusters: set[str] = set()
    n_quadruples = 0
    for r in heldout:
        rng = random.Random(f"c1-int:{corpus.seed}:{r.spec_id}")
        found = _shared_fsm_quadruple(r, rng)
        if found is None:
            continue
        spec_b, x, y = found
        v_ax, v_ay = check(r.spec, x), check(r.spec, y)
        v_bx, v_by = check(spec_b, x), check(spec_b, y)
        if v_ax.valid and not v_ay.valid and not v_bx.valid and v_by.valid:
            n_quadruples += 1
            clusters.add(r.safety_hash)  # one cluster per contributing FSM, disjoint by construction

    report = {
        "n_heldout_specs": len(heldout),
        "n_quadruples": n_quadruples,
        "n_clusters": len(clusters),
    }
    if len(clusters) < MIN_HELDOUT_SPECS:
        failures.append(
            f"C1-int: only {len(clusters)} disjoint shared-FSM clusters found "
            f"(< MIN_HELDOUT_SPECS={MIN_HELDOUT_SPECS})"
        )
    return AuditResult(failures, report)


# ---------------------------------------------------------------------------
# Gate 4 -- C3 decoy balance (PROTOCOL.md §4.5). Descriptive only: a failure
# here downgrades C3, it never fails `ctebm data --audit`.
# ---------------------------------------------------------------------------


def _tv_distance(a: list, b: list) -> float:
    """Total variation distance between the empirical distributions of two
    (possibly empty) multisets: `0.5 * sum_k |P(k) - Q(k)|`."""
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    ca, cb = Counter(a), Counter(b)
    na, nb = sum(ca.values()), sum(cb.values())
    keys = set(ca) | set(cb)
    return 0.5 * sum(abs(ca[k] / na - cb[k] / nb) for k in keys)


def _response_prop(spec: Spec) -> str:
    return next(p.response for p in spec.properties if isinstance(p, RespondWithin))


def _response_positions(spec: Spec, trace: Trace) -> list[int]:
    response = _response_prop(spec)
    states = derive_states(spec.fsm, trace.events)
    return [i for i, s in enumerate(states) if response in spec.fsm.labels.get(s, frozenset())]


def _event_3grams(events: tuple[str, ...]) -> list[tuple[str, str, str]]:
    return [tuple(events[i : i + 3]) for i in range(len(events) - 2)]


def _state_event_next_triples(spec: Spec, trace: Trace) -> list[tuple[int, str, int]]:
    states = derive_states(spec.fsm, trace.events)
    return [(states[i], event, states[i + 1]) for i, event in enumerate(trace.events)]


def audit_c3_decoy_balance(records: list[Record]) -> AuditResult:
    """PROTOCOL.md §4.5's four FROZEN tolerances, on the matched T3 cohort,
    per family, negatives vs their twins. A failure downgrades C3 to
    descriptive only (never fails `ctebm data --audit`) -- see
    `run_all_audits`. Tolerances are never invented or tuned here; they are
    copied verbatim from the table.
    """
    failures: list[str] = []
    report: dict = {}
    t3 = [r for r in records if r.tier == "t3" and r.regime == "matched"]
    by_family: dict[str, list[Record]] = {}
    for r in t3:
        by_family.setdefault(r.family, []).append(r)

    for family, recs in sorted(by_family.items()):
        neg = [r for r in recs if r.label == 0]
        twin = [r for r in recs if r.label == 1]
        if not neg or not twin:
            report[family] = {"skipped": "no negative/twin cohort"}
            continue

        neg_counts = [len(_response_positions(r.spec, r.trace)) for r in neg]
        twin_counts = [len(_response_positions(r.spec, r.trace)) for r in twin]
        count_mad = abs(sum(neg_counts) / len(neg_counts) - sum(twin_counts) / len(twin_counts))

        neg_pos = [p for r in neg for p in _response_positions(r.spec, r.trace)]
        twin_pos = [p for r in twin for p in _response_positions(r.spec, r.trace)]
        timing_tv = _tv_distance(neg_pos, twin_pos)

        neg_grams = [g for r in neg for g in _event_3grams(r.trace.events)]
        twin_grams = [g for r in twin for g in _event_3grams(r.trace.events)]
        gram_tv = _tv_distance(neg_grams, twin_grams)

        neg_triples = [t for r in neg for t in _state_event_next_triples(r.spec, r.trace)]
        twin_triples = [t for r in twin for t in _state_event_next_triples(r.spec, r.trace)]
        triple_tv = _tv_distance(neg_triples, twin_triples)

        family_failures = []
        if count_mad > RESPONSE_COUNT_TOLERANCE:
            family_failures.append(f"response-event count MAD {count_mad:.3f} > {RESPONSE_COUNT_TOLERANCE}")
        if timing_tv > RESPONSE_TIMING_TV_TOLERANCE:
            family_failures.append(f"response-timing TV {timing_tv:.3f} > {RESPONSE_TIMING_TV_TOLERANCE}")
        if gram_tv > EVENT_3GRAM_TV_TOLERANCE:
            family_failures.append(f"event 3-gram TV {gram_tv:.3f} > {EVENT_3GRAM_TV_TOLERANCE}")
        if triple_tv > STATE_EVENT_NEXT_TV_TOLERANCE:
            family_failures.append(f"(state,event,next-state) TV {triple_tv:.3f} > {STATE_EVENT_NEXT_TV_TOLERANCE}")

        report[family] = {
            "response_count_mad": count_mad,
            "response_timing_tv": timing_tv,
            "event_3gram_tv": gram_tv,
            "state_event_next_tv": triple_tv,
            "n_negatives": len(neg),
            "n_twins": len(twin),
        }
        if family_failures:
            failures.append(f"{family}: " + "; ".join(family_failures))

    return AuditResult(failures, report)


# ---------------------------------------------------------------------------
# Gate 5 -- C4 registry feasibility (PROTOCOL.md §6.3).
# ---------------------------------------------------------------------------


def audit_c4_registry_feasibility(corpus: Corpus) -> AuditResult:
    """How many negatives have a minimum-Hamming repair within `B_edit = 3`?
    Every tier's per-spec witness negative (`t1`/`t2`/`t3`) is checked with
    the exact `search.min_hamming_repair`, never a stored label. Publishes the
    `d_opt` histogram (PROTOCOL.md §6.3: a reader must see the difficulty
    distribution, not assume the edit radius is the difficulty). The hard
    floor reuses `MIN_HELDOUT_SPECS` as the general headline-stratum minimum
    (PROTOCOL.md §1/§3) -- §6.3 does not give the C4 registry its own count.
    """
    failures: list[str] = []
    histogram: dict[str, int] = {}
    feasible_by_split: dict[str, set[str]] = {}
    for r in corpus.records:
        spec_feasible = False
        for tier in ("t1", "t2", "t3"):
            witness = r.tier_witnesses.get(tier)
            if witness is None:
                continue
            result = min_hamming_repair(r.spec, witness.events)
            key = "infeasible" if result is None else str(result[1])
            histogram[key] = histogram.get(key, 0) + 1
            if result is not None and result[1] <= B_EDIT:
                spec_feasible = True
        if spec_feasible:
            feasible_by_split.setdefault(r.split, set()).add(r.spec_id)

    n_feasible_heldout = len(feasible_by_split.get("test_structural", set()))
    report = {
        "d_opt_histogram": dict(sorted(histogram.items())),
        "n_feasible_specs_by_split": {split: len(ids) for split, ids in feasible_by_split.items()},
        "n_feasible_heldout_specs": n_feasible_heldout,
    }
    if n_feasible_heldout < MIN_HELDOUT_SPECS:
        failures.append(
            f"C4: only {n_feasible_heldout} held-out specs have a negative repairable within "
            f"B_edit={B_EDIT} (< MIN_HELDOUT_SPECS={MIN_HELDOUT_SPECS})"
        )
    return AuditResult(failures, report)


# ---------------------------------------------------------------------------
# Gate 6 -- C6 goal feasibility (PROTOCOL.md §6.3).
# ---------------------------------------------------------------------------


def audit_c6_goal_feasibility(corpus: Corpus) -> AuditResult:
    """How many goal-carrying specs have a constraint-respecting
    goal-reaching plan inside the horizon? Recomputed directly via
    `search.shortest_goal_plan`, never the corpus's own cached
    `cost_goal_and_constraints`. Publishes the `len_opt` histogram
    (PROTOCOL.md §6.3). Only `corpus.build_corpus`-generated specs carry a
    goal -- the handcrafted `test_family_param` families do not (`fsm.py`'s
    factories never set one) -- so this gate is silently vacuous on them,
    which is correct, not a gap.
    """
    failures: list[str] = []
    histogram: dict[str, int] = {}
    goal_specs_by_split: dict[str, set[str]] = {}
    feasible_by_split: dict[str, set[str]] = {}
    for r in corpus.records:
        if r.spec.goal is None:
            continue
        goal_specs_by_split.setdefault(r.split, set()).add(r.spec_id)
        plan = shortest_goal_plan(r.spec, corpus.horizon)
        key = "infeasible" if plan is None else str(plan[1])
        histogram[key] = histogram.get(key, 0) + 1
        if plan is not None:
            feasible_by_split.setdefault(r.split, set()).add(r.spec_id)

    n_feasible_heldout = len(feasible_by_split.get("test_structural", set()))
    report = {
        "len_opt_histogram": dict(sorted(histogram.items())),
        "n_goal_specs_by_split": {split: len(ids) for split, ids in goal_specs_by_split.items()},
        "n_feasible_specs_by_split": {split: len(ids) for split, ids in feasible_by_split.items()},
        "n_feasible_heldout_specs": n_feasible_heldout,
    }
    if n_feasible_heldout < MIN_HELDOUT_SPECS:
        failures.append(
            f"C6: only {n_feasible_heldout} held-out goal-carrying specs have a feasible plan "
            f"(< MIN_HELDOUT_SPECS={MIN_HELDOUT_SPECS})"
        )
    return AuditResult(failures, report)


# ---------------------------------------------------------------------------
# Orchestration.
# ---------------------------------------------------------------------------


def run_all_audits(records: list[Record], stats: DatasetStats, corpus: Corpus) -> dict:
    """Run every gate. `gates` holds every `AuditResult` by name;
    `hard_failures` holds only the gates whose failure must fail `ctebm data
    --audit` (`ok` is `True` iff `hard_failures` is empty); `c3_decoy_balance`
    is reported separately and never contributes to `ok` -- PROTOCOL.md §4.5
    downgrades C3 to descriptive only on failure, it does not fail the run.
    """
    gates = {
        "pair_coupling": audit_pair_coupling(records, stats),
        "split_completeness": audit_split_completeness(corpus),
        "c1_int_feasibility": audit_c1_int_feasibility(corpus),
        "c4_registry_feasibility": audit_c4_registry_feasibility(corpus),
        "c6_goal_feasibility": audit_c6_goal_feasibility(corpus),
    }
    c3_decoy = audit_c3_decoy_balance(records)
    hard_failures = {name: result.failures for name, result in gates.items() if result.failures}
    return {
        "gates": gates,
        "c3_decoy_balance": c3_decoy,
        "hard_failures": hard_failures,
        "ok": not hard_failures,
    }


def audit_c3_decoy_balance_frozen(corpus, *, split: str | None = None) -> dict:
    """PROTOCOL.md §4.5's four FROZEN tolerances, run on the **frozen corpus**
    (`data/corpus_v2/`) rather than the legacy v1 generator.

    §4.5 as originally written groups "per family", naming `traces.Record.family`
    -- the legacy generator's three archetypes. The frozen corpus has no such
    field, so that instruction was not executable on the corpus it governs.
    §4.5a (revised 2026-08-18, R1) replaces the grouping axis with `horizon`
    and requires the pooled cohort beside it. **The four tolerances are the same
    module constants the legacy audit uses** -- imported, not restated, so they
    cannot drift apart.

    Every pair in this corpus is counterfactually coupled by construction, so
    "the matched T3 cohort" is the whole of T3: each `PairRecord` carries its
    negative AND its twin in one row, which is a better fit for this comparison
    than the legacy record list, where twins had to be matched up first.

    Descriptive only. Nothing here raises on a tolerance breach: §4.5 already
    reports C3 as descriptive for an independent reason, and a breach was
    predicted in §4.5a before this ran.

    DO-7 (2026-09-08): `"fit"`/`"dev"` are not `PairRecord.split` values --
    they are `dataset.tuning_split`'s carve-out of `"train"` at the FSM root
    (PROTOCOL.md §4.7), reused here rather than re-deriving the same formula.
    """
    pairs = [p for p in corpus.pairs if p.tier == "t3"]
    if split in (FIT, DEV):
        pairs = [p for p in pairs if tuning_split(p.fsm_hash, p.split) == split]
    elif split is not None:
        pairs = [p for p in pairs if p.split == split]

    def cohort_stats(cohort: list) -> dict:
        neg_counts, twin_counts = [], []
        neg_pos, twin_pos, neg_grams, twin_grams, neg_tri, twin_tri = [], [], [], [], [], []
        for p in cohort:
            spec = corpus.specs[p.spec_id].spec
            neg, twin = Trace(events=p.negative), Trace(events=p.positive)
            npos, tpos = _response_positions(spec, neg), _response_positions(spec, twin)
            neg_counts.append(len(npos)); twin_counts.append(len(tpos))
            neg_pos += npos; twin_pos += tpos
            neg_grams += _event_3grams(neg.events); twin_grams += _event_3grams(twin.events)
            neg_tri += _state_event_next_triples(spec, neg)
            twin_tri += _state_event_next_triples(spec, twin)

        if neg_counts:  # a real (fit/dev/test_structural/horizon) slice can be empty; 0/0 is "no evidence", not a crash
            count_mad = abs(sum(neg_counts) / len(neg_counts) - sum(twin_counts) / len(twin_counts))
            signed = (sum(twin_counts) - sum(neg_counts)) / len(neg_counts)
        else:
            count_mad, signed = 0.0, 0.0
        stats = {
            "n_pairs": len(cohort),
            "response_count_mad": count_mad,
            "response_count_mean_signed_twin_minus_negative": signed,
            "response_timing_tv": _tv_distance(neg_pos, twin_pos),
            "event_3gram_tv": _tv_distance(neg_grams, twin_grams),
            "state_event_next_tv": _tv_distance(neg_tri, twin_tri),
        }
        stats["breaches"] = [
            name for name, value, tol in (
                ("response_count_mad", stats["response_count_mad"], RESPONSE_COUNT_TOLERANCE),
                ("response_timing_tv", stats["response_timing_tv"], RESPONSE_TIMING_TV_TOLERANCE),
                ("event_3gram_tv", stats["event_3gram_tv"], EVENT_3GRAM_TV_TOLERANCE),
                ("state_event_next_tv", stats["state_event_next_tv"], STATE_EVENT_NEXT_TV_TOLERANCE),
            ) if value > tol
        ]
        return stats

    by_horizon = {}
    for p in pairs:
        by_horizon.setdefault(p.horizon, []).append(p)

    return {
        "grouping_axis": "horizon",
        "grouping_axis_authority": "PROTOCOL.md §4.5a (revised 2026-08-18, R1)",
        "split_filter": split,
        "tolerances": {
            "response_count_mad": RESPONSE_COUNT_TOLERANCE,
            "response_timing_tv": RESPONSE_TIMING_TV_TOLERANCE,
            "event_3gram_tv": EVENT_3GRAM_TV_TOLERANCE,
            "state_event_next_tv": STATE_EVENT_NEXT_TV_TOLERANCE,
        },
        "per_horizon": {str(h): cohort_stats(c) for h, c in sorted(by_horizon.items())},
        "pooled": cohort_stats(pairs),
    }
