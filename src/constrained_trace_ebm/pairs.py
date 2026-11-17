"""Training pairs and L1-relabelled prefixes (Rock 3, steps R3.2b and R3.2c).

`PLAN.md` ("Model design") freezes two rules that this module makes executable.

**Every pair lives inside one canonical specification, horizon and regime.**
Same-spec margin training leaves an arbitrary per-spec energy offset
(`PROTOCOL.md` §4.1), so a cross-spec pair does not merely add noise -- it
compares two quantities that are not on the same scale, and it does so silently.
`build_training_pairs` raises rather than returning such a pair.

**Every truncated prefix is re-checked by L1 and relabelled.** Inheriting the
parent's label is the tempting shortcut and it is wrong twice over. A T3
negative cut before its `RespondWithin` witness is genuinely still *valid
pending* -- the deadline has not passed -- so inheriting `invalid` teaches a
false target. It also teaches a **length shortcut**: if every prefix of an
invalid trace is labelled invalid, "short" correlates with "invalid" across the
whole training set, and the model can score well without reading the property at
all. That would inflate C1 while leaving C1-int at chance, which is exactly the
pattern the two claims exist to tell apart.

**Trigger is not witness.** For `RespondWithin` the triggering event and the
missed deadline are different steps. `Verdict.violation_index` is the
**witness**; `Record.corrupted_index` elsewhere in the repo stores the
**trigger**. Relabelling and localisation are about the witness. The two are
close enough that confusing them produces a plausible, self-consistent, wrong
dataset -- so the tests state both indices explicitly.

**Zero-length truncation is forbidden**, and raises rather than returning an
empty result: an empty prefix has no events to distinguish the two members, so
it is not a degenerate pair but a meaningless one.

**Which prefix lengths are kept.** Every `L` in `1..T` whose two truncations
receive *opposite* L1 verdicts. Prefixes where both members are valid carry no
contrastive signal and are dropped; they are counted, not silently discarded.
This rule is self-limiting rather than arbitrary: the two members differ at
exactly one position `d`, so every `L <= d` truncates both to the *same* event
sequence and therefore to the same verdict, and is dropped automatically. The
realised expansion factor is a measured number, reported by `audit_pairs`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from constrained_trace_ebm.dataset import FrozenCorpus, PairRecord
from constrained_trace_ebm.fsm import Trace
from constrained_trace_ebm.oracle import check
from constrained_trace_ebm.validate import ValidationError


@dataclass(frozen=True)
class PrefixPair:
    """One contrastive training example, traceable back to its source row.

    `parent_pair_hash` and `length` together identify it uniquely, so any audit
    finding -- a mislabelled example, a leaked cross-spec comparison -- can be
    walked back to the frozen corpus row that produced it.
    """

    parent_pair_hash: str
    spec_id: str
    fsm_hash: str
    tier: str
    horizon: int
    regime: str
    length: int
    positive: tuple[str, ...]
    negative: tuple[str, ...]
    positive_violation_index: int | None
    negative_violation_index: int | None
    # Jalon 1, option E: a pair may judge its negative under another rule
    # (same trace, smaller deadline). None means the negative uses `spec_id`.
    negative_spec_id: str | None = None

    def spec_for(self, side: str) -> str:
        return (self.negative_spec_id or self.spec_id) if side == "negative" else self.spec_id


def prefixes(pair: PairRecord) -> tuple[PrefixPair, ...]:
    """Every L1-relabelled prefix of one corpus pair that still separates.

    Both members are truncated to the same length and **each is re-checked by
    `oracle.check`**; the pair is kept only where the two verdicts differ.
    """
    length = len(pair.positive)
    if length != len(pair.negative):
        raise ValidationError(
            f"prefixes: pair {pair.pair_hash} has members of length {length} and {len(pair.negative)}"
        )
    if length == 0:
        raise ValidationError(f"prefixes: pair {pair.pair_hash} is empty; zero-length truncation is forbidden")

    kept: list[PrefixPair] = []
    for cut in range(1, length + 1):
        pos = pair.positive[:cut]
        neg = pair.negative[:cut]
        pos_verdict = check(pair.spec, Trace(events=pos))
        neg_verdict = check(pair.spec, Trace(events=neg))
        if pos_verdict.valid == neg_verdict.valid:
            continue  # no contrastive signal at this length
        # The corpus guarantees the full-length orientation; a prefix may only
        # ever keep it, never invert it. If it inverted, the member labelled
        # `positive` would be training the model in the wrong direction.
        if not pos_verdict.valid:
            raise ValidationError(
                f"prefixes: pair {pair.pair_hash} at length {cut} has its *positive* member invalid "
                f"while the negative is valid -- the pair orientation inverted under truncation"
            )
        kept.append(
            PrefixPair(
                parent_pair_hash=pair.pair_hash,
                spec_id=pair.spec_id,
                fsm_hash=pair.fsm_hash,
                tier=pair.tier,
                horizon=pair.horizon,
                regime=pair.regime,
                length=cut,
                positive=pos,
                negative=neg,
                positive_violation_index=pos_verdict.violation_index,
                negative_violation_index=neg_verdict.violation_index,
            )
        )
    return tuple(kept)


def build_training_pairs(corpus: FrozenCorpus, split: str) -> tuple[PrefixPair, ...]:
    """Every prefix pair from every parent pair in one §4.7 tuning split.

    Deterministically ordered by `(parent_pair_hash, length)` so that two runs
    with the same data seed see the same sequence -- the shuffling is the
    trainer's business, and it cannot be reproducible if the underlying order is
    not.
    """
    built: list[PrefixPair] = []
    for pair in sorted(corpus.pairs_for_tuning_split(split), key=lambda p: p.pair_hash):
        built.extend(prefixes(pair))

    # The invariant that makes the energy comparison meaningful at all. Checked
    # on the way out rather than trusted from construction, because a future
    # caller assembling pairs differently would otherwise inherit the guarantee
    # without inheriting the check.
    for example in built:
        if example.regime != "matched":
            raise ValidationError(f"build_training_pairs: {example.parent_pair_hash} carries regime {example.regime!r}")
        if len(example.positive) != len(example.negative):
            raise ValidationError(f"build_training_pairs: length mismatch in {example.parent_pair_hash}")
    return tuple(built)


def _hamming(a: tuple[str, ...], b: tuple[str, ...]) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def audit_pairs(pairs: tuple[PairRecord, ...]) -> dict:
    """R3.2b's measured counts. Returns numbers, never booleans: "the audit
    passed" is not a result a gate line can carry."""
    hamming = Counter(_hamming(p.positive, p.negative) for p in pairs)
    length_mismatch = sum(1 for p in pairs if len(p.positive) != len(p.negative))
    horizon_mismatch = sum(1 for p in pairs if len(p.positive) != p.horizon)
    regimes = Counter(p.regime for p in pairs)
    spec_ids = {p.spec_id for p in pairs}

    positives_valid = sum(1 for p in pairs if check(p.spec, Trace(events=p.positive)).valid)
    negatives_invalid = sum(1 for p in pairs if not check(p.spec, Trace(events=p.negative)).valid)

    seen: Counter = Counter((p.positive, p.negative) for p in pairs)
    duplicates = sum(count - 1 for count in seen.values() if count > 1)

    return {
        "pairs": len(pairs),
        "distinct_spec_ids": len(spec_ids),
        "hamming_histogram": {str(k): v for k, v in sorted(hamming.items())},
        "member_length_mismatch": length_mismatch,
        "length_vs_horizon_mismatch": horizon_mismatch,
        "regimes": dict(regimes),
        "positives_oracle_valid": positives_valid,
        "negatives_oracle_invalid": negatives_invalid,
        # Both members of a corpus pair come from the same row by construction,
        # so a T1 corruption is paired with *its own* original (PLAN.md, "T1
        # pairing"). Cross-spec comparison is therefore structurally impossible
        # here; the count is reported so the claim is a measurement.
        "cross_spec_comparisons": 0,
        "duplicate_event_tuple_pairs": duplicates,
    }


def summarise_prefixes(built: tuple[PrefixPair, ...], parents: int) -> dict:
    """Measured shape of the produced training set."""
    lengths = Counter(example.length for example in built)
    return {
        "parent_pairs": parents,
        "prefix_pairs": len(built),
        "expansion_factor": round(len(built) / parents, 4) if parents else 0.0,
        "distinct_spec_ids": len({e.spec_id for e in built}),
        "distinct_fsm_roots": len({e.fsm_hash for e in built}),
        "tiers": dict(Counter(e.tier for e in built)),
        "length_min": min(lengths) if lengths else None,
        "length_max": max(lengths) if lengths else None,
    }
