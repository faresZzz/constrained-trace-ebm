"""Read side of the frozen corpus `build.write_corpus` materializes to
`data/corpus_v2/` (PLAN.md Rock 2, PROTOCOL.md §1.9). Every consumer downstream
of the corpus -- training, evaluation, the C1-int registry -- needs this
module; `build.py` only ever writes.

**The exact inverse of `build.py`, not a re-derivation of it.** Every JSON
shape read here is dictated by `build.py`'s own `_serialize_fsm`/
`_serialize_spec`/`_serialize_pair`/`_serialize_quadruple` -- this module does
not invent a schema, it inverts one that already exists. Where `build.py`
picks a convention (`"<state>|<event>"` transition keys, `property_ids`
stored pre-sorted, `spec_id` = `identity.planning_hash`), this module follows
it without re-deriving why; see `build.py`'s own module docstring for that.

**Why parsing `property_ids` back into `Property` objects needs a safety net,
not just a parser.** `never:`/`respond:`/`reach:` ids are hand-rolled string
formats (`properties.py`), and a parser for a hand-rolled format can silently
mis-group tokens (e.g. read `"never:grant0+grant1"` as the single atom
`"grant0+grant1"` instead of two) and still produce *something* that looks
like a valid `Property` -- the corpus would then train, evaluate, and report
completely normal-looking numbers against a spec that is not the one the
corpus actually certified. Byte-identity is the only check strong enough to
rule this out: every parsed property is re-serialized via its own `.id()` and
compared against the stored string, and every reconstructed `Spec` has all
three of its identities (`identity.fsm_hash`, `identity.safety_hash`,
`identity.planning_hash`) recomputed and compared against the stored
`fsm_hash`/`safety_hash`/`spec_id`. Every root's `fsm_hash` is independently
recomputed too (`_parse_root`), not only reached transitively through its
specs. None of this is optional or warn-and-continue: any mismatch raises
`validate.ValidationError` naming the offending id or hash.

**`spec_id` is `identity.planning_hash(spec)`**, confirmed against
`build.py`'s own `_serialize_spec` (`"spec_id": identity.planning_hash(spec)`)
-- not assumed here, since the two are independent identities (`identity.py`'s
own module docstring) that only coincide because `build.py` chose to key
specs by the finer one.

**Property order is not recoverable, and does not need to be.**
`_serialize_spec` writes `property_ids` pre-sorted
(`sorted(prop.id() for prop in spec.properties)`), so this module reconstructs
`Spec.properties` in that same sorted order, not creation order. Every hash
this module verifies (`safety_hash`, `planning_hash`) already sorts
internally, and `oracle.check` only uses `spec.properties`'s order to break a
tie between two violations witnessed at the *same* step index -- which never
changes `Verdict.valid`, the only field this module's own tests (and every
C1-C5 consumer) depend on.

**Joined records, because no single on-disk row has everything.** A pair row
on disk carries a `spec_id` string, not a `Spec`; a root row carries an
`fsm_hash`-keyed FSM with no spec attached. `SpecRecord`/`PairRecord` resolve
these joins once, at load time (`load_corpus`), so a caller never has to
thread `roots`/`specs` dicts through its own code just to ask "what spec does
this pair belong to" -- `pair.spec` is already the fully reconstructed,
hash-verified `Spec`.

**Registry rows reuse `intervention.InterventionQuadruple` verbatim** rather
than a new record type: `registry.json`'s rows (`fsm_hash`, `horizon`,
`spec_a`, `spec_b`, `x`, `y`) are exactly that dataclass's fields, and on disk
`spec_a`/`spec_b` are full nested `specs.json`-shaped rows -- they go through
the identical spec-parsing-and-verification path as every other spec
(`_parse_spec_record`), so a `spec_a` that failed to round-trip is exactly as
loud a failure as any other mis-parsed spec, never a special case.

**`verify_hashes`.** The default (`True`) recomputes sha256 over each of the
four data files' raw on-disk bytes and compares against `manifest.json`'s own
`materialized_file_hashes` -- the same digest `build.write_corpus` embeds
there (`hashlib.sha256(text.encode()).hexdigest()`, computed on the text it is
about to write; since it writes that text verbatim via `path.write_text`,
hashing the bytes back off disk reproduces the identical digest). This is the
only check `verify_hashes` can skip: the per-property and per-spec identity
checks above have no such escape hatch anywhere in this module, because they
are the whole point of it. `verify_hashes=False` exists so a test that
deliberately writes a malformed *property id* (not a corrupted file) is not
also paying for, or incidentally tripping over, the unrelated file-hash check.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from constrained_trace_ebm import identity
from constrained_trace_ebm.fsm import FSM, Spec
from constrained_trace_ebm.intervention import InterventionQuadruple
from constrained_trace_ebm.properties import Never, Property, Reach, RespondWithin
from constrained_trace_ebm.validate import ValidationError

DEFAULT_CORPUS_DIR = Path("data/corpus_v2")

# Same four filenames, same order, as build._DATA_FILENAMES -- not load-bearing
# here (each is looked up by name below, never by position), kept identical
# anyway so a diff between the two modules stays easy to eyeball.
_DATA_FILENAMES: tuple[str, ...] = ("roots.json", "specs.json", "pairs.json", "registry.json")

# PROTOCOL.md §4.7. The frozen corpus ships two split labels, `train` and
# `test_structural`; §4.6 selects the tuning configuration on a `dev` split that
# does not exist on disk. §4.7 carves it out of `train` at the **FSM root**, the
# only admissible unit (R6, §1.2): splitting at the spec would put two specs of
# one root on opposite sides and leak the dynamics tuning must stay blind to.
#
# The rule is a pure function of the frozen canonical identity, so it needs no
# seed, is reproducible from the manifest alone, and is outcome-blind by
# construction. `% 5` reuses the partition idiom already in `corpus.py` rather
# than introducing a second convention.
TUNING_SPLIT_MOD = 5
TUNING_SPLIT_DEV_RESIDUE = 0

FIT = "fit"
DEV = "dev"
TEST_STRUCTURAL = "test_structural"


def tuning_split(fsm_hash: str, split: str) -> str:
    """Three-way split: `"fit"`, `"dev"` or `"test_structural"` (PROTOCOL.md §4.7).

    `split` is the frozen on-disk label, which this never overrides -- a
    `test_structural` root stays `test_structural`, so no carve-out rule can
    ever reach the held-out side by accident. Only `train` is subdivided.

    Carried as a field on every record rather than left to callers, because a
    caller that forgets to apply it trains on its own selection split and the
    numbers still look entirely normal.
    """
    if split == TEST_STRUCTURAL:
        return TEST_STRUCTURAL
    if split != "train":
        raise ValidationError(f"tuning_split: unknown frozen split {split!r}")
    is_dev = int(fsm_hash[:8], 16) % TUNING_SPLIT_MOD == TUNING_SPLIT_DEV_RESIDUE
    return DEV if is_dev else FIT


@dataclass(frozen=True)
class RootRecord:
    """One `roots.json` row: a canonical FSM plus its frozen split assignment.
    Self-contained -- unlike `SpecRecord`/`PairRecord`, nothing needs joining
    in, since an FSM root has no other on-disk row to join against.

    `split` is the frozen on-disk label; `tuning_split` is §4.7's three-way
    derivation of it. Both are kept: provenance checks compare against the
    frozen label, training and selection use the derived one.
    """

    fsm_hash: str
    fsm: FSM
    split: str
    tuning_split: str


@dataclass(frozen=True)
class SpecRecord:
    """One `specs.json` row, joined against its root: `spec` is the fully
    reconstructed, hash-verified `Spec` (real `FSM`, real `Property` objects)
    -- never the raw `property_ids`/`goal_id` strings, which are exactly the
    unsafe shortcut this module's safety net exists to prevent (module
    docstring).
    """

    spec_id: str
    fsm_hash: str
    safety_hash: str
    spec: Spec


@dataclass(frozen=True)
class PairRecord:
    """One `pairs.json` row, joined against its spec (`spec`, via `spec_id`)
    and against `manifest.json`'s `near_cluster_assignment` (`near_cluster_id`,
    via `fsm_hash`) -- the two things a bare pair row cannot answer about
    itself.
    """

    pair_hash: str
    fsm_hash: str
    spec_id: str
    tier: str
    horizon: int
    witness_index: int
    split: str
    tuning_split: str
    positive: tuple[str, ...]
    negative: tuple[str, ...]
    spec: Spec
    near_cluster_id: int
    # PROTOCOL.md §4.7: the frozen corpus realises exactly one regime. Every
    # pair here is a coupled counterfactual -- same canonical spec, same
    # horizon, differing at exactly one event position -- which *is* the
    # `matched` regime, by construction rather than by subsetting. Carried as a
    # field so §7's `spec x tier x split x regime x arm x checkpoint_seed` key
    # can be written from a record instead of from a literal at the call site.
    regime: str = "matched"


@dataclass(frozen=True)
class FrozenCorpus:
    """The corpus in memory, joined and hash-verified -- see module docstring.
    `roots`/`specs` are dicts, keyed by the identity a caller actually joins
    on; `pairs`/`registry` are tuples, since nothing on disk joins *against*
    them.
    """

    manifest: dict[str, object]
    roots: dict[str, RootRecord]  # keyed by fsm_hash
    specs: dict[str, SpecRecord]  # keyed by spec_id
    pairs: tuple[PairRecord, ...]
    registry: tuple[InterventionQuadruple, ...]

    def pairs_for_split(self, split: str) -> tuple[PairRecord, ...]:
        """Every pair whose root was assigned to `split` (`"train"` or
        `"test_structural"`). The one convenience filter worth having;
        anything more elaborate is a caller's own comprehension over
        `self.pairs`.
        """
        return tuple(pair for pair in self.pairs if pair.split == split)

    def pairs_for_tuning_split(self, split: str) -> tuple[PairRecord, ...]:
        """Every pair whose root falls in `"fit"`, `"dev"` or
        `"test_structural"` under PROTOCOL.md §4.7. This is the filter training
        and configuration selection must use; `pairs_for_split` returns the
        frozen two-way label and would silently hand a caller its own dev set.
        """
        if split not in (FIT, DEV, TEST_STRUCTURAL):
            raise ValidationError(f"pairs_for_tuning_split: unknown tuning split {split!r}")
        return tuple(pair for pair in self.pairs if pair.tuning_split == split)

    def roots_for_tuning_split(self, split: str) -> tuple[RootRecord, ...]:
        """The FSM roots in one §4.7 tuning split -- the unit every count,
        bootstrap and independence check is stated in (R6)."""
        if split not in (FIT, DEV, TEST_STRUCTURAL):
            raise ValidationError(f"roots_for_tuning_split: unknown tuning split {split!r}")
        return tuple(root for root in self.roots.values() if root.tuning_split == split)


# ---------------------------------------------------------------------------
# sha256 verification of manifest.json's materialized_file_hashes.
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    """The same digest `build.write_corpus` embeds in `materialized_file_hashes`
    (`hashlib.sha256(text.encode()).hexdigest()`, computed there on the text
    about to be written): since `write_corpus` writes that text verbatim via
    `path.write_text(text)`, hashing the file's raw bytes back off disk
    reproduces the identical digest -- verified directly against a real
    `data/corpus_v2/manifest.json` while writing this module. This calls the
    same stdlib digest `build.py` uses, not a reimplementation of it, just fed
    bytes read from disk instead of bytes about to be written.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_materialized_hashes(corpus_dir: Path, manifest: dict[str, object]) -> None:
    expected = manifest["materialized_file_hashes"]
    for filename in _DATA_FILENAMES:
        actual = _sha256_file(corpus_dir / filename)
        if actual != expected[filename]:
            raise ValidationError(
                f"load_corpus: {filename} sha256 mismatch -- on-disk={actual} "
                f"manifest.materialized_file_hashes[{filename!r}]={expected[filename]} "
                "(the file does not match what the manifest says was materialized)"
            )


# ---------------------------------------------------------------------------
# Property id parsing -- the inverse of Never/RespondWithin/Reach.id()
# (properties.py), with the mandatory round-trip and vocabulary safety net
# described in the module docstring.
# ---------------------------------------------------------------------------

_RESERVED_SEPARATORS: tuple[str, ...] = ("+", "->", "@")


def _check_atom(atom: str, vocabulary: frozenset[str], vocabulary_name: str, prop_id: str) -> None:
    """`atom` must contain none of the id format's own separators (else the
    split that produced it cannot be trusted to be the *only* way to read
    `prop_id`) and must be a real member of the corpus's own declared
    vocabulary (`manifest["vocabulary"]`, passed in by the caller -- never
    just the constants imported into this module, since this parser is meant
    to trust only what the corpus itself declares).
    """
    for separator in _RESERVED_SEPARATORS:
        if separator in atom:
            raise ValidationError(
                f"_parse_property: atom {atom!r} parsed out of id {prop_id!r} contains reserved "
                f"separator {separator!r} -- the id format is ambiguous"
            )
    if atom not in vocabulary:
        raise ValidationError(
            f"_parse_property: {atom!r} parsed out of id {prop_id!r} not in {vocabulary_name}={sorted(vocabulary)}"
        )


def _parse_atom_set(raw: str, atomic_props: frozenset[str], prop_id: str) -> frozenset[str]:
    atoms = raw.split("+")
    for atom in atoms:
        _check_atom(atom, atomic_props, "atomic_props", prop_id)
    return frozenset(atoms)


def _parse_deadline(raw: str, prop_id: str) -> int:
    if not raw.isdigit():
        raise ValidationError(f"_parse_property: non-numeric deadline {raw!r} in id {prop_id!r}")
    return int(raw)


def _parse_property(prop_id: str, atomic_props: frozenset[str], events: frozenset[str]) -> Property:
    """Invert `.id()` for the three property shapes this corpus generates
    (`never:`, `respond:`, `reach:` -- `fsm.py`'s own module docstring:
    `NextImplies` is deliberately excluded from generation this cycle). A
    `next:` id is therefore rejected loudly, never silently skipped or
    guessed at: telling its `trigger->required` shape apart from `respond:`'s
    `trigger->response@k=k` shape by the *absence* of a `@k=` suffix is
    exactly the kind of guess this parser refuses to make.

    Every branch ends in the same mandatory check: re-serialize the parsed
    property via its own `.id()` and demand byte-equality with `prop_id`
    (module docstring) -- this is what makes a mis-parse impossible to pass
    silently, e.g. a parser that mis-grouped `"a+b"` into one atom instead of
    two would otherwise still produce a `Property` object that looks
    plausible.
    """
    if prop_id.startswith("never:"):
        props = _parse_atom_set(prop_id.removeprefix("never:"), atomic_props, prop_id)
        prop: Property = Never(props=props)
    elif prop_id.startswith("respond:"):
        body = prop_id.removeprefix("respond:")
        if "->" not in body or "@k=" not in body:
            raise ValidationError(f"_parse_property: malformed respond id (missing '->' or '@k='): {prop_id!r}")
        trigger, _, rest = body.partition("->")
        response, _, k_part = rest.rpartition("@k=")
        _check_atom(trigger, events, "events", prop_id)
        _check_atom(response, atomic_props, "atomic_props", prop_id)
        prop = RespondWithin(trigger=trigger, response=response, k=_parse_deadline(k_part, prop_id))
    elif prop_id.startswith("reach:"):
        body = prop_id.removeprefix("reach:")
        if "@k=" not in body:
            raise ValidationError(f"_parse_property: malformed reach id (missing '@k='): {prop_id!r}")
        props_part, _, k_part = body.rpartition("@k=")
        prop = Reach(props=_parse_atom_set(props_part, atomic_props, prop_id), k=_parse_deadline(k_part, prop_id))
    elif prop_id.startswith("next:"):
        raise ValidationError(
            f"_parse_property: 'next:' ids are not expected in this corpus (NextImplies is excluded "
            f"from generation this cycle -- fsm.py's own module docstring): {prop_id!r}"
        )
    else:
        raise ValidationError(f"_parse_property: unrecognized property id shape: {prop_id!r}")

    reserialized = prop.id()
    if reserialized != prop_id:
        raise ValidationError(
            f"_parse_property: round-trip mismatch -- parsed {prop!r}, whose own .id()={reserialized!r} "
            f"does not match the stored id {prop_id!r}"
        )
    return prop


# ---------------------------------------------------------------------------
# Per-file row parsing -- the exact inverse of build.py's _serialize_* helpers.
# ---------------------------------------------------------------------------


def _parse_root(record: dict[str, object]) -> RootRecord:
    """Invert `build._serialize_fsm` plus the `fsm_hash`/`split` fields
    `build.write_corpus` stamps onto every root row, and independently
    recompute `identity.fsm_hash` -- not merely reached transitively through
    whichever specs happen to reference this root (module docstring)."""
    labels = {int(state): frozenset(props) for state, props in record["labels"].items()}
    transitions: dict[tuple[int, str], int] = {}
    for key, target in record["transitions"].items():
        state_str, event = key.split("|", 1)
        transitions[(int(state_str), event)] = target
    fsm = FSM(n_states=record["n_states"], transitions=transitions, initial=record["initial"], labels=labels)

    recomputed = identity.fsm_hash(fsm)
    if recomputed != record["fsm_hash"]:
        raise ValidationError(
            f"_parse_root: recomputed fsm_hash {recomputed!r} != stored fsm_hash {record['fsm_hash']!r}"
        )
    return RootRecord(
        fsm_hash=record["fsm_hash"],
        fsm=fsm,
        split=record["split"],
        tuning_split=tuning_split(record["fsm_hash"], record["split"]),
    )


def _parse_spec_record(
    record: dict[str, object],
    roots: dict[str, RootRecord],
    atomic_props: frozenset[str],
    events: frozenset[str],
) -> SpecRecord:
    """Invert `build._serialize_spec`. Shared verbatim by `specs.json` rows and
    by `registry.json`'s nested `spec_a`/`spec_b` rows (same on-disk shape --
    module docstring): a `spec_a` that failed to round-trip is exactly as loud
    a failure as any other mis-parsed spec, never a special case.
    """
    root = roots.get(record["fsm_hash"])
    if root is None:
        raise ValidationError(
            f"_parse_spec_record: spec_id={record['spec_id']!r} references fsm_hash="
            f"{record['fsm_hash']!r}, which has no matching root"
        )

    properties = tuple(_parse_property(prop_id, atomic_props, events) for prop_id in record["property_ids"])
    goal: Reach | None = None
    goal_id = record["goal_id"]
    if goal_id is not None:
        parsed_goal = _parse_property(goal_id, atomic_props, events)
        if not isinstance(parsed_goal, Reach):
            raise ValidationError(
                f"_parse_spec_record: goal_id {goal_id!r} parsed to {type(parsed_goal).__name__}, not Reach"
            )
        goal = parsed_goal

    spec = Spec(fsm=root.fsm, properties=properties, goal=goal)

    recomputed_fsm_hash = identity.fsm_hash(spec.fsm)
    if recomputed_fsm_hash != record["fsm_hash"]:
        raise ValidationError(
            f"_parse_spec_record: spec_id={record['spec_id']!r}: recomputed fsm_hash "
            f"{recomputed_fsm_hash!r} != stored {record['fsm_hash']!r}"
        )
    recomputed_safety_hash = identity.safety_hash(spec)
    if recomputed_safety_hash != record["safety_hash"]:
        raise ValidationError(
            f"_parse_spec_record: spec_id={record['spec_id']!r}: recomputed safety_hash "
            f"{recomputed_safety_hash!r} != stored {record['safety_hash']!r}"
        )
    recomputed_spec_id = identity.planning_hash(spec)
    if recomputed_spec_id != record["spec_id"]:
        raise ValidationError(
            f"_parse_spec_record: recomputed planning_hash {recomputed_spec_id!r} != stored "
            f"spec_id {record['spec_id']!r}"
        )

    return SpecRecord(
        spec_id=record["spec_id"], fsm_hash=record["fsm_hash"], safety_hash=record["safety_hash"], spec=spec
    )


def _parse_pair(
    record: dict[str, object], specs: dict[str, SpecRecord], cluster_id_by_hash: dict[str, int]
) -> PairRecord:
    """Invert `build._serialize_pair`, joined against `specs` (by `spec_id`)
    and `cluster_id_by_hash` (by `fsm_hash`, itself derived from
    `manifest.json`'s `near_cluster_assignment`)."""
    spec_record = specs.get(record["spec_id"])
    if spec_record is None:
        raise ValidationError(f"_parse_pair: spec_id {record['spec_id']!r} has no matching spec record")
    cluster_id = cluster_id_by_hash.get(record["fsm_hash"])
    if cluster_id is None:
        raise ValidationError(
            f"_parse_pair: fsm_hash {record['fsm_hash']!r} missing from manifest near_cluster_assignment"
        )

    return PairRecord(
        pair_hash=record["pair_hash"],
        fsm_hash=record["fsm_hash"],
        spec_id=record["spec_id"],
        tier=record["tier"],
        horizon=record["horizon"],
        witness_index=record["witness_index"],
        split=record["split"],
        tuning_split=tuning_split(record["fsm_hash"], record["split"]),
        positive=tuple(record["positive"]),
        negative=tuple(record["negative"]),
        spec=spec_record.spec,
        near_cluster_id=cluster_id,
    )


def _parse_registry_row(
    record: dict[str, object],
    roots: dict[str, RootRecord],
    atomic_props: frozenset[str],
    events: frozenset[str],
) -> InterventionQuadruple:
    """Invert `build._serialize_quadruple` into the `InterventionQuadruple`
    `intervention.py` already defines (module docstring: reused verbatim,
    not reinvented as a new record type -- its five fields are exactly
    `registry.json`'s row shape)."""
    spec_a = _parse_spec_record(record["spec_a"], roots, atomic_props, events).spec
    spec_b = _parse_spec_record(record["spec_b"], roots, atomic_props, events).spec
    return InterventionQuadruple(
        fsm_hash=record["fsm_hash"],
        spec_a=spec_a,
        spec_b=spec_b,
        x=tuple(record["x"]),
        y=tuple(record["y"]),
        horizon=record["horizon"],
    )


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------


def load_corpus(corpus_dir: Path = DEFAULT_CORPUS_DIR, *, verify_hashes: bool = True) -> FrozenCorpus:
    """Load, join, and hash-verify the frozen corpus under `corpus_dir` -- the
    exact inverse of `build.write_corpus`. See the module docstring for the
    safety net every record goes through and for what `verify_hashes` does
    and does not control.

    Read order matches the dependency order of the joins: `manifest.json`
    (vocabulary, `materialized_file_hashes`, `near_cluster_assignment`) ->
    `roots.json` (needed by every spec) -> `specs.json` (needed by every pair
    and by `registry.json`'s nested rows) -> `pairs.json` -> `registry.json`.
    """
    corpus_dir = Path(corpus_dir)
    manifest: dict[str, object] = json.loads((corpus_dir / "manifest.json").read_text())

    if verify_hashes:
        _verify_materialized_hashes(corpus_dir, manifest)

    atomic_props = frozenset(manifest["vocabulary"]["atomic_props"])
    events = frozenset(manifest["vocabulary"]["events"])

    roots_raw = json.loads((corpus_dir / "roots.json").read_text())
    roots = {record["fsm_hash"]: _parse_root(record) for record in roots_raw}

    specs_raw = json.loads((corpus_dir / "specs.json").read_text())
    specs = {record["spec_id"]: _parse_spec_record(record, roots, atomic_props, events) for record in specs_raw}

    cluster_id_by_hash = {
        fsm_hash: entry["near_cluster_id"] for fsm_hash, entry in manifest["near_cluster_assignment"].items()
    }

    pairs_raw = json.loads((corpus_dir / "pairs.json").read_text())
    pairs = tuple(_parse_pair(record, specs, cluster_id_by_hash) for record in pairs_raw)

    registry_raw = json.loads((corpus_dir / "registry.json").read_text())
    registry = tuple(_parse_registry_row(record, roots, atomic_props, events) for record in registry_raw)

    return FrozenCorpus(manifest=manifest, roots=roots, specs=specs, pairs=pairs, registry=registry)
