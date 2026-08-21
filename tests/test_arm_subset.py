"""`train.run_all(arms=...)`: train a subset of arms without disturbing the
registry entries of arms not retrained.

Motivating scenario (see the caller): `local_window` needs its first
checkpoints while the existing `global`/`event_only` checkpoints and their
`training_runs.json` entries must survive untouched --
`evaluation._load_checkpoints` raises if a declared arm's entry goes
missing, so overwriting the file with only the just-trained arm(s) would
break `ctebm eval`.

Builds a tiny two-root synthetic `FrozenCorpus` by hand (`fsm.handshake()`,
already used across `tests/test_fsm.py`) rather than `dataset.load_corpus()`:
`run_all` has no override for the training/dev sets it builds internally via
`pairs.build_training_pairs`, so that cost scales with whatever corpus is
passed in -- measured directly against the real corpus,
`build_training_pairs(FIT)` alone takes ~44s, wildly disproportionate to what
a merge-behaviour test needs to prove. `training_budget_steps=1` keeps every
`train_one` call this file makes to a single optimiser step.

Every test that runs a real `train_one` stubs out `train.declare_m4`
(`declare_moment` defaults `True` and is not threaded through
`run_arm`/`run_all` -- out of this change's scope to add). Monkeypatching the
module attribute `train.MOMENTS_PATH` alone would NOT be enough:
`declare_m4`'s own `path: Path = MOMENTS_PATH` default is bound once at
import time, and `train_one` calls `declare_m4(...)` without overriding it --
so only a stub of the function itself keeps `results/moments.json`
untouched. `MOMENTS_PATH` is patched too, purely so `run_all`'s own trailing
`MOMENTS_PATH.read_text()` (a plain read, but one that would otherwise read
the real repo state) stays tmp-scoped as well.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from constrained_trace_ebm import config, train
from constrained_trace_ebm.cli import main
from constrained_trace_ebm.dataset import (
    FrozenCorpus,
    PairRecord,
    RootRecord,
    SpecRecord,
)
from constrained_trace_ebm.fsm import handshake
from constrained_trace_ebm.validate import ValidationError

# A length-4 (positive, negative) pair for fsm.handshake(k=4), verified with
# oracle.check while writing this file: the negative never responds within
# the deadline (violation_index=3), the positive responds at step 2 and stays
# valid at every prefix cut. So pairs.prefixes keeps exactly the full-length
# cut (the one length where the two verdicts oppose) and no earlier cut risks
# prefixes.py's "positive invalid while negative valid" orientation-inversion
# ValidationError.
_POSITIVE = ("req0", "rel0", "tick", "tick")
_NEGATIVE = ("req0", "tick", "tick", "tick")


def _pair(pair_hash: str, fsm_hash: str, spec_id: str, spec, tuning_split: str, near_cluster_id: int) -> PairRecord:
    return PairRecord(
        pair_hash=pair_hash,
        fsm_hash=fsm_hash,
        spec_id=spec_id,
        tier="t3",
        horizon=len(_POSITIVE),
        witness_index=3,
        split="train",
        tuning_split=tuning_split,
        positive=_POSITIVE,
        negative=_NEGATIVE,
        spec=spec,
        near_cluster_id=near_cluster_id,
    )


def _tiny_corpus() -> FrozenCorpus:
    """Two roots -- one `fit`, one `dev` -- each with one pair, enough for
    `run_all`'s internal `pairs.build_training_pairs`/`dev_subsample` to
    produce exactly one training example and one dev example. Field values
    outside what `run_all`'s own call chain reads (module docstring of
    dataset.py) are placeholders: this corpus is never round-tripped through
    `dataset.load_corpus`'s JSON parsing, so it carries none of that path's
    hash-verification obligations."""
    fit_spec, dev_spec = handshake(k=4), handshake(k=4)
    roots = {
        "root-fit": RootRecord(fsm_hash="root-fit", fsm=fit_spec.fsm, split="train", tuning_split="fit"),
        "root-dev": RootRecord(fsm_hash="root-dev", fsm=dev_spec.fsm, split="train", tuning_split="dev"),
    }
    specs = {
        "spec-fit": SpecRecord(spec_id="spec-fit", fsm_hash="root-fit", safety_hash="sh-fit", spec=fit_spec),
        "spec-dev": SpecRecord(spec_id="spec-dev", fsm_hash="root-dev", safety_hash="sh-dev", spec=dev_spec),
    }
    pairs = (
        _pair("pair-fit-0", "root-fit", "spec-fit", fit_spec, "fit", near_cluster_id=0),
        _pair("pair-dev-0", "root-dev", "spec-dev", dev_spec, "dev", near_cluster_id=1),
    )
    manifest = {
        "git_commit": "0" * 40,
        "seed": 0,
        "materialized_file_hashes": {},
        "near_cluster_assignment": {"root-fit": {"near_cluster_id": 0}, "root-dev": {"near_cluster_id": 1}},
    }
    return FrozenCorpus(manifest=manifest, roots=roots, specs=specs, pairs=pairs, registry=())


def _existing_training_runs() -> dict:
    """Mimics `training_runs.json` right after `global`/`event_only`
    finished -- only the shape `_load_checkpoints` and this file's own
    assertions read: `arm`, `winning_grid_index`, `grid`, `checkpoints`."""
    return {
        "preflight": {"stale_marker": True},
        "arms": {
            "global": {"arm": "global", "winning_grid_index": 3, "grid": ["g"], "checkpoints": ["c"]},
            "event_only": {"arm": "event_only", "winning_grid_index": 5, "grid": ["g"], "checkpoints": ["c"]},
        },
        "runs": [{"arm": "global", "stale_marker": True}, {"arm": "event_only", "stale_marker": True}],
    }


# ---------------------------------------------------------------------------
# _merge_training_runs in isolation -- pure dict logic, no corpus needed.
# ---------------------------------------------------------------------------


def test_merge_replaces_only_the_arm_keys_the_new_record_trained() -> None:
    existing = {
        "preflight": {"old": 1},
        "arms": {"global": {"g": 1}, "event_only": {"e": 1}},
        "runs": [{"arm": "global", "r": "old"}],
    }
    record = {"preflight": {"new": 1}, "arms": {"local_window": {"l": 1}}, "runs": [{"arm": "local_window", "r": "new"}]}

    merged = train._merge_training_runs(existing, record)

    assert merged["arms"] == {"global": {"g": 1}, "event_only": {"e": 1}, "local_window": {"l": 1}}
    assert merged["preflight"] == {"new": 1}  # outside `arms`: this run produced one, so it wins
    # `runs` is filtered by each entry's own arm, not taken wholesale: the untouched
    # arm's record survives, which is the whole point -- see `_merge_training_runs`.
    assert merged["runs"] == [{"arm": "global", "r": "old"}, {"arm": "local_window", "r": "new"}]


def test_merge_replaces_rather_than_accumulates_when_the_same_arm_is_retrained() -> None:
    """Filtering by arm is what keeps `runs` from growing without bound: a second
    pass over the same arm must supersede the first, not stack onto it."""
    existing = {"arms": {"local_window": {"l": 1}}, "runs": [{"arm": "local_window", "r": "first"}]}
    record = {"arms": {"local_window": {"l": 2}}, "runs": [{"arm": "local_window", "r": "second"}]}

    merged = train._merge_training_runs(existing, record)

    assert merged["runs"] == [{"arm": "local_window", "r": "second"}]


def test_merge_with_no_existing_file_is_just_the_new_record() -> None:
    record = {"preflight": {"p": 1}, "arms": {"global": {"g": 1}}, "runs": []}
    assert train._merge_training_runs({}, record) == record


def test_merge_retraining_an_arm_replaces_only_that_arms_old_entry() -> None:
    existing = {"arms": {"global": {"stale": True}, "event_only": {"e": 1}}}
    record = {"arms": {"global": {"fresh": True}}}
    merged = train._merge_training_runs(existing, record)
    assert merged["arms"] == {"global": {"fresh": True}, "event_only": {"e": 1}}


# ---------------------------------------------------------------------------
# arms= validation.
# ---------------------------------------------------------------------------


def test_run_all_rejects_an_unknown_arm_before_touching_any_corpus(tmp_path: Path) -> None:
    """`out`/`checkpoint_dir` still point at `tmp_path`, defensively: current
    `run_all` validates before ever touching either, so this would be safe
    even against the real `results/` defaults, but the test should not rely
    on that ordering to stay true forever."""
    with pytest.raises(ValidationError, match="bogus"):
        train.run_all(arms=("bogus",), out=tmp_path / "runs.json", checkpoint_dir=tmp_path / "ckpt")


def test_cli_train_rejects_an_unknown_arm(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="bogus"):
        main(
            [
                "train",
                "--arms",
                "bogus",
                "--out",
                str(tmp_path / "runs.json"),
                "--checkpoint-dir",
                str(tmp_path / "ckpt"),
            ]
        )


def test_run_all_default_arms_are_all_three(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`run_all()` with no `arms=` must train exactly `train.ARMS`, in order.
    `run_arm` is stubbed to a recorder so this pays for zero real training --
    the real-training path is exercised by the merge test below instead."""
    seen: list[str] = []

    def _fake_run_arm(corpus, arm, **kwargs) -> dict:
        seen.append(arm)
        return {"arm": arm, "grid": [], "winning_grid_index": 0, "winning_grid_point": {}, "checkpoints": []}

    monkeypatch.setattr(train, "run_arm", _fake_run_arm)
    monkeypatch.setattr(train, "MOMENTS_PATH", tmp_path / "moments.json")

    record = train.run_all(_tiny_corpus(), out=tmp_path / "runs.json", checkpoint_dir=tmp_path / "ckpt")

    assert train.ARMS == ("global", "event_only", "local_window")
    assert seen == list(train.ARMS)
    assert set(record["arms"]) == set(train.ARMS)


# ---------------------------------------------------------------------------
# The test that counts: a real (tiny) run_all(arms=("local_window",)) must
# merge onto an existing file rather than overwrite it.
# ---------------------------------------------------------------------------


def test_run_all_with_a_subset_merges_onto_the_existing_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(train, "declare_m4", lambda run: None)
    monkeypatch.setattr(train, "MOMENTS_PATH", tmp_path / "moments.json")

    out = tmp_path / "training_runs.json"
    existing = _existing_training_runs()
    out.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")

    frozen = config.FrozenConfig(training_budget_steps=1)
    record = train.run_all(
        _tiny_corpus(), out=out, checkpoint_dir=tmp_path / "ckpt", frozen=frozen, arms=("local_window",)
    )

    # Returned record: all three arms visible, not just the one just trained.
    assert set(record["arms"]) == {"global", "event_only", "local_window"}

    on_disk = json.loads(out.read_text())
    assert set(on_disk["arms"]) == {"global", "event_only", "local_window"}

    # The critical property: the two untouched arms are byte-for-byte (via
    # JSON, character-for-character) identical to what was already there.
    assert on_disk["arms"]["global"] == existing["arms"]["global"]
    assert on_disk["arms"]["event_only"] == existing["arms"]["event_only"]

    # The newly trained arm is real: 8 grid points (seed 0) + 2 more seeds
    # for the winner (config.MODEL_SEEDS = (0, 1, 2)) = 10 train_one calls.
    local = on_disk["arms"]["local_window"]
    assert local["arm"] == "local_window"
    assert len(local["grid"]) == len(config.FrozenConfig().grid) == 8
    assert len(local["checkpoints"]) == len(config.MODEL_SEEDS) == 3

    # Decision, documented here and in the report: fields outside `arms`
    # take this run's fresh version rather than the old file's stale one.
    assert on_disk["preflight"] != existing["preflight"]
    assert "stale_marker" not in on_disk["preflight"]

    # `runs` is the exception, and deliberately so: it is a provenance log in a
    # git-tracked file, so the untouched arms' entries survive and the retrained
    # arm's are appended. Dropping them would destroy the record of every run
    # that produced the checkpoints this file still points at.
    kept = [r for r in on_disk["runs"] if r["arm"] != "local_window"]
    assert [r["arm"] for r in kept] == ["global", "event_only"]
    assert all(r["stale_marker"] for r in kept)
    assert len(on_disk["runs"]) == len(kept) + len(local["grid"]) + len(local["checkpoints"]) - 1


def test_a_crash_mid_arm_never_amputates_the_arms_already_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The flush() requirement: a crash partway through training must leave
    the arms that were already on disk exactly as they were, never a
    half-written or missing entry for them."""
    monkeypatch.setattr(train, "declare_m4", lambda run: None)
    monkeypatch.setattr(train, "MOMENTS_PATH", tmp_path / "moments.json")

    out = tmp_path / "training_runs.json"
    existing = _existing_training_runs()
    out.write_text(json.dumps(existing, indent=2, sort_keys=True) + "\n")

    real_train_one = train.train_one
    calls = {"n": 0}

    def _flaky_train_one(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated crash mid-arm")
        return real_train_one(*args, **kwargs)

    monkeypatch.setattr(train, "train_one", _flaky_train_one)

    frozen = config.FrozenConfig(training_budget_steps=1)
    with pytest.raises(RuntimeError, match="simulated crash mid-arm"):
        train.run_all(
            _tiny_corpus(), out=out, checkpoint_dir=tmp_path / "ckpt", frozen=frozen, arms=("local_window",)
        )

    on_disk = json.loads(out.read_text())
    assert on_disk["arms"]["global"] == existing["arms"]["global"]
    assert on_disk["arms"]["event_only"] == existing["arms"]["event_only"]
    assert "local_window" not in on_disk["arms"]  # crashed before its summary was ever assigned
    # The two pre-existing arms' run records survive the crash untouched, and the
    # one grid point that completed before it is appended -- a crash must cost the
    # work it interrupted, never the record of work already finished.
    assert [r["arm"] for r in on_disk["runs"]] == ["global", "event_only", "local_window"]
