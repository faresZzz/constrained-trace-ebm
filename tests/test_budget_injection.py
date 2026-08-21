"""Budget injection: `train_one(budget=...)` must rebuild the frozen config it
stamps into the checkpoint -- never leave the default's `config_hash` on a
checkpoint that ran a different number of steps. That mismatch is the trap
this module exists to close: before the fix, `budget=` changed the loop bound
but not the provenance, so a checkpoint's own `config_hash` could describe a
run that never happened.

Fast and targeted, like `test_evaluation.py`: the real corpus is loaded once
per module and only a handful of pairs are ever fed to `train_one`, at a
budget of a few steps -- enough to exercise the real save path without paying
for a real run. `declare_moment=False` throughout, so no test here ever
writes to `results/moments.json`; `tmp_path` throughout, so no test here ever
writes to `results/checkpoints`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from constrained_trace_ebm import config, dataset, evaluation, pairs, train
from constrained_trace_ebm.dataset import DEV, FIT
from constrained_trace_ebm.pairs import PrefixPair
from constrained_trace_ebm.validate import ValidationError

# PLAN.md/PROTOCOL.md's frozen default: TRAINING_BUDGET_STEPS=1500. Every one
# of the 20 existing checkpoints was stamped with this hash; this file's first
# job is to prove nothing here moved it.
DEFAULT_HASH = "641495f4424ae2b43d8e038d06c68c4f9f0713141e1c9e664ecc72484d076942"


def test_default_config_hash_is_unchanged() -> None:
    """`config.py` was not touched by this change: the default budget stays
    1500 and its hash stays the one every existing checkpoint carries."""
    assert config.FrozenConfig().config_hash() == DEFAULT_HASH


def test_overridden_budget_hash_differs_from_default() -> None:
    assert config.FrozenConfig(training_budget_steps=15_000).config_hash() != DEFAULT_HASH


@pytest.fixture(scope="module")
def corpus() -> dataset.FrozenCorpus:
    return dataset.load_corpus()


@pytest.fixture(scope="module")
def tiny_examples(corpus: dataset.FrozenCorpus) -> tuple[list[PrefixPair], list[PrefixPair]]:
    """A handful of real prefix pairs -- enough for `batches()` to produce at
    least one batch per split. Built directly from three parent pairs per
    split rather than `pairs.build_training_pairs`'s full ~233k-pair fit set,
    since a budget-injection test needs `train_one` to run, not a real corpus
    pass."""
    fit_pairs = sorted(corpus.pairs_for_tuning_split(FIT), key=lambda p: p.pair_hash)[:3]
    dev_pairs = sorted(corpus.pairs_for_tuning_split(DEV), key=lambda p: p.pair_hash)[:3]
    training = [ex for p in fit_pairs for ex in pairs.prefixes(p)]
    dev = [ex for p in dev_pairs for ex in pairs.prefixes(p)]
    return training, dev


def test_train_one_with_a_nondefault_budget_stamps_its_own_hash(
    corpus: dataset.FrozenCorpus,
    tiny_examples: tuple[list[PrefixPair], list[PrefixPair]],
    tmp_path: Path,
) -> None:
    """The anti-regression case: `train_one(..., budget=N)` with `N != 1500`
    must produce a checkpoint whose `config["training_budget_steps"]` is `N`
    and whose `config_hash` is the hash of the config *at N steps* -- never
    the default's, no matter what `budget` was passed.
    """
    training, dev = tiny_examples
    budget = 4
    result = train.train_one(
        corpus,
        arm="event_only",
        grid_index=0,
        model_seed=0,
        checkpoint_dir=tmp_path,
        budget=budget,
        training_examples=training,
        dev_examples=dev,
        declare_moment=False,
    )

    payload = torch.load(result.checkpoint_path, map_location="cpu", weights_only=False)
    expected_hash = config.FrozenConfig(training_budget_steps=budget).config_hash()

    assert payload["config"]["training_budget_steps"] == budget
    assert payload["config_hash"] == expected_hash
    assert payload["config_hash"] != DEFAULT_HASH


def _fake_checkpoint(config_hash: str) -> evaluation._Checkpoint:
    """Mirrors `test_evaluation.py`'s `_fake_checkpoint`: the guard only ever
    reads plain fields off `_Checkpoint`, so a real `.pt` buys this test
    nothing but wall time."""
    return evaluation._Checkpoint(
        arm="global",
        grid_index=7,
        model_seed=0,
        path=Path("fake.pt"),
        sha256="0" * 64,
        config_hash=config_hash,
        corpus_manifest_commit="deadbeefdeadbeef",
        materialized_file_hashes={},
        train_fsm_hashes=(),
        state_dict={},
    )


def test_guard_stale_checkpoints_accepts_or_rejects_a_nondefault_budget() -> None:
    """`_guard_stale_checkpoints` must accept a non-default-budget checkpoint
    when told what to expect, and refuse it (as stale) when it isn't --
    falling back silently to the default's hash is exactly the blind spot
    `expected=` exists to close."""
    budget_hash = config.FrozenConfig(training_budget_steps=15_000).config_hash()
    ckpt = _fake_checkpoint(budget_hash)

    evaluation._guard_stale_checkpoints([ckpt], expected=budget_hash)  # must not raise

    with pytest.raises(ValidationError, match="stale checkpoint"):
        evaluation._guard_stale_checkpoints([ckpt])


def test_run_all_preflight_reflects_nondefault_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`run_all(frozen=FrozenConfig(training_budget_steps=N))` with `N != 1500`
    must produce a preflight block whose `config_hash` and `budget_steps` fields
    reflect the passed `frozen` config, not the default.

    This is a non-regression test for the fix where `run_all` passes its `frozen`
    parameter to `preflight()` -- without that pass, the preflight block would
    record the default's hash despite the run using a different budget.
    """
    from constrained_trace_ebm.dataset import (
        FrozenCorpus,
        PairRecord,
        RootRecord,
        SpecRecord,
    )
    from constrained_trace_ebm.fsm import handshake

    # Build a minimal corpus with one fit pair and one dev pair, enough to produce
    # one training example and one dev example, without loading the real corpus.
    # (The real corpus takes ~44s on corpus construction alone.)
    fit_spec, dev_spec = handshake(k=4), handshake(k=4)
    roots = {
        "root-fit": RootRecord(fsm_hash="root-fit", fsm=fit_spec.fsm, split="train", tuning_split="fit"),
        "root-dev": RootRecord(fsm_hash="root-dev", fsm=dev_spec.fsm, split="train", tuning_split="dev"),
    }
    specs = {
        "spec-fit": SpecRecord(spec_id="spec-fit", fsm_hash="root-fit", safety_hash="sh-fit", spec=fit_spec),
        "spec-dev": SpecRecord(spec_id="spec-dev", fsm_hash="root-dev", safety_hash="sh-dev", spec=dev_spec),
    }
    positive = ("req0", "rel0", "tick", "tick")
    negative = ("req0", "tick", "tick", "tick")
    pairs = (
        PairRecord(
            pair_hash="pair-fit-0", fsm_hash="root-fit", spec_id="spec-fit", tier="t3", horizon=4,
            witness_index=3, split="train", tuning_split="fit",
            positive=positive, negative=negative, spec=fit_spec, near_cluster_id=0,
        ),
        PairRecord(
            pair_hash="pair-dev-0", fsm_hash="root-dev", spec_id="spec-dev", tier="t3", horizon=4,
            witness_index=3, split="train", tuning_split="dev",
            positive=positive, negative=negative, spec=dev_spec, near_cluster_id=1,
        ),
    )
    manifest = {
        "git_commit": "0" * 40,
        "seed": 0,
        "materialized_file_hashes": {},
        "near_cluster_assignment": {"root-fit": {"near_cluster_id": 0}, "root-dev": {"near_cluster_id": 1}},
    }
    corpus = FrozenCorpus(manifest=manifest, roots=roots, specs=specs, pairs=pairs, registry=())

    # Stub train.run_arm to avoid actual training; preflight is all we test here.
    def _fake_run_arm(corpus, arm, **kwargs) -> dict:
        return {"arm": arm, "grid": [], "winning_grid_index": 0, "winning_grid_point": {}, "checkpoints": []}

    monkeypatch.setattr(train, "run_arm", _fake_run_arm)
    monkeypatch.setattr(train, "MOMENTS_PATH", tmp_path / "moments.json")
    monkeypatch.setattr(train, "declare_m4", lambda run: None)

    # The non-default budget to test.
    budget = 42
    frozen = config.FrozenConfig(training_budget_steps=budget)
    expected_hash = frozen.config_hash()

    # Run with the custom budget and minimal arms to speed up the test.
    record = train.run_all(
        corpus,
        out=tmp_path / "runs.json",
        checkpoint_dir=tmp_path / "ckpt",
        frozen=frozen,
        arms=("event_only",),
    )

    # Assertions: preflight must reflect the passed frozen config, not the default.
    assert record["preflight"]["config_hash"] == expected_hash
    assert record["preflight"]["config_hash"] != DEFAULT_HASH
    assert record["preflight"]["budget_steps"] == budget
    assert record["preflight"]["budget_steps"] != 1500
