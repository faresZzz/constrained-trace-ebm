"""Jalon 1 on a GPU: train in float32 with bf16 autocast, read the weights back in float64.

The float64 path itself is unchanged bit for bit (energies and gradients of M1, C2
and both M2, old code against new: results/jalon1/check_float64_same.py, journal
17/11). Here, each check runs on the real code and on a broken copy (rule 31).
"""

from __future__ import annotations

import random

import pytest
import torch

from constrained_trace_ebm import model as M
from constrained_trace_ebm import model_v2 as M2
from constrained_trace_ebm import option_e as E
from constrained_trace_ebm import pairs, train
from constrained_trace_ebm.dataset import DEV, FIT, load_corpus
from constrained_trace_ebm.identity import planning_hash
from constrained_trace_ebm.pairs import PrefixPair


@pytest.fixture(scope="module")
def corpus():
    return load_corpus()


@pytest.fixture(scope="module")
def setup(corpus):
    """One rule at deadlines 4..12 on one trace (as in test_jalon1_models)."""
    record = corpus.specs[min(corpus.specs)]
    events = E.WalkTable(record.spec, 22).sample(6, False, random.Random(0))
    specs = {planning_hash(E.spec_at(record.spec, k)): E.spec_at(record.spec, k) for k in range(4, 13)}
    batch = [PrefixPair(f"t{k}", sid, record.fsm_hash, "registry", 22, "matched", 22, events, events, None, None)
             for k, sid in zip(range(4, 13), specs)]
    return train.FeatureCache(corpus, specs), batch


@pytest.fixture(autouse=True)
def float64_after():
    yield
    M.set_compute_dtype(torch.float64)


# ---------------------------------------------------------------- bf16: state and energy stay float32


def _check_amp(setup, build) -> None:
    """Under autocast the products run in bf16; the state u and the energy sum stay float32 by type promotion
    (the float32 position and gate tensors join them), which this check pins down."""
    cache, batch = setup
    M.set_compute_dtype(torch.float32)
    for marks in (False, True):
        torch.manual_seed(0)
        model = build(marks).eval()
        inputs = train._stack(cache, batch, "positive", "m2_marks" if marks else "m2_number")
        with torch.no_grad():
            reference = model(**inputs).energy
            with torch.autocast("cpu", dtype=torch.bfloat16):
                amp = model(**inputs).energy
        assert amp.dtype == torch.float32, amp.dtype
        # bf16 products: about 1.4 % of the energy range at initialisation (2.9 on energies of +-217)
        assert (amp - reference).abs().max() < 0.05 * reference.abs().max(), (amp - reference).abs().max()


def test_bf16_keeps_state_and_energy_in_float32(setup) -> None:
    _check_amp(setup, lambda marks: M2.RecursiveEnergy(marks=marks))


def test_amp_check_rejects_pure_bf16(setup) -> None:
    """Defect: the cheap option, every weight in bf16 (no float32 master copy, a bf16 energy)."""
    with pytest.raises(AssertionError):
        def pure_bf16(marks):
            M.set_compute_dtype(torch.bfloat16)  # weights, inputs, state and energy all in bf16
            return M2.RecursiveEnergy(marks=marks)

        _check_amp(setup, pure_bf16)


# ---------------------------------------------------------------- a run: precision recorded, float64 restored


def _check_run(corpus, tmp_path, run) -> None:
    fit = [p for p in pairs.build_training_pairs(corpus, FIT) if p.tier in ("t1", "t2")][:64]
    dev = [p for p in pairs.build_training_pairs(corpus, DEV) if p.tier in ("t1", "t2")][:32]
    result = run(corpus, arm="m2_number", grid_index=0, model_seed=0, checkpoint_dir=tmp_path, budget=2,
                 training_examples=fit, dev_examples=dev, declare_moment=False, precision="bf16", device="cpu")
    payload = torch.load(result.checkpoint_path, weights_only=False, map_location="cpu")
    assert payload["precision"] == "bf16"
    assert {v.dtype for v in payload["state_dict"].values() if v.is_floating_point()} == {torch.float32}
    assert M._DTYPE == torch.float64 and M2._DTYPE == torch.float64  # the next model is built in float64
    model = train._build_model("m2_number")
    model.load_state_dict(payload["state_dict"])
    assert {p.dtype for p in model.parameters()} == {torch.float64}


def test_bf16_run_reads_back_in_float64(corpus, tmp_path) -> None:
    _check_run(corpus, tmp_path, train.train_one)


def test_run_check_rejects_a_dtype_left_behind(corpus, tmp_path) -> None:
    def no_reset(corpus, **kw):  # defect: the float32 setting outlives the run
        M.set_compute_dtype(torch.float32)
        result = train.train_one(corpus, **kw)
        M.set_compute_dtype(torch.float32)
        return result

    with pytest.raises(AssertionError):
        _check_run(corpus, tmp_path, no_reset)


# ---------------------------------------------------------------- another device (MPS here, CUDA on Modal)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no second device on this machine")
def test_m2_runs_on_another_device(setup) -> None:
    """Every tensor M2 builds follows its inputs' device (before 17/11 three did not)."""
    cache, batch = setup
    M.set_compute_dtype(torch.float32)
    torch.manual_seed(0)
    model = M2.RecursiveEnergy(marks=True).eval()
    inputs = train._stack(cache, batch, "positive", "m2_marks")
    with torch.no_grad():
        cpu = model(**inputs).energy
        other = model.to("mps")(**train.on_device(model, inputs)).energy.cpu()
    assert torch.allclose(cpu, other, rtol=1e-3, atol=1e-2)


# ---------------------------------------------------------------- the marginal cache, warmed in parallel


def _check_warm(corpus, setup, warm) -> None:
    _, registry = setup
    examples = [p for p in pairs.build_training_pairs(corpus, FIT) if p.tier in ("t1", "t2")][:200] + registry
    warmed, lazy = train.FeatureCache(corpus, setup[0]._extra), train.FeatureCache(corpus, setup[0]._extra)
    warm(warmed, examples)
    computed = len(warmed._marginals)
    for e in examples:
        for side in ("positive", "negative"):
            events = e.positive if side == "positive" else e.negative
            args = (e.spec_for(side), e.parent_pair_hash, side, events, e.length)
            assert torch.equal(warmed.marginal(*args), lazy.marginal(*args))
    assert len(warmed._marginals) == computed  # nothing was left for the lazy path


def test_warm_cache_equals_lazy_cache(corpus, setup) -> None:
    _check_warm(corpus, setup, lambda cache, examples: cache.warm(examples, processes=2))


def test_warm_check_rejects_one_side_for_both(corpus, setup) -> None:
    def one_side(cache, examples):  # defect: the positive trace's marginal stored for both sides
        for e in examples:
            parent = cache._parent_trace(e.parent_pair_hash, "positive") or e.positive
            m = train.hard_state_marginal(cache.spec(e.spec_id).fsm, parent)
            cache._marginals[(e.parent_pair_hash, "positive")] = cache._marginals[(e.parent_pair_hash, "negative")] = m

    with pytest.raises(AssertionError):
        _check_warm(corpus, setup, one_side)
