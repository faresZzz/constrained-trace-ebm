"""Every milestone-0 test is proved in both directions (project rule 31).

A test is a *check*: a function of an implementation bundle that raises
AssertionError when the bundle is wrong. Each check runs three ways:

    test_real              on the real `exact` modules (red until they exist)
    test_reference_passes  on `reference.REFERENCE`, a correct brute-force
                           stand-in: the normal case, the check must pass
    test_mutant_fails      on each mutant listed for the check, a copy of the
                           reference with one deliberate, realistic defect:
                           the abnormal case, the check must raise
                           AssertionError (any other exception does not count)

A check with no mutant is refused at collection: it could be an empty test.
"""

import importlib
from types import SimpleNamespace

import pytest

from tests.exact import mutants, reference


def real_bundle(names):
    """The real modules named in `names`; fail (not skip) if one is missing."""
    mods = {}
    for name in names:
        try:
            mods[name] = importlib.import_module(f"constrained_trace_ebm.exact.{name}")
        except ImportError:
            pytest.fail(f"exact/{name}.py is not written yet")
    return SimpleNamespace(**mods)


def three_way(checks, needs, marks=()):
    """`checks`: {name: (check_fn, [mutant names])}. Returns the three test functions."""
    for name, (_, killers) in checks.items():
        assert killers, f"check {name} has no mutant: it is not proved to catch anything"
        for k in killers:
            assert k in mutants.MUTANTS, f"unknown mutant {k}"
    names = sorted(checks)
    pairs = [(c, k) for c in names for k in checks[c][1]]

    @pytest.mark.parametrize("check", names)
    def test_real(check):
        checks[check][0](real_bundle(needs))

    @pytest.mark.parametrize("check", names)
    def test_reference_passes(check):
        checks[check][0](reference.REFERENCE)

    @pytest.mark.parametrize("check,mutant", pairs, ids=[f"{c}-{k}" for c, k in pairs])
    def test_mutant_fails(check, mutant):
        with pytest.raises(AssertionError):
            checks[check][0](mutants.MUTANTS[mutant]())

    for mark in marks:
        test_real, test_reference_passes, test_mutant_fails = (
            mark(test_real), mark(test_reference_passes), mark(test_mutant_fails))
    return test_real, test_reference_passes, test_mutant_fails
