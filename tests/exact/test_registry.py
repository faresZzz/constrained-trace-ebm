"""T12 -- the milestone-0 instance sets (protocol: "Instances, graines, effectifs").

Written before `exact/registry.py`; fails until task 3 lands. Expected API:

    registry.guarded(corpus)          a corpus view that serves the `dev`
                                      tuning split only and raises on any
                                      other split (test_structural closed, P6)
    registry.dev_registry(corpus)     build_repair_registry on that view
    registry.exploration_ids()        the 90 ids frozen in
                                      docs/jalon0/exploration_ids.txt
    registry.split(instances, ids)    -> (exploration, confirmation), where
                                      confirmation drops every (spec_id, tier)
                                      cell an exploration instance touches
"""

from collections import Counter

import pytest

from constrained_trace_ebm.dataset import FIT, TEST_STRUCTURAL
from tests.exact import reference
from tests.exact.harness import three_way



def t12_guard(impl):
    """test_structural (and fit) are refused by the guarded view, both accessors."""
    view = impl.registry.guarded(reference.corpus())
    for split in (TEST_STRUCTURAL, FIT):
        for accessor in (view.pairs_for_split, view.pairs_for_tuning_split):
            try:
                accessor(split)
            except Exception:
                continue
            raise AssertionError(f"{accessor.__name__}({split!r}) was not refused")


def t12_counts(impl):
    """Dev registry 242/239/231 over 32 machines; 90 exploration ids (30 per d_opt);
    confirmation 158/156/149 with no cell shared with the exploration."""
    reg = impl.registry
    instances = reg.dev_registry(reference.corpus())
    assert dict(Counter(i.d_opt for i in instances)) == {1: 242, 2: 239, 3: 231}
    assert len({i.fsm_hash for i in instances}) == 32
    ids = reg.exploration_ids()
    by_id = {i.instance_id: i for i in instances}
    assert len(ids) == 90 and set(ids) <= set(by_id)
    assert Counter(by_id[x].d_opt for x in ids) == {1: 30, 2: 30, 3: 30}
    exploration, confirmation = reg.split(instances, ids)
    cells = lambda xs: {(i.spec_id, i.tier) for i in xs}
    assert len(exploration) == 90 and len(cells(exploration)) == 84
    assert dict(Counter(i.d_opt for i in confirmation)) == {1: 158, 2: 156, 3: 149}
    assert not cells(exploration) & cells(confirmation)


CHECKS = {
    "T12_guard": (t12_guard, ["guard_open"]),
    "T12_counts": (t12_counts, ["split_drops_ids_only", "registry_drops_a_cell", "exploration_ids_truncated"]),
}

# Building the dev repair registry takes about 30 s on the Mac (cached once per run).
test_real, test_reference_passes, test_mutant_fails = three_way(
    CHECKS, needs=("registry",), marks=(pytest.mark.slow,))
