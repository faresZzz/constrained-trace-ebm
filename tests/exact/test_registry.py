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

from constrained_trace_ebm.dataset import DEV, FIT, TEST_STRUCTURAL, load_corpus

try:
    from constrained_trace_ebm.exact import registry
except ImportError:  # tests are written first: fail, never skip, until task 3 lands
    registry = None

# Building the dev repair registry takes about 30 s on the Mac.
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def corpus():
    if registry is None:
        pytest.fail("exact/registry.py is not written yet (task 3)")
    return load_corpus()


@pytest.fixture(scope="module")
def instances(corpus):
    return registry.dev_registry(corpus)


@pytest.fixture(scope="module")
def sets(instances):
    return registry.split(instances, registry.exploration_ids())


@pytest.mark.parametrize("split", [TEST_STRUCTURAL, FIT])
def test_guard_refuses_other_splits(corpus, split):
    view = registry.guarded(corpus)
    with pytest.raises(Exception):
        view.pairs_for_split(split)
    with pytest.raises(Exception):
        view.pairs_for_tuning_split(split)


def test_dev_registry_counts(instances):
    assert dict(Counter(i.d_opt for i in instances)) == {1: 242, 2: 239, 3: 231}
    assert len({i.fsm_hash for i in instances}) == 32


def test_exploration_ids(instances):
    ids = registry.exploration_ids()
    by_id = {i.instance_id: i for i in instances}
    assert len(ids) == 90 and set(ids) <= set(by_id)
    assert Counter(by_id[x].d_opt for x in ids) == {1: 30, 2: 30, 3: 30}


def test_confirmation_counts_and_disjoint_cells(sets):
    exploration, confirmation = sets
    assert len(exploration) == 90
    assert dict(Counter(i.d_opt for i in confirmation)) == {1: 158, 2: 156, 3: 149}
    cells = lambda xs: {(i.spec_id, i.tier) for i in xs}
    assert len(cells(exploration)) == 84
    assert not cells(exploration) & cells(confirmation)
