"""Milestone-0 instance sets (protocol: "Instances, graines, effectifs"; test T12).

    guarded(corpus)         a corpus view serving the `dev` tuning split only;
                            any other split raises (test_structural closed, P6)
    dev_registry(corpus)    `build_repair_registry` on that view (242/239/231)
    exploration_ids()       the 90 ids frozen in docs/jalon0/exploration_ids.txt
    split(instances, ids)   (exploration, confirmation); confirmation drops
                            every (spec_id, tier) cell an exploration id touches
    fingerprint(instances)  SHA-256 of the sorted instance ids (journal)
"""

import hashlib
from pathlib import Path

from constrained_trace_ebm.dataset import DEV
from constrained_trace_ebm.synthesis import build_repair_registry

EXPLORATION_FILE = Path(__file__).resolve().parents[3] / "docs" / "jalon0" / "exploration_ids.txt"
_REGISTRIES = {}


class GuardedCorpus:
    """Serves the dev tuning split only; both accessors refuse any other split."""

    def __init__(self, corpus):
        self._corpus = corpus

    def pairs_for_tuning_split(self, split):
        if split != DEV:
            raise PermissionError(f"milestone 0 reads the dev split only, not {split!r}")
        return self._corpus.pairs_for_tuning_split(DEV)

    # build_repair_registry reads through this accessor
    pairs_for_split = pairs_for_tuning_split


def guarded(corpus):
    return GuardedCorpus(corpus)


def dev_registry(corpus):
    """The dev repair registry, built once per corpus object (about 30 s)."""
    key = id(corpus)
    if key not in _REGISTRIES:
        _REGISTRIES[key] = build_repair_registry(guarded(corpus), split=DEV)[0]
    return _REGISTRIES[key]


def exploration_ids():
    lines = EXPLORATION_FILE.read_text().splitlines()
    return frozenset(line.strip() for line in lines if line.strip())


def split(instances, ids):
    by_id = {i.instance_id: i for i in instances}
    missing = set(ids) - set(by_id)
    if missing:
        raise KeyError(f"exploration ids absent from the registry: {sorted(missing)[:3]}")
    exploration = [by_id[x] for x in sorted(ids)]
    cells = {(i.spec_id, i.tier) for i in exploration}
    return exploration, [i for i in instances if (i.spec_id, i.tier) not in cells]


def fingerprint(instances):
    ids = sorted(i.instance_id for i in instances)
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()
