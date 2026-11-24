"""Milestone 2 sealed-set filtering and the D13 read-once gate."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from constrained_trace_ebm import build, descriptors, generator

SEALED_SEED = 20261126
J1_SEED = 20260808
N_CANDIDATE_ROOTS = 4000
D_NEAR_J1 = 0.26920438957475995
J1_DIR = Path('data/corpus_j1')
FREEZE_PATH = Path('results/jalon2/step2/freeze.json')
REGISTRY_FILE = 'registry_sealed.json'
PAIRS_FILE = 'pairs_sealed.json'


def near_filter(new_roots, j1_roots, scalers, d_near):
    """D18: compare to every old root, irrespective of its split.

    Inputs contain RootRecord objects. Dropped values contain only the reason;
    their keys identify the rejected roots. Both outputs have hash-sorted order.
    """
    old = list(j1_roots.values()) if isinstance(j1_roots, dict) else list(j1_roots)
    new = list(new_roots.values()) if isinstance(new_roots, dict) else list(new_roots)
    hashes = {r.fsm_hash for r in old}
    reference = [descriptors.descriptor(r.fsm, scalers) for r in old]
    kept, dropped = [], {}
    for root in sorted(new, key=lambda r: r.fsm_hash):
        if root.fsm_hash in hashes:
            dropped[root.fsm_hash] = 'identical'
            continue
        desc = descriptors.descriptor(root.fsm, scalers)
        if any(descriptors.descriptor_distance(desc, d) <= d_near for d in reference):
            dropped[root.fsm_hash] = 'near'
        else:
            kept.append(root)
    return kept, dropped


def j1_scalers():
    """Reconstruct the original pilot; reject a changed generator or seed."""
    manifest = json.loads((J1_DIR / 'manifest.json').read_text())
    pool = generator.build_pilot_pool(build._derive_seed(J1_SEED, 'pilot'), max(300, N_CANDIDATE_ROOTS))
    if generator.pilot_pool_hash(pool) != manifest['pilot_pool_hash']:
        raise ValueError('milestone-1 pilot pool hash mismatch')
    return descriptors.fit_scalers(pool)


@contextmanager
def _exclusive(lock):
    """Serialize declarations/reads across processes, including atomic replacement."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.with_name(lock.name + '.guard').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(guard, fcntl.LOCK_UN)


def _atomic_write(path, state):
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(state, stream, sort_keys=True, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def declare(lock, retained_arm):
    """Declare the dev-selected arm once; an identical declaration is a no-op."""
    lock = Path(lock)
    with _exclusive(lock):
        if lock.exists():
            if json.loads(lock.read_text())['retained_arm'] != retained_arm:
                raise PermissionError('the retained arm cannot change')
            return
        _atomic_write(lock, dict(retained_arm=retained_arm, reads=[]))


def read_once(lock, arm, seed):
    """Allow each arm/control and seed exactly once after the dev declaration."""
    lock = Path(lock)
    with _exclusive(lock):
        if not lock.exists():
            raise PermissionError('declare the retained arm before reading')
        state = json.loads(lock.read_text())
        if not state.get('retained_arm'):
            raise PermissionError('no retained arm declared')
        if any(r['arm'] == arm and r['seed'] == seed for r in state['reads']):
            raise PermissionError('this arm and seed have already been read')
        state['reads'].append(dict(arm=arm, seed=seed, utc=datetime.now(timezone.utc).isoformat()))
        _atomic_write(lock, state)


def load_sealed(sealed_dir, lock, arm, seed):
    """Verify every frozen file before recording access; serve those same bytes.

    Returns {file name: parsed JSON} for every file of the freeze (the repair registry and the pair
    registry): one read per arm and seed covers both, so G1 and G2 come from the same read."""
    expected = json.loads(FREEZE_PATH.read_text())['materialized_file_hashes']
    payloads = {name: (Path(sealed_dir) / name).read_bytes() for name in sorted(expected)}
    for name, payload in payloads.items():
        if hashlib.sha256(payload).hexdigest() != expected[name]:
            raise PermissionError(f'sealed file sha256 mismatch: {name}')
    read_once(lock, arm, seed)
    return {name: json.loads(payload) for name, payload in payloads.items()}
