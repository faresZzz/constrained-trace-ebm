"""Single-defect enumerated stand-ins for the energy-map checks."""

from copy import deepcopy
from types import SimpleNamespace

from tests.exact import reference_carte as R


def _bundle(**changes):
    return SimpleNamespace(carte=SimpleNamespace(**{**vars(R.carte), **changes}))


def _plain_order():
    def toy(*args):
        out = deepcopy(R.toy_map(*args))
        out['rows'] = out['cols'] = [list(a) for a in R.BF.all_traces(R.BF.TOY_EVENTS, 3)]
        idx = {tuple(r['trace']): i for i, r in enumerate(out['traces'])}
        out['grid'] = [[idx[tuple(r + c)] for c in out['cols']] for r in out['rows']]
        return out
    return _bundle(toy_map=toy)


def _deadline_three():
    return _bundle(toy_map=lambda betas=R.BETAS: R.toy_map(betas, deadline=3))


def _stop_first():
    return _bundle(toy_map=lambda betas=R.BETAS: R.toy_map(betas, stop_first=True))


def _no_valid_stop():
    def toy(*args):
        out = deepcopy(R.toy_map(*args))
        for i, row in enumerate(out['traces']):
            if row['valid']:
                row['greedy']['d_opt'].append((i + 1) % 729)
        return out
    return _bundle(toy_map=toy)


def _round_identity():
    def toy(*args):
        out = deepcopy(R.toy_map(*args))
        for i, row in enumerate(out['traces']):
            row['r1'] = [[i] for _ in out['betas']]
        return out
    return _bundle(toy_map=toy)


def _hard_beta():
    def toy(*args):
        out = deepcopy(R.toy_map(*args))
        for row in out['traces']:
            row['E_beta'] = [row['E_conf']] * len(out['betas'])
        return out
    return _bundle(toy_map=toy)


def _cube_hard():
    def cube():
        out = R.cube()
        for r in out['traces']:
            r['valleys'] = [False, False]
        return out
    return _bundle(cube=cube)


def _cut_same_weight():
    return _bundle(cut=lambda A, inst, n=41: R.cut(A, inst, n, mix_both=True))


MUTANTS_CARTE = {
    'carte_plain_order': _plain_order, 'carte_deadline_three': _deadline_three,
    'carte_stop_first': _stop_first, 'carte_no_valid_stop': _no_valid_stop,
    'carte_round_identity': _round_identity, 'carte_hard_beta': _hard_beta,
    'carte_cube_hard': _cube_hard, 'carte_cut_same_weight': _cut_same_weight,
}


def _pick_by_id_only():
    def pick(instances, specs=None):
        jobs = [(specs[i.spec_id], i) for i in instances] if specs is not None else list(instances)
        for A, inst in sorted(jobs, key=lambda job: job[1].instance_id):
            try:
                R.cut(A, inst, n=2)
            except StopIteration:
                continue
            return A, inst
        raise ValueError('No eligible instance')
    return _bundle(pick_cut_instance=pick)


MUTANTS_CARTE['carte_pick_by_id_only'] = _pick_by_id_only
