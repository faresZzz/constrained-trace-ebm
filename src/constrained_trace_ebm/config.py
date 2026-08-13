"""The frozen training configuration (`PROTOCOL.md` §4.6, §4.7).

§4.6 requires that "the chosen configuration, the full grid, both parameter
counts and the config hash are recorded in the frozen training config before the
first training run". This module *is* that config: one importable source of
truth, rather than a JSON file that can drift from the code reading it.

**What is hashed, and what is not.** `config_hash()` covers the *declared*
contract -- architecture, grid, selection rule, split rule, seeds, optimisation
budget. It deliberately excludes the measured parameter counts, which are
*derived* from the architecture: folding them in would make the hash move when a
torch version changes how a module reports its parameters, and a config hash that
moves without a protocol change is worse than useless for provenance. The counts
are recorded next to the hash and checked against §4.2's +-5% band by
`assert_capacity_matched`.

**Three things §4.6 left undeclared, declared here.** Each is written before any
model exists, so none can have been chosen to fit a number.

1. **The scale regulariser `alpha`.** `PLAN.md` ("Model design") freezes the loss
   as `max(0, m + E_pos - E_neg) + alpha*(E_pos^2 + E_neg^2)` and the Rock 3 plan
   said "`m` and `alpha` belong to the grid to be frozen". §4.6's grid then froze
   `learning rate x weight decay x margin` -- `alpha` is in the loss but in no
   grid and has no declared value, so the loss is not executable as written.
   `alpha` is therefore a **fixed constant, not a tuned axis**, which also keeps
   §4.6's "8 configurations, identical for every arm" literally true. Value and
   reasoning below.
2. **The optimisation budget and the stopping rule.** §4.2 requires the control
   to share "the same data, the same loss, the same tuning grid", and the Rock 3
   plan adds "same seeds and stopping rule"; none of the three was a number.
   Declared below as a step budget rather than an epoch count, so the arms stay
   comparable even though the event-only arm's batches are cheaper.
3. **The batch size**, for the same reason: an undeclared batch size makes
   "same data" unverifiable, since it changes how many gradient steps one pass
   over the corpus produces.

**The `SINK` slot is part of the declared shape, not an implementation detail**
(R3, `PROTOCOL.md` §1): the state marginal is `MAX_STATES` real slots **plus one
dedicated sink row**, so `STATE_SLOTS = 11`. `SINK = -1` stays a sentinel and is
never used as an index.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from itertools import product

from constrained_trace_ebm.fsm import EVENTS, MAX_STATES, P_MAX, T_MAX
from constrained_trace_ebm.validate import ValidationError

# Declared input shape (PROTOCOL.md §2, §5.1 of the Rock 3 plan).
STATE_SLOTS = MAX_STATES + 1  # ten real state slots + one dedicated sink row (R3)
N_EVENTS = len(EVENTS)
PROPERTY_SLOTS = P_MAX


@dataclass(frozen=True)
class Architecture:
    """PROTOCOL.md §4.6, verbatim. `d_ff` is the only axis that differs between
    arms, and only for the event-only control, which loses embedding parameters
    when states and spec are removed (§4.2's +-5% capacity band)."""

    layers: int = 4
    d_model: int = 128
    heads: int = 4
    d_ff: int = 256
    dropout: float = 0.1
    max_positions: int = T_MAX  # learned absolute embeddings
    pooling: str = "sum_over_t"  # unchanged across every arm (§4.3)


@dataclass(frozen=True)
class GridPoint:
    learning_rate: float
    weight_decay: float
    margin: float


# PROTOCOL.md §4.6: a minimal factorial product, 8 points, identical for every
# arm. Built by `product` rather than written out, because the requirement is
# equality across arms and a product is equal by construction.
LEARNING_RATES: tuple[float, ...] = (3e-4, 1e-3)
WEIGHT_DECAYS: tuple[float, ...] = (0.0, 1e-2)
MARGINS: tuple[float, ...] = (0.5, 1.0)

GRID: tuple[GridPoint, ...] = tuple(
    GridPoint(learning_rate=lr, weight_decay=wd, margin=m)
    for lr, wd, m in product(LEARNING_RATES, WEIGHT_DECAYS, MARGINS)
)


def tie_break_key(point: GridPoint) -> tuple[float, float, float]:
    """§4.6's tie-break, declared in advance: lowest learning rate, then lowest
    weight decay, then lowest margin."""
    return (point.learning_rate, point.weight_decay, point.margin)


# --- The three values §4.6 left undeclared -------------------------------

# `PLAN.md`'s loss anchors the energy scale with `alpha*(E_pos^2 + E_neg^2)`.
# Without it the hinge is invariant to adding a constant to every energy and to
# scaling the whole landscape, so the model can drive the margin to satisfaction
# by growing rather than by separating. `alpha` has to be small enough that the
# hinge -- which is O(m), and m is 0.5 or 1.0 -- stays the term being minimised,
# and large enough to bite before the energies run away. At `alpha = 1e-2` the
# regulariser reaches the size of the margin only once |E| is around 7, so the
# landscape is anchored to single digits while the hinge dominates everywhere a
# useful solution lives. Fixed, not tuned: making it a fourth grid axis would
# either break §4.6's "8 configurations" or silently halve the coverage of the
# three axes that are declared.
SCALE_REGULARISER_ALPHA = 1e-2

BATCH_SIZE = 64

# L3 computes in float64, like everything else in this project.
#
# **float32 was measured and rejected, and the numbers are worth keeping.** It is
# 3.2x faster on the component that dominates a training step -- the 4-layer
# encoder costs 3761 ms per forward+backward in float64 against 1189 ms in
# float32 at `B = 128, T = 30` on this machine (the bilinear head is 55 ms
# either way, so the encoder is the whole cost). Against that:
#
# - `E` versus the explicit sum of its unmasked `e_{t,p}` drifted to **2-4e-6**,
#   over R3.2a's `1e-6` gate, purely from float32 accumulation order. That one is
#   fixable by accumulating the sum in float64, and it was fixed.
# - The one that decided it: **the energy stopped being a function of the example
#   alone**. With batches homogeneous in horizon and *no padding at all*, the same
#   trace scored **5.4e-5** apart depending on how many other examples shared its
#   batch -- float32 CPU GEMM picks different blocking at different batch sizes.
#
# A headline energy that depends on its batch mates is not reproducible, and
# reproducibility is what this whole measurement contract is for: `detection.csv`
# would carry numbers that a rerun with different batching could not reproduce,
# and BLAS blocking is not stable across machines. Buying 3.2x with that is the
# wrong trade here, whatever it would be worth elsewhere.
#
# The compute cost is paid instead on the lever §4.8 declares for it: the step
# budget, set from measured throughput.
MODEL_DTYPE = "float64"

# Step budget rather than epoch count: the event-only arm drops the state and
# spec inputs, so one pass over the corpus is cheaper for it than for the global
# arm. Equal epochs would hand the two arms unequal optimisation, which is
# exactly the asymmetry §4.2 forbids. Equal *steps* at equal batch size is the
# comparable budget.
#
# The number itself is set from a measured throughput before the first training
# run -- measuring how fast the model runs on train data is not a result, and
# R9's prohibition is on reading the structural test split, not on timing. Until
# it is set, `config_hash` refuses to produce a hash, so an incomplete config
# cannot be used to train and then be reconstructed afterwards.
# Set 2026-08-13 from measured throughput, before any training run, per §4.8.
#
# Measured on this machine (8 logical cores, float64, batch of 64 pairs = 128
# traces, at the fit split's mean prefix length of 17.2): **~800 ms** per step
# for the global arm and **~450 ms** for event-only. The run list is 8 grid
# configurations at seed 0 plus 2 further seeds for the winner, per arm -- 10
# runs per arm, 20 in total -- which puts the whole rock at roughly
# `20 x 1500 x 0.63 s ~ 5.2 h` of training plus ~50 min of dev evaluation.
#
# 1500 steps x 64 pairs is **96,000 pair presentations, 0.41 epochs** over the
# 233,427 fit prefix pairs. That is a compute-envelope decision, declared in
# advance and **identical for every arm and every grid point**, which is the
# property §4.2 actually requires. It is recorded here rather than justified as
# sufficient: if the arms undertrain, they undertrain equally, and C1 failing
# under a declared budget is a claim outcome, not a protocol violation.
TRAINING_BUDGET_STEPS: int | None = 1500
DEV_EVAL_EVERY_STEPS = 250

# Selection reads a fixed, deterministic subsample of dev rather than all 85,540
# dev prefix pairs: a full pass costs ~18 min and would be paid 6 times per run,
# 20 times over -- more than the training it is meant to steer. The subsample is
# drawn once, stratified, and reused for **every arm, configuration and seed**,
# so the comparison it feeds is exact even though the estimate it produces is
# noisier than a full pass would be.
DEV_EVAL_PAIRS = 2048

# torch's default here is 4 of the machine's 8 logical cores. Pinned so that a
# rerun on the same machine spends the same wall time, and so the recorded
# throughput above means something.
TORCH_THREADS = 8

# §4.6's selection metric, and the checkpoint rule that goes with it. Ties on the
# dev metric keep the earliest evaluation, so the rule cannot be nudged by
# running longer.
SELECTION_METRIC = "paired_ranking_accuracy_on_dev"
SELECTION_TIE_BREAK = "earliest_evaluation_step"

MODEL_SEEDS: tuple[int, ...] = (0, 1, 2)
DATA_SEED = 20260812
EVAL_SEED = 20260813

# PROTOCOL.md §3: "At least 60 independent held-out FSM roots must contribute
# to every headline stratum". Module-level only -- see FrozenConfig's
# docstring below for why this must never become a dataclass field.
MIN_HELDOUT_FSMS = 60

# PROTOCOL.md §3: "a percentile bootstrap over FSM roots, B = 10000, alpha =
# 0.05, one-sided in the claimed direction".
BOOTSTRAP_REPLICATIONS = 10_000
BOOTSTRAP_ALPHA = 0.05


@dataclass(frozen=True)
class FrozenConfig:
    """Everything a training run must agree on, and the only thing a checkpoint's
    provenance needs to name."""

    architecture: Architecture = field(default_factory=Architecture)
    grid: tuple[GridPoint, ...] = GRID
    scale_regulariser_alpha: float = SCALE_REGULARISER_ALPHA
    batch_size: int = BATCH_SIZE
    training_budget_steps: int | None = TRAINING_BUDGET_STEPS
    dev_eval_every_steps: int = DEV_EVAL_EVERY_STEPS
    dev_eval_pairs: int = DEV_EVAL_PAIRS
    model_dtype: str = MODEL_DTYPE
    selection_metric: str = SELECTION_METRIC
    selection_tie_break: str = SELECTION_TIE_BREAK
    model_seeds: tuple[int, ...] = MODEL_SEEDS
    data_seed: int = DATA_SEED
    eval_seed: int = EVAL_SEED
    # PROTOCOL.md §4.7 -- named here so a checkpoint's provenance records which
    # split rule produced its training set, not merely that some rule did.
    split_rule: str = "PROTOCOL.md 4.7: dev iff int(fsm_hash[:8],16) % 5 == 0, within train"

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["grid"] = [asdict(point) for point in self.grid]
        payload["model_seeds"] = list(self.model_seeds)
        return payload

    def config_hash(self) -> str:
        if self.training_budget_steps is None:
            raise ValidationError(
                "config_hash: training_budget_steps is unset. PROTOCOL.md §4.6 requires the full "
                "configuration to be frozen before the first training run; hashing a config with an "
                "open budget would produce a provenance record that cannot identify what was run."
            )
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()


CAPACITY_BAND = (0.95, 1.05)  # PROTOCOL.md §4.2


def assert_capacity_matched(global_params: int, control_params: int) -> float:
    """§4.2: the event-only control must sit within +-5% of the global arm. The
    ratio is returned so a caller records the measured number rather than the
    fact that a check passed."""
    if global_params <= 0:
        raise ValidationError(f"assert_capacity_matched: global_params must be positive, got {global_params}")
    ratio = control_params / global_params
    low, high = CAPACITY_BAND
    if not low <= ratio <= high:
        raise ValidationError(
            f"event-only control is {ratio:.4f} of the global arm's parameter count, outside "
            f"PROTOCOL.md §4.2's [{low}, {high}] band ({control_params} vs {global_params}). "
            f"Adjust d_ff for the control arm only (§4.6)."
        )
    return ratio


PARAMETER_LIMIT = 1_000_000  # PROTOCOL.md §4.6


def assert_within_parameter_limit(n_params: int) -> None:
    if n_params >= PARAMETER_LIMIT:
        raise ValidationError(
            f"model has {n_params} parameters, at or above PROTOCOL.md §4.6's declared "
            f"< {PARAMETER_LIMIT} limit"
        )
