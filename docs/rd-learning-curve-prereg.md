# R-d — the 15,000-step learning curve: run design and reading rule

*Addendum to [`attribution-prereg.md`](attribution-prereg.md) §2. Written and committed **before any
15,000-step run exists**. Its commit is its timestamp. It fixes the four things §2 left open — the rung
set, the run list, the reproduction control, and the number behind the word "markedly" — and it changes
no frozen threshold.*

> **Provenance note, 2026-08-20.** The header's claim — "written and committed before any
> 15,000-step run exists" — is not established by this repository's history, and the commit that
> landed this file (`c01d822`) said so plainly: its commit is late relative to the numbers it
> governs. What the history shows: this file was committed on 2026-08-20, 72 seconds before the
> results commit (`44095e0`), and every R-d provenance file (`results/rd15k/*.run_config.json`,
> `rung1500_identity_proof.json`, `training_runs.json`) records `git_commit 1a86add`, dated
> 2026-08-14 — the runs predate this document's commit by six days. On this repository a
> declaration's commit *is* its timestamp, so the anteriority claimed above is a recorded debt,
> not a guarantee — unlike cycle 2's R-c, whose pre-registration (`aeb7fce`) does precede its
> results in git. Line references are exact at commit `c01d822`: `PROTOCOL.md` references were
> already shifted +39 lines at birth (§4.5a landed 16 seconds earlier, in `40bf096`), and `src/`
> references were shifted by the implementation commit that followed.

---

## 0. Why this document exists at all

`attribution-prereg.md` §2 declares R-d: budget raised to **15,000 steps**, intermediate checkpoints,
**C1 and C1-int recomputed at each rung**, cost ≈ 18 h, gated on R-c. The gate **opened**:
[`attribution-results.md`](attribution-results.md) records that R-c returned `partial`, so the dynamics
shortcut was not confirmed, and *"the gate therefore opens by the literal rule."*

What §2 did **not** fix is a reading rule. §3.3 states the falsification condition as:

> **If C1-int rises markedly at 15,000 steps, this candidate is refuted.**

**"Markedly" is not a number.** On this repository that gap has a known cost: a reading rule written
after the numbers is indistinguishable from a reading rule chosen to fit them. This document closes it
before the first run, in the same three-band form R-c already used.

## 1. What R-d is not

> **R-d cannot re-measure Rock 3's claims. Its numbers belong to a different budget, hence a different
> configuration; they are published beside the 1500-step verdicts, never in their place.**
> — `attribution-prereg.md` §2

Restated so it cannot be lost:

- **C1 keeps its published verdict at 1 500 steps**: lower bound `0.7722072120949074`, point gain
  `0.24795645254629628`. R-d does not touch it and issues **no competing C1 verdict**.
- The 15,000-step numbers are **descriptive**. They carry no threshold and decide no claim.
- **Rock 4 stays at 1 500 steps.** `PROTOCOL.md` §4.6 requires a budget "identical for every arm"; a
  `local_window` arm trained at a different budget than the `global` arm it is compared against would
  make C3 a comparison of two budgets. R-d and Rock 4 are independent tracks.
- Nothing here revises `PROTOCOL.md`. §4.8's 1 500 steps stays the frozen budget, and its own
  justification already anticipated this case: *"if the arms undertrain they undertrain equally, and C1
  failing under a declared budget is a claim outcome, not a protocol violation"*
  ([PROTOCOL.md:951](../PROTOCOL.md#L951)).

If R-d shows a large gain, the correct consequence is a **declared budget revision in a later cycle**,
argued and committed under R1 — not a silent restatement of C1.

## 2. The run list, and the scope decision inside it

> **Six runs: the two arms at their already-selected winning grid points, seeds 0, 1, 2, at 15 000
> steps.** `global` at `g7`, `event_only` at `g2`.

**The 8-point grid is not re-tuned, and this is a declared scope decision, not an oversight.** §4.6's
selection rule already chose `g7` and `g2` on dev paired ranking accuracy under the frozen protocol.
Re-running all 8 grid points at 15 000 steps would be 20 runs at roughly ten times the Rock 3 cost —
well over 50 h — and would additionally change *which* configuration is being extended, making the curve
a comparison of two different things at its two ends. Extending the selected configuration is the
measurement §2 asked for.

The cost of the declared six runs, from §4.8's measured throughput (~800 ms/step `global`, ~450 ms
`event_only`): **≈ 15.6 h of training** plus dev evaluation, consistent with §2's ≈ 18 h estimate.

## 3. The rungs

> **Rungs: `{1500, 3000, 6000, 10000, 15000}` steps.**

At each rung a checkpoint is written carrying the state selected by §4.8's rule — best dev paired
ranking accuracy seen at or before that step, ties to the earliest — and stamped with the config hash of
**that rung's** budget, never the run's final one. C1 and C1-int are recomputed at each rung, per §2.

The dev evaluation already runs every 250 steps ([train.py:346](../src/constrained_trace_ebm/train.py#L346))
but its value is currently discarded. R-d persists it, giving a 60-point dev curve per run at no compute
cost, alongside the 5 evaluated rungs.

Five rungs rather than ten: the curve's shape is what is being measured, and doubling the rungs doubles
the stored checkpoints and the evaluation passes without adding shape.

## 4. The reproduction control — free, and it must pass

**Rung 1 500 of an R-d run and the corresponding Rock 3 run share every input**: same arm, same grid
point, same seeds, same data order, same selection rule. The first 1 500 steps of a 15,000-step run are
the same computation as a 1 500-step run.

> **Control: at rung 1500, `detection.csv` must reproduce the published Rock 3 rows for that arm to
> `max_abs_difference = 0.0`.**

Precedent for demanding exactly zero: the R-c identity control measured
`{"bit_identical": true, "cells_compared": 1365, "max_abs_difference": 0.0}`
(`results/channel_ablation.json`), and `MODEL_DTYPE = "float64"` is why
([config.py:141](../src/constrained_trace_ebm/config.py#L141)).

⛔ **If this control fails, R-d stops and reports.** A non-zero difference means the training path is not
reproducible, which would put the published Rock 3 numbers in question — a defect to diagnose, not a
tolerance to widen. The rest of the curve would be uninterpretable anyway.

## 5. The reading rule — fixed here, before the first 15,000-step number exists

### 5.1 C1-int, which is what R-d is actually for

C1-int's declared hurdle is a lower bound `> 0.50`; its random null is `0.25`; it currently sits at point
estimate `0.03333333333333333`, lower bound `0.0`. The bands below use the **FSM-bootstrap lower bound**
over the frozen 30-root cohort, `B = 10000`, `α = 0.05`, exactly as `PROTOCOL.md` §3 specifies — no new
statistic is introduced.

| Verdict | Condition at 15 000 steps | Meaning |
|---|---|---|
| **candidate 4 refuted** | lower bound **> 0.25** | the model acquired specification-conditional ordering beyond the random null purely by training longer. §3.3's prediction is wrong and under-training was a real contributor. |
| **candidate 4 corroborated** | point estimate **≤ 0.10** | essentially unmoved from `0.03333`. Ten times the budget bought nothing, as predicted. |
| **partial** | strictly between | **published as partial, with the number.** No causal attribution either way. |

`0.25` is the random null already declared in `PROTOCOL.md` §3, not a new threshold. `0.10` is three
times the current point estimate and still far below the null — a band that "unmoved" can occupy and
"markedly risen" cannot.

**This rule is not adjustable after the numbers.** If the outcome lands on a band edge it is reported on
that edge.

### 5.2 C1 detection, including T3

**No verdict.** The 15,000-step AUROCs are reported as a curve, per tier, with the 1 500-step values
shown as the rung-1500 anchor. The quantity of interest, stated before it is measured, is the **T3**
FSM-macro AUROC of the `global` arm, whose 1 500-step value is `0.5971571180555556`.

**Prediction recorded here, before the run:** T3 detection **will improve** with budget, because §3.2b
records all three head checkpoints peaking at the last evaluated step — the runs were still climbing
when they were stopped. This prediction is about detection only. It is **not** a prediction about
C1-int, where §3.3's opposite prediction stands unchanged: a model converging harder onto
within-specification discrimination does not thereby acquire a conditional ordering it was never asked
for. **The two can both be right**, and R-d is worth running precisely because the repository's leading
explanation says they will be.

## 5.3 R-d/bis — the third arm, so C3 can be re-measured at the extended budget

*Declared as an addendum before any 15,000-step number exists, and recorded here rather than in a new
file so the whole extended-budget experiment reads as one thing.*

§2 scopes R-d to `global` and `event_only`, because its question was C1-int's failure. That scope makes
C3 unmeasurable at the extended budget, and C3 at the frozen budget has a real weakness worth stating
plainly: **it compares two models trained for 0.41 epoch.** Its Δ of `+0.005686` on T3, lower bound
`−0.012771`, may reflect that neither arm has learned enough for a receptive-field difference to show,
rather than that the difference does not exist.

> **R-d/bis: `local_window` at its already-selected winner `g5`, seeds 0/1/2, 15,000 steps, same rungs.
> Three further runs, ~10 h, bringing the extended-budget total to nine runs and ~28 h.**

**What this does not do.** It does not replace C3's pre-registered verdict. The frozen-budget C3 —
`Δ = +0.005686`, lower bound `−0.012771`, failed against the `≥ 0.10` floor — stays exactly as measured
and reported, for the same reason §1 gives for C1: numbers from a different budget are a different
configuration, published **beside**, never **in place of**. An extended-budget C3 is an *additional*
measurement whose threshold was not pre-registered, and it is reported as such.

**One caveat, stated before the numbers.** All three grid winners (`g7`, `g2`, `g5`) were selected on
dev **at 1 500 steps**. Extending them assumes that selection transfers to a ten-times-longer budget,
which is not established. Re-tuning all 8 points for 3 arms at 15,000 steps would cost well over 50 h
and is not done — the same trade §2 already declares for R-d, carried here unchanged rather than
quietly forgotten.

**Reading rule for the extended-budget Δ, fixed here before it is computed.** The `≥ 0.10` floor is
C3's pre-registered threshold at the frozen budget and is **not** transplanted. The extended-budget Δ
is reported with its paired bootstrap interval and **no success/failure verdict**, alongside the
frozen-budget Δ and the per-tier ventilation of both. What it can establish is narrow and worth being
explicit about: if the extended-budget Δ on T3 stays inside the frozen-budget interval, under-training
is not what suppressed C3; if it moves markedly, then C3's frozen-budget reading was measuring a
budget, not a receptive field. **Both outcomes are informative, and neither changes C3's verdict.**

## 5.3b R-d/ter — the classifier at the extended budget, so both registries stay total

*Declared before the run, like §5.3, and for a reason that is a consequence of an earlier decision
rather than a new ambition.*

`ctebm eval --baselines` gates **both** Rock 4 registries on one checkpoint load requiring all of
`BASELINE_ARMS`. That coupling was kept deliberately: if `localisation.csv` could be written without the
full arm set, C2 could be published from a partial run. The cost of keeping it is that **neither**
registry can be produced at 15,000 steps while `binary_classifier` exists only at 1,500.

Two ways out. Decoupling the registries would retire a guarantee that was put there on purpose.
Extending the classifier keeps it, and makes the extended-budget picture **symmetric with the frozen
one** — all four arms at both budgets, rather than a 15,000-step set with a hole in it.

> **R-d/ter: `binary_classifier` at its already-selected winner `g6`, seeds 0/1/2, 15,000 steps, same
> rungs. Three runs.**

`g6` carries `margin = 0.5`, and that is not a free choice: margin has no term in a BCE objective, so
`{g6, g7}` trained to bit-identical metrics and `config.tie_break_key`'s declared order picked the lower
margin. That control is recorded in `results/classifier_margin_inertness.json` — all four
margin-duplicate pairs bit-identical in `final_loss`, `best_dev_accuracy` and `best_step`, which is what
establishes the classifier received **4 effective tuning attempts, not 8**, and therefore no selection
advantage over the energy arms' 8 distinct points.

**What this does not do.** It issues no verdict. §5.3's rule governs the whole extended-budget set: the
frozen-budget thresholds are not transplanted, the numbers are reported with their intervals beside the
1,500-step ones, and the pre-registered verdicts stand where they are. The classifier remains what
`PROTOCOL.md` §3 already calls it — a **strict control, never the evidence** for a claim.

**The caveat §5.3 carries applies here unchanged**: `g6` was selected on dev at 1,500 steps, and
extending it assumes that selection transfers to a ten-times-longer budget. Re-tuning at 15,000 steps is
not done, for the same cost reason, and is declared rather than forgotten.

## 5.4 Throughput: the 4.4x is outside the computation, and the sentence it contradicts

§4.8 records **"~800 ms/step for the global arm, ~450 ms for event-only"**, measured on the target
machine before the first training run, and derives both the 1500-step budget and a "roughly 5.2 h"
estimate from it. R-d measured **~180 ms/step** for the same arm: a clean 15,000-step run in 2708 s.
That is a factor of **4.4**.

**No conclusion is threatened, and the reason is already proven rather than argued.** The rung-1500
control shows the nine checkpoints are identical **tensor by tensor** to the published ones
(`results/rd15k/rung1500_identity_proof.json`, `torch.equal` on every parameter). Different numerics --
float32, a smaller batch, degraded precision -- **cannot** produce identical tensors. Whatever accounts
for the speed therefore lies outside the arithmetic: feature caching, threads actually used, or an
over-conservative first estimate. It is not a shortcut taken in the computation.

**Journalled, not silently repaired.** §4.8 states its figure as measured on this machine, and the
1500-step budget is justified from it; one of the two measurements is wrong. **§4.8 is not rewritten** --
a measurement is not edited after the fact. What is corrected is the sentence drawn from it: the compute
envelope §4.8 describes is roughly four times more pessimistic than the machine delivers, so 1500 steps
cost *less* than that section claims. The budget was not mis-set; the cost of raising it was
overstated. A future R1 revision of §4.8 would cite this paragraph.

## 5.5 The control is flat -- measured by value, not by argmax

`event_only`'s `best_step` across seeds is `{14000, 500, 1000}`. Reading that as "it plateaus at 500
steps" **does not describe these data**: one seed peaks at step 14,000. On a flat, noisy dev curve, and
under §4.8's "best accuracy, ties resolved to the earliest evaluation", the argmax wanders and its
position carries almost nothing. **The value carries everything.**

Dev paired ranking accuracy, three seeds x two budgets:

| arm | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| **`event_only`** | 0.582031 -> 0.590332 (**+0.0083**) | 0.602539 -> 0.602539 (**+0.000000**) | 0.581055 -> 0.581055 (**+0.000000**) |
| `global` | 0.929199 -> 0.961426 (+0.0322) | 0.889160 -> 0.955566 (+0.0664) | 0.862305 -> 0.952637 (+0.0903) |
| `local_window` | 0.893555 -> 0.954102 (+0.0605) | 0.875000 -> 0.976074 (+0.1011) | 0.862305 -> 0.962402 (+0.1001) |

**On two seeds of three, the control's best checkpoint after 15,000 steps is the one it had already
found inside 1500 -- an improvement of exactly zero.** The two arms with specification access gain 3 to
10 points over the same budget increase.

This is the form of the statement that survives the objection "your argmax is noise", because it never
uses the argmax. It bears on C1's control, not on C1's verdict: `event_only` is not budget-limited, so
C1's margin cannot be attributed to an undertrained control.

## 5.6 Prediction on the extended-budget Delta, recorded before `test_structural` is scored

R-d/bis puts `local_window` **above** `global` on dev, on two seeds of three (0.9541 / 0.9761 / 0.9624
against 0.9614 / 0.9556 / 0.9526). A structural argument that predates these numbers already permits
that.

**The coupling contract makes discrimination local by construction.** All 36,112 pairs sit at
event-level Hamming distance exactly 1, and the single edit falls on the violation witness. Under the
`sum_t` pooling §4.3 freezes for both arms, a pair's ranking depends only on the positions where the two
contexts differ. **A wide receptive field is therefore not required to rank the pair.**

**Bounded honestly, because the naive version is refuted by our own data.** T1 is the most local tier and
carries the *largest* frozen-budget Delta (`+0.054145`, against `+0.005686` on T3). The argument removes
the **necessity** of a wide receptive field; it does not bound its **advantage**. Anyone reading it as
"local should therefore win everywhere" is contradicted by T1 before the extended-budget numbers exist.

> **Recorded before any `test_structural` scoring at 15,000 steps: the extended-budget Delta is not
> required to be positive. If it comes out negative, that is consistent with a structural argument
> written before the numbers, not a new discovery.**

No verdict attaches either way -- §5.3 already withholds the `>= 0.10` floor from this budget.

## 5.7 Where the extended-budget artefacts live, and one registry per rung

Two decisions taken before the first rung is scored.

**The artefacts are not under `/tmp`.** R-d and R-d/bis produced **54 checkpoints** (9 head + 45 rung)
and about 15 h of compute. They live at **`results/rd15k/`**: `checkpoints/` for the weights, ignored by
`.gitignore`'s `checkpoints/` and `*.pt` exactly as `results/checkpoints/` is, and `training_runs.json`
plus the per-rung registries beside them, which **are** published. `.gitignore`'s `!results/*.csv`
negation is scoped one level deep, so a matching negation for `results/rd15k/` was added rather than
leaving R-d's registries silently unpublishable.

**One detection registry per rung, header unchanged.** `claims._DETECTION_KEY` is
`(spec_id, tier, split, regime, arm, checkpoint_seed)` -- **no rung axis** -- and `_load_rows` raises on
a duplicate key, so five rungs cannot share one file. Adding a rung column is worse, not better:
`_load_rows` validates the header as a set **and in order**, so any read of the published
`results/detection.csv` -- the file carrying C1's verdict -- would raise immediately on a widened schema.

> **The only safe shape: one file per rung, header identical to the frozen §7 schema, under R-d's own
> directory -- `results/rd15k/detection_rung{N}.csv` and `results/rd15k/claims_rung{N}.json`.**

The rung checkpoints are scored by the existing machinery by giving them the filename it expects
(`{arm}_g{grid}_s{seed}.pt`) in a per-rung staging directory. Each rung checkpoint carries the
`config_hash` of **its own** budget, so the stale-checkpoint guard must be given the matching config at
each rung -- which is exactly what the `--training-budget-steps` injection exists for, and what
`preflight` reports before the pass.

## 6. Provenance, and the defect this run had to fix first

R-d requires a config whose `training_budget_steps` is 15 000. That value is a **field of
`FrozenConfig`** ([config.py:215](../src/constrained_trace_ebm/config.py#L215)) and is therefore inside
`config_hash()` — which is correct: a different budget *is* a different configuration.

A latent defect was found while preparing this run and is recorded here because it would have corrupted
the provenance silently. `train_one` fixed `frozen = config.FrozenConfig()` in the function body
([train.py:296](../src/constrained_trace_ebm/train.py#L296)) while accepting a separate `budget`
argument that overrode only the loop bound. A run launched with `budget=15000` would have trained for
15 000 steps and then stamped its checkpoint with the **1 500-step** config and config hash
([train.py:365](../src/constrained_trace_ebm/train.py#L365)) — a checkpoint whose recorded provenance
contradicted what produced it, and which `_guard_stale_checkpoints`
([evaluation.py:199](../src/constrained_trace_ebm/evaluation.py#L199)) would have accepted as current.
The budget argument now reconstructs the configuration it implies, so the stamped hash always matches the
steps actually run, and a regression test holds it there.

`FrozenConfig()`'s default stays `1500`, and the default config hash stays
`641495f4424ae2b43d8e038d06c68c4f9f0713141e1c9e664ecc72484d076942`. R-d writes to its own checkpoint and
results directories; the 1 500-step artefacts are not touched.
