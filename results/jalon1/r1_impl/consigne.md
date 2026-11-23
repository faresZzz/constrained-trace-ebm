# Task: implement steps 1-3 of the protocol revision R1 (jalon 1), plus the fit-only ladder script of step 4

Read first, in this order: `docs/jalon1/PROTOCOLE_JALON_1_R1_2026-11-23.md` (the plan; it is decided, do not
redesign it), then `scripts/gate_test_review.py` (the exploratory code the plan comes from: `MlpGru`, `renaming`,
`swapped_rule`, `k_star_and_origin`), then the parts of `src/constrained_trace_ebm/{bascule,jalon1,option_e,train,
features,model_v2}.py` you need. The repository's AGENTS.md rules apply.

## Hard limits
- No git commit, no branch, no push, no stash. Do not touch: any `PROTOCOLE*.md`, `docs/jalon1/JOURNAL.md`,
  `docs/jalon1/GATES.md`, `data/corpus_j1/option_e.json`, `results/jalon1/full/`, `results/jalon1/gate_test*/`,
  `scripts/gate_test_*.py`, `scripts/fit_test_*.py`, PROTOCOL.md, PLAN.md.
- NEVER compute the energy of a trained model on a `dev` or `test_structural` registry (no dev reading before R1
  is committed). Tests use hand-written energies, untrained models, or `fit` rows only. `test_structural` stays
  behind `jalon1.read_once`.
- No network, nothing paid. CPU only. Use `.venv/bin/python`. No `sys.path` manipulation. Public code and
  docstrings in English. Keep it small: no new abstraction that the plan does not need.

## What to build

1. `src/constrained_trace_ebm/model_v3.py`: `StatefulEnergy(size, equality=False)`, same `forward` signature and
   `EnergyOutput` as `model_v2.RecursiveEnergy`, dtype as M1/M2 (float64).
   Per step it reads ONLY: `event_dist` [B,T,6]; arrival labels `state_marginal[:, 1:] @ spec_labels` [B,T,6]; the
   sink bit `state_marginal[:, 1:, SINK_ROW]` [B,T,1]; the whole `spec_properties` flattened and repeated at every
   step. It must NOT read state identities (pre/post one-hots) nor `spec_transitions`.
   Computation: per-step MLP (Linear -> ReLU -> Linear, 64 hidden, output d), then `nn.GRU` over the steps whose
   input is [MLP output, the k field of every slot], then a Linear head giving one energy per step; the energy is the
   sum over steps weighted by `step_mask`. Sizes: "S" d = 8, GRU 32; "L" d = 16, GRU 64.
   `equality=True` (the ceiling "M3-égalité"): the names are removed. Per slot the step input is
   [type one-hot, role, three marks, k], the marks being the atomic tests the exact judge makes on names:
   (event_dist . slot trigger), (arrival labels . slot response), and "every proposition of the slot holds in the
   state reached" for the props multi-hot (0 when the slot has no props). Plus the sink bit. Nothing else.
2. Arms, wired where the existing arms are (`train._build_model`, `train._stack` masking, `jalon1.ARMS`):
   `m3s`, `m3l`; `m3s_blind`, `m3l_blind` (every property slot zeroed: the rule entirely hidden);
   `m3s_khid`, `m3l_khid` (the k field of every slot zeroed); `m3s_eq`, `m3l_eq` (`equality=True`).
3. Shuffled names for the M3 arms at training only: per example one permutation of the 6 events and one of the 6
   propositions, the same for the positive and the negative side, applied to `event_dist`, to the proposition axis
   of `spec_labels`, and in every slot to the trigger field (events), the response field and the props multi-hot
   (propositions); `spec_transitions` permuted on its event axis for consistency. Evaluation keeps corpus names.
4. End-of-trace stratum: a registry `fit_end` (k* 5..9, `from_end` True, fit only, 4 traces per cell, horizon and
   k*). Write the result to a NEW file `data/corpus_j1/option_e_r1.json` = every row of `option_e.json` unchanged +
   the new rows (the per-registry RNG is keyed by the registry name, so existing rows must come out identical:
   assert it). `jalon1.examples` (or an R1 variant) adds the two kinds of option-E pairs built from `fit_end` rows
   with a tier of their own (`e_end`) so they can be followed apart. The fit threshold stays on the `fit` registry.
5. Measures (in `bascule.py` / an R1 section of `jalon1.py`, or one new module `jalon1_r1.py` if cleaner):
   - "link": for each row of a main registry, the swapped rules (trigger replaced by each other event; response by
     each other proposition; trace and the rest of the rule unchanged); new k* with `option_e.k_star`; keep the
     swaps whose new k* is in 5..9, not `from_end`, and different from the old k*. J = share of kept swaps where
     the model is right (per `bascule.per_trace`) under the original rule AND under the swapped rule, separately
     for trigger and response; also "right under the swapped rules" and its delay-only level
     (`bascule.best_delay_only` on the swapped k*). Machine bootstrap as `bascule.combined`.
   - "count": paired difference (`bascule.paired`) of the threshold-free same-delay score between an M3 arm and
     its `_blind` control.
   - `gate_r1`: three clauses. compare = `bascule.gate` unchanged; link = for trigger and for response, lower
     bound of J > 0 AND lower bound of right-under-swapped > the computed delay-only level; count = lower bound of
     the paired difference > 0. Return the clauses and which sentence of R1's table is allowed.
   - reported only: verdict agreement on a registry when names are shuffled at evaluation (fixed seed).
6. Training entry point for the M3 arms (float64, CPU, Adam lr 1e-3, batch 64, margin 0.5, the R1 examples):
   reuse `train.train_one` if it takes these settings cleanly, else a short dedicated loop. During training, log the
   paired ranking accuracy of every tier apart (t1, t2, e_rules, e_traces, e_end) on a fixed slice of FIT.
   Checkpoints must be readable by the evaluation code.
7. `scripts/fit_ladder_m3.py <arm> <n_machines> <steps>`: FIT ONLY. Train on the R1 examples of the first n fit
   machines (sorted hash), 80 % of the pairs; report, per tier, the accuracy on the training pairs, on the 20 %
   held out on the same machines, and on the pairs of the next n FIT machines. Writes a JSON under
   `results/jalon1/r1_fit_ladder/`. Do not run it beyond a 20-step smoke test.

## Tests: `tests/test_jalon1_r1.py`, every one in both directions (a correct case that passes, a realistic wrong
case that must fail), fast (seconds)
- link measure seeded: exact judge on the swapped rule (hand energy with the swapped k*) gives J = 1; a judge that
  ignores the swap (hand energy with the original k* for both) gives J = 0; the best delay-only verdict gets
  exactly its computed level under swapped rules.
- shuffled names: the judge's atomic tests (the three marks of the equality model) are unchanged for 100 % of
  the examples after a renaming; a renaming applied to the trace but not to the rule changes them.
- `m3*_khid`: the energy does not depend on k; `m3*_blind`: the energy does not depend on the rule; the plain
  arm depends on both (untrained model, random init).
- M3 does not read state identities: permuting the non-sink state slots consistently (marginal, labels) leaves
  the energy unchanged; and it does read the sink bit.
- `fit_end`: the rows of `option_e.json` are all in `option_e_r1.json`, unchanged; every `fit_end` row has
  `from_end` True by `option_e.k_star`; a draw that reused the `fit` registry's RNG key would change the fit rows
  (show it on one cell).
- the equality model's energy is invariant under a renaming without any training; the plain model's is not.

## When done
Run `tests/test_jalon1_r1.py`, and the existing `tests/test_bascule.py`, `tests/test_option_e.py`,
`tests/test_jalon1_eval.py`, `tests/test_jalon1_models.py` (they must still pass). Then print a report: files
created or changed with line counts, test results (counts), every deviation from this brief and why, and
anything in the plan you found undefined (do not fill a gap silently: list it).
