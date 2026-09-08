# Cycle 3 reframing

## 1. What this document is

This is a reformulation, written during cycle 3, after a structural audit of the model and of the
cycle-2 repair experiments. It does not change what was measured in cycles 1-2; it changes how four of the
resulting claims should be read in light of what the audit found.

The cycle 1-2 documents are archives and are **not modified** by this reframing: `PLAN.md`,
`PROTOCOL.md`, and the dated pre-registrations in `docs/` — `docs/rock4-*.md`,
`docs/rd-learning-curve-prereg.md`, `docs/rock5-*.md`, `docs/attribution-*.md`. Each of those
carries its own committed timestamp and stands under its own protocol. This document cites them; it
does not rewrite them.

No new measurable claim is introduced here. Sections 2 and 3 restate facts about the existing
measurements and the existing code, and reword four claims — C1, C1-int, C3, C6 — accordingly.

## 2. The F1-F5 diagnosis

**F1 — the energy is a bilinear form of two sums.**
`E = (Σ_t h_t)ᵀ A (Σ_p s_p) + b·T·P`. Proof: `src/constrained_trace_ebm/model.py:293-343`. The
temporal properties never enter the encoder; they select a reading direction over a trace summary
that is computed without them. Consequence: C1-int, C2, and T3 are bounded by construction.

**F2 — the control classifier does not receive the properties**
(`src/constrained_trace_ebm/model.py:477-478`) and scores T1 0.9996 · T2 0.9270 · T3 0.6638, macro
**0.9046** — above the energy on every tier. Consequence: the tiers are decidable without reading
the specification; the control used against C1 was the wrong one.

**F3 — the goal carries no training signal.** `oracle.py` contains no `goal`; no pair in the frozen
corpus differs only by `Reach`; its delay is `k = 6` on 540/540 specs. The exact control (L2) also
misses the C6 bar under this condition: 0.144 macro-FSM under gradient descent.

**F4 — under the same no-restart protocol, L2 repairs to 0.550 and beats random (0.477); L3 scores
0.152 and loses to random (0.295); the BCE classifier scores 0.201.** Consequence: the cause of the
C4/C5 failure is the learned landscape, not the frozen rule — and it is not specific to the margin
loss. These four numbers come from the Rock 5 repair-and-planning run; its code and its run
configuration are committed (`results/synthesis.run_config.json` carries the commit, config, manifest
and checkpoint hashes), while the per-instance table `results/synthesis.csv` is not tracked, for size.
The C6 figures in section 3 come from the same run.

**F5 — the "local" arm of C3 is not local.** Four banded layers with `|Δt| ≤ 1` give a receptive
field of ±4 (`src/constrained_trace_ebm/model.py:229-232`); 72% of deadlines (`k ≤ 8`) fit inside
the receptive field of a single position. C3 therefore compared two near-global models: its result
is undetermined, not negative.

## 3. The claims, reformulated

**C1.** A model reading the FSM and the trace detects violations on unseen machines; the
specification's contribution is measurable on T3 only.
Measured in cycle 1: bootstrap LB 0.772207, point estimate 0.787348, gain 0.247956 over the
event-only control.
Breakdown, never the aggregate alone: global T1 0.9001 · T2 0.7679 · T3 0.5972; event-only
0.5618 · 0.5450 · 0.4812; local-window 0.8460 · 0.7251 · 0.5915.
The point that motivates this reframing: macro T2+T3 is **0.683**, and the classifier that never
sees the properties (F2) scores macro **0.9046**. That control belongs next to C1, not in a
footnote.

**C1-int.** Kept. Measured 0.033333, LB 0.0, against a 0.50 bar.
What needs specifying: the current control varies a single `Never`, which confines it to T2 by
theorem (see `docs/attribution-results.md`, "Result: the registry is 30/30 T2"). The missing
cohort would vary a single `RespondWithin` instead of a `Never`, which gives a 100% T3 registry. It
is specified, not yet built.

**C3.** Withdrawn as originally written: measured Δ +0.005686, LB −0.012771 — but F5 shows the two
arms being compared were both near-global, so that comparison does not settle anything. Reposed as
a curve instead: T3 detection grows with iteration depth (or receptive field width), T1 stays flat.
At an extended, exploratory budget of 15,000 steps, T3 gains +0.043717.

**C6.** Under this protocol, the exact cost reaches 0.14, the learned cost reaches 0.03. That is the
point of the claim: the requested bar is not cleared by the exact objective either. Like the F4
numbers above, these two come from the committed Rock 5 run.

## 4. The cycle 3 measurement regime

- Threshold pre-registration ends here. Cycle 3 is exploratory: free iteration on the calibration
  splits (`fit` and `dev`), with a dated log of what changed and why.
- Claims are read as effect sizes against their controls, with intervals — not against bars
  declared in advance.
- One rule survives unchanged: the `test_structural` split stays quarantined during design. It
  opens only for rare confirmation points, on a design that has already stabilized, each preceded
  by a short reading note written the day before.
- Git tags mark versions; they are not commitments.
- The verdicts of cycles 1-2 stand as they are, under their own protocol, in their own documents.
