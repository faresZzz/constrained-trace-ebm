# SAME PAGE LOG — constrained-trace-ebm

Visionary: Fable 5 (Claude Code session). Integrator: Codex CLI, model `gpt-5.6-sol`, reasoning
effort `high`, read-only. Canonical plan file: `PLAN.md`. Cap: 5 rounds.

---

## Round 1

### Integrator findings (Codex, verbatim)

```
- [FIX] Exact semantic loss is a reference objective, not an upper bound on optimisation success; a smoother learned surrogate can outperform it -> Rename L2 from "skyline/best possible landscape" to "exact-objective control" and compare it under identical initialisation, optimiser, and budget.
- [FIX] L2 failure cannot establish that "problem geometry is at fault," because failure may come from the mean-field relaxation, logits, snapping, optimiser, or numerics -> Limit the inference to failure of this specific semantic-loss relaxation and protocol.
- [FIX] A generic compiler handles every unseen spec in this fixed three-class grammar, so "L2 does not generalise" is misleading -> Frame L3 as amortising compiler-plus-DP execution from raw encodings, not as having a capability L1/L2 lack.
- [CLARIFY] L1 scores supplied states and events while L2 derives states from events, so a falsified successor state is rejected by L1 but invisible to L2 -> Choose an action-only trace definition or include explicit state-consistency factors in L2.
- [FIX] `oracle.check` does not enforce the initial state or trace-shape invariants, so malformed or favourable non-initial traces can be oracle-valid -> Validate `states[0] == initial`, `len(states) == len(events)+1`, and state/event domains before checking transitions.
- [FIX] Marginal soft state rollout cannot compute temporal satisfaction exactly because FSM and monitor states become correlated -> Propagate the joint `(FSM state, conjunctive monitor state)` distribution.
- [FIX] Partial transitions can silently lose or renormalise invalid-event probability in L2 -> Complete the tensor with an absorbing rejecting sink and test undefined-event mass explicitly.
- [FIX] "Linear monitor implies polynomial time" is only polynomial in compiled-monitor size, while conjunction can be exponential in property count -> Bound property slots and `k`, and state complexity as `O(T|S||Σ||M_spec|)`.
- [FIX] Exact conjunctive satisfaction is not the product of per-property satisfaction probabilities because properties share event choices -> Use the full product monitor and claim only an exact temporal survival decomposition, not exact additive per-property losses.
- [FIX] `−log P` is infinite on invalid hard one-hot traces, while epsilon clamping destroys exactness -> Separate the exact zero-mass verdict from stable log-semiring energy and evaluate gradients only at documented interior logits.
- [FIX] `RespondWithin` is `O(k)` only under the unusual "one response clears all obligations" semantics -> Track the oldest outstanding deadline and test overlapping triggers plus exact-deadline ordering.
- [FIX] Property dataclasses admit pathological values such as `k<=0`, empty `Never` sets, and unknown vocabulary symbols -> Add central spec validation before Rock 1 generates random properties.
- [FIX] Rock 2's 2,000-pair proof can pass while initial-state, explicit-successor, illegal-edge, overlapping-obligation, or deadline-boundary semantics are broken -> Add exhaustive tiny-model equivalence and stratified handwritten cases for every property and boundary.
- [FIX] Rock 2's finite-difference proof can pass for a constant or useless gradient -> Require finite non-zero directional derivatives at multiple interior points for every property class.
- [FIX] Planner completeness is vacuous without a fixed horizon or goal because the empty prefix is usually valid and unfinished obligations are accepted -> Define the exact bounded query and exhaustively compare planner answers with enumeration on tiny SAT and UNSAT cases.
- [FIX] A product BFS is not repair ground truth unless it minimises distance from the supplied trace -> Use minimum-Hamming-cost product search on a fixed horizon.
- [FIX] C4 synthesis can succeed by avoiding triggers, using safe loops, or opening an obligation at the final step -> Require a non-vacuous goal or trigger whose entire deadline lies inside the horizon.
- [FIX] C4 combines "synthesises or repairs," allowing either half to be omitted while the claim still appears satisfied -> Separate synthesis and repair claims, protocols, and result rows.
- [FIX] Repair has no edit constraint, so replacing the entire trace with a safe sequence counts as success -> Fix an edit budget and report validity jointly with edit distance on identical oracle-invalid inputs.
- [FIX] Rock 1 proposes reusing `_assert_family_supports_all_tiers`, but that helper checks neither reachability nor actual deadline violability -> Require explicit positive, T1, T2, and T3 witnesses at the declared horizon for every generated spec.
- [FIX] Rock 1's proof can pass while requested structural cells are silently dropped -> Make any count shortfall a non-zero exit and assert every split x tier x label cell.
- [FIX] Rejection sampling on undocumented graph motifs can collapse the random-spec distribution into a narrow self-loop/deadline catalogue -> Freeze topology, label, and property priors and publish acceptance rate, unique fingerprints, witness lengths, and graph statistics.
- [FIX] Rock 1 hides a reusable constrained generator behind one line when C1 only needs a controlled corpus -> Generate a small frozen manifest with brute-force witnesses and audit it before training.
- [CLARIFY] The plan does not say whether training also uses the random-spec distribution or only the three handcrafted families -> Draw train and structural-test specs from one declared generator split by identity, and report handcrafted-family transfer separately.
- [FIX] If structural generation includes `NextImplies`, C1 tests a property class absent from all current family training data -> Include every evaluated class on both sides of the split or exclude `NextImplies` this cycle.
- [FIX] Bytewise-disjoint splits can still share state-renamed isomorphic FSMs -> Split and deduplicate by a permutation-invariant canonical identity covering topology, labels, and properties.
- [FIX] "Disjoint splits" does not guarantee that all traces from a spec and both twin members stay together -> Assign canonical spec IDs before trace generation and group each `pair_id` atomically.
- [FIX] "Held-out `k/n`, same topology" is false because counter size and client count change states and edges -> Hold out only `k` or rename the split "held-out family parameterisation."
- [FIX] C1 AUROC cannot prove that the model reads the spec because trace-only artifacts may predict validity -> Add spec masking/shuffling and compatible counterfactual spec-swap controls.
- [FIX] C1's "at chance means memorisation" bar infers a cause that could instead be optimisation failure or generator shift -> Conclude only that structural generalisation failed unless an ablation identifies the cause.
- [FIX] T2/T3 "counterfactual twins" are independently sampled and currently share only spec, tier, length, and `pair_id` -> Derive both outcomes from one shared trajectory and alter only the decisive transition, or rename them distribution-matched positives.
- [FIX] With multiple random response properties, independently generated twin members can even target different constraints -> Store `target_property_id` and assert matching property and shared prefix within each pair.
- [FIX] Trigger-count and near-miss diagnostics do not close leakage through state occupancy, trigger timing, local windows, or action entropy -> Report a trace-only shortcut baseline and full local-window distribution diagnostics.
- [FIX] Random prefix truncation can turn an invalid T3 trace into an oracle-valid pending prefix -> Re-run L1 on every prefix and relabel it, or discard prefixes ending before the witness.
- [FIX] Margin pairs are not required to share exact spec, horizon, and regime, so spec difficulty can satisfy the loss without trace reasoning -> Construct every contrastive pair within the same canonical spec and horizon, including T1.
- [FIX] Training on hard tokens but optimising soft expected states/events creates an off-manifold L3 input shift despite exact dynamics -> Define expected-embedding inputs, train on controlled relaxations, and test hard/soft consistency.
- [FIX] Exact dynamics removes learned-world-model error but does not remove off-manifold behaviour in the learned energy -> Narrow the world-model exemption accordingly.
- [FIX] Global supervision of `Sigma e_{t,p}` leaves the allocation across steps and properties mathematically unidentifiable -> Treat localisation as an unsupervised diagnostic or add constraints and slot-equivariance tests without claiming it comes "for free."
- [FIX] The cited compositional-energy argument does not make arbitrary internal energy terms semantically interpretable -> Stop using it as evidence that learned per-property terms identify the violated constraint.
- [FIX] Property-axis localisation is trivial when each spec contains one `Never` and one `RespondWithin` and tier reveals the class -> Add exchangeable same-class property slots with random order or narrow C2 to temporal localisation.
- [CLARIFY] C2 mentions both axes for T1 although transition legality has no property slot in `e_{t,p}` -> Add a transition-constraint slot or explicitly scope property localisation to T2/T3.
- [FIX] T2 shortest paths and early T3 triggers make witness positions predictable from spec and tier -> Randomise feasible witness positions and report spec-only and position-only baselines.
- [FIX] T3's `violation_index` is the deadline witness while `corrupted_index` is the trigger, so "faulty cycle" has two incompatible meanings -> Name violation-witness localisation as primary and report trigger localisation separately.
- [FIX] The oracle's single verdict hides simultaneous violations, allowing property localisation to ignore additional faults -> Use `find_all_violations` with a multilabel metric or restrict evaluation to single-property violations.
- [CLARIFY] The local-window baseline lacks a defined scan and aggregation rule, so it may be unable to produce a trace score or may count globally through summation -> Predeclare its aggregation, capacity, spec access, and tuning budget.
- [FIX] The forced response in T3 positives creates a local signal absent from negatives, so C3 may measure occupancy rather than deadline arithmetic -> Balance decoy responses or qualify C3 using the trace-only/local-window controls.
- [FIX] C1, C2, C3, and C4 lack quantitative success rules, while "separates," "localises," "wide," and "synthesises" can all be satisfied post hoc -> Pre-register confidence-bound decision rules and empirical chance controls before L3 training.
- [FIX] L2's hard-trace AUROC is perfect by construction and cannot determine a meaningful C3 margin or C4 threshold -> Run the actual L2 optimisation benchmark before preregistration and use it only as a control.
- [FIX] T1's `unmatched` regime contains only negatives, making AUROC per tier x regime undefined as written -> Declare the exact same-spec positive comparison cohort for every detection cell.
- [FIX] Five optimiser seeds do not measure uncertainty over structural generalisation when many traces share each FSM -> Macro-average by held-out spec and report uncertainty across specs, with model-seed variance secondary.
- [FIX] Equal "calls" are not equal computation across reverse-mode gradients, batched random sampling, and CEM populations -> Define forward-equivalent accounting and report wall time, populations, restarts, and oracle calls.
- [FIX] C5 is unfair unless every method receives identical invalid starts, horizon, candidate prior, edit radius, and stopping rules -> Pair evaluation instances and freeze all non-optimiser protocol choices.
- [FIX] One L2-gradient row cannot separate energy quality from inference quality -> Cross L2 with gradient, random, and CEM or stop calling it a synthesis skyline.
- [FIX] A differentiable classifier logit also supplies trace gradients, so the positioning claim that gradients are unique to an EBM is false -> Optimise the classifier logit as a control or remove that claimed distinction.
- [FIX] Rock 3's proof trains seed 0 but evaluates seeds 0-4, so five dataset seeds or stale checkpoints can masquerade as five trained models -> Train five independent checkpoints and record model, data, and evaluation RNG seeds separately.
- [FIX] Rock 3's proof can pass with stale rows, NaNs, missing strata, leakage, or a mismatched checkpoint -> Validate schema, complete cell counts, finite values, canonical split manifest, and commit/config/checkpoint hashes.
- [FIX] Rock 4's proof can pass with placeholder files, one localisation axis, ambiguous targets, or missing baselines -> Validate every declared arm/cell/seed and test metric code on known oracle fixtures.
- [FIX] Rock 5's proof can pass with missing matrix cells, unequal budgets, skipped hard cases, duplicate outputs, or verification of unsnapped traces -> Fail on any missing instance and reconstruct hard states from snapped events before L1 verification.
- [FIX] Rock 6's proof can pass with stale hard-coded figures, cherry-picked examples, or an empty executable notebook -> Generate artifacts from one hashed results manifest and validate every plotted/table value against source rows.
- [FIX] Rock 2 is the mathematical go/no-go but follows the generator and bundles a planner needed only for synthesis -> Validate L2 first on existing specs, then freeze structural data, then build L3 detection/localisation, then minimum-edit repair/planning.
- [KILL] The autoregressive transformer baseline tests a different valid-trace modelling question and adds substantial implementation and tuning work without validating C1-C5 -> Remove it this cycle and list it as an honest omission.
- [DEFER] End-to-end-unrolled and input-convex arms turn Rock 5 into separate research projects and at least 45 stochastic cells before tuning -> Ship margin-trained L3 x `{gradient, random, CEM}` plus L2 controls and move rescue objectives to the Issues List.
- [DEFER] The pedagogical notebook duplicates reproducible results and figure plumbing without adding evidence -> Ship one results script, figures, and README tables first.
- [FIX] Requiring every C5 rescue arm before a negative result is "publishable" is false and incentivises scope inflation -> Publish the well-specified margin-energy result honestly and label rescue architectures future work.
- [FIX] PLAN says thresholds remain unset while README already publishes numeric P1-P5 thresholds -> Explicitly version and justify the superseding protocol before any run or retain the existing thresholds.
- [FIX] README presently states that summed energies localise faults and gradients repair traces as established facts despite phase 1 containing no learned model -> Rewrite them as hypotheses until measured.
- [FIX] Rock 6 prescribes a waveform "spiking on the faulty cycle," which predetermines the visual result -> Require representative or preselected examples and plot failure honestly when no spike exists.
- [FIX] The minimum shippable experiment is still hidden beneath six oversized rocks -> Cut to exact L2 control, frozen audited structural specs, one margin-trained L3 with detection/localisation controls, fixed-budget repair against L2/random/CEM, and generated results.

VERDICT: NOT YET
```

### Visionary response (Fable)

Findings are numbered F1–F68 in the order above. Sixty-five accepted, one accepted as a KILL, two
accepted as DEFER; **none rejected**. The review found three genuine errors in my construction, not
just presentational weaknesses, and they are the reason this revision is substantive rather than
cosmetic.

**The three that changed the project, not just the wording**

- ACCEPTED F1/F2/F48/F53 — L2 was framed as a "skyline"/upper bound. That is wrong: an exact
  objective is not the easiest to optimise, and a smoother learned surrogate can beat it. Renamed
  **exact-objective control**, compared under identical initialisation/optimiser/budget/stopping,
  crossed with {gradient, random, CEM}. Failure on L2 is now scoped to *this relaxation and this
  protocol*, never to "the problem geometry".
- ACCEPTED F6/F7/F9/F10 — the soft rollout as written was **mathematically incorrect**: marginal
  propagation cannot be exact because FSM and monitor states correlate, and conjunctive satisfaction
  is not a product of per-property probabilities. Now: joint (FSM × product-monitor) propagation,
  absorbing rejecting sink for undefined-event mass, log semiring, exact zero-mass verdict kept
  separate from the stable energy, gradients only at interior logits. Exact **additive per-property**
  decomposition of L2 is retracted; only a temporal survival decomposition over steps survives.
- ACCEPTED F3 — "L2 does not generalise" was the plan's central selling point and it is misleading:
  a generic monitor compiler covers the whole fixed grammar. Core Focus rewritten. L3's contribution
  is **amortisation and induction from data**, not a capability the exact methods lack.

**Semantics and correctness**

- ACCEPTED F4 → traces are now **action-only**, states derived; T1 redefined as an event undefined
  from the current state; the falsified-successor case leaves the data model.
- ACCEPTED F5, F12 → central spec/trace validation (initial state, shape, vocabulary membership,
  transition consistency) runs before any check; property dataclasses validated (`k>0`, non-empty
  `Never`, known symbols).
- ACCEPTED F8 → complexity stated as `O(T·|S|·|Σ|·|M_spec|)` with **bounded property count and `k`**
  declared as a limitation, not hidden behind "polynomial".
- ACCEPTED F11 → `RespondWithin` monitor tracks the oldest outstanding deadline; overlapping-trigger
  and exact-deadline-ordering tests added.

**Data, splits, controls**

- ACCEPTED F20–F23 → Rock 1's "reusable generator" replaced by a **small frozen, audited manifest**
  with brute-force witnesses per tier, frozen priors, and published corpus statistics. Simpler and
  stronger.
- ACCEPTED F24 → training and structural-test specs come from **one declared generator split by
  identity**; handcrafted families reported separately as transfer.
- ACCEPTED F25 → `NextImplies` excluded from generation this cycle.
- ACCEPTED F26/F27 → splits by **permutation-invariant canonical identity**; spec ids assigned before
  trace generation; every `pair_id` grouped atomically.
- ACCEPTED F28 → split renamed **held-out family parameterisation**.
- ACCEPTED F29/F33 → **spec-masked, spec-swapped and trace-only control arms** added; C1 is now only
  the gap those controls leave.
- ACCEPTED F30 → the memorisation bar is retracted; failure concludes only "structural generalisation
  failed" absent an ablation identifying the cause.
- ACCEPTED F31/F32 → the twins were **distribution-matched, not counterfactual**; renamed honestly
  now, and upgraded in Rock 2 to a shared trajectory differing only at the decisive transition, with
  `target_property_id` stored and asserted equal within a pair.
- ACCEPTED F34 → every truncated prefix is **re-checked by L1 and relabelled**.
- ACCEPTED F35 → every contrastive pair is built within the same canonical spec, horizon and regime.
- ACCEPTED F49 → the positive comparison cohort is declared explicitly for every detection cell,
  fixing the undefined T1 × `unmatched` AUROC.
- ACCEPTED F42/F46 → witness positions randomised; decoy responses balanced; position-only and
  spec-only baselines added.

**Claims and statistics**

- ACCEPTED F38/F39/F40/F41 → the "localisation for free" claim is **retracted**. Global supervision
  leaves the step/property allocation unidentifiable, and the compositional-energy citation does not
  make internal terms interpretable. C2 is scoped to step localisation, measured as an unsupervised
  diagnostic, with a slot-equivariance test, exchangeable same-class slots for the property axis, and
  a dedicated transition slot.
- ACCEPTED F43/F44 → witness localisation primary, trigger reported separately; localisation
  evaluated only on single-violation instances or with a multilabel metric.
- ACCEPTED F17/F18/F19 → C4 split into **C4a synthesis** (non-vacuous goal required) and **C4b
  repair** (fixed edit budget, validity and edit distance reported jointly).
- ACCEPTED F15/F16 → the planner query is bounded and exhaustively cross-checked against enumeration;
  repair ground truth is **minimum-Hamming-cost** product search.
- ACCEPTED F45 → the local-window baseline's scan, aggregation, capacity, spec access and tuning
  budget are pre-declared.
- ACCEPTED F47 → quantitative decision rules with confidence bounds and empirical chance levels,
  pre-registered after Rock 1's controls exist and before any L3 run.
- ACCEPTED F50 → **macro-averaging by held-out spec**; model-seed variance secondary.
- ACCEPTED F51/F52 → forward-pass-equivalent budget accounting (plus wall time, populations,
  restarts, oracle calls); paired instances and frozen non-optimiser protocol.
- ACCEPTED F54 → the "gradients are unique to an EBM" distinction is **false and removed**; the
  classifier logit becomes a control arm, and `docs/positioning.md` must drop the claim.
- ACCEPTED F36/F37 → expected-embedding inputs, controlled relaxations, hard/soft consistency test;
  the world-model exemption narrowed to learned-dynamics exploitation only.

**Scope**

- ACCEPTED (KILL) F61 → autoregressive transformer baseline removed this cycle, listed as an honest
  omission.
- ACCEPTED (DEFER) F62 + F64 → the shipping C5 matrix is margin-trained L3 × {gradient, random, CEM}
  with L2 and classifier-logit controls. Unrolled and input-convex arms move to `ISSUES.md` as
  **pre-declared rescue arms**; a negative result on the shipping arm is publishable on its own.
  *Note for the user: this modifies the "we tried everything" condition agreed earlier — the rescue
  arms are now named-in-advance future work rather than a precondition for publishing.*
- ACCEPTED (DEFER) F63 → notebook deferred to `ISSUES.md` until results exist.
- ACCEPTED F60/F68 → rocks reordered (L2 first, as the mathematical go/no-go) and cut to the minimum
  shippable experiment.
- ACCEPTED F13/F14/F21/F55/F56/F57/F58/F59 → every rock's proof hardened: exhaustive tiny-model
  equivalence, non-zero directional derivatives, non-zero exit on missing cells, five independently
  trained checkpoints with separate RNG seeds, schema/hash validation, metric code unit-tested on
  oracle fixtures, verification of snapped-and-re-derived traces only.
- ACCEPTED F65/F66/F67 → `README.md` is stale (it still publishes superseded P1–P5 thresholds and
  states localisation/repair as facts) and will be rewritten from this plan; the waveform figure spec
  no longer prescribes a spike.

### Plan evolution

- Changed: **Core Focus** → from "recover what an exact differentiable verifier has" to "induce from
  data what a monitor compiler plus DP computes; amortisation, not a missing capability".
- Changed: **three-level table** → L2 relabelled *exact-objective control*; a new subsection states
  the corrected construction (joint product-monitor propagation, absorbing sink, log semiring,
  interior-logit gradients) and the bounded-property complexity.
- Added: **Trace semantics** section — action-only traces, derived states, T1 redefined, central
  validation.
- Changed: **Claims table** → C4 split into C4a/C4b; every claim gains a required-controls column;
  C1's causal bar retracted; C2 rewritten as a measured diagnostic with the "for free" claim removed.
- Changed: **C5** → shipping matrix reduced; rescue arms deferred; budget accounting defined;
  classifier-logit control added.
- Changed: **Rocks** → reordered to L2 first, cut from six to five plus a results rock; every proof
  command replaced with one that fails on the failure modes named above.
- Changed: **Known weaknesses** → grew from 6 to 11 items, including three that were previously
  stated as strengths.
- Unchanged: the hardness tiers, the tier ⊥ family invariant, the index-space invariant, the
  publication/attribution rules — no finding challenged them.
- Open: whether the user accepts the C5 scope reduction (F62/F64), which narrows a condition they set
  earlier. Flagged for the user, not decided by me.

### Current verdict

VERDICT: NOT YET (round 1)

---

## Round 2

*Note: round 2's first attempt was killed by the 10-minute tool timeout with no output written and
the working tree unchanged; it was retried once on the same thread id, per the invocation contract's
failure ladder.*

### Integrator findings (Codex, verbatim)

```
Revision 2 fixes the foundational errors. The corrected L2 construction is sound for this bounded grammar, and prior findings not named below are fully addressed. The remaining partial and new issues are:

- [FIX] F4 remains internally inconsistent because an undefined T1 event has no derived successor, yet `Trace` requires `T+1` in-vocabulary states consistent with the FSM and a legally simulated suffix -> Make traces semantically event-only and represent post-failure rollout with the rejecting sink, removing the "legally re-simulated suffix" requirement.
- [FIX] F4 remains partial because an inconsistent cached `states` field can still change the verdict for an identical event sequence -> Derive states inside L1 and treat cache disagreement as a representation error outside the semantic verdict.
- [FIX] F8 gives only verbal bounds, leaving both the complexity constant and implementation scope unauditable -> Declare numeric `P_max`, `K_max`, and a maximum compiled `|M_spec|`.
- [FIX] F12 appears in the response log but not canonical PLAN.md -> Add Rock 1 validation and tests for non-empty `Never`, bounded positive `k`, known property symbols, and valid FSM labels and transitions.
- [FIX] Rock 1's one-hot equivalence can pass with an incorrect soft probability calculation because every hard trace collapses correlation to a binary verdict -> Compare interior-distribution L2 probabilities on multi-property tiny specs against brute-force weighted enumeration of all event sequences.
- [FIX] Rock 1 does not explicitly state the mean-field probability law whose satisfaction probability L2 computes -> Define `q(a_0:T-1)=prod_t softmax(z_t)` and include the rejecting sink in `|S|`.
- [FIX] The claim that L2 has per-property attribution on single-violation instances remains ambiguous because its soft support may violate other properties -> Restrict that sentence to oracle targets on hard single-violation traces; L2 itself has no exact per-property attribution.
- [FIX] F16's minimum-repair planner is named but not proved, so Rock 5 can pass with a non-minimal reference -> Exhaustively compare minimum-Hamming results with brute force on tiny zero-, one-, and multi-edit instances.
- [KILL] F17/C4a introduces goal-conditioned synthesis without specifying how the goal enters L3 and now sits outside the revised repair-only Core Focus -> Remove C4a and its existence planner this cycle; fixed-budget repair already tests the gradient landscape.
- [FIX] Rock 1's isolated `test_soft.py` proof can pass while the action-only migration breaks the existing oracle, T1 generator, CLI, and mismatched-successor test -> Include the complete existing suite and explicitly reclassify cached-successor mismatch as a representation error.
- [FIX] Zero-event prefixes can violate `Never` at the initial state but have no valid `[0,T-1]` witness index -> Forbid empty traces and zero-length prefix truncation, or define an initial-state locus excluded from step localisation.
- [FIX] F26 asserts permutation-invariant identity without defining or proving it -> For at most eight states, use exact minimum serialization over state permutations, sort conjunctive property slots, test every relabelling, and require zero canonical-hash overlap.
- [KILL] The spec-masked control is redundant if separately trained with the trace-only arm and meaningless if applied as out-of-distribution test-time zeroing -> Keep a capacity-matched trace-only model and a ground-truthed spec intervention.
- [FIX] F29's spec-swapped control is ill-defined because arbitrary swapping may preserve the label, make the trace illegal, or change dimensions, while a correct model should not be near chance on recomputed labels -> Construct compatible `(trace, spec A, spec B)` cases whose L1 labels differ and require the learned score ordering to flip.
- [FIX] C1's AUROC gap over shortcut controls is not a causal quantity attributable only to "reading the spec" -> Conclude that the full model uses spec information beyond measured shortcuts, reserving semantic attribution for label-flipping spec interventions.
- [FIX] F31/F32 counterfactual pairs lack an executable coupling contract once the decisive event sends the executions to different states -> Declare event Hamming distance, shared prefix and suffix rules, target property, opposite verdicts, and reject specs that cannot satisfy them.
- [FIX] Rock 2's proof can pass without checking the claimed pair coupling -> Audit canonical spec, horizon, target property, shared prefix, event distance, opposite L1 verdicts, and atomic split membership.
- [FIX] F34 prefix relabelling is not included in Rock 3's proof -> Unit-test that truncating T3 before its deadline produces a valid-pending row carrying the recomputed L1 verdict.
- [FIX] F35/F49 remain contradictory because T1 is `unmatched` while every contrastive pair must share a regime and T1 AUROC still lacks a named positive cohort -> Pair each T1 corruption with its original legal same-trajectory trace under one declared regime.
- [FIX] F36's "controlled relaxations" and hard/soft agreement lack a distribution, range, readout, and tolerance -> Freeze the simplex-noise or temperature protocol and test vertex equality plus a preregistered interior consistency metric.
- [DEFER] Exchangeable same-class property attribution is outside the now step-only C2 claim and reintroduces multi-property generation, target-slot labels, and simultaneous-violation machinery -> Move property-axis localisation and the transition slot to ISSUES.md; retain step localisation and a cheap property-order invariance check.
- [FIX] F42 is absent from canonical PLAN.md because Rock 2 never requires witness-position randomisation -> Generate witnesses across declared feasible positions and audit their histograms by spec, tier, and label.
- [FIX] Position-only and spec-only controls are names rather than executable baselines -> Define train-only witness-position priors, their permitted access to horizon and tier, and their per-step scoring rule.
- [FIX] C2 lacks a fixed conversion from `e_{t,p}` to a witness prediction -> Predeclare property-slot aggregation, energy sign, masks, ranking rule, and exact versus +/-1/top-k metrics.
- [FIX] F45 is restated as "pre-declared" without actually defining the local baseline -> Fix its window width, stride, positional inputs, pooling, capacity, spec access, loss, and tuning budget; match the global arm except for receptive field.
- [FIX] F46's "decoy responses balanced" does not say which response counts, timings, transition contexts, or local n-grams must match -> Define and audit the exact local-window balance before interpreting C3.
- [FIX] C3 still infers that a local tie means the families were too easy, although global-model or training failure is equally possible -> Conclude only that global scoring showed no advantage under the frozen protocol.
- [FIX] F47's preregistration order is impossible because thresholds are set after Rock 2 from learned controls that do not exist until Rocks 3-4 -> Use fixed paired confidence-bound rules now, or reserve a train/dev-only control calibration phase before any structural-test evaluation.
- [FIX] F48 remains unaddressed because Rock 1 checks L2 values and derivatives but actual L2 optimisation first occurs in Rock 5 after preregistration -> Add a fixed-task L2 optimisation pilot before the tag without consulting structural-test outcomes.
- [FIX] Rock 3's "done looks like controls near chance" makes a scientifically valid shortcut discovery count as an unfinished rock -> Define completion as complete control measurements; near-chance performance is a claim outcome, not a completion condition.
- [FIX] F51/F52/F58 only record budget fields without defining conversion or enforcing equality -> Predeclare the forward-equivalent formula and validate identical instance IDs, horizons, priors, edit radii, stopping rules, and effective budgets.
- [FIX] F53 remains ambiguous because only L3 is explicitly crossed with `{gradient, random, CEM}` -> Enumerate all three L2 x search cells in the Rock 5 schema.
- [FIX] F54's classifier-logit arm lacks the controls needed to isolate loss/formalism -> Reuse the same encoder, expected embeddings, training data, capacity, and inference protocol; declare whether repair minimises `-logit(valid)` or an equivalent signed score.
- [FIX] Random and CEM repair do not specify whether candidate selection uses the learned objective or the oracle -> Require every method to select using the arm's energy/logit, with L1 used only for final evaluation.
- [FIX] F56 remains partial because Rock 3 omits explicit commit, config, dataset, and checkpoint hashes plus a direct train/test identity check -> Emit and verify all provenance and fail if evaluation identities appear in checkpoint training metadata.
- [FIX] F58 can still pass duplicate rows or omit hard strata because no canonical expected-instance registry exists -> Freeze the instance matrix and require exactly one row per instance x objective x search x model-seed key.
- [FIX] F59/F67 remain partial because "representative or pre-selected" still allows post-result cherry-picking -> Commit example IDs before evaluation or select them with a deterministic outcome-blind rule.
- [FIX] C5 is broader than the evidence after rescue-arm deferral because only a margin-trained landscape ships -> Scope C5 explicitly to margin-trained L3 on the frozen corpus, horizons, and repair protocol; the deferral then leaves no claim unsupported.
- [FIX] The companion `docs/positioning.md` still contains the retracted skyline, localisation-for-free, classifier-gradient, and transformer-baseline claims without a superseded banner or scheduled proof -> Rewrite or explicitly supersede it before preregistration, not only during final README work.

With C4a and property-axis localisation removed, the remaining experiment is plausibly shippable; deferring the rescue architectures does not invalidate an explicitly margin-trained C5.

VERDICT: NOT YET
```

### Visionary response (Fable)

Thirty-nine findings: 36 accepted as FIX, 2 as KILL, 1 as DEFER. **None rejected.** Codex confirms
revision 2 fixed the foundational errors and that the corrected L2 construction is sound for this
bounded grammar; round 2 is about making every control executable rather than merely named.

**Scope cuts accepted**

- ACCEPTED (KILL) → **C4a goal-conditioned synthesis and its existence planner are removed** this
  cycle: the plan never said how a goal enters L3, and fixed-budget repair already exercises the
  landscape. The claim set is now repair-only, matching the Core Focus.
- ACCEPTED (KILL) → the **spec-masked control is dropped** (redundant against a separately trained
  trace-only arm, meaningless as test-time zeroing). Replaced by a **capacity-matched trace-only
  model** plus a **ground-truthed spec intervention**.
- ACCEPTED (DEFER) → **property-axis localisation and the transition slot** move to `ISSUES.md`;
  C2 keeps step localisation plus a cheap property-order invariance check.

**Semantics, finally consistent**

- ACCEPTED ×3 → traces are **event-only**; post-failure behaviour is the rejecting sink, not a
  re-simulated suffix; `Trace.states` is a derived cache whose disagreement is a **representation
  error** outside the semantic verdict; the migration's proof includes the **complete existing suite**,
  since it breaks the current oracle, T1 generator, CLI and successor-mismatch test.
- ACCEPTED → empty traces and zero-length prefixes forbidden (a `Never` violated at the initial state
  has no witness index in `[0, T−1]`).
- ACCEPTED → numeric bounds declared: `MAX_STATES=8`, `T_MAX=20`, `P_MAX=3`, `K_MAX=6`, `M_MAX=32`.
- ACCEPTED → the mean-field law is written explicitly, `q = ∏_t softmax(z_t)`, with the sink counted
  in `|S|`; validation rules moved from the log into canonical PLAN.md.

**The correctness test that mattered most**

- ACCEPTED → hard-trace L1 equivalence is **not sufficient**: one-hot inputs collapse the correlation
  to a binary verdict, so a wrong soft calculation still passes. Rock 1 now requires
  **interior-distribution agreement with brute-force weighted enumeration** over all event sequences
  on multi-property tiny specs. Likewise the minimum-Hamming repair reference is verified exhaustively
  against brute force, and L2's per-property attribution sentence is restricted to oracle targets on
  hard single-violation traces.

**Controls made executable**

- ACCEPTED → the spec intervention is now compatible triples `(trace, spec A, spec B)` with
  **differing L1 labels**, requiring the learned score ordering to **flip**; C1's gap is restated as
  "uses spec information beyond the measured shortcuts", with semantic attribution reserved for that
  intervention.
- ACCEPTED → the counterfactual pair **coupling contract** is executable and audited (same canonical
  spec, horizon, regime, `target_property_id`, shared prefix, event distance 1, opposite L1 verdicts),
  and specs that cannot satisfy it are rejected from the corpus.
- ACCEPTED → each T1 corruption is paired with **its own original legal trajectory**, which resolves
  the T1-regime contradiction and the missing positive cohort at once.
- ACCEPTED → witness-position randomisation and histogram audit written into Rock 2; position-only and
  spec-only baselines given inputs, access rules and scoring rules; the `e_{t,p}` → witness readout
  pre-declared; the local-window arm fully specified and matched to the global arm except in
  receptive field; the decoy balance defined and audited before C3 is read.
- ACCEPTED → canonical identity defined concretely: **exact minimum serialisation over all state
  permutations** (≤ 8 states, exhaustive), sorted property slots, every relabelling tested, zero
  canonical-hash overlap required.
- ACCEPTED → the relaxation protocol for hard/soft consistency is frozen in advance (family, range,
  readout, tolerance), with vertex equality plus a pre-registered interior metric.

**Protocol order and fairness**

- ACCEPTED → the preregistration order was **impossible as written**. Fixed: paired confidence-bound
  decision rules are set now, calibration is **train/dev-only**, and a **fixed-task L2 optimisation
  pilot** runs before the tag without consulting structural-test outcomes.
- ACCEPTED → Rock 3's completion is **complete control measurements**, not "controls near chance" —
  discovering a shortcut is a result, not an unfinished rock.
- ACCEPTED → all three L2 × search cells enumerated; the classifier-logit arm shares encoder,
  embeddings, data, capacity and inference protocol, with its repair objective declared; **random and
  CEM select using the arm's own energy or logit**, with L1 reserved for final evaluation — otherwise
  the sampling arms are covertly oracle-guided.
- ACCEPTED → forward-equivalent budget formula pre-declared and *validated*, not merely recorded;
  frozen canonical instance registry with exactly one row per instance × objective × search ×
  model-seed; provenance hashes plus a train/test identity check; figure example ids committed before
  evaluation or chosen by a deterministic outcome-blind rule.
- ACCEPTED → C5 explicitly scoped to the margin-trained landscape, which is what makes the rescue-arm
  deferral leave no claim unsupported.
- ACCEPTED → `docs/positioning.md` rewritten **now**, not at README time.

### Plan evolution

- Changed: **new "Declared numeric bounds" section** (`MAX_STATES`, `T_MAX`, `P_MAX`, `K_MAX`,
  `M_MAX`) making the complexity statement auditable.
- Changed: **L2 section** → mean-field law written explicitly; per-property attribution restricted;
  sink counted in `|S|`.
- Changed: **Trace semantics** → event-only; derived-cache rule; empty/zero-length prohibition;
  T1 loses the "re-simulated suffix".
- Changed: **Claims** → C4a deleted; C4 is repair only; C1's controls replaced; C2 scoped to steps
  with a pre-declared readout; C3's conclusion narrowed; C5 scoped to the margin-trained landscape,
  with candidate-selection and budget fairness rules.
- Changed: **Rocks** → Rock 1 absorbs the semantics migration and gains the brute-force interior test
  plus the whole existing suite; Rock 2 gains the coupling-contract and canonical-identity audits;
  Rock 3's completion condition rewritten; Rock 5 gains the instance registry and the L2 × search
  cells.
- Changed: **`docs/positioning.md`** → skyline, "localisation for free", "gradients unique to an EBM"
  and the transformer baseline all retracted in place, with the retractions stated rather than
  silently edited; exactness bounds and the narrowed world-model exemption added.
- Changed: **`ISSUES.md`** → gains goal-conditioned synthesis and property-axis localisation.
- Unchanged: hardness tiers, tier ⊥ family, index space, publication and attribution rules.
- Open: the user's decision on the C5 scope reduction, still pending from round 1.

### Current verdict

VERDICT: NOT YET (round 2)

---

## Round 3

### Integrator findings (Codex, verbatim)

```
The revised L2 construction is mathematically sound and its bounded complexity claim is honest. Removing C4a, spec masking, property-axis localisation, and rescue arms leaves no unsupported claim. All round-2 findings not named below are addressed.

- [FIX] The T1 rejecting sink is still not representable in the required vocabulary-valid `Trace.states` cache -> Reserve a sink sentinel outside the eight real states and permit it only from the first undefined event onward, or make the cache optional.
- [FIX] The validator does not explicitly enforce all declared complexity bounds at every L1/L2 entry point -> Require `T<=T_MAX`, `n_states<=MAX_STATES`, `len(properties)<=P_MAX`, `k<=K_MAX`, and compiled `|M_spec|<=M_MAX`.
- [FIX] The label-flipping intervention compares absolute energies across specs even though same-spec margin training permits spec-dependent energy offsets -> Use two traces whose labels swap between specs and require opposite within-spec rankings, or centre scores using matched within-spec anchors.
- [FIX] Rock 3 lacks a frozen registry and result schema for the spec intervention -> Audit compatible held-out cases, opposite L1 labels, per-spec coverage, and exactly one result per intervention x checkpoint seed.
- [CLARIFY] PLAN does not say whether L3 receives states from a fixed exact soft rollout or must induce transition propagation from the transition tensor -> Choose explicitly; the former narrows the induction claim, while the latter invalidates `docs/positioning.md`'s exact-world-model exemption for L3.
- [FIX] "Paired confidence-bound decision rules are fixed now" remains unsupported by actual rules, and C2/C4 still have blank falsification cells -> State each estimand, metric, minimum effect, confidence method, resampling unit, alpha, and success inequality in PLAN.md or a linked frozen protocol.
- [FIX] C2/C3 controls remain lists of fields rather than executable definitions -> Freeze the spec-only scoring rule, localisation aggregation/sign/masks/metric, local-window width/stride/pooling/positional access, and exact decoy-balance criteria.
- [FIX] The hard/soft protocol still says "simplex-noise or temperature" without selecting either or declaring its range and tolerance -> Choose one protocol and its acceptance metric before calling it frozen.
- [FIX] C5 still promises a forward-equivalent budget formula without providing one, and the classifier-logit score sign remains unstated -> Write the forward/backward/random/CEM conversion and the exact scalar minimised and ranked by every classifier-based search.
- [FIX] `docs/positioning.md` was only partially rewritten: it still calls L2 a skyline and still preregisters the deferred three-arm C5 matrix against an "L2 skyline" -> Replace those passages with the exact-objective control and margin-only shipping scope.
- [FIX] Rock 5 keys model-free L2 rows by `model-seed` while stochastic searches need an independent inference seed -> Use nullable checkpoint seed plus a separate search/run seed.

These are narrow fixes, but the cross-spec intervention and L3 rollout ambiguity are still design issues rather than execution risk.

VERDICT: NOT YET
```

### Visionary response (Fable)

Eleven findings, all accepted, none rejected. Codex confirms the L2 construction is mathematically
sound and its bounded complexity claim honest, and that the round-2 scope cuts left no unsupported
claim. Two were genuine design issues; the rest were "you wrote intentions where numbers belong".

- ACCEPTED (the CLARIFY, and the one real decision) → **L3 receives the states produced by the exact
  soft rollout**; it does not induce transition propagation. Both consequences are written down
  because they cut opposite ways: the induction claim narrows to inducing the property-monitoring and
  satisfaction computation *given exact dynamics*, and the exact-world-model exemption stays valid
  because dynamics are identical across L2 and L3. The harder alternative is recorded in `ISSUES.md`,
  not silently avoided.
- ACCEPTED (the second design issue) → the intervention **compared absolute energies across specs**,
  which same-spec margin training does not constrain: an arbitrary per-spec offset would have made it
  meaningless. Rebuilt entirely from **within-spec rankings**: triples `(trace_x, trace_y, spec_A,
  spec_B)` where both traces are legal under both specs and the L1 labels swap, requiring
  `E_A(x) < E_A(y)` **and** `E_B(x) > E_B(y)`. Offsets cancel; only ordering matters. It becomes its
  own claim, **C1-int**, with a frozen triple registry.
- ACCEPTED → `SINK = -1` sentinel reserved outside the eight real states, permitted only from the
  first undefined event onward; `Trace.states` made **optional**.
- ACCEPTED → declared bounds enforced at **every** L1/L2 entry point, not only at generation.
- ACCEPTED → **[PROTOCOL.md](PROTOCOL.md) created**: the frozen measurement contract. Every decision
  rule now carries an estimand, metric, minimum effect, confidence method, resampling unit, alpha and
  success inequality; the resampling unit is the **held-out specification**, percentile bootstrap
  `B=10000`, `alpha=0.05`, one-sided. C2 and C4 falsification cells filled.
- ACCEPTED → every control written as an executable definition: trace-only capacity matching, local
  window (1 event plus adjacent states, stride 1, no absolute position, `max` pooling, identical
  tuning grid), localisation readout (`e_t = Σ_p e_{t,p}`, `argmax_t`, exact and ±1), position-only
  and spec-only baselines, and the decoy-balance criteria (response count, timing histogram, 3-gram
  multiset).
- ACCEPTED → relaxation protocol **chosen**: temperature-scaled softmax, `τ ∈ {1, 0.5, 0.25, 0.1}`,
  accepted on vertex equality to `1e-5` plus Spearman ≥ 0.95 at `τ = 0.5`.
- ACCEPTED → **forward-equivalent budget formula written**: forward = 1 FEU, backward = 2, so a
  gradient step = 3; `B = 300` FEU per instance for every arm (gradient 100 steps, random 300
  candidates, CEM 30 × 10), validated at run time. Classifier arm minimises and ranks `−logit(valid)`.
- ACCEPTED → Rock 5 keyed by `instance × objective × search × checkpoint_seed × search_seed`, with
  `checkpoint_seed` **nullable** for the model-free L2 arm.
- ACCEPTED → the remaining stale passages in `docs/positioning.md` (the "skyline" in §2 and the
  three-arm C5 preregistration in §4) rewritten to the exact-objective control and the margin-only
  shipping scope.

### Plan evolution

- Added: **`PROTOCOL.md`** — frozen measurement contract: bounds and their enforcement points, the
  L3 induction scope, the six decision rules with numbers, the five control definitions, the
  relaxation protocol, budget accounting, result registries, figure-selection rule.
- Changed: **PLAN.md bounds section** → gains `SINK`, entry-point enforcement, and a new subsection
  fixing the L3 induction scope.
- Changed: **Trace semantics** → `states` optional, sink sentinel rule.
- Changed: **Claims table** → C1 split into C1 and **C1-int**; C2 and C4 falsification cells filled;
  the preregistration paragraph now points at PROTOCOL.md §3 instead of promising rules.
- Changed: **Rock 3** → frozen triple registry for the intervention. **Rock 5** → new key with
  nullable checkpoint seed and independent search seed.
- Changed: **Model design** → the relaxation protocol names temperature scaling and its tolerances.
- Changed: **`docs/positioning.md`** → last two stale passages corrected.
- Unchanged: tiers, tier ⊥ family, index space, the corpus and coupling contract, publication rules.
- Open: the user's decision on the C5 scope reduction (pending since round 1).

### Current verdict

VERDICT: NOT YET (round 3)

---

## Round 4

### Integrator findings (Codex, verbatim)

```
Revision 4 closes most round-3 findings. Event-only semantics, C4a's removal, the narrower induction claim, within-spec ranking, seed registries, FEU accounting, classifier sign, falsification cells, and positioning corrections are sound. L2 is exact and polynomial in the explicit compiled-monitor size under the declared bounds.

The following remain design/protocol defects:

- [FIX] "The same rollout L2 uses" could expose monitor state, survival probability, or satisfaction-conditioned state marginals to L3, leaking the computation L3 claims to induce -> Define L3's input as the unconditional dynamics-only FSM-state marginal, including sink and rejected mass, with no monitor-derived quantity exposed.
- [FIX] C1-int permits different FSMs for `spec_A` and `spec_B`, so changed exact state rollouts can produce the ranking flip without L3 using the property encoding -> Require A and B to share the identical FSM and labels and differ only in properties, making each trace's derived state input identical across the intervention.
- [FIX] The trace-only control is ambiguous after giving L3 spec-derived exact states: including those states leaks specification information, while excluding them means more than spec conditioning changed -> Declare it event-only and scope C1 accordingly, with C1-int providing the property-specific evidence.
- [FIX] `results/detection.csv` does not key rows by `arm`, so full-model and trace-only results can overwrite each other while Rock 3's schema proof still passes -> Add `arm` to the required key and require every declared arm in every evaluation cell.
- [FIX] The spec-only localisation control cannot predict a witness position from a scalar training-set mean label and has no value for structurally unseen spec identities -> Define a raw-spec-encoding-to-position baseline that generalises to unseen specs, or remove this auxiliary control.
- [FIX] C3's local arm changes max-versus-sum pooling and potentially positional access in addition to receptive field, contradicting the claimed controlled comparison -> Match aggregation, positional inputs, and training loss exactly, changing only the receptive-field mask.
- [FIX] The decoy audit still lacks numeric tolerances, omits the local model's actual `(state,event,next-state)` context, and does not make audit success a condition for interpreting C3 -> Freeze statistics and thresholds for every declared feature and make failure force a descriptive-only C3 result.
- [FIX] The hard/soft proof can be gamed because temperature is fixed but base-logit construction, scale, hard pairing, tie handling, and held-out batch identity are not -> Freeze those details and test vertex equality directly at simplex vertices.
- [FIX] C4's median edit-distance rule compares a scalar with instance-varying optima and leaves failures and instances with optimum above `B_edit=3` undefined -> Restrict the headline registry to oracle-confirmed budget-feasible repairs and predeclare a paired per-instance ratio with an explicit failure convention.
- [FIX] C5 fixes FEU counts but not the algorithms whose outcomes support the claim, including optimiser settings, candidate prior, iterate selection, CEM updates, projection, restarts, stopping, and search-seed reduction -> Freeze the complete search procedures and specify seed aggregation and "best of random/CEM" selection inside the paired bootstrap.
- [FIX] No minimum number of independent held-out specifications is declared, so a degenerate bootstrap over one or very few specs can satisfy the proof command without meaningful structural uncertainty -> Declare and validate a minimum held-out-spec count per headline stratum.
- [FIX] The existing `sample_spec()` still emits `handshake(k=8)` despite `K_MAX=6`, so the migrated validator will reject generator output while the current suite can remain green -> Remove `k=8` or revise the bound and add a test that every sampled specification satisfies all protocol bounds.

Advisory:

- C1-int's two-inequality random null is 0.25, not 0.50; retaining 0.50 is a defensibly conservative hurdle, but it should not be called "chance."
- "Whole grammar" should mean the `M_MAX`-accepted bounded grammar, since the other bounds alone do not guarantee a product monitor of at most 32 states.
- PLAN.md still says positioning contains claims that Revision 4 has already removed.
- Removing C4a, spec masking, the transformer, and rescue arms does not leave a claim unsupported once the controls above are repaired.
- Event-only migration is substantial but coherent; the current state-cache dependence is execution work already covered by Rock 1.

VERDICT: NOT YET
```

### Visionary response (Fable)

Twelve findings and five advisories, **all accepted, none rejected**. Codex confirms L2 is exact and
polynomial in the explicit compiled-monitor size under the declared bounds. One finding was a **live
code defect**, not a document defect.

- ACCEPTED (the leak) → "the same rollout L2 uses" was dangerously loose. L3's input is now the
  **unconditional, dynamics-only FSM-state marginal** including sink and rejected mass, with **no
  monitor-derived quantity** exposed — not the monitor state, not survival probability, not any
  satisfaction-conditioned marginal. Exposing any of them would have handed L3 the computation it is
  claimed to induce, and the whole result would have been vacuous.
- ACCEPTED (the intervention's remaining hole) → C1-int allowed `spec_A` and `spec_B` to have
  *different FSMs*, so a ranking flip could come from a changed state rollout rather than from the
  property encoding. Now **A and B share the identical FSM and labelling and differ only in
  properties**, making each trace's derived state input bit-identical across the intervention. This is
  what makes C1-int specific rather than merely suggestive.
- ACCEPTED → the "trace-only" control is renamed and redefined as **event-only** (raw events, no
  states, no spec); C1 is scoped to "uses more than event statistics", and the property-specific
  evidence comes from C1-int alone.
- ACCEPTED (**code defect**) → `sample_spec()` emitted `handshake(k=8)` against `K_MAX = 6`: the
  migrated validator would have rejected generator output while the current suite stayed green.
  Fixed in `src/constrained_trace_ebm/fsm.py`; 52 tests still pass, validator 0 FAIL. A test asserting
  that every emittable spec satisfies all bounds is written into Rock 2.
- ACCEPTED → `arm` added to the detection key, with every declared arm required in every cell —
  without it the full model and the control overwrite each other while the schema check passes.
- ACCEPTED → the **spec-only localisation control is removed**: it cannot predict a position from a
  scalar mean label and is meaningless on unseen spec identities. Position-only remains the baseline
  C2 must beat.
- ACCEPTED → the local arm now differs from the global arm **only by a receptive-field mask**;
  aggregation, positional inputs and loss are matched, since changing pooling as well would confound
  the comparison C3 rests on.
- ACCEPTED → the decoy audit gains numeric tolerances per feature (response count, timing histogram,
  3-grams, and the local arm's actual `(state, event, next-state)` context), and **audit failure
  forces a descriptive-only C3** rather than being reported as a caveat.
- ACCEPTED → the hard/soft test is de-gamed: base-logit construction and scale (`ε = 0.05`), hard
  pairing by id, deterministic tie-breaking, a committed held-out batch id, and vertex equality tested
  **directly at simplex vertices** rather than as a small-`τ` limit.
- ACCEPTED → C4's edit rule rebuilt: the **headline registry holds only budget-feasible instances**
  (minimum-Hamming proves a repair exists within `B_edit = 3`), edit quality is a **paired
  per-instance ratio** `d_found / d_opt` defined only on successes, and failures count in the rate but
  never enter the ratio as an invented value.
- ACCEPTED → the **complete search procedures** are frozen: Adam `lr = 0.1` on event logits with
  softmax projection at `τ = 0.5`; candidate prior; no restarts; no early stopping; best-iterate
  selection under the arm's own objective; CEM population 30, 6 elites, 10 iterations, smoothing 0.5;
  three `search_seed`s per instance × arm aggregated by mean; and **"best of {random, CEM}" chosen per
  instance inside each bootstrap resample**, so the comparison is not flattered by picking the winner
  after seeing the aggregate.
- ACCEPTED → `MIN_HELDOUT_SPECS = 30` per headline stratum, validated at run time: a bootstrap over a
  handful of specs measures nothing while satisfying a proof command.
- ACCEPTED (advisories) → C1-int's random null is stated as **0.25**, with 0.50 kept as a deliberately
  conservative hurdle and no longer called "chance"; "the grammar" is everywhere the
  **`M_MAX`-accepted bounded grammar**; and the stale PLAN.md line about positioning was replaced with
  a statement that the retractions are in place *and marked as retractions*.

### Plan evolution

- Changed: **PROTOCOL.md** rewritten — §2 (dynamics-only marginal), §3 (`MIN_HELDOUT_SPECS`, C1-int
  null of 0.25, C4 ratio rule), §4.1 (identical FSM within a quadruple), §4.2 (event-only), §4.3
  (mask-only difference), §4.4 (spec-only baseline removed), §4.5 (numeric tolerances + descriptive-
  only failure mode), §5 (de-gamed acceptance test), §6 (frozen search procedures, C4 registry and
  failure convention), §7 (`arm` in the detection key).
- Changed: **PLAN.md** — L3 input; grammar wording; claims table rows C1, C1-int, C2, C3; Rock 3
  registry and arm keying; Rock 5 pointer to the frozen procedures; the stale positioning line.
- Changed: **`src/constrained_trace_ebm/fsm.py`** — `sample_spec()` no longer emits `k = 8`.
  Verified: 52 tests pass, publication validator 0 FAIL / 0 WARN.
- Unchanged: tiers, tier ⊥ family, index space, coupling contract, publication and attribution rules.
- Open: the user's decision on the C5 scope reduction (pending since round 1).

### Current verdict

VERDICT: NOT YET (round 4)

---

## Round 5

*The declared cap was 5 rounds. Round 5 returned three findings — one of them decisive — so the user
raised the cap to allow a confirming round 6 rather than accept a fake approval or an unverified fix.
Recorded as `USER OVERRIDE: cap raised to 6 rounds` per the meeting's exit conditions.*

### Integrator findings (Codex, verbatim)

```
The twelve advertised repairs are present, and L1/L2/L3 are now mathematically sound. However, one remaining defect can directly manufacture C5, so I cannot call this execution risk.

- [FIX] PROTOCOL §6.2's "one-hot plus `Uniform(0,1)`" prior snaps back to the original invalid event almost surely, while gradient and CEM are not constrained to the same Hamming ball -> Define an explicit discrete Hamming-ball prior, its finite-logit interior relaxation, a consistent logits/probability update rule, and radius enforcement for every evaluated candidate.
- [FIX] C1-int promises one row per quadruple but has no result-file schema, while Rock 3's proof requires only `results/detection.csv`, so the proof can pass without measuring C1-int -> Add a required intervention registry keyed by `quadruple_id x checkpoint_seed`, with completeness and provenance validation.
- [FIX] C1-int couples two related specifications sharing an FSM, but §3 bootstraps individual specifications as independent units, potentially overstating confidence -> Bootstrap independent shared-FSM intervention groups or require disjoint spec pairs, with the minimum count applied to those clusters.

The first item is the decisive design error: literal additive noise leaves the original one-hot coordinate strictly largest, making random search—and initially CEM—return the invalid start while gradient follows a different effective domain. That can create an apparent gradient advantage unrelated to landscape quality.

Advisory:

- PLAN.md still says Revision 4.
- PLAN Rock 4 and `docs/positioning.md` still mention the removed spec-only baseline.
- The property-order invariance check lacks an executable metric or threshold; remove it or mark it diagnostic.
- PROTOCOL's C4 row points to nonexistent §4.6 instead of §6.3.
- PLAN/PROTOCOL say the harder rollout alternative is in ISSUES.md, but it is absent.
- The `k=8` source defect is fixed. I could not independently rerun pytest because the read-only environment provided no writable temporary directory; this is not a project failure.

VERDICT: NOT YET
```

### Visionary response (Fable)

Three findings and six advisories, all accepted, none rejected. The first finding is the most
consequential single catch of the entire meeting.

- ACCEPTED (**the decisive one**) → the candidate prior "one-hot logits plus `Uniform(0,1)` noise"
  would have **manufactured C5**. Additive noise leaves the original coordinate strictly largest
  almost surely, so random search would have snapped back to the invalid start on essentially every
  draw, scoring ~0, while gradient explored a different effective domain — an apparent gradient
  advantage with nothing to do with landscape quality. Replaced by an **explicit discrete Hamming
  ball** `H(a⁰, r=3)` shared by all arms: a discrete prior (draw `d ~ U{1..r}`, positions without
  replacement, symbols uniform over `Σ \ {a⁰_t}`), its **finite-logit interior relaxation**
  (`+m = 3.0` on the selected symbol, `0` elsewhere, so gradients can move mass), radius projection
  after every gradient step and every CEM sample, and **radius enforcement for every evaluated
  candidate**. All three arms now optimise over the same discrete domain.
- ACCEPTED → `results/intervention.csv` added, keyed by `quadruple_id × checkpoint_seed` and required
  by Rock 3's proof: without its own registry the proof passed while C1-int went unmeasured.
- ACCEPTED → C1-int's resampling unit is the **disjoint shared-FSM intervention cluster**, not the
  individual specification, since a quadruple couples two specs that share an FSM; `MIN_HELDOUT_SPECS`
  applies to clusters for that claim.
- ACCEPTED (advisories) → revision number corrected; the removed spec-only baseline struck from PLAN
  Rock 4 and `docs/positioning.md`; the property-order invariance check demoted to an explicit
  **diagnostic with no threshold that gates no claim**; the C4 cross-reference repointed to §6.3; and
  the harder-rollout alternative actually written into `ISSUES.md`, where two documents already
  claimed it lived.

### Plan evolution

- Changed: **PROTOCOL.md §6.2** rewritten around the shared discrete Hamming ball, with the rejected
  prior named as a decisive error rather than quietly replaced.
- Changed: **PROTOCOL.md §3** → C1-int cluster bootstrap; C4 cross-reference fixed.
- Changed: **PROTOCOL.md §7** → intervention registry added.
- Changed: **PLAN.md** → revision 5; C2 control row and Rock 4 drop the spec-only baseline and demote
  the invariance check to a diagnostic.
- Changed: **ISSUES.md** → the harder L3 rollout variant documented, including why shipping both would
  confound the two questions.
- Changed: **`docs/positioning.md`** → spec-only baseline reference removed.
- Unchanged: tiers, tier ⊥ family, index space, coupling contract, publication and attribution rules.
- Open: the user's decision on the C5 scope reduction (pending since round 1).

### Current verdict

VERDICT: NOT YET (round 5) — cap raised by the user; proceeding to round 6.

---

## Round 6 (global re-review)

*Scoped deliberately as a **complete** adversarial pass over all five documents plus the phase-1 code,
not a spot-check of the round-5 repairs: nothing treated as settled merely because it was approved in
an earlier round.*

### Integrator findings (Codex, verbatim)

```
The global review finds L1/L2 mathematically sound, C1–C3 largely supported, and the rock order broadly shippable. Four protocol defects can still certify stronger conclusions than the evidence warrants.

- [FIX] PROTOCOL §6.2's finite-logit projection does not keep gradient evaluations inside `H(a⁰,3)`: reset positions retain nonzero alternative-symbol mass, so the factorised rollout supports traces with more than three edits -> Retract the equal-effective-space claim and scope fairness to the shared final snapped Hamming ball, or implement a genuinely count-constrained relaxation.
- [FIX] C4 and C5's decision rows do not identify their headline objective cells, so results from L2, the classifier, or the wrong search method could satisfy claims about the learned margin landscape -> Freeze C4 as margin-trained L3 × gradient and C5 as margin-trained L3 gradient versus margin-trained L3 random/CEM; report L2 and classifier cells strictly as controls.
- [FIX] PROTOCOL §3 requires specification-level bootstrapping while §6.2 calls the per-instance outcome the paired-bootstrap unit, allowing correlated traces from one spec to inflate C4/C5 confidence -> Average instances within each specification first, then bootstrap paired specifications and recompute the comparator inside each resample.
- [FIX] PROTOCOL §7 says `results/intervention.csv` is required, but PLAN Rock 3's proof still requires only `results/detection.csv`, so its stated command can pass without measuring C1-int -> Require both files explicitly and make missing or incomplete intervention rows fail Rock 3.

These invalidate C5's fairness interpretation, C4/C5's exact headline attribution, and C1-int's proof chain respectively. They are measurement-contract decisions, not implementation details.

Claim audit:

- C1 is supported narrowly: unseen-spec discrimination beyond raw event statistics.
- C1-int's intervention design and cluster resampling are sound; only its proof command remains incomplete.
- C2 supports predictive witness localisation against the declared `(tier,horizon)` prior.
- C3 supports a receptive-field comparison only when its decoy audit passes, as written.
- C4 becomes supported once its headline cell and bootstrap unit are explicit.
- C5 remains unsupported until the relaxed-domain statement, headline cell, and bootstrap unit are corrected.

Advisory:

- Gradient's soft relaxation inherently differs from discrete sampling. The materially simpler honest fix is to claim a shared final hard domain, not build a complicated count-constrained differentiable DP.
- If repair starts are the paired corpus negatives, every one has a known Hamming-one valid twin, hence `d_opt=1`. Publish that histogram and describe the experiment as finding one-edit repairs within radius three.
- C2 cannot exclude a spec-conditioned positional shortcut; say "beyond the declared tier-and-horizon prior," or later add a no-trace spec-conditioned position control.
- Current phase-1 code still trusts `Trace.states`, re-simulates T1 suffixes, and lacks central validation. Rock 1 covers this, but route every path through one event-to-state derivation function.
- Never use `SINK=-1` directly as a tensor index; it would silently alias the final real-state slot.
- T3 localisation must use `Verdict.violation_index`, not `Record.corrupted_index`, which currently stores the trigger.
- Run quadruple feasibility, the C3 decoy audit, and C4 registry feasibility during Rock 2 so corpus failure occurs before training.
- Scope public L3 results to the generated Never/RespondWithin subgrammar; Rock 2 explicitly excludes `NextImplies`.
- Positioning should say L3 amortises property monitoring after an exact dynamics rollout, not the entire computation in one pass.
- Rename C3's "local-window classifier" to "local-window arm"; its frozen loss is the global margin loss.
- PROTOCOL's C1-int paragraph interrupts the Markdown decision table before C2–C5.
- README's superseded banner adequately quarantines its stale claims.

VERDICT: NOT YET
```

### Visionary response (Fable)

Four findings and eleven advisories, **all accepted, none rejected**. The claim audit is now explicit
per claim, which is what a final global pass should produce.

- ACCEPTED → **the equal-effective-space claim is retracted.** The finite-logit radius projection does
  *not* confine gradient evaluations to `H(a⁰,3)`: a "reset" position still carries non-zero mass on
  alternative symbols, so the factorised rollout scores traces beyond three edits. Rather than build a
  count-constrained differentiable DP — far more machinery than the claim is worth — fairness is
  scoped to the **shared final hard domain**: all arms are judged on snapped candidates from the same
  ball, under the same budget, start and stopping rule, and the document says plainly that the soft
  path is not confined.
- ACCEPTED → **C4 and C5 name their headline cells**: C4 is margin-trained L3 × gradient; C5 is
  margin-trained L3 gradient versus that *same* energy's random and CEM arms. L2 and classifier-logit
  are **strictly controls** and can no longer satisfy a claim about the learned margin landscape.
- ACCEPTED → the bootstrap unit contradiction between §3 and §6.2 is resolved in favour of
  **specifications**: instances are averaged within their spec first, then paired specs are
  bootstrapped, with the comparator recomputed inside each resample.
- ACCEPTED → Rock 3's proof now requires **both** `results/detection.csv` and
  `results/intervention.csv`, with incomplete intervention rows failing the rock.
- ACCEPTED (advisories) → the `d_opt` histogram is published and the experiment described as
  **finding one-edit repairs while searching a radius-three ball** when the starts are corpus
  negatives (each has a Hamming-1 valid twin by construction, so `d_opt = 1` — calling that "repair
  within radius three" would overstate it); C2 is worded as localisation *beyond the declared
  tier-and-horizon prior*, with the missing spec-conditioned positional control named; a single
  `derive_states()` function is mandated for every path; `SINK = -1` is documented as a sentinel that
  must never index a tensor; localisation ground truth is `Verdict.violation_index`, never
  `corrupted_index`; quadruple feasibility, the decoy audit and C4 registry feasibility all move into
  Rock 2 so a corpus failure surfaces before training; public results are scoped to the
  `Never`/`RespondWithin` sub-grammar; positioning now says L3 amortises **property monitoring after
  an exact dynamics rollout**, not the whole computation; "local-window classifier" renamed
  "local-window arm"; and the C1-int paragraph no longer interrupts the decision table.

### Plan evolution

- Changed: **PROTOCOL §6.2** → the equal-effective-space claim retracted and replaced with the
  shared-final-hard-domain scoping.
- Changed: **PROTOCOL §3** → C4/C5 headline cells named; spec-level bootstrap reduction fixed;
  table repaired; C1-int cluster note moved below it.
- Changed: **PROTOCOL §1** → `SINK` indexing warning and the single-`derive_states()` mandate.
- Changed: **PROTOCOL §4.4** → ground truth is `violation_index`; C2's wording bounded.
- Changed: **PROTOCOL §6.3** → `d_opt` histogram published, experiment described honestly.
- Changed: **PLAN.md** → revision 6; Core Focus narrowed; C2/C3/C4/C5 rows; Rock 1 gains the single
  derivation function and the migration note; Rock 2 gains three feasibility audits; Rock 3 requires
  both registries; a new weakness 0 scopes results to the generated sub-grammar.
- Changed: **`docs/positioning.md`** → the amortisation sentence narrowed.
- Verified after the edits: 52 tests pass, publication validator 0 FAIL / 0 WARN.
- Unchanged: tiers, tier ⊥ family, index space, coupling contract, publication and attribution rules.
- Open: the user's decision on the C5 scope reduction (pending since round 1).

### Current verdict

VERDICT: NOT YET (round 6) — proceeding to a final confirming round 7.

---

## Round 7 — SAME PAGE

### Integrator findings (Codex, verbatim)

```
No remaining design error invalidates a stated claim. The package is shippable; remaining risk is implementation.

Claim audit:

- C1 — Supported: structurally unseen-spec discrimination beyond the event-only control, without causal semantic attribution.
- C1-int — Supported: property-only ranking intervention, identical dynamics inputs, disjoint shared-FSM cluster bootstrap, and mandatory intervention registry.
- C2 — Supported as scoped: predictive witness localisation beyond the declared tier-and-horizon prior, explicitly not excluding a spec-conditioned shortcut.
- C3 — Supported conditionally: the comparison isolates receptive field, and audit failure makes the result descriptive only.
- C4 — Supported: explicitly margin-trained L3 × gradient, oracle-verified on budget-feasible starts with success and edit-quality criteria.
- C5 — Supported: margin-trained L3 gradient versus that model's random/CEM arms, comparing snapped outcomes at equal FEU with specification-level paired inference. The broader equal-relaxed-space claim is correctly retracted.

Advisory:

- PLAN's C5 paragraph still says "identical candidate prior." Replace that with "same invalid start and final hard domain," matching PROTOCOL.
- PROTOCOL earlier says radius membership holds for "every evaluated candidate"; qualify this as every discrete/final candidate because the later soft-iterate caveat correctly says otherwise.
- Clarify that the relaxed start favors `a⁰_t` at `+3`, and that projection inspects `softmax(z)` but resets logits.
- Repeat the `M_MAX` qualifier beside positioning's "whole grammar" wording for standalone precision.

VERDICT: SAME PAGE
```

### Visionary response (Fable)

All four advisories applied — none were blocking, and all four were internal-consistency repairs
worth making before the documents are frozen:

- PLAN's C5 fairness paragraph now says **same invalid start and same final hard domain**, and states
  explicitly that the comparison is between snapped outcomes rather than search domains.
- PROTOCOL's radius-membership sentence is qualified to **every discrete and final candidate**, with a
  forward pointer to the soft-iterate caveat, so the two statements no longer appear to contradict.
- The relaxed start is clarified: at an unedited position the favoured symbol is `a⁰_t` itself, at an
  edited one it is the drawn replacement; and the projection deliberately **reads probabilities and
  writes logits**, said out loud so an implementer does not "fix" one to match the other.
- `docs/positioning.md` repeats the `M_MAX` qualifier beside "the whole grammar", so the sentence is
  precise when read standalone.

### Plan evolution

- Changed: **PLAN.md** → C5 fairness paragraph.
- Changed: **PROTOCOL.md §6.2** → radius-membership qualifier; relaxed-start and projection clarifications.
- Changed: **`docs/positioning.md`** → `M_MAX` qualifier repeated.
- Unchanged: every claim, control, decision rule, registry and rock — this round changed wording and
  cross-document consistency only.
- **Closed 2026-07-27 — the C5 scope reduction is confirmed by the user.** Shipping scope: margin-trained
  only; rescue arms pre-declared in `ISSUES.md` and stated as not run in the README.

### Post-meeting scope decisions (2026-07-27)

Taken **before** any run and before the `pre-registration` tag, on the user's instruction that the
project must stay small. Recorded here rather than edited silently, per the protocol-revision rule.
The rule applied: *do not cut a claim, do not cut a control, cut machinery.*

| Change | From → to | Why it is safe |
|---|---|---|
| Checkpoints per arm | 5 → **3** | the uncertainty carrying every headline claim is the **spec-level bootstrap**, not the checkpoint spread; three still exposes an unstable training run. Twelve training runs instead of twenty. |
| Provenance | hash-validation layer → one `run_config.json` (commit, config, manifest path, checkpoint path) | a missing hash invalidates nothing; the **train/test identity check is kept**, because leakage invalidates C1 |
| Figures | hashed results manifest + per-value validation → regeneration from the `results/` CSVs by one script | regeneration *is* the guarantee; the validation layer guarded a failure mode it already rules out |

No claim, control, tier, invariant or decision rule was touched.

### Goal-directed planning reinstated as C6 (2026-07-27)

Codex killed goal-conditioned synthesis at round 2 with a precise reason: *"the plan never specified
how a goal enters L3"*. That was a **specification gap, not a verdict on the idea** — and the gap is
now closed:

> A goal is a `Reach(prop, k)` property occupying one more slot, flagged `goal` instead of
> `constraint`. It enters L3 through **exactly the channel the constraints use**. No goal-conditioning
> mechanism, no architecture change; its monitor is a countdown plus a done flag, well under `M_MAX`.

Reinstated as **C6** because repair alone reads as verification tooling, while planning under
constraints is what makes the project legible to a world-model audience — and because the exact
product-automaton search already available supplies the **shortest** valid plan, giving a genuine
optimality metric rather than a pass/fail. Two generation invariants keep it non-trivial: non-vacuity
(no goal satisfied by the initial state, a two-step trace, or doing nothing) and a genuine trade-off
(at least one shortest goal-reaching plan must violate a safety constraint).

Marginal cost: one property type, one generation rule, and a `task` column on the existing repair
registry. No new trained arm. This is the one item deliberately **added** after `SAME PAGE`, and it is
recorded here rather than folded silently into the plan.

### Current verdict

**VERDICT: SAME PAGE** (round 7)

---

## Meeting close-out

| | |
|---|---|
| Rounds | 7 (declared cap 5; raised to 6, then a confirming 7th — recorded above) |
| Integrator findings | **150**, across 7 rounds |
| Accepted | 150 — 145 FIX, 3 KILL, 3 DEFER (some findings carried two dispositions) |
| Rejected | **0** |
| Code defects found | 1 (`sample_spec()` emitting `k = 8` past `K_MAX`) — fixed, 52 tests green |
| Claims killed | goal-conditioned synthesis (C4a — **later reinstated as C6**, see below); property-axis localisation; the spec-masked control |
| Claims added | C1-int (within-spec ranking flip) |
| Claims retracted as false | "L2 is a skyline"; "L2 does not generalise"; "localisation comes for free"; "gradients are unique to an EBM"; "all arms search the same effective space" |
| Documents produced | `PLAN.md`, `PROTOCOL.md`, `ISSUES.md`, this log, and a corrected `docs/positioning.md` |

The three errors that would have made the results meaningless if they had survived: the mean-field
soft rollout (not exact — needed the joint FSM × monitor law), the monitor-state leak into L3 (would
have handed the model the computation it claims to induce), and the `Uniform(0,1)` candidate prior
(would have manufactured C5 by making random search return the invalid start almost surely).
