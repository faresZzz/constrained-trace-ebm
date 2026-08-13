# Cycle 2 — R-c results: channel permutation on the detection registry

Companion to [`attribution-prereg.md`](attribution-prereg.md), which was committed at `aeb7fce`
**before any number below existed**. That file is not edited; this one records what the experiment
returned. Rock 3 remains closed at `0522a91` and none of its verdicts move.

Artefacts: `results/channel_ablation.json`, `results/channel_ablation.csv` (5460 rows = 4 arms ×
455 cells × 3 seeds). Wall time **52.9 s**.

## The control that makes the comparison mean anything

The `identity` arm — donor = self on both channels — reproduces `results/detection.csv`'s global rows
**exactly**: **4095 values compared, maximum absolute difference `0.0`**, and its median FSM-macro
AUROC equals the published C1 point estimate `0.7873480902777777` **bit for bit**. Any difference
under a real permutation is therefore caused by the permutation and by nothing else. The three
per-horizon derangements were verified to be permutations with no fixed point (1879 + 2690 + 2711 =
7280 pairs).

## The pre-registered reading: `partial`

Median FSM-macro AUROC over the three checkpoints, bands frozen in advance at **survives ≥ 0.75**
(C1's own floor) and **collapses ≤ 0.544759** (the event-only control's published upper bound):

| Arm | per-seed | median | verdict |
|---|---|---:|---|
| `identity` | 0.801440 / 0.787348 / 0.771785 | **0.787348** | survives |
| `dynamics` permuted | 0.654850 / 0.653284 / 0.644853 | **0.653284** | **partial** |
| `property` permuted | 0.659049 / 0.662616 / 0.640676 | **0.659049** | **partial** |
| `both` permuted | 0.643226 / 0.659690 / 0.639909 | **0.643226** | **partial** |

No arm crossed either band. By the pre-registered rule the reading is **`partial`**, published as
such. **No branch of the reading rule fired**, including the one that would have opened or closed
R-d cleanly.

Scrambling *either* channel costs about the same (≈ 0.13 AUROC), and scrambling *both* costs barely
more than scrambling one. Measured as a fraction of the identity arm's margin over 0.5: `dynamics`
retains **53.3 %**, `property` **55.4 %**, `both` **49.8 %**. For scale, the separately **trained**
event-only model retains **13.7 %** — but that is a different network, not a permutation, and the two
are not interchangeable.

## Why it came out partial — a post-hoc per-tier breakdown

**This section is exploratory.** It was not pre-registered, it carries no threshold, and it decides
nothing. It is reported because it explains the `partial` and because every effect in it is
**consistent in sign across all three checkpoints** — the paired per-seed differences never change
sign in any cell of the table below.

| Tier | what it tests | `identity` | `dynamics` permuted | `property` permuted |
|---|---|---:|---:|---:|
| **T1** | table lookup — an undefined event | **0.9001** | **0.6579** (−0.242) | 0.7220 (−0.178) |
| **T2** | reachability to a forbidden state | 0.7679 | 0.6578 (−0.110) | 0.6533 (−0.129) |
| **T3** | a missed bounded-response deadline | 0.5972 | **0.6400 (+0.043)** | **0.5439 (−0.053)** |

The overall median is partial because **the three tiers depend on opposite channels, and the
macro-average cancels them**:

- **T1 leans on the dynamics channel.** Scrambling it costs 0.242 — by far the largest single effect
  in the experiment. That is what T1 *is*: an event undefined from the current state, a fact about
  the transition table.
- **T3 leans on the property channel, and only on it.** Scrambling the property channel drops T3 to
  **0.5439**, marginally *below* the frozen collapse band of 0.544759 — on this tier alone, the model
  falls to the event-only control's level. Scrambling the **dynamics** channel instead *raises* T3, by
  +0.032 / +0.049 / +0.053 across the three seeds. The true dynamics channel is not merely unhelpful
  for the tier that requires temporal reasoning; it is mildly **misleading**.
- **T2 sits between them**, losing roughly equally to either.

So the model does use the specification channel, and it uses it where the tier design says it must.
That is consistent with the Rock 3 property ablation, which found the channel **read but unaligned**
on the C1-int quadruples: read, yes — the T3 column shows it — but not in the trace-specific way the
intervention requires.

## A hypothesis about this experiment's own design, raised and refuted

Before reading the numbers, one confound was suspected: the pre-registration hands a row's **negative**
member the donor's **negative** marginal. A T1 negative reaches the **sink**, so its marginal carries
a signature its positive twin lacks — the donor's marginal could therefore have carried the *label*,
and the permuted arms would have been measuring that rather than the trace.

**Refuted by the data.** If the donor marginal carried the label, T1 — where the sink signature is
strongest — would retain the *most* under dynamics permutation. It retains the **least**: 39.5 %
against 58.9 % for T2 and 144.1 % for T3. The design holds.

## Two limits, and one defect in the pre-registration itself

1. **The per-tier table is post-hoc.** The pre-registered statistic is the overall median and the
   pre-registered reading is `partial`. Nothing in the tier breakdown may be quoted as a
   pre-registered result.
2. **`both` at 0.643 exceeds the trained event-only model's 0.539**, and that gap is not explained
   here. The pre-registration flagged the shape of this observation in advance and named the first
   hypothesis to rule out — a defect in the permutation machinery — which the bit-identical identity
   control argues against. The remaining candidates (the global arm's trace pathway is simply
   stronger; residual signal in in-distribution donor tensors) are **not** distinguished by this
   experiment.
3. **The reading rule as written contains an unreachable branch, and that is an error in the
   pre-registration, not in the implementation.** `corpus-artefact`'s condition (`dynamics`,
   `property` **and** `both` all survive) is a strict subset of `not-a-dynamics-scorer`'s (`dynamics`
   survives), so under the listed first-match order it can never be reported. The rule was **not**
   reordered after the fact; the implementation follows it literally and records every independently
   satisfied condition in a `reading_branches_matched` field, so a shadowed match would still be
   visible. In this run only `partial` matched, so nothing was shadowed and the outcome is unaffected.
   Any future use of this rule should evaluate `corpus-artefact` **before** `not-a-dynamics-scorer`;
   that correction is declared here rather than applied retroactively.

## Gate for R-d

The pre-registration states that R-d runs **unless R-c confirms the dynamics shortcut**. It did not:
the reading is `partial`, and `dynamics` neither collapsed nor survived. **The gate therefore opens
by the literal rule**, with the caveat that the input to the gate is not the clean branch the rule
anticipated.

---

# R-c/bis — C1-int ventilated by tier: declaration, written before looking

Committed before the measurement so that "written first" is verifiable in git rather than asserted.
**Exploratory and post-hoc**, exactly like the C1 tier breakdown above: no threshold, no
pre-registered status, and it decides no claim. It is run because R-c showed that C1's macro-average
cancelled tiers with opposite mechanisms, and **C1-int is a macro-average over the same tiers whose
composition nobody has looked at.**

## Why this could matter, stated before the numbers

In a C1-int quadruple, `PROTOCOL.md` §4.1 guarantees — and Rock 3 verified 30/30 — that the
**dynamics channel is bit-identical between spec A and spec B**. Whatever the model computes from it
therefore contributes **identically** to `E_A` and `E_B`. Only the property channel can move the
*difference*, so a ranking can invert only if the property channel outweighs the dynamics-driven part
of the ordering.

R-c measured exactly that balance, per tier: on **T1** the ordering is dominated by dynamics
(scrambling it costs 0.242); on **T3** it is driven by the property (scrambling it drops T3 below the
frozen collapse band). So *where the registry sits* decides whether a flip was ever mechanically
available.

## How the tier is derived — the registry does not store one

`InterventionQuadruple` carries no tier field. Each quadruple has **two** violating
`(spec, trace)` combinations, `(A, y)` and `(B, x)`; each is classified from `oracle.check`'s
`Verdict.violated`:

| `violated` | tier |
|---|---|
| `"transition"` — an undefined event, the run reaches the sink | **T1** |
| the id of a `Never` property | **T2** |
| the id of a `RespondWithin` property | **T3** |
| the id of a `Reach` property | goal, reported separately |

## Reading rule

- **Registry dominated by T1/T2** → C1-int asks for the property channel on tiers whose ordering
  scores from the dynamics, which is **bit-identical between A and B by construction**. The ≈ 0 flip
  rate is then **structurally forced**; neither the budget nor the loss is its cause, and **R-d would
  say nothing**. → To be written as a **design defect of the control, not a failure of the model**:
  *a control that cannot succeed by construction is information about the control.*
- **Registry T3-heavy, or a non-trivial flip rate on T3 alone** → the failure is real on the tier
  where the channel is actually used, and **R-d becomes interesting, restricted to T3** and therefore
  far cheaper.
- **Mixed composition with no per-tier signal** → published as is; R-d keeps its original shape.

## What is reported

Composition of the 30 quadruples by tier; flip rate per tier; and both marginals — `P(rank_a_ok)`
and `P(rank_b_ok)` — per tier.

## Result: the registry is 30/30 **T2**, and that is forced, not incidental

Measured:

| | T1 | **T2** | T3 | goal |
|---|---:|---:|---:|---:|
| violation tier of `(A, y)` | 0 | **30** | 0 | 0 |
| violation tier of `(B, x)` | 0 | **30** | 0 | 0 |

Both sides of all thirty quadruples violate a `Never`. Per-tier flip rate and marginals are therefore
degenerate — there is exactly one cell:

| tier | rows | roots | flip rate | `P(rank_a_ok)` | `P(rank_b_ok)` |
|---|---:|---:|---:|---:|---:|
| **T2** | 90 | 30 | **0.0778** | 0.4889 | 0.5222 |

**This composition is not a property of this registry — it is a theorem about §4.1's construction.**
A and B share the FSM, the labelling, every `RespondWithin` (deadlines and roles) and the `Reach`,
and differ in exactly one `Never`. Suppose `y` is invalid under A and valid under B. Then:

- `y` cannot violate a **transition** (T1): that depends only on the FSM, which is identical, so `y`
  would be invalid under B too;
- `y` cannot violate a **`RespondWithin`** (T3): those are bit-identical, so again `y` would be
  invalid under B;
- `y` cannot violate the **`Reach`** goal: identical as well.

So `y`'s only violation under A is `Never(P_A)`, and symmetrically for `x` under B. **Any registry
satisfying §4.1 is 100 % T2. It cannot contain a T1 or a T3 quadruple.** The measurement confirms the
proof 30/30 rather than discovering it.

### The reading: a design limit of the control, not a failure of the model

The declared rule's first branch fires. Stated precisely, because the blunt version overstates it:

**C1-int is structurally confined to the `Never` tier, and is blind to T3 — the tier where the
specification channel demonstrably drives the ordering.** R-c measured that dominance directly:
on T3 the property channel is the *only* thing that helps (scrambling it drops T3 below the frozen
collapse band; scrambling the dynamics *raises* it), whereas on T2 the two channels contribute
comparably (−0.129 against −0.110). The intervention therefore probes the middle tier and can never
reach the best one.

Why this suppresses the flip, mechanically. Write the within-spec gap as

```
E_A(x) − E_A(y) = D(x, y) + P_A(x, y)
E_B(x) − E_B(y) = D(x, y) + P_B(x, y)
```

`D` is the dynamics-driven part and is **the same term on both lines**, because §4.1 makes the
dynamics inputs bit-identical between A and B (verified 30/30). A flip needs `P_A` and `P_B` to
**straddle** `−D`: the property channel's *differential* between two `Never`s must outweigh the
common dynamics-driven gap. On the one tier C1-int can occupy, `D` is large.

**What this does and does not license.** It does **not** say the control cannot succeed — a flip is
mechanically available on T2, and 7 of 90 rows achieved one. It says the control **can only ever
probe one of the three tiers, and not the one where the channel matters most**, so a near-zero flip
rate is weaker evidence about the model than it appears. *A control confined by construction is
information about the control.*

**Consequence for R-d, and it is decisive.** R-d would train longer on the same objective over the
same corpus. It would not change **which tier C1-int probes** — that is fixed by §4.1's construction
and is independent of the training budget. The variant the reading rule offered as the cheap
alternative, "R-d restricted to T3", is **impossible**: C1-int has no T3 rows and cannot have any.

**The constructive successor, named but not built.** A T3-capable intervention would hold everything
identical and vary exactly one **`RespondWithin`** — its deadline `k`, say — instead of one `Never`.
That would probe the tier where R-c shows the channel actually carries the ordering. It requires a
new held-out cohort and its own pre-registration, and is **out of scope here**.

---

# Candidate 4 — the objective does not contain what C1-int measures

Declared in [`attribution-prereg.md`](attribution-prereg.md) §3 and written out here. It needs no
run. **It is the most explanatory of the four candidates; it is not established.** `PROTOCOL.md` §3
still forbids asserting a cause, and nothing below is quoted as a measured result.

## The analytic half

The frozen loss is

```
L = mean_pairs[ max(0, m + E_pos − E_neg) ] + α · mean_pairs[ E_pos² + E_neg² ]
```

and **every training pair lives inside a single specification** — both members share `spec_id`.

1. **The hinge's gradient vanishes at the margin.** Once `E_neg − E_pos ≥ m` the term is exactly
   zero and so is its derivative. Measured in **R3.2b**: the gap converges *to* `m`. The fixed point
   of the loss **is** the margin, so learning pressure stops the moment a pair is ordered by `m` —
   it never pushes toward *how* that ordering was obtained.
2. **The regulariser is specification-blind.** `α(E_pos² + E_neg²)` only shrinks magnitudes. It
   carries no information about which specification was presented.

**No term of the declared objective has a gradient that depends on comparing the same trace under two
specifications.** The objective is fully satisfied by any function ordering each `(spec, pair)`
correctly by `m` — including one that orders from the dynamics alone, which R-c shows is largely what
happens on T1 and T2.

C1-int requires the opposite: `E_A(x) − E_A(y)` and `E_B(x) − E_B(y)` must carry **opposite signs** —
a **specification-conditional** ordering the loss never asks for.

## The empirical half — measured, and the first count was wrong

| Measure | Value |
|---|---:|
| distinct unordered trace pairs in `fit` | **228,120** |
| pairs whose orientation **swaps** between two specifications (any root) | **715** |
| pairs whose orientation swaps between two specifications of the **same `fsm_hash`** — the exact C1-int structure | **12** |

**A first count said 545 and was wrong, and the discrepancy is part of the argument.** Counting at
the level of an individual **trace** — "does this trace carry opposite labels under two specs of one
root?" — gives 545. But that is not the C1-int structure. C1-int is about a **pair** `{x, y}` whose
*roles* swap: `x` valid and `y` invalid under A, the reverse under B. A single trace flipping label
between two specs happens whenever the two specs disagree about it at all; a **pair** flipping
*orientation* requires them to disagree about both members in opposite directions. Counted correctly:
**12 out of 228,120**, i.e. **0.005 %**, about **one in 19,000**.

So the contrast is **negligible, not absent** — and even on those 12, the loss still rewards no
inversion, because it only ever compares the two members of one pair inside one specification.

## The bounded conclusion

**Learning pressure toward a specification-conditional ordering is near-absent from the objective and
near-absent from the data.** If that is the cause, C1-int does not measure a failure of learning; it
measures **an objective that does not contain the thing being tested**.

This is marked as **the most explanatory candidate, not as established**. What would refute it is
already declared: if C1-int rose markedly under a much larger budget, the candidate is wrong. What
would corroborate it is a loss with a term comparing one trace across two specifications — a design
change, not a fix, and outside this cycle.

## Second instance of an argument the repository already carried

[`positioning.md`](positioning.md) §4, on C5: *"A margin loss trains the energy to **discriminate**,
not to **be descendable**."* The second instance has the same shape on another axis:

> **A margin loss trains the energy to discriminate *within* a specification, not to be *conditional
> on* the specification.**

Both times the fixed point of the objective does not contain the property being claimed — once
*descendability*, once *conditionality*. Arriving twice independently is a reason to treat it as a
property of the margin loss rather than an excuse for this particular failure.
