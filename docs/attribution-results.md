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
