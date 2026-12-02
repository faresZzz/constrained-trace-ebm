# CTE, milestone 2: report

27 November 2026 · Farès Zaghouane. Milestone 2, "descend", under the protocol of 24 November
(`PROTOCOLE_JALON_2_2026-11-24.md`, decisions D10 to D20) and its dated journal (`JOURNAL.md`), which takes
precedence for every frozen setting. The only citable result is the read of the new sealed set, done once on
27/11 (`results/jalon2/step6/sealed/analysis.json`; lock `results/jalon2/step6/sealed_lock.json`). Every headline
number is the mean over the three seeds per trace, then over the traces of a machine, then over machines; a
machine's score far from the valid set is the equal-weight mean of the distances d = 2 to 5 it has (D16). Brackets
give the 95 % interval of a bootstrap over machines (2 000 draws, seed 0, the R1 precedent); comparisons between
arms are paired on the same draws. Dev numbers are reported apart (section 7): the retained arm was chosen on dev.

## In short

- **The milestone 2 gate is passed on the sealed set.** On 10 023 faulty traces of 60 machines drawn on 24/11 and
  never seen, the energy learned at milestone 1 (A0, M3-S as it is, 10 377 parameters) is descended by solver D to an
  optimal repair far from the valid set (d = 2 to 5) on 35.1 % of the traces [32.7, 37.6], where a perfect judge gets
  0 by theorem. Its repair follows the rule: under a rule with the trigger swapped it repairs both versions optimally
  26.2 % of the time [23.1, 29.6], with the response swapped 30.0 % [26.1, 34.3], where a rule-blind solver gets 0 by
  theorem. Sentence allowed by the protocol: "the learned energy is descended beyond one gesture on rules and
  machines never seen, and its repair depends on the rule".
- **The rule does the work.** The same network with the rule hidden reaches 8.2 % [6.8, 9.6]; A0 is 26.9 points above
  it [24.8, 29.2].
- **Far from the ceiling, and below a hand-written energy.** The exact energy reaches 100 % with the same solver; A0
  is 64.9 points under it [62.4, 67.3]. E_conf, written by hand from the automaton, reaches 80.5 % [78.2, 82.8]; A0 is
  45.4 points under it [42.5, 48.2]. Success falls fast with d: 100 % at d = 1, then 64 %, 36 %, 22 % and 12 % at d = 5.
- **H4, training for repair.** On 60 machines, training on one-gesture neighbours (A1, 40.7 %) or on soft traces
  (A3, 43.3 %) descends further than A0: +5.7 points [4.0, 7.2] and +8.3 points [5.5, 11.0]. The 19 dev machines
  could not separate them, so the tie rule written before the dev read kept A0, and the gate reads A0 as declared.
  Labels taken on the solver's path (A2, A2-ladder) do worse than A1, against hypothesis B. Every arm drops from
  d = 2, as statement 6 predicts for an energy trained as a judge.
- **The cost of A3.** The arm that descends furthest reads the rule worst: its J_rep is the lowest (19.1 / 21.9 %),
  and on dev it lost part of milestone 1's delay reading (0.67-0.75 against 0.96-1.0).
- **Negative result kept: no learned energy guides the gradient solver.** Solver B (one gradient read on a soft
  trace) repairs 0.2 to 0.6 % of the traces with any learned energy, chance being 0.1 %, while the exact -log P
  repairs 100 % with the same code. The learned energies rank real traces, not soft ones.
- **H5 holds.** The rate of dead ends of an energy along the exact repair path, measured on half of the traces,
  predicts its success on the other half (Spearman rho -0.76 [-0.79, -0.72]) far better than its detection quality
  (-0.11) and a little better than the distance d itself (-0.69). The difference to d is small: +0.067 [0.027, 0.102].
- **What it is worth.** A structural result on a synthetic, easy bench: a small generic network trained only to judge
  traces under a rule gives an energy that a greedy solver can follow for several gestures on unseen machines and
  rules, guided by the rule. It is not yet a good repair energy: the hand-written E_conf, which uses the automaton,
  does twice as well.

**The two counts.** 12 points found (section 8, one of them a negative result; section 6 holds a second negative
result). 5 still open, each with its reason; 7 settled.

## 1. The question and the gate

Milestone 1 showed that M3-S reads a deadline rule: it judges a trace right and flips its verdict at the right
delay. A judge is not a guide. The theory of the protocol (part A, statements 4 and 6) makes it exact: a perfect
judge of complete traces gives every faulty neighbour the same value, so a solver that follows it repairs a trace
at one gesture from the valid set and nothing beyond. Labels "valid / faulty", those of milestone 1, admit a
perfect fit that repairs nothing beyond one gesture. Whether M3-S does better is a bet on generalisation.

Solver D changes, at each round, the one gesture whose replacement the energy ranks lowest, and stops on a valley
(no neighbour lower) or when the trace is valid; the exact judge certifies the trace returned. Starting at distance d
from the valid set, D succeeds optimally if it returns a valid trace in exactly d rounds. Statement 1 makes the
rounds exact: D succeeds optimally if and only if every one of its first d rounds is useful.

The gate (D12, P6 levels, solver D, sealed set):

- **G1, descend further than a judge**: optimal success, d = 2 to 5, lower bound above 0, the proven level of a
  perfect judge (statement 4); chance is lower still (statement 3).
- **G2, repair by the rule**: J_rep, the share of frozen pairs (a trace, and the same trace under the rule with its
  trigger, or its response, swapped) repaired optimally under both rules, lower bound above 0, the proven level of a
  rule-blind solver (statement 5). Required because the pairs cover 57 (trigger) and 59 (response) of the 60
  machines, above half (D15).

These bars are low on purpose, as in R1: passing them says the energy is neither a flat judge nor blind to the rule,
not that it is good. The figure quoted is the measure, beside the ceiling (1) and the hand-written energy.

## 2. The citable result (sealed set, read once)

The sealed set (D10, D17, D18): 60 machines kept by a new call of the milestone 1 generator, seed 20261126 written
to the journal before the draw; none identical or near (descriptor distance at least 0.285, d_near 0.269) to the 180
machines of milestone 1. Its repair registry has 10 023 faulty traces (machines per d = 1..5: 60, 60, 60, 56, 49).
Before the lock was touched, the registry was rebuilt and its fingerprint matched the freeze of step 2. A0 was
declared first; then each (arm, seed) was read once, 19 reads in all; no further read is possible. Statement 1 at
budget d agrees with the solver on 100 % of the rows of the 18 checkpoints (seeded control).

| Measure (A0, solver D) | A0 | Ceiling (exact d_S) | Cheat, proven level |
| --- | --- | --- | --- |
| G1: optimal success, d = 2..5 | 0.351 [0.327, 0.376] | 1.000 | judge 0.000; chance 0.001 |
| G2: J_rep, trigger swapped | 0.262 [0.231, 0.296] (57 machines) | 1 | rule-blind 0 |
| G2: J_rep, response swapped | 0.300 [0.261, 0.343] (59 machines) | 1 | rule-blind 0 |

Both clauses pass. Beside the gate:

| Comparison | Value |
| --- | --- |
| Gap to the ceiling, 1 - A0 | 0.649 [0.624, 0.673] |
| A0 minus E_conf (hand-written, 0.805 [0.782, 0.828]) | -0.454 [-0.482, -0.425] |
| A0 minus the rule-blind control (0.082 [0.068, 0.096]) | +0.269 [0.248, 0.292] |
| E_beta at beta = 6 (hand-written soft judge), solver D | 1.000 |
| A0 by d = 1, 2, 3, 4, 5 | 1.000, 0.642, 0.357, 0.221, 0.117 |
| A0 success at budget T (any length), d = 2..5 | 0.762 [0.727, 0.795] |

The rule-blind control is milestone 1's `m3s_blind` as it is (D19: A0 trains nothing, so "A0's recipe with the rule
masked" is that model). Its J_rep is 0 on every pair and seed, as statement 5 proves, and its 8.2 % is what the
machine alone, without the rule, already gives.

## 3. H4: what training for repair changes

Four ways to retrain M3-S on fit only, three seeds each, starting from M3-S of the same seed. A1: margins between a
valid trace and its faulty one-gesture neighbours. A2: run solver D on fit, and at every live round that ends badly
add a margin between a useful neighbour and the chosen one. A2-ladder (D20, added before any dev read): the label is
the whole exact repair path from the current trace. A3: regression of the energy of soft traces towards the exact
-log P. Step counts were fixed on fit (journal 26/11: A1 20 000 steps; A2, A2-ladder and A3 6 000 steps, longer
training wore their descent down even on their own training machines).

Sealed set, solver D, d = 2..5, and the two J_rep:

| Arm | G1 | J_rep trigger | J_rep response | Seeds one by one |
| --- | --- | --- | --- | --- |
| A0, M3-S as it is | 0.351 [0.327, 0.376] | 0.262 | 0.300 | 0.390 / 0.317 / 0.345 |
| A1, one-gesture neighbours | 0.407 [0.385, 0.430] | 0.212 | 0.238 | 0.425 / 0.218 / 0.578 |
| A2, labels on the solver's path | 0.293 [0.271, 0.319] | 0.224 | 0.233 | 0.364 / 0.109 / 0.407 |
| A2-ladder, the exact path as label | 0.315 [0.298, 0.333] | 0.248 | 0.247 | 0.212 / 0.364 / 0.369 |
| A3, soft traces | 0.433 [0.403, 0.463] | 0.191 | 0.219 | 0.415 / 0.400 / 0.485 |

Every arm passes both clauses on the sealed set too. The predictions, written before any read (protocol, "H4 et H5"):

- **"No drop with d" (A) is contradicted.** k = 1 minus the d = 2..5 mean is 0.57 to 0.71 for every arm (A1 0.592
  [0.569, 0.614]). The drop from d = 2 that statement 6 predicts for an energy trained as a judge holds for every arm,
  including those trained for repair.
- **"A2 above A1" (B) is contradicted.** A2 minus A1 -0.114 [-0.130, -0.096], A2-ladder minus A1 -0.092 [-0.112,
  -0.074]; at d = 1 all within 0.002, as B predicts. On fit, every A2 lesson pushed one faulty trace down with nothing
  below it, and the solver stopped there (valleys 68 to 227); the ladder removed most valleys but not the gap.
- **A1 and A3 do beat A0** on 60 machines: A1 minus A0 +0.057 [0.040, 0.072], A3 minus A0 +0.083 [0.055, 0.110],
  A3 minus A1 +0.026 [-0.002, 0.052] (undecided). Dev's 19 machines gave A3 minus A0 +0.073 [-0.034, 0.153]: a tie,
  so the rule kept the cheapest arm.
- **Soft traces (solver B, beta 6).** Every arm 0.002-0.006, chance 0.001; A3 minus chance +0.005 [0.002, 0.008].
  Neither B's "A3 clearly above" nor A's "A1 suffices with B" holds: section 6.

## 4. H5: what predicts success

Reformulated by D11, because the original H5 is true by theorem (statement 1; kept as a seeded control, 100 %). Each
machine's registry is split into halves X and Y by a seed written in advance. For each unit (machine, arm, seed, d in
2..5): on X, the dead-end rate of the energy along the exact repair path (definition 3) and its detection AUROC
(faulty traces against their exact repairs); on Y, the optimal success of D. Sealed set, 3 255 units, 60 machines:

| Spearman rho with success on Y | Value |
| --- | --- |
| dead-end rate on X | -0.758 [-0.792, -0.720] |
| detection on X | -0.108 [-0.139, -0.077] |
| distance d | -0.691 [-0.717, -0.664] |
| abs(impasse) - abs(detection) | 0.650 [0.604, 0.693] |
| abs(impasse) - abs(d) | 0.067 [0.027, 0.102] |

Both differences are above 0: A's prediction holds, on dev (0.759 and 0.103) as on the sealed set. What it means in
plain words: every arm detects faults almost perfectly (measure 7, section 5), yet they repair very differently, and
how often the energy kills a repair along the exact path says so in advance. The margin over d alone is small; much of
what the dead-end rate carries is how far the trace is.

## 5. Reported without being required

- **Quality and cost.** On successes at budget T, A0 returns a trace 1.50 x d gestures away from the start (A1 1.35,
  A3 1.38, A2 1.49, A2-ladder 1.61). Cost per success: about 1 200 to 1 850 energy evaluations, 0.4 to 0.9 s on the Mac.
- **Path.** Dead ends on 1.0-1.4 % of the live rounds and valleys on 1.5-2.2 % at budget T, first dead end near round
  19-20; 41-53 % of the rows fail optimally (a non-useful round within the first d).
- **Breakdowns of A0.** Length 22: 0.355, 30: 0.357. Seen deadlines 0.357 [0.334, 0.380], the unseen deadline 7:
  0.345 [0.314, 0.378], not below. By fault: deadline 0.406, never 0.401, refused gesture 0.366. A3 repairs deadline
  faults best (0.588).
- **Solver B against solver D, same energy.** B is near zero for every learned energy (section 6); for the exact
  energy both reach 1.000 (B at beta_S and at 6).
- **Measure 7, detection (dev only).** The milestone 1 evaluator: AUROC per corpus tier at least 0.95 for every arm and
  seed (A0 0.989-1.000). The milestone 1 delay measure ("right", main registry): A0 0.999 / 0.992 / 0.958 by seed, A1
  1.000 / 1.000 / 0.864, A2 1.000 x 3, A2-ladder 1.000 / 0.999 / 0.996, A3 0.674 / 0.750 / 0.704. Not read on the
  sealed set (point 8 of section 8).

## 6. Negative results

1. **No learned energy guides solver B.** At beta 6, every arm repairs 0.2-0.6 % of the traces optimally beyond one
   gesture and at most 7.2 % at d = 1; chance is 0.1 %. The exact -log P, with the same solver code, repairs 100 %.
   This held on fit for every arm at every beta tried, including A3, the arm trained on soft traces. The learned
   energies rank real traces; their gradient on a soft trace does not point to a repair. Milestone 0 had shown the
   same solver with the exact energy beating every sampler by 99 points: the gain of the gradient exists for the
   exact energy and is not carried by these learned ones.
2. **Labels on the solver's path hurt.** A2 and A2-ladder, the arms built to fix the solver's own mistakes, end below
   A1 (section 3), and on fit their descent wore down with longer training (20 000 steps: A2 0.103, A3 0.039 on their
   own machines). Pushing a faulty trace down without the trace below it creates valleys.

## 7. The dev read and the choice of arm

Dev: 19 machines, 2 911 traces, read on 26/11 after the analysis code was committed (a3e1fcd). Every arm passed G1 and
both G2: A0 0.335 [0.286, 0.400], A1 0.380, A2 0.284, A2-ladder 0.336, A3 0.408 [0.348, 0.465]. The best, A3, was tied
by interval with A0, A1 and A2-ladder; the rule written before the read keeps the cheapest of the tied arms, A0. The
sealed set shows that A1 and A3 do descend further; the rule gave the gate to the arm that trained nothing, which
makes the gate harder to pass, not easier. The rule-blind control on dev: 0.058 [0.039, 0.077], J_rep 0 / 0.

## 8. Limits and gaps

1. **The bench is easy when the automaton is given** (open; reason: the protocol of milestone 3 decides what to
   compare against). E_conf, written by hand, repairs 80.5 %; E_beta at beta 6 repairs 100 %. The learned energy does
   not know the automaton and reads the rule; that is the point of the comparison, but a reader should not take 35 %
   as "a hard task solved in part".
2. **Far from the ceiling** (open; reason: no arm closes it, the best is A3 at 0.433). A0 is 65 points from the exact energy, A3 57.
3. **The retained arm is not the best arm** (settled by the rule written before dev). A0 was kept by the tie rule; A1
   and A3 are better on the sealed set. Any later milestone that needs the best energy should start from A3 or A1,
   knowing A3's cost in rule reading.
4. **A3 reads the rule worse** (open; reason: not studied; it is a cost of the soft regression, measured, not
   explained). Lowest J_rep on the sealed set, and on dev the milestone 1 delay measure falls to 0.67-0.75.
5. **The seeds spread widely** (open; reason: three seeds per arm, set by the protocol). A1 0.218 to 0.578 on the sealed
   set; the arm comparisons average seeds per trace and are paired, but a single training run says little.
6. **Solver B gets nothing from learned energies** (settled as a negative result, section 6).
7. **Empty cells** (settled by D16). Some (machine, d, length) cells cannot be filled: the machine has no faulty trace
   that far. 40 of 600 on the sealed set (1 at d = 3, 11 at d = 4, 28 at d = 5), 25 of 190 on dev; the list is in the
   appendix. A machine is scored on the d it has.
8. **Measure 7 was read on dev only** (open; reason: the sealed lock is spent, each (arm, seed) was read once for the
   gate, H4 and H5, and measure 7 was not in that read). The detection and delay numbers of section 5 are optimistic
   dev numbers.
9. **H5 beats d only by a little** (settled: reported with its interval, 0.067 [0.027, 0.102]).
10. **The page announced gradient maps** for this milestone (the maps of sections 6 and 11 for the learned energy).
    They were not made: the protocol's step 7 asks for the side-by-side repair, and solver B's result says the
    learned gradient is not informative (settled: replaced by the demonstration of section 9, and the page says so).
11. **The demonstration uses seed 0 and dev traces** (settled by the protocol: no new sealed access). The three seeds'
    outcomes on each trace are shown beside it.
12. **A scope incident at step 1** (settled, journal 24/11): while inspecting formats, the implementer printed part of
    one test_structural machine description. Nothing of that split was judged or counted, and test_structural is no
    longer the sealed set (D10).

Open: 1, 2, 4, 5, 8 (none of them bears on the gate). Settled: 3, 6 (a negative result, kept), 7, 9, 10, 11, 12.

## 9. Demonstration

The project page (section 16, "appris contre exact, ronde par ronde") shows the same faulty dev trace repaired twice
by solver D: with A0 (seed 0) and with the exact energy, round by round, with a slider over rounds. The data are
written by `pages_projet/cte_calculs/jalon2_cote.py` (PhD_World_Models_JEPA): it redoes each descent and checks that it
gives back exactly the stored dev read (outcome and the class of every round), and that the exact side repairs in d
useful rounds; loaded with the seed 1 checkpoint in place of seed 0 (`--mutant`), the check fails. The three traces,
chosen by a rule written in the script (the first in registry order, shortest path for b and c):

- a, d = 3, a deadline fault: A0 makes three useful changes, as the exact energy; all three seeds succeed.
- b, d = 3, a deadline fault: A0 takes one useful step, then neutral and harmful ones, and stops after 12 rounds in a
  valley; the exact energy repairs in 3. Seed 1 repairs this trace; seeds 0 and 2 do not.
- c, d = 3, a refused gesture: A0 returns a valid trace in 4 rounds (one neutral step), one gesture longer than needed.

## 10. Figures

`reports/figures/jalon2/` holds the images for the site, captured from the page's own figures
(`pages_projet/cte_calculs/jalon2_captures.mjs`): optimal success by d for every energy (arms, rule-blind control,
judge, chance, E_conf, the exact ceiling), J_rep with and without the rule, and the H5 scatter. Their data are
written by `pages_projet/cte_calculs/jalon2_figures.py` from the stored sealed reads, with no model run; the script
recomputes G1 and the per-d values of each arm, the controls and the three rho of H5 with the analysis code and stops
if any differs from `analysis.json`; averaging only one seed (`--mutant`) makes it stop.

## Appendix: empty cells (D16)

Machine (first six characters of its id) / length, by d. Sealed set:

- d = 3 (1): 124479/22
- d = 4 (11): 05642c/22, 0cc21b/22, 124479/22, 124479/30, 5b77eb/22, 5b77eb/30, 625ca2/22, 625ca2/30, af033b/22,
  af033b/30, c5b5a2/22
- d = 5 (28): 05642c/22, 05642c/30, 0cc21b/30, 124479/22, 124479/30, 1343c6/22, 1343c6/30, 34a796/22, 34a796/30,
  54fccc/22, 54fccc/30, 599b5f/22, 5b77eb/22, 5b77eb/30, 625ca2/22, 625ca2/30, 7345b1/22, 7345b1/30, 8dde38/22,
  8dde38/30, a386c4/22, af033b/22, af033b/30, b8fb5f/22, ba0ce2/22, c5b5a2/22, c5b5a2/30, cbac2d/22

Dev:

- d = 3 (3): b72c5f/22, b72c5f/30, f30167/22
- d = 4 (9): 5f47f7/22, 5f47f7/30, b39c38/30, b72c5f/22, b72c5f/30, bc1d0f/30, e83a63/22, f30167/22, f30167/30
- d = 5 (13): 1533e9/22, 5f47f7/22, 5f47f7/30, b39c38/22, b39c38/30, b72c5f/22, b72c5f/30, bc1d0f/22, de4e77/30,
  e83a63/22, e83a63/30, f30167/22, f30167/30

Besides, 91 sealed cells and 28 dev cells hold between 1 and 19 traces (c = 20 at most per cell).

## Sources

- Protocol, journal and reviews: `docs/jalon2/` (`PROTOCOLE_JALON_2_2026-11-24.md`, `JOURNAL.md`, `relectures/`).
- Results: `results/jalon2/step5/dev/analysis.json` (dev), `results/jalon2/step6/sealed/analysis.json` (sealed); the
  part files stay local.
- Local commits: 26cbb97 (protocol), 8fd2d04 (step 1), 2ce4c41 (step 2, sealed draw), 11ae7f1 and 089573d (step 3),
  d60f3c2 (step 4), a3e1fcd, edfd7e3, be088c3 (step 5), d676d05 (step 6).
- Compute: everything on the Mac, no paid GPU.
- Correction: the step 6 journal entry gave "gap to the ceiling 0.593" and "A0 minus E_conf -0.397"; those two
  `analysis.json` fields are computed on the arm the analysis recomputes as its choice (A1 on the sealed set), not on
  the declared A0. The A0 values above are recomputed with the same code (journal, 27/11, step 7).
