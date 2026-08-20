# PROTOCOL — frozen measurement contract

*Everything here is fixed **before** any run and git-tagged `pre-registration`. Nothing may change
after the tag except by a visible commit stating what changed and why. Companion to
[PLAN.md](PLAN.md); this file exists so that "pre-registered" means something checkable.*

---

## 1. Declared bounds (enforced at every L1 and L2 entry point)

| Constant | Value |
|---|---|
| `MAX_STATES` | 10 |
| `T_MAX` (horizon) | 30 |
| `P_MIN` (properties per spec, minimum) | 1 |
| `P_MAX` (properties per spec) | 3 |
| `K_MAX` (deadline) | 10 |
| `M_MAX` (compiled product-monitor states) | 128 |
| `SINK` (rejecting sink sentinel) | `-1` |
| `MIN_HELDOUT_FSMS` | 60 per headline stratum; C1-int has its separate 30-root cohort |

Enforcement is at **every** entry point, not only at generation, and a test asserts that every
specification the generators can emit satisfies all of them.

**"The grammar" always means the `M_MAX`-accepted bounded grammar.** The other bounds alone do not
guarantee a product monitor of at most 128 states; a spec whose compiled monitor exceeds `M_MAX` is
outside the grammar this project handles, and is rejected rather than truncated.

**Sink representation.** `Trace.states` is an **optional derived cache**. When present it must be
vocabulary-valid up to the first undefined event, with `SINK = -1` permitted only from that event
onward. The semantic verdict never depends on the cache; a disagreeing cache is a representation
error raised by the validator.

**`SINK = -1` is a sentinel, never a tensor index.** Used directly as an index it would silently
alias the last real-state slot. Tensor code maps it to a dedicated appended row, and a test asserts
that no code path indexes with a negative state.

**One derivation function.** Every path — oracle, generators, CLI, encoders, figures — derives states
from events through a **single** `derive_states()` implementation. Two implementations would drift,
and the drift would be invisible until it silently changed a verdict.

**Two-sided test contract.** Every mathematical object, public operation, module, or metric that is
introduced or changed is tested on both sides of the same behavioural boundary: (i) an accepted case
with an independently known result (hand calculation, exhaustive enumeration, or a distinct exact
oracle), and (ii) a falsifying or rejected case that must fail at the intended boundary. A test that
would remain green if the verdict or guard were ignored is not evidence. Trivial accessors and data
containers may be exercised through the behavioural contract that contains them.

### 1.1 Corpus constants (revised before the `pre-registration` tag)

Rock 2 introduced numbers that affect the measured distribution, so they are declared here rather
than left as implementation details. Revising any of them after the tag requires a visible commit.

| Constant | Value | What it decides |
|---|---|---|
| `CORPUS_HORIZONS` | `{14, 22, 30}` | the only trace horizons; masks, not padding symbols, mark shorter traces |
| `CORPUS_HORIZONS_T3` | `{22, 30}` | **revised 2026-08-08.** T3 cohorts exclude horizon 14 — see the T3 note below |
| `FSM_MIN_STATES` | 7 | **revised 2026-08-08** (was 4). Minimal state count of a corpus root; below 7 no minimal FSM can host a non-vacuous goal *and* a constraint that strictly raises the cost of reaching it — see the strata note below |
| `FSM_MAX_STATES` | 10 | unchanged; equals `MAX_STATES` |
| `TRAIN_FSM_COUNT` | 120 | exact number of distinct minimal canonical FSM roots in `train` |
| `TEST_STRUCTURAL_FSM_COUNT` | 60 | exact number of structurally held-out FSM roots |
| `SPECS_PER_FSM` | 3 | three semantically distinct specifications attached to every FSM root |
| `C1_INT_CLUSTER_COUNT` | 30 | exact number of disjoint held-out FSM roots in the frozen C1-int registry |
| `TRAIN_PAIRS_PER_TIER_SPEC` | 32 | paired positive/negative examples for each **materialised** tier/spec cohort |
| `EVAL_PAIRS_PER_TIER_SPEC` | 16 | paired examples for each **materialised** held-out tier/spec cohort |
| `MIN_COHORTS_PER_ROOT` | 7 | **added 2026-08-08.** A root enters the corpus if it materialises at least 7 of its 9 `(spec, tier)` cohorts — see the completeness note below |
| `MIN_TIER_SHARE` | 0.15 | **added 2026-08-08.** Corpus-wide floor on each tier's realised/possible cohort ratio; falling below it aborts the build |
| `RESPOND_K_MIN` | 4 | lower bound for `RespondWithin`; avoids reducing every response obligation to a one-step local pattern |
| `RESPOND_K_MAX` | 10 | upper bound; equals `K_MAX` |
| `GOAL_K_MIN` | 2 | lower bound for `Reach`; initial-state and one-step goals are excluded |
| `MIN_ADMISSIBLE_POOL_CLUSTERS` | 1,800 | at least ten certified proximity clusters per selected root before farthest-first |
| `MAX_POOL_CANDIDATES` | `max(30,000, 200 × n_target)` | **revised 2026-08-08** (was a flat 10,000). Deterministic fail-fast cap; reaching it without feasible quotas aborts generation. It is a *termination* bound only: the acceptance region is fixed by the pilot-derived caps and the goal-gadget check, so drawing more candidates can never make an unacceptable root acceptable, and the cap therefore cannot bias *which* roots enter — only whether enough are collected. A flat 10,000 was sized for `n_target = 120` and silently became a scale limit |
| `NEAR_CLUSTER_SEED` | `0` | deterministic tie-breaking and grouped split allocation |

The old stochastic witness budgets and the old hash-modulo split are retired. Witness existence and
construction are exact (§1.6), and the split unit is the FSM proximity cluster (§1.8). The 15
hand-written family-transfer specifications remain a separate secondary cohort; they do not count
toward the 120/60 structural roots.

For T1 and T2, the 32 training pairs are allocated `11/11/10` across horizons 14/22/30, with the
location of the 10-count cell rotated by `(fsm_hash, spec_index, tier)`. The 16 evaluation pairs use
the analogous `6/5/5` rotation. Thus no horizon is tied to a fixed spec role, tier, split, or target
label.

**Strata (revised 2026-08-08).** Roots have minimal state counts `7..10`, balanced to within one root
per stratum: `120 = 4 × 30` and `60 = 4 × 15`. Strata 4, 5 and 6 are **excluded, and this is a
finding rather than a limitation worked around**. A root can carry claim C6 only if forbidding a
monitored proposition leaves the goal reachable *and strictly more expensive* to reach. That requires
a unique shortest path `s0 → p1 → p2 → t` plus a detour chain avoiding both `p1` and `p2` — seven
states, and the floor is exact: self-loops cannot pad a shortest path, because BFS distance never
uses a self-loop when a direct edge exists. Measured on 500 raw candidates per stratum, strata 4, 5
and 6 carry that structure **0.00 %** of the time, against 43.6–49.6 % for strata 7..10.

**T3 horizons (revised 2026-08-08).** T3 cohorts draw their 32 training pairs `16/16` across horizons
`{22, 30}` and their 16 evaluation pairs `8/8`; horizon 14 is excluded for this tier only, and the
allocation is even, so no deficit cell rotates. Reason: with `RespondWithin` deadlines in the declared
`4..10` domain, a trigger cannot fall in the last quarter of a 14-step horizon — the deadline would
have no room to expire inside the trace. That quartile is structurally empty, triggers crowd into
three quartiles instead of four, and §1.7's 50 % quartile cap breaks. Measured: 14 of 22 T3 cohort
failures were horizon-14-specific, and no horizon-tied failure reason ever appeared at 22 or 30.
Lowering `RESPOND_K_MIN` below 4 was rejected as it contradicts this section's own stated rationale.

**Cohort completeness (revised 2026-08-08).** The nominal `120 × 3 × 3 × 32 = 34,560` training and
`60 × 3 × 3 × 16 = 8,640` held-out pairs are **targets, not guarantees**. A root enters the corpus
when it materialises at least `MIN_COHORTS_PER_ROOT = 7` of its 9 `(spec, tier)` cohorts. Partial
cohorts are admitted because a corpus need not be perfectly balanced to be usable, but the missing
cohorts are **not** uniformly distributed across tiers, so admitting them without a floor would turn
an imbalance into a systematic bias against one tier. `MIN_TIER_SHARE = 0.15` is that floor, checked
corpus-wide and aborting the build when breached. **The manifest publishes realised counts, never
nominal ones.** Realised at the `pre-registration` build (seed `20260808`): cohorts
`T1 527/540`, `T2 511/540`, `T3 318/540`, for **36,112 pairs** over 180 roots, with the C1-int
registry at its exact target of 30.

**Held-out conditioning (declared 2026-08-08).** The held-out population is not a single split-blind
diversity draw. Thirty of its sixty roots are additionally required to admit a C1-int quadruple,
because eligibility is 11.8 % of certified roots: a neutral draw of 60 would yield about 7, never 30,
so the registry cannot be discovered after selection and must condition it. Both sub-pools are chosen
by farthest-first — 30 among eligible roots, 30 among the remainder — so diversity is preserved
within each. This has no effect on C1–C5, which never read the registry.

### 1.2 Dataset hierarchy and statistical independence

The materialised hierarchy is:

```text
near_cluster_id
  └── fsm_hash (minimal, canonical FSM root)
        ├── spec A
        ├── spec B
        └── spec C
              └── horizon × tier × paired traces
```

All three specs and every trace derived from an FSM stay in one split. A proximity cluster is also
atomic: no cluster may cross train/test. Counts of specs or traces never masquerade as counts of
independent structures. Point estimates reduce pairs within spec, then specs within `fsm_hash`;
headline uncertainty bootstraps held-out `fsm_hash` roots (§3).

The end-to-end boundary is explicit:

```mermaid
flowchart LR
    A["Quota table and fixed seeds"] --> B["Construct reachable labelled FSM candidates"]
    B --> C["Reduce reachability and minimise exactly"]
    C --> D["Bliss canonical form and fsm_hash"]
    D --> E["Construct specs A, B, and C"]
    E --> F["Exact FSM × monitor certification"]
    F --> G["Trace census and semantic signatures"]
    G --> H["Descriptors, D_NEAR, and near clusters"]
    H --> I["Quota-aware farthest-first selection"]
    I --> J["Atomic split: 120 train and 60 held-out roots"]
    J --> K["Freeze dataset, manifest, and C1-int/C4/C6 registries"]
    K --> L["Training loader: read-only artifacts"]
```

Every arrow through `K` belongs to Rock 2 and executes before training. The loader at `L` may shuffle
example order, but it may not generate, repair, select, recluster, or relabel an example.

### 1.3 Constructive FSM pool

Pool construction is an offline Rock-2 operation, never an on-the-fly training operation. For every
requested root size 4 through 10, the generator:

1. creates a reachable event-labelled backbone from the initial state;
2. adds deterministic labelled edges to a target transition-density bin;
3. closes cycles and strongly connected components to satisfy the currently most under-filled
   structural bins;
4. places a target number of self-loops, then fills remaining event slots without violating
   determinism;
5. assigns state propositions constructively so that candidate `Never`, `RespondWithin`, and `Reach`
   properties have non-vacuous witnesses;
6. minimises and canonicalises the result (§1.4), then admits it only if it fills a declared quota
   and supports the exact witness obligations (§1.6).

This is seeded combinatorial construction with exact certification, not blind random rejection.
Marginal quotas cover: minimal state count, transition density, number and size distribution of
strongly connected components, directed reachable diameter, cycle-rank/short-cycle bins, and
self-loop rate. They are **marginal**, not a Cartesian product that would create thousands of empty
cells. Within each split, counts in every feasible bin differ by at most one. Sizes 4..10 are likewise
balanced to within one root — with strata revised to `7..10` (§1.1), `120 = 4 × 30` and `60 = 4 × 15`
divide exactly. **Corrected 2026-08-08:** this section previously cited Tarjan's linear-time algorithm
[Tarjan, 1972](https://doi.org/10.1137/0201010) for strongly connected components. The implementation
uses `igraph.Graph.connected_components(mode="strong")`, which is **Kosaraju's** two-pass algorithm,
not Tarjan's. The SCC partition is identical either way, so no measured quantity is affected — but the
citation named an algorithm the corpus does not run, and a protocol that misnames its own tooling
cannot be checked. All recorded graph statistics are recomputed by the audit rather than trusted from
the generator.

Density and continuous-feature bin edges are the tertiles of a committed, outcome-free pilot pool.
The pilot seed, pool hash, feature definitions, and bin edges are frozen before `pre-registration`.
No L3 score, label prediction, or downstream claim result participates in pool construction.

### 1.4 Reachability reduction, exact minimisation, and canonical identity

Unreachable real states are removed first. The remaining partial deterministic FSM is totalised with
one uniquely coloured rejecting sink, and states are initially partitioned by their proposition set
(with the initial-state bit retained). Hopcroft partition refinement then merges exactly those Moore
states that no event word can distinguish; the synthetic sink is removed after minimisation. A root
counts in size stratum `s` only when its **minimal** real-state count is `s`. This follows Hopcroft's
automaton-minimisation algorithm [Hopcroft, 1971](https://i.stanford.edu/TR/CS-TR-71-190.html).

Canonicalisation uses a pinned Bliss implementation of individualisation/refinement, not enumeration
of `(s-1)!` state permutations. The partial directed, event-coloured FSM is encoded as a vertex-colour
preserving undirected gadget:

```text
state(source) -- OUT(event) -- IN(event) -- state(target)
```

State colours encode the initial bit and exact proposition set; `OUT(event)` and `IN(event)` have
distinct colours for every vocabulary event, so neither direction nor event names may be permuted.
The canonical coloured adjacency serialization is hashed to obtain `fsm_hash`. Bliss is an established
canonical-labelling algorithm for sparse graphs [Junttila and Kaski, 2007](https://doi.org/10.1137/1.9781611972870.13),
within the individualisation/refinement framework analysed by
[McKay and Piperno, 2014](https://doi.org/10.1016/j.jsc.2013.09.003).

Before accepting the migration, every existing 4..8-state FSM and a committed permutation battery
must give the same isomorphism partition under exhaustive canonicalisation and Bliss. The audit also
checks idempotence, invariance under at least 100 seeded renamings per size stratum, event-colour
sensitivity, initial-state sensitivity, and proposition-colour sensitivity. The exact Bliss version
and options are stored in the manifest.

### 1.5 Three specifications per FSM

Specs are synthesised from graph reachability and monitor feasibility, never by attaching random
property names and hoping for a witness. Each FSM receives roles A, B, and C; role is provenance only
and is not exposed to L3.

- A is a non-vacuous `Never + RespondWithin` safety/response specification plus an admissible `Reach`
  goal for planning.
- B changes at least one monitored proposition while preserving physical dynamics. On C1-int roots,
  B is the exact intervention companion defined in §4.1: **only `Never` changes**; `RespondWithin`,
  its deadline, the `Reach` goal, and its deadline are bit-identical to A.
- C changes the temporal obligation (trigger, response, or deadline) and, when needed for goal
  coverage, the Reach target, while remaining inside the same bounded grammar.

Across the corpus, proposition choices, trigger/response events, `RespondWithin` deadlines 4..10,
`Reach` deadlines 2..10, and property-slot order are balanced subject to feasibility. The lower
bounds prevent the long-dependency cohort from collapsing into purely immediate obligations;
`K_MAX = 10` is a component bound, not permission to overflow the monitor: compilation must still
contain at most `M_MAX = 128` product-monitor states. Trivial goals, impossible goals, and missing
genuine trade-offs remain rejected under §1.10's definitions and §6.

### 1.6 Exact product-automaton witness synthesis

Every positive/negative pair is found by finite-state reachability, not Monte Carlo. Properties are
compiled to deterministic bounded monitors and synchronised with the FSM. A paired search advances a
positive and negative word together over event pairs, carrying a Hamming counter capped at one,
their monitor states, and their first-witness metadata. Dynamic programming/BFS over this finite
product enumerates feasible semantic cells and retains deterministic predecessor ranks; lexicographic
unranking yields reproducible words without enumerating `|Σ|^T` traces.

The acceptance predicates are exact:

- positive: all FSM steps defined and all monitored properties satisfied (or legitimately pending at
  a prefix end);
- T1: the negative's first rejecting event is an undefined FSM transition;
- T2: every transition is defined and the negative first reaches a `Never`-forbidden state;
- T3: every transition is defined, no `Never` violation occurs, and an outstanding
  `RespondWithin` obligation misses its deadline; trigger and violation indices are stored separately;
- paired contract: positive and negative have Hamming distance exactly one, share FSM/spec/horizon,
  and L1 independently reproduces both verdicts.

Minimum-edit repair and soonest safe-goal planning are shortest-path searches in the corresponding
FSM × monitor product. This is the standard automata-theoretic reduction of temporal satisfaction to
reachability in a product construction [Vardi and Wolper, 1986](https://doi.org/10.1109/LICS.1986.8).
Counts, predecessor tables, and witnesses are recomputed by an independent audit path; a stochastic
fallback is forbidden.

### 1.7 Trace diversity and duplicate caps

Exact event-sequence hashes remove literal duplicates, but are not used as distances. Each trace also
stores a semantic signature containing: canonical state path, transition-coverage bitset and
histogram, product-monitor path, property slot, tier, trigger/response/deadline/first-witness indices,
response lag, prefix-verdict sequence, and horizon-normalised position bins.

Within one `(fsm_hash, spec_id, tier)` paired cohort, aggregated across its three declared horizons:

- an exact event sequence may occur once;
- an exact paired event edit may occur once;
- at most two pairs may share the same combined positive/negative semantic signature;
- at least 75% of the 32 training pairs (24) and 16 evaluation pairs (12) must have distinct semantic
  signatures;
- no horizon-position quartile may contain more than 50% of triggers or first witnesses when that
  field is applicable.

The same legal trace may deliberately appear under two specs of the same FSM when the exact L1 label
or ranking changes; that is conditioning evidence, not an accidental duplicate. All caps are audited
after materialisation. A spec unable to meet them is replaced before the split is frozen.

### 1.8 FSM proximity, near-duplicate clusters, and selection

`fsm_hash` proves equality only; cryptographic hash distance is meaningless. Diversity uses a
committed descriptor with three `[0,1]` metric components: (i) normalised structural features from
§1.3, (ii) normalised `L1` distance between colour-refinement/WL histograms for rounds 0..3, and
(iii) normalised `L1` distance between exact uniform-event DP profiles (sink mass, proposition
occupancy, transition occupancy, and bounded state/label-path histograms at horizons 1..30). The
composite distance is their equal-weight sum. Colour refinement is based on the Weisfeiler--Lehman
method; the graph-kernel formulation and its efficient feature maps are described by
[Shervashidze et al., 2011](https://www.jmlr.org/papers/v12/shervashidze11a.html).

Feature scales and the near-duplicate threshold are calibrated once on the committed, outcome-free
pilot pool. For every candidate, compute its nearest-neighbour composite distance; `D_NEAR` is the
nearest-rank empirical 5th percentile of that vector, with rank
`max(1, ceil(0.05 * n))` after ascending sort. The pilot manifest publishes `p5/p50/p95`, pool hash,
scalers, and the resulting threshold. Targeted synchronous-product checks compute the exact
first-disagreement distribution for pairs immediately below and above `D_NEAR`; this is an audit of
the descriptor, not a subjective opportunity to move the threshold. No L3 outcome is available, and
all quantities are frozen before the tag.

Connected components under the frozen near-edge relation define `near_cluster_id`. Candidate
construction continues until there are at least 1,800 certified components satisfying the marginal
quota support; reaching 10,000 candidates without that support is a hard failure. At most one root
from any component may enter the final 180-root corpus. Components are therefore atomic by
construction, and the audit reports within/between-split nearest distances and fails on any
cross-split pair below `D_NEAR`.

The exact near-edge scan is blockwise: its worst case is `O(N^2 d)` descriptor time and
`O(Nd + N)` persistent memory, plus near-linear union-find work; only one distance block is live and
no `N × N` matrix is stored. This potentially dominant cost is why `MAX_POOL_CANDIDATES` is fixed and
why the whole operation is materialised once before training.

After selection, the 180 one-root clusters are ordered by
`sha256(NEAR_CLUSTER_SEED || near_cluster_id)` and assigned by deterministic deficit filling to the
under-filled train or held-out marginal quota, subject to exact totals 120/60. If those totals or a
quota are infeasible, pool construction continues; no cluster is split and no downstream outcome is
consulted.

Within quota strata, final roots are chosen by deterministic farthest-first traversal, with ties
broken by `fsm_hash`. With `N` admissible pool candidates, `K=180` selected roots, and descriptor
dimension `d`, cached nearest-selected distances give time `O(NKd)` and memory `O(Nd + N)`; no
`N×N` matrix is materialised. Farthest-first is the classical 2-approximation for metric k-center
[Gonzalez, 1985](https://doi.org/10.1016/0304-3975(85)90224-5). Targeted exact synchronous-product
checks run only for nearest-neighbour/finalist pairs and leakage auditing, not all pool pairs.

### 1.9 Offline materialisation and manifest

Generation, minimisation, canonicalisation, exact search, signature construction, clustering, and
farthest-first execute once in Rock 2. Training only reads the frozen artifacts; it never generates a
new FSM, searches for a witness, recomputes a cluster, or changes a split. At minimum the dataset
contains canonical FSMs, three specs per root, paired traces, the 30-row intervention registry,
repair/planning feasibility registries, diversity descriptors, the audit report, and one manifest.

The manifest records: schema/generator versions and git commit; every seed; vocabulary and all bounds;
Bliss version/options; canonical serialization and `fsm_hash`; minimisation map; `near_cluster_id` and
split; quota/bin definitions and realised counts; descriptor/scaler definitions, weights, threshold,
nearest-neighbour quantiles; every spec/property/monitor size; pair/signature hashes; exact-search
algorithm version; provenance parent ids; and hashes of all materialised files. Re-running Rock 2 from
the same inputs must be byte-stable. Any failed quota, count, cap, feasibility, identity, provenance,
or leakage check exits non-zero.

### 1.10 Three definitions that decide measured quantities

**Idle.** A step is **idle** iff it changes **neither the FSM state nor the product-monitor state**.
Two weaker readings are rejected: `event == "tick"` (a genuine action in `bounded_counter`, where it
increments the counter) and "the FSM self-loops" (`reset` self-loops in that family's draining state
while re-opening a `RespondWithin` obligation — real temporal work that would have cost nothing).
This sets C6's `len_opt` and the non-vacuity guard's "all-idle trace".

**Single-violation instance.** A trace is eligible for C2 localisation iff it violates **exactly one
property slot**, regardless of how many times that slot is witnessed. Slot-level, not
occurrence-level: the oracle reports one first witness per property, and occurrence counting would
need machinery the project does not have.

**Genuine trade-off** (`PLAN.md`, Rock 2). The binding inequality is
`cost(goal alone) < cost(goal + constraints)`, with both costs returned by exact search. A weaker
existential condition would admit a tied, constraint-respecting shortest plan and would therefore
fail to prove that the specification imposes any planning cost.

## 2. What L3 receives — the induction scope

**L3 receives the unconditional, dynamics-only FSM-state marginal** produced by the soft rollout:
the distribution over the ten padded real-state slots plus the sink, including rejected mass, with the
per-step event distribution. **No monitor-derived quantity is exposed** — not the monitor state, not
the survival probability, not any satisfaction-conditioned state marginal. Exposing any of those
would hand L3 the very computation it is claimed to induce.

Consequences, stated because they cut in opposite directions:

- The induction claim **narrows**: L3 must induce the property-monitoring and satisfaction
  computation *given exact dynamics*. It is not claimed to induce FSM semantics.
- The **exact-world-model exemption stays valid**: dynamics are exact and identical across L2 and L3,
  so a repair failure cannot be blamed on learned dynamics.

The harder alternative — L3 sees only events and the raw transition tensor, and induces propagation
itself — is recorded in `ISSUES.md` as future work.

## 3. Decision rules

**Three identities, one structural root.** `fsm_hash` identifies the minimal canonical dynamics and
labelling alone. A specification also has a **safety identity** (`fsm_hash` plus safety/response
properties, goal excluded) and a **planning identity** (the same plus the goal). The planning identity
is `spec_id`; the safety identity prevents goal-only twins from being treated as different verification
tasks. Split assignment occurs above both, at atomic `near_cluster_id`, and all descendants of one
`fsm_hash` remain together (§1.2).

**Resampling unit: the held-out FSM root.** Headline estimands are reduced pair → spec → `fsm_hash`;
uncertainty is a **percentile bootstrap over FSM roots**, `B = 10000`, `alpha = 0.05`, one-sided in the
claimed direction. **At least 60 independent held-out FSM roots must contribute to every headline
stratum**, validated at run time — three specs and hundreds of traces from one dynamics graph do not
create structural independence. Where an estimand is paired across arms, methods, or interventions,
the same sampled FSM indices are used on both sides. The one-root-per-`near_cluster_id` corpus rule
makes the FSM root and selected proximity cluster identical statistical units. C1-int is the declared
exception: it uses its exact 30-root intervention cohort and bootstraps those 30 shared-FSM clusters.
**Three** independently trained checkpoints; the point estimate is the median over checkpoints of the
FSM-macro-average.

*Reduced from five to three on 2026-07-27, before any run and before the `pre-registration` tag, as a
declared scope decision (`OBJECTIFS.md` §7). It is affordable because the **uncertainty that carries
every headline claim is the FSM-level bootstrap**, not the checkpoint spread; checkpoints are
reported as a secondary robustness number, and three still exposes a wildly unstable training run.
Four trained arms × three seeds is twelve training runs rather than twenty.* Model-seed variance is reported separately and never substitutes for FSM
variance.

| Claim | Estimand | Success inequality | Minimum effect |
|---|---|---|---|
| **C1** | FSM-macro AUROC, structurally-unseen split, matched regime | one-sided 95% bootstrap lower bound `> max(0.75, event-only control upper bound)` | ≥ 0.10 AUROC over the event-only control's point estimate |
| **C1-int** | §4.1 intervention: fraction of quadruples whose within-spec ranking flips as the L1 labels swap | lower bound `> 0.50` | the random null is **0.25** (two independent inequalities); 0.50 is a deliberately conservative hurdle, not "chance" |
| **C2** | top-1 witness localisation within ±1 step, single-violation T2/T3 | lower bound `>` position-only baseline's upper bound | ≥ 0.15 absolute |
| **C3** | ΔAUROC (global − local-window arm) on T3, matched regime | one-sided lower bound `≥ 0.10` | 0.10 |
| **C4** | **margin-trained L3 × gradient**: oracle-verified repair success within `B_edit = 3`, on the budget-feasible registry (§6.3) | lower bound `≥ 0.50`, **and** the paired per-instance edit ratio `d_found / d_opt` has median ≤ 2.0 | — |
| **C5** | **margin-trained L3 × gradient** minus **margin-trained L3 × best-of-{random, CEM}**, at equal FEU | one-sided paired bootstrap lower bound `> 0` | > 0 |
| **C6** | **margin-trained L3 × gradient**, planning task: oracle-confirmed goal reached with no constraint violated, on the goal-feasible registry | lower bound `≥ 0.50`, **and** the paired per-instance plan-length ratio `len_found / len_opt` has median ≤ 1.5 | — |

**C4 and C5 name their headline cells explicitly.** Without that, a result from the L2 or
classifier-logit arm — or from the wrong search method — could satisfy a claim that is about the
**learned margin landscape**. L2 and classifier-logit cells are **strictly controls**, never the
evidence for C4 or C5.

**C1-int's resampling unit is the shared-FSM intervention cluster.** A quadruple couples two specs
that share an FSM, so bootstrapping them as independent specs would overstate confidence. The 30
clusters are disjoint — each held-out FSM contributes exactly one quadruple — and are generated and
frozen exactly as §4.1 specifies.

**C4, C5, and C6 bootstrap FSM roots, not instances or specs.** The reduction is fixed: average
instances within specification, specifications within `fsm_hash`, then bootstrap paired FSM roots,
recomputing the best-of-{random, CEM} comparator **inside each resample**. Treating three related
specs or their many traces as independent would inflate confidence.

Thresholds are deliberately modest: a bar that can be cleared or missed honestly is worth more than
an ambitious one that invites post-hoc adjustment.

**Failure wording is pre-committed.** C1 failing means *structural generalisation failed*, not "the
model memorises". C3 failing means *global scoring showed no advantage under this frozen protocol*,
not "the families were too easy". No causal attribution without an ablation that identifies the cause.

### 3.1 Measured outcomes and the caveats that must travel with them (added 2026-08-13, post-tag)

**Why this section is a post-tag addition, stated plainly.** §3 fixes the decision rules; it does not
fix how a *result* must be reported once measured. C1 cleared its floor by 0.022207 and C1-int failed
at the null of a coherent specification-blind scorer — two outcomes that are easy to summarise
misleadingly, in opposite directions.
**Nothing below changes an estimand, a threshold, an inequality, a resampling unit, alpha, or a
minimum effect.** Every number in §3 is untouched. What is added is a reporting obligation, and it
was written *after* the numbers precisely because it constrains how those numbers may be quoted.

| Claim | Outcome | The numbers |
|---|---|---|
| **C1** | **held, thin margin** | `LB 0.772207 > max(0.75, 0.544759) = 0.75`, margin **0.022207**; point gain **0.247956 ≥ 0.10**. ⚠️ **Under-training runs against this arm** — all three `global` checkpoints peak at the **last evaluated step** (`best_step = 1500/1500`) — so **the margin is more likely understated than inflated** (§3.2b–c). |
| **C1-int** | **failed** | `LB 0.0` against the 0.50 hurdle; double-flip rate **0.03333**, at the null of a coherent specification-blind scorer (0), slightly above it — see §3.2(a) |

Three statements are **mandatory** wherever these results are reported — abstract, README, figure
caption, slide, or summary table:

1. **C1's margin is reported with C1.** "C1 passes" without `0.772207 vs 0.75` beside it misstates
   the result. The binding constraint was the **absolute floor of 0.75**, not the event-only control,
   whose upper bound (0.544759) is far below it. The alternative reading of §3's `pair → spec →
   fsm_hash` reduction — a specification's AUROC pooled across its tiers rather than averaged over
   them — shifts the point estimate by **0.0124**; **its lower bound was not computed**, because §7's
   per-`spec × tier` registry key does not carry the cross-tier comparisons it would need. The point
   estimates agree. The bounds were not shown to agree, and no summary may imply otherwise.
2. **C1-int's cohort is entirely at horizon 14.** §4.1 requires one quadruple per selected held-out
   `fsm_hash` and does not require horizon diversity, so this is a property of the frozen registry,
   not a defect. It bounds the statement: the failure is measured at a single horizon, and nothing
   here speaks to the within-spec ranking at horizons 22 or 30.
3. **One R9 deviation is disclosed, and stays disclosed.** While building the evaluation, a smoke
   test was run against the `test_structural` split to check that the scoring path worked, where the
   `dev` split answered the same question at the same cost; R9 confines such reads to train/dev. It
   printed a paired ranking accuracy over 256 pairs of one checkpoint. No design decision followed
   it — the reduction, the bootstrap, the success inequalities, the arm set and both registry schemas
   were fixed in writing beforehand. The substance R9 protects is intact; what is lost is that a
   reader could have deduced the ordering from the procedure and must now take it on trust. It is
   recorded here, in the frozen contract, rather than in a working log, because a disclosure filed
   somewhere unread is not a disclosure.

> ### The model reads the specification — the repository's first clear positive
>
> On **T3** — the tier whose violation is a *missed bounded-response deadline*, and therefore the one
> tier that cannot be decided without reading a `RespondWithin` — scrambling the
> specification-property channel between rows drops detection from **0.5972 to 0.5439**, marginally
> *below* the frozen collapse band of `0.544759`, i.e. down to the event-only control's level.
> Scrambling the **dynamics** channel instead **raises** T3, by +0.032 / +0.049 / +0.053. Every
> effect is consistent in sign across all three checkpoints.
>
> The specification channel is not decoration. On the tier that needs it, removing it **destroys**
> detection; on that same tier the dynamics channel is mildly **misleading**. This is the first
> measurement in this repository showing the learned energy using its specification input for what
> the input is for.
>
> **Status, stated once**: measured in R-c (`docs/attribution-results.md`),
> **exploratory and post-hoc**. The pre-registered statistic was the overall median, whose reading
> was `partial`. This carries no threshold and gates no claim. It is reported as a result because the
> effect is large, directional and seed-consistent — not because it was declared in advance.

**On attribution.** §3 forbids causal attribution without an ablation that identifies the cause. That
ablation was authorised, declared in full — design, permutation, and numeric reading bands — **before
it was run**, and executed without retraining, without a new checkpoint, and without touching a
threshold: the same 90 rows rescored with the same three checkpoints, with the specification-property
channel permuted between rows by a fixed derangement.

**Outcome: reading `R-a`.** The permuted flip count is **11** (pre-declared band `[2, 12]`) and the
permuted neither count is **6** (band `[2, 10]`); both inside, so the pre-declared reading is that the
pairing has no effect. A control makes the comparison meaningful: scoring each row against **itself**
reproduces `results/intervention.csv` **bit for bit** (360/360 energies, max difference `0.0`), so any
difference under the real permutation comes from the permutation alone.

**The attribution this licenses, stated exactly.** The specification channel is **not** an unused
input — all 360 energies move under permutation, 49 of 90 rows change their `(rank_a_ok, rank_b_ok)`
cell, and `(E_A(y) − E_A(x)) − (E_B(y) − E_B(x))` is never exactly zero. What the ablation shows is
that **a stranger's property set produces flip statistics indistinguishable from the true one**: the
real property-to-trace correspondence confers no measurable advantage over a random one. C1-int
therefore fails because the channel is not used *in a trace-specific way*, not because a signal is
present with the wrong sign.

Three limits are part of that statement. **(a)** The permuted flip count moved *up*, 7 to 11 — 1.6
standard deviations, inside the band, and it must not be read as the permutation performing better;
the honest reading is no detectable difference. **(b)** With a neither count of 6 the noise is ±4.7,
so "movement is unaligned rather than sign-inverted" is *consistent with* the data, not proved by it.
**(c)** The permutation was run on the 90 intervention rows only. Extending the conclusion to C1's
detection performance is an inference from the shared encoder and shared channel, **not a second
measurement**; `detection.csv` was not permuted.

### 3.2 Three dated precisions on the measured outcomes (recorded 2026-08-13, after §3.1)

**§3 is unchanged. No estimand, threshold, inequality, resampling unit, alpha or minimum effect
moves.** C1-int's hurdle remains **0.50** and the failure against it remains unambiguous. What
follows corrects one *description* of an already-published number, and records two measurements taken
on already-published artefacts.

#### (a) "Below the null" was the wrong description, and it misled in the harmful direction

§3 records the C1-int random null as **0.25**, "two independent inequalities". The marginals confirm
that premise: `P(rank_a_ok) = 0.4889` and `P(rank_b_ok) = 0.5222` — each inequality on its own is at
chance, and their product is `0.2553 ≈ 0.25`. **What fails is the independence, and it fails
structurally.**

There are therefore **two** reference points, not one:

| reference | what it describes | predicted double-flip rate |
|---|---|---:|
| **random scorer** | each inequality an independent coin flip | **0.25** |
| **coherent scorer, blind to the specification** | one ordering of `(x, y)`, the same whichever of A or B is presented | **0** |

The second follows from arithmetic, not from a model: if `E_A(x) − E_A(y)` and `E_B(x) − E_B(y)`
carry the same sign, then `E_A(x) < E_A(y)` and `E_B(x) > E_B(y)` cannot both hold — **exactly one
does**, and the double-flip rate goes to zero. Measured: **77 of 90 rows satisfy exactly one**.

Measured double-flip rate — **0.03333** (§3's estimand: the median over the three checkpoints) and
**7/90 = 0.0778** (the pooled raw count). **Both sit at the coherent-blind-scorer null of 0, slightly
above it.** Neither is "below a null": the applicable reference for an energy that orders coherently
is 0, not 0.25.

**The phrase "below the 0.25 null" is withdrawn from every text in this repository.** It suggested a
pathology — an energy performing worse than chance — where the measurement says something else and
more specific.

**The positive reading, which is the point.** Landing on the coherent-blind-scorer null is a
**characterisation of the model, not an absence of one**. The statement the data supports is:

> **The learned energy behaves like a coherent scorer that is largely insensitive to the
> specification.** It orders each trace pair consistently; that ordering does not invert when the
> `Never` conjunction it is conditioned on is exchanged.

This is corroborated independently by the permutation ablation (below): the channel is read — all 360
energies move, 49 of 90 rows change cell — but a stranger's property set produces flip statistics
indistinguishable from the true one.

#### (b) Equal budget did not produce equal convergence, so §4.8's stated rationale is false

§4.8 fixes the budget in optimiser steps rather than epochs and justifies it: *"if the arms
undertrain, they undertrain equally."* Measured on the committed artefacts:

| arm | `best_step` (budget 1500, dev evaluated every 250) |
|---|---|
| **global** | **1500 · 1500 · 1500** — all three head checkpoints peak at the **last evaluation** |
| event-only | 1000 · 500 · 1000 |

All eight global grid points at seed 0 peak at 1250 or 1500, never earlier. **The global arm was
still improving when the budget ran out; the control had plateaued.** The budget was equal — which is
what §4.2 requires and what was delivered — but **the convergence was not**, so the quoted rationale
is **empirically false**.

**§4.8 is not rewritten.** The sentence was false when it was written, and it is the measurement that
establishes this; replacing it would erase the fact that the frozen contract asserted something the
data later contradicted. It stands, with this correction beside it.

#### (c) Under-training runs against the global arm, so C1's margin is conservative

The corollary of (b), to be written **beside the margin every time it is quoted**: the arm that was
still improving is the one C1 rests on. More optimisation would be expected to raise its AUROC, not
lower it. **C1 therefore clears its floor by 0.022207 under a budget that disadvantages it**, and the
margin is more likely understated than inflated. This weakens no claim and strengthens none — it
fixes the direction of a known bias, which a reader would otherwise have to guess.

## 4. Control definitions (executable)

### 4.1 Within-spec ranking-flip intervention (C1-int)

Absolute energies are **not** comparable across specs: same-spec margin training leaves an arbitrary
per-spec offset. The intervention therefore uses **within-spec rankings only**.

A valid quadruple is `(trace_x, trace_y, spec_A, spec_B)` where:

- **`spec_A` and `spec_B` share the identical FSM and labelling and differ only in one
  `Never` conjunction.** This is what makes the intervention specific: each trace's derived state input is
  then *bit-identical* across A and B, so a ranking flip cannot come from a changed rollout — only
  from the property encoding.
- both traces are legal under the shared FSM;
- the L1 labels **swap**: under `spec_A`, `x` valid and `y` invalid; under `spec_B`, `x` invalid and
  `y` valid.

**Frozen Option-4 construction.** C1-int is an intentional held-out cohort, not an opportunistic scan
of ordinary examples. On an eligible held-out FSM, A and B have bit-identical `RespondWithin` and
`Reach` slots (including deadlines and roles) and differ in exactly one field: A's `Never(P_A)` is
replaced by B's `Never(P_B)`, with `P_A != P_B`. Exact BFS/DP over
`FSM × monitor(A) × monitor(B)` searches the two language differences
`L(A) − L(B)` and `L(B) − L(A)` and returns `x` and `y` deterministically. Absence after complete
bounded reachability proves the FSM ineligible; it is not confused with a failed sampling budget.
Generation continues under the held-out intervention quota until exactly 30 distinct `fsm_hash`
roots are registered. This should arise naturally from §1.5's paired A/B synthesis, but the explicit
registry and audit remain mandatory evidence.

Success requires `E_A(x) < E_A(y)` **and** `E_B(x) > E_B(y)`. Per-spec offsets cancel.

Frozen registry: one quadruple per selected held-out `fsm_hash`, audited for identical canonical FSM,
exactly-one-`Never` change, identical other slots, legal traces, opposite L1 labels, no train proximity
cluster, and uniqueness of both language-difference witnesses; exactly one result row per
`intervention_root_id × checkpoint_seed`.

#### 4.1.1 What this construction can and cannot probe — a structural result (2026-08-14)

**Theorem. Any registry satisfying §4.1 is 100 % T2, and can contain no T1 and no T3 quadruple.**

*Proof.* Let `(x, y, spec_A, spec_B)` satisfy §4.1: A and B share the FSM, the labelling, every
`RespondWithin` and the `Reach`, and differ in exactly one `Never`; `y` is invalid under A and valid
under B. Then `y` cannot violate a **transition** — that depends only on the FSM, which is identical,
so `y` would be invalid under B too. `y` cannot violate a **`RespondWithin`** or the **`Reach`** —
both are bit-identical between A and B, with the same consequence. Its only remaining violation under
A is therefore `Never(P_A)`, which is precisely the T2 construction. The same argument applies to `x`
under B. ∎

The frozen 30-root registry was measured against this and is **30/30 T2 on both sides of every
quadruple** — the measurement confirms the theorem rather than discovering it.

**What it means for C1-int, and it is a statement about the control, not about the model.** The
intervention is structurally confined to the safety (`Never`) tier and is **blind to T3** — the tier
where the specification channel demonstrably carries the ordering (`docs/attribution-results.md`:
scrambling that channel drops T3 detection below the event-only control's upper bound, while
scrambling the dynamics channel *raises* it). Mechanically, write the within-specification gap as
`D + P_A` and `D + P_B`, where `D` is the dynamics-driven part and is **the same term on both sides**
because §4.1 makes the dynamics inputs bit-identical; a flip requires `P_A` and `P_B` to **straddle**
`−D`, and on the one tier the control can occupy, `D` is large.

This does **not** say the control cannot succeed — a flip is mechanically available on T2, and 7 of
90 rows achieved one. It says the control **can only ever probe one of the three tiers, and not the
one where the channel matters most**, so a near-zero flip rate is weaker evidence about the model
than it appears. Two consequences follow directly:

- **No training budget changes which tier the control probes.** That is fixed by the construction,
  not by optimisation, so a longer-budget rerun could not resolve the ambiguity.
- A T3-capable successor must vary exactly one **`RespondWithin`** instead of one `Never`; the
  symmetric argument shows such a registry would be 100 % T3. It is specified and deferred in
  `ISSUES.md`, on measured grounds.

*A control confined by construction is information about the control.*

### 4.2 Event-only control (C1)

Because L3 now receives dynamics-derived states, a "trace-only" model is ambiguous: keeping those
states leaks specification-independent dynamics *and* the transition structure, while dropping them
changes more than spec conditioning. The control is therefore declared **event-only** — the raw event
sequence, no states, no spec — capacity-matched (same encoder family, parameter budget within 5%,
same data, same loss, same tuning grid).

C1 is scoped accordingly: beating this control shows the model uses more than event statistics. The
property-specific evidence comes from **C1-int**, not from C1.

### 4.3 Local-window baseline (C3)

Identical to the global arm in encoder, spec access, **aggregation, positional inputs**, loss,
capacity and tuning grid. The **only** difference is a receptive-field mask: each per-step term may
attend to one event plus its two adjacent states, and nothing else. Pooling stays whatever the global
arm uses (`Σ_t`), because changing pooling as well would confound the comparison that C3 rests on.

### 4.4 Localisation readout (C2)

`e_t = Σ_p e_{t,p}`; predicted witness = `argmax_t e_t` over unmasked steps; the energy sign is fixed
so that higher = more violating. Metrics: exact-step accuracy and within-±1 accuracy, on
single-violation instances only.

- **Position-only baseline**: predicts the training-set modal witness position conditioned on
  `(tier, horizon)`; no trace access, no spec access. This is the baseline C2 must beat.
- **Ground truth is `Verdict.violation_index`**, never `Record.corrupted_index` — the latter stores
  the *trigger* for T3, and using it would silently score localisation against the wrong step.
- C2's wording is bounded accordingly: beating this baseline shows localisation **beyond the declared
  tier-and-horizon prior**. It cannot exclude a spec-conditioned positional shortcut; a no-trace,
  spec-conditioned position control would be needed for that, and is not run this cycle.
- *The spec-only localisation control is removed.* It cannot predict a position from a scalar mean
  label, and has no meaning for structurally unseen spec identities.

### 4.5 Decoy balance audit (C3)

For the matched T3 cohort, per family, negatives versus their twins:

| Feature | Statistic | Tolerance |
|---|---|---|
| response-event count | mean absolute difference | ≤ 0.50 events |
| response timing | total-variation distance between position histograms | ≤ 0.10 |
| event 3-grams | total-variation distance between multiset frequencies | ≤ 0.10 |
| `(state, event, next-state)` triples — the local arm's actual context | total-variation distance | ≤ 0.10 |

**Audit success is a condition for interpreting C3.** If any tolerance fails, C3 is reported as
**descriptive only**: the numbers are published with the failed audit beside them, and no claim about
global-versus-local reasoning is made.

**C3 is descriptive by construction, and this is now known in advance (2026-07-28).** The counterfactual
coupling contract requires every T3 negative's twin to be at event-level Hamming distance exactly 1.
For a `RespondWithin` violation, the single edit that makes the trace valid *is* the one that supplies
the response — so twins structurally carry more response evidence than their negatives. The legacy
pilot corpus confirmed the mechanism (mean signed difference `+0.68`; 60 of 120 pairs at exactly
`+1`; arbiter response-count MAD rising from `0.22` at `n_per_tier = 25` to `1.14` at 150), but these
numbers are pilot evidence, **not results for the revised corpus defined in §1**. The revised audit is
still run and published. The coupling contract and causal decoy balance remain incompatible for T3,
so C3 is reported as descriptive only; this is a pre-declared design consequence, not a surprise
failure.

#### 4.5a The grouping axis, revised 2026-08-18 (R1) — the rule as written is not executable on the corpus it audits

**What changed.** §4.5 above says "per family". That word names `traces.Record.family`, the three
archetypes (`arbiter`, `handshake`, `bounded_counter`) of the **legacy v1** generator. The frozen
corpus this section is supposed to audit — `data/corpus_v2/`, defined in §1 — has **no `family` field
and no synonym**: its roots come from constructive stratified FSM sampling, an axis unrelated to those
archetypes. §4.5's own instruction, *"The revised audit is still run and published"*, therefore could
not be carried out at all.

**Why this is revised rather than worked around.** This repository's rule for touching a frozen
document is that a rule must be **literally unexecutable**, which is what justified the four earlier
revisions. This one names a field that does not exist in the data it governs. The alternative —
silently substituting a grouping axis in the code — would be exactly the invisible revision the freeze
exists to prevent.

**What is revised, and what is not.**

> **The grouping axis on the revised corpus is `horizon` (`{22, 30}`), and the pooled cohort is
> reported beside it.**

- **The four tolerances do not move.** `0.50`, `0.10`, `0.10`, `0.10`, exactly as tabled above. This
  revision changes *how the cohort is partitioned*, never what is measured or what counts as a breach.
- **`horizon` is chosen for §4.5's own reason.** "Per family" existed so an imbalance inside one
  stratum could not be diluted by the others. On this corpus `horizon` is what partitions the timing
  distributions — which is precisely what two of the four statistics measure — and it splits the T3
  cohort evenly, 4 264 pairs each.
- **Scope**: the 8 528 T3 pairs, with the `test_structural` subset (1 648) reported separately, since
  that is the split C3 is measured on. Every pair in this corpus is counterfactually coupled by
  construction, so "the matched T3 cohort" is the whole of T3 here; there is no `regime` field to
  filter on and none is invented.
- **C3's status is untouched.** §4.5 already reports C3 as descriptive only, for a reason independent
  of this audit's outcome. Nothing here can change that, in either direction.

**Prediction recorded before the revised audit is run.** The **response-event count** tolerance is
expected to **fail**. §4.5 above states the mechanism that forces it: for a `RespondWithin` violation
the single edit that makes the trace valid *is* the one supplying the response, so twins carry more
response evidence than their negatives by construction. An audit that passed would be more surprising
than one that fails, and would itself need explaining.

### 4.6 Encoder architecture and shared tuning grid (committed 2026-08-12 in `ffa31af`, post-tag — dating corrected in §4.7)

**Why this is a post-tag revision, stated plainly.** §4.2 and §4.3 require every control to share "the
same tuning grid" and "the same encoder family, capacity" as the main arm. Neither the grid nor the
architecture was ever written down, which made that equality unverifiable — the `pre-registration`
tag was posted on 2026-08-08 with both still open, and it should not have been. They are declared
here, under rule R1's requirement of a visible commit stating what changed and why.

**What this does and does not cost.** No L3 model exists, no training has run, and no result of any
kind has been produced — so nothing declared here can have been influenced by an outcome, which is
the substance the pre-registration is meant to protect. What is lost is the cleanliness of the audit
trail: a reader must now check two artefacts (the tag, and this revision) instead of one.

#### Architecture (O3-ARCH)

A **non-causal Transformer encoder**. Fixed here:

| | |
|---|---|
| layers | 4 |
| `d_model` | 128 |
| heads | 4 |
| `d_ff` | 256 |
| dropout | 0.1 |
| positional | learned absolute embeddings over `T_MAX = 30` |
| output | linear head emitting `e_{t,p}` per step `t` and property slot `p` |
| pooling | `Σ_t`, unchanged across every arm (§4.3) |
| target size | **< 1,000,000** parameters; verified and recorded before the first training run |

**The deciding argument is C3, not performance.** §4.3 requires the local-window control to be
identical to the global arm in encoder, aggregation, positional inputs, loss and capacity, with the
**only** difference being a receptive-field mask. A recurrent encoder cannot satisfy that: recurrence
sees the whole prefix by construction, so a "local" variant would be a *different architecture*, and
the comparison C3 rests on would be confounded by more than the mask. A dilated convolutional encoder
fails for the neighbouring reason: shrinking the receptive field changes depth, hence capacity. In an
attention encoder the local window **is** a mask — same weights, same shapes, same parameter count,
same optimiser — so §4.3's "only difference" is literally true rather than approximately true.

The C3 mask is a band of width 3: position `t` attends to `{t-1, t, t+1}` and nothing else.

The C1 event-only control (§4.2) uses the same encoder with the state-marginal and specification
inputs removed. Because that removes embedding parameters, `d_ff` is adjusted for that arm alone to
land inside §4.2's **±5 %** capacity band, and both counts are recorded in the frozen config. No other
axis differs.

#### Shared tuning grid (O3-GRID)

A **minimal factorial grid, 8 configurations, identical for every arm** — global, event-only and
local-window:

| axis | values |
|---|---|
| learning rate | `{3e-4, 1e-3}` |
| weight decay | `{0.0, 1e-2}` |
| margin | `{0.5, 1.0}` |

A factorial product is chosen over a hand-picked list of named configurations because the requirement
is **equality across arms**, not coverage. A product is identical across arms by construction and can
be checked at a glance; a curated list has to be kept in step by hand, in the same order, in three
places.

- **Selection metric**: paired ranking accuracy on the **dev** split, the same metric for every arm.
- **Tie-break**, deterministic and declared in advance: lowest learning rate, then lowest weight
  decay, then lowest margin.
- **Every arm runs all 8 configurations.** Selecting a different number per arm would silently
  advantage whichever arm got more attempts.
- **No structural-test-split quantity is read at any point during tuning** (rule R9).
- The chosen configuration, the full grid, both parameter counts and the config hash are recorded in
  the frozen training config before the first training run.

### 4.7 The dev split and the `regime` axis (declared 2026-08-12, post-tag)

**Why this is a second post-tag revision.** §4.6 declares the selection metric as "paired ranking
accuracy on the **dev** split", and rule R9 scopes every calibration to "train/dev only". The frozen
corpus contains no `dev` split: `data/corpus_v2/` carries exactly two split labels — `train` (120 FSM
roots, 28,832 pairs) and `test_structural` (60 roots, 7,280 pairs). Separately, §7 keys
`results/detection.csv` on `spec × tier × split × regime × arm × checkpoint_seed` and §3 scopes C1 and
C3 to the "matched regime", but no materialised record carries a `regime` field and Rock 2 never
defined one. Each gap leaves a frozen rule unexecutable as written, so both are closed here under R1's
requirement of a visible commit stating what changed and why.

**What this does and does not cost.** As with §4.6: no L3 model exists, no training has run, and no
result of any kind has been produced, so nothing declared here can have been influenced by an outcome
— which is the substance the pre-registration protects. What is lost is again audit-trail
cleanliness: a reader must now check three artefacts (the tag, §4.6, and this section) instead of one.

#### The dev split

**Carved out of `train`, never out of `test_structural`.** The unit is the FSM root (`fsm_hash`),
because R6 and §1.2 make the root — not the spec, not the trace — the atom of every split. Two specs
sharing a root landing on opposite sides would leak the very dynamics tuning must stay blind to.

> A train root is a **dev** root iff `int(fsm_hash[:8], 16) % 5 == 0`. Every other train root is a
> **fit** root. `test_structural` is untouched.

Realised on the frozen corpus, measured at declaration time:

| | roots | pairs |
|---|---:|---:|
| `train` → fit | 88 | 21,088 |
| `train` → dev | 32 | 7,744 |
| `test_structural` | 60 | 7,280 |

Also verified at declaration time: `dev ∩ test_structural = 0` roots; `dev ∩ C1-int registry = 0`
roots (the 30-root intervention cohort lies entirely inside `test_structural`); and each dev root
occupies its own `near_cluster_id` — 32 clusters for 32 roots — so §1.8's one-root-per-cluster rule
continues to hold inside the carve-out.

The rule is a pure function of the frozen canonical identity, so it is reproducible from the manifest
alone, introduces no new seed, and is blind to every outcome by construction. The `% 5` form reuses
the partition idiom already present in the codebase rather than adding a second convention.

**Composition of the carve-out, measured — and the order it was measured in.** The rule was fixed
first, on the grounds above; the composition below was measured afterwards and is reported whatever it
says. It was not selected for. Had it come out badly skewed, the honest move would have been to record
the skew, not to shop for a modulus.

| | t1 / t2 / t3 | horizon 14 / 22 / 30 | `n_states` 7 / 8 / 9 / 10 |
|---|---|---|---|
| fit (88 roots) | .390 / .372 / .238 | .255 / .372 / .373 | 21 / 22 / 23 / 22 |
| dev (32 roots) | .388 / .372 / .240 | .253 / .374 / .373 | 7 / 11 / 9 / 5 |

Tier and horizon composition track the fit split to within 0.002. The `n_states` stratum counts are
lumpier — 32 roots drawn by a hash residue will not divide four strata evenly — but the deviation is
sampling noise in a rule that cannot see `n_states`, not a systematic tilt. Nothing in §4.6's
selection metric is stratified by `n_states`, so this does not bias configuration choice; it is
recorded because an unrecorded imbalance is the kind of thing a reader should not have to rediscover.

**Dev is a tuning split, not an evaluation split.** It selects among §4.6's 8 grid configurations and
does nothing else. No headline estimand, confidence interval or threshold is computed on it, so §3's
`MIN_HELDOUT_FSMS ≥ 60` does not apply to it — that bound governs headline strata on
`test_structural`.

#### The `regime` axis

The frozen corpus realises **exactly one regime, `matched`**, and does so by construction rather than
by selection: every pair in `pairs.json` is a coupled counterfactual whose positive and negative share
the same canonical spec and the same horizon and differ at exactly one event position — audited over
all 36,112 pairs. This is the executable form of `PLAN.md`'s counterfactual pair coupling contract,
which replaced the v1 corpus's merely distribution-matched pairs.

Consequences, stated so that a reader does not go looking for missing levels:

- `regime` stays in §7's `detection.csv` key with the single declared value `matched`. Keeping the
  column costs nothing and keeps the key stable if a second regime is ever generated; dropping it
  would silently change the registry schema.
- C1's and C3's "matched regime" filter is therefore **satisfied by construction, not by subsetting**.
  It is a no-op on this corpus and is recorded as one, rather than presented as a restriction that
  was applied.
- No claim in §3 is widened or narrowed by this. A corpus carrying an `unmatched` regime would support
  a comparison this cycle cannot make; that comparison is not claimed anywhere.

#### Correction to §4.6's stated date

§4.6 was headed "declared 2026-08-09". The git record shows its commit `ffa31af` is dated
**2026-08-12 02:28:52 +0200**, while the `pre-registration` tag resolves to `c7a53b0`, dated
**2026-08-09 00:56:11 +0200** — a three-day gap between the stated date and the verifiable one. The
heading is corrected rather than left standing: only the commit date can be checked, and an audit
trail whose stated dates disagree with the record it points at is worth less than one that admits the
gap. The substantive guarantee is unchanged and independently checkable — no model, no training run
and no result existed at either date, nor at the time of this section.

### 4.8 Loss constant, batch size and optimisation budget (declared 2026-08-12, post-tag)

Three quantities that §4.6's grid does not contain but that a training run cannot proceed without.
All three are declared here before any model exists, so none can have been chosen to fit a number.
Recorded in the frozen config (`config.py`) and covered by its hash.

**The scale regulariser `α`.** `PLAN.md` freezes the objective as
`max(0, m + E_pos − E_neg) + α(E_pos² + E_neg²)`, and the Rock 3 plan stated that "`m` and `α` belong
to the grid to be frozen". §4.6's grid then froze `learning rate × weight decay × margin`: `α` appears
in the loss, in no grid, and with no value — the loss is not executable as written. `α` is therefore a
**fixed constant, not a tuned axis**, which also keeps §4.6's "8 configurations, identical for every
arm" literally true rather than quietly becoming 16.

> **`α = 1e-2`.**

Without the term the hinge is invariant both to adding a constant to every energy and to rescaling the
whole landscape, so a model can satisfy the margin by growing instead of by separating. `α` must stay
small enough that the hinge — which is `O(m)`, and `m` is `0.5` or `1.0` — remains the term being
minimised, and large enough to bite before the energies run away. At `α = 1e-2` the regulariser
reaches the size of the margin only once `|E|` is around 7, so the landscape is anchored to single
digits while the hinge dominates everywhere a useful solution lives.

**Batch size and optimisation budget.** §4.2 requires the control to share "the same data, the same
loss, the same tuning grid", and the Rock 3 plan adds identical seeds and stopping rule. None of those
was a number, and without one "same data" is unverifiable: batch size decides how many gradient steps
one pass over the corpus produces.

> **Batch size `64`. Budget expressed in optimiser steps, not epochs. Dev evaluation every `250`
> steps; the selected checkpoint is the best dev `paired ranking accuracy`, ties resolved to the
> earliest evaluation.**

Steps rather than epochs because the event-only arm drops the state-marginal and specification inputs,
so one pass over the corpus is cheaper for it than for the global arm; equal epochs would hand the two
arms unequal optimisation, which is the asymmetry §4.2 exists to forbid. Equal steps at equal batch
size is the comparable budget. Resolving dev ties to the *earliest* evaluation keeps the rule from
being nudged by simply running longer.

The step count itself is set from a **measured throughput on the fit split**, before the first
training run, and recorded in the frozen config at that point. Timing how fast the model runs is not a
result, and R9's prohibition is on reading the structural test split, not on measuring wall time. Until
the count is set, `config.FrozenConfig.config_hash()` refuses to produce a hash — an incomplete config
cannot be used to train and then be reconstructed afterwards.

> **Set 2026-08-13, before any training run: `1500` steps.** Measured on the target machine
> (8 logical cores, float64, 64 pairs = 128 traces per batch, at the fit split's mean prefix length of
> 17.2): ~800 ms/step for the global arm, ~450 ms for event-only. The run list is 8 grid points at
> seed 0 plus 2 further seeds for the winner, per arm — 10 runs per arm, 20 in total — putting the
> rock at roughly 5.2 h of training plus ~50 min of dev evaluation.

1500 steps × 64 pairs is **96,000 pair presentations, 0.41 epochs** over the 233,427 fit prefix pairs.
That is a compute-envelope decision, declared in advance and **identical for every arm and every grid
point**, which is the property §4.2 actually requires. It is recorded rather than argued to be
sufficient: if the arms undertrain they undertrain equally, and C1 failing under a declared budget is
a claim outcome, not a protocol violation.

**Selection reads a fixed dev subsample, not all of dev.** A full pass over the 85,540 dev prefix
pairs costs ~18 minutes and would be paid six times per run, twenty runs over — more than the training
it steers. `DEV_EVAL_PAIRS = 2048`, drawn once, stratified, and reused for **every arm, configuration
and seed**. The estimate is noisier than a full pass; the comparison it feeds is exact, which is what
equality across arms requires.

#### Compute precision, and one measurement that decided it

L3 computes in **float64**, like the rest of the project. float32 was implemented, measured and
rejected, and the numbers are recorded because the trade is not obvious: float32 is **3.2×** faster on
the component that dominates a step (the 4-layer encoder, 3761 ms → 1189 ms per forward+backward at
`B = 128, T = 30`; the bilinear head is 55 ms either way).

Two costs were measured against that. The first — `E` drifting **2–4e-6** from the explicit sum of its
own unmasked `e_{t,p}`, over the `1e-6` engineering gate — is pure accumulation order and was fixed by
accumulating the energy in float64 while the network stays in whatever `MODEL_DTYPE` says. The second
decided it: with batches homogeneous in horizon and **no padding at all**, the same trace scored
**5.4e-5** apart depending on how many other examples shared its batch, because float32 CPU GEMM picks
different blocking at different batch sizes. In float64 the same measurement is **5.7e-14**.

A headline energy that depends on its batch mates is not reproducible, and BLAS blocking is not stable
across machines — `results/detection.csv` would carry numbers a rerun could not reproduce. The 3.2× is
bought instead on the lever this section already declares for it: the step budget.

## 5. Relaxation protocol (hard/soft consistency)

**Temperature-scaled softmax over event logits**, `τ ∈ {1.0, 0.5, 0.25, 0.1}`, chosen for its single
scalar knob and clean `τ → 0` limit. To keep the test from being gameable, the following are frozen
too:

- **base logits**: `z_t = log(one_hot(a_t) · (1 − ε) + ε/|Σ|)` with `ε = 0.05`, so scale is fixed and
  not tuned per test;
- **hard pairing**: each soft input is paired with the hard trace it was built from, by id;
- **ties**: `argmax` ties are broken by the lowest event index, deterministically;
- **held-out batch**: a fixed, committed batch id, frozen before any run.

Acceptance, both required:

1. **Vertex equality** — evaluated **directly at simplex vertices** (exact one-hot inputs, not a
   small-`τ` limit): the soft-path energy equals the hard-input energy to `1e-5` absolute.
2. **Interior consistency** — Spearman ≥ 0.95 between soft and hard energy rankings on the frozen
   batch at `τ = 0.5`.

## 6. Repair, planning and search procedures (C4, C5, C6)

**Two task families, one implementation.** Every row carries a `task` column:

| `task` | Start | Success (oracle-confirmed) | Quality metric |
|---|---|---|---|
| `repair` | an oracle-invalid trace | valid, within `B_edit = 3` of the start | edit ratio `d_found / d_opt` |
| `planning` | the discrete prior alone | goal reached **and** no safety constraint violated | plan-length ratio `len_found / len_opt` |

Planning has **no edit-radius constraint** — there is no start trace to stay near. Its search space is
the full event sequence of the instance's horizon, and its budget, arms, seed aggregation and
bootstrap are identical to repair's. `len_opt` comes from the exact product-automaton search, which
returns the **soonest-arriving** valid goal-reaching plan.

**`len` is the index at which the goal is first satisfied** (revised 2026-07-28, before the tag).
It previously counted non-idle actions, for the stated purpose that padding a plan with idles must not
improve the ratio. Steps-to-goal serves that purpose equally — a padded plan arrives no sooner — and
repairs a defect the old rule had under §1.10's idle definition: an open `RespondWithin` countdown moves
the monitor at every step, so **no** step was idle and `len_opt` saturated at the horizon for 53% of
goal-carrying specs, making `len_found / len_opt` trivially ≤ 1 and the median-ratio threshold
unmeasurable. Steps-to-goal is bounded by `k ≤ K_MAX`, so it cannot saturate.

**Goal admissibility, enforced at generation** (`PLAN.md`, Rock 2): a goal is rejected if it is
satisfied by the initial state, by any trace shorter than two steps, or by an all-idle trace; the
deadline must lie entirely inside the horizon; and the exact searches must establish the binding
inequality `cost(goal alone) < cost(goal + constraints)`, so every shortest safe plan pays a strict
cost for respecting the specification rather than walking straight through it.

### 6.1 Budget

**Forward-equivalent units (FEU)**: forward = 1, backward = 2, so one gradient step = 3; one
candidate evaluation = 1. Every arm receives **`B = 300` FEU per instance**:

| Search | Configuration | FEU |
|---|---|---|
| gradient | 100 steps | 300 |
| random | 300 candidates | 300 |
| CEM | population 30 × 10 iterations | 300 |

Equality is **validated at run time**, alongside wall time, population sizes, restarts and oracle
calls.

### 6.2 The search procedures, frozen

FEU parity alone does not pin down the algorithms whose outcomes carry the claim, so:

**The search space is one explicit discrete set, shared by every arm**: the Hamming ball
`H(a⁰, r) = { a : Hamming(a, a⁰) ≤ r }` around the invalid start `a⁰`, with `r = B_edit = 3`.
Defining the prior as "one-hot logits plus `Uniform(0,1)` noise" would have been a **decisive
protocol error**: additive noise leaves the original coordinate strictly largest almost surely, so
random search would snap back to the invalid start every time and gradient would appear to win for
reasons unrelated to landscape quality. Radius membership is **enforced for every discrete and final
candidate**, in every arm — soft iterates are a separate matter, treated at the end of this section.

- **Common to all arms**: identical invalid start `a⁰`; horizon fixed to the instance's; the search
  space above; **stopping** only at budget exhaustion (no early stop, so budgets are comparable);
  **iterate selection** = the best-scoring candidate under the arm's own objective, not the last;
  **no restarts**.
- **Discrete prior** `π(a⁰, r)`: draw `d ~ Uniform{1..r}`, then `d` positions uniformly without
  replacement, then for each a symbol uniform over `Σ \ {a⁰_t}`. Every draw lies in the ball and
  differs from the start.
- **Interior relaxation of the prior**: logits `z_t` with the selected symbol at `+m` (`m = 3.0`) and
  all others at `0` — finite, so gradients can move probability mass, unlike a hard one-hot. At an
  **unedited** position the favoured symbol is `a⁰_t` itself; at an edited one it is the drawn
  replacement.
- **Note on the projection's two spaces**: the per-position deviation is read from `softmax(z_t)`, a
  probability, while the reset writes **logits** back to their start values. Reading probabilities and
  writing logits is intentional, and stated here so an implementer does not "fix" one to match the
  other.
- **Random**: 300 i.i.d. draws from `π(a⁰, r)`.
- **CEM**: population 30, 6 elites, 10 iterations, independent per-step categoricals refit on elites
  with smoothing 0.5, no covariance; initialised at the relaxed start. Every sampled candidate is
  **projected into the ball** by keeping the `r` positions whose sampled symbol is most probable
  under the current categoricals and reverting the remainder to `a⁰`.
- **Gradient**: Adam, `lr = 0.1`, `β = (0.9, 0.999)`, on the event logits initialised at the relaxed
  start. After each step the iterate is renormalised by softmax at `τ = 0.5` (**disambiguated
  2026-08-12 — see "Renormalisation, disambiguated" below; the reading is binding, the constants are
  unchanged**) **and radius-projected**: per-position deviation `1 − softmax(z_t)[a⁰_t]` is computed,
  the top-`r` positions stay free, and every other position is reset to its start logits. The final
  snap is `argmax`; if the snapped trace still exceeds `r`, the smallest-deviation excess positions
  revert to `a⁰`.

#### Renormalisation, disambiguated (declared 2026-08-12, post-tag)

"the iterate is renormalised by softmax at `τ = 0.5`" admits two readings that are not equivalent
over 100 steps, and the frozen text does not separate them:

- **(A) sharpening** — `z ← log_softmax(z / τ)`. `log_softmax` is idempotent on log-probabilities, so
  at `τ = 0.5` each step doubles the logit gaps and renormalises.
- **(B) bounded** — `z ← log_softmax(z)` each step, with `τ` applied where §5 applies it, when the
  objective is evaluated: `log P` is read at `z / τ`.

**(A) is degenerate, and this is arithmetic, not opinion.** The relaxed prior sets a gap of `m = 3.0`;
doubling gives `6 → 12 → 24 → 48`, and in float64 the softmax is **exactly** one-hot — `1 − p_max`
underflows to `0.0` — by **step 4** of 100. Adam's additive `lr = 0.1` step cannot counteract a
geometric doubling, so the arm burns its whole 300-FEU budget without moving. It does not raise, does
not produce a `NaN`, and does not evaluate a single non-finite objective; it simply returns its
starting point while every diagnostic looks healthy.

Measured on the R3.0b pilot (fit split, 32 instances × 3 arms × 3 search seeds = 288 runs,
`results/pilot_l2.json`):

| arm | FEU spent | non-finite evals | runs with ≥1 improving step | mean improving steps /100 | oracle-verified repairs |
|---|---|---|---|---|---|
| random | 300 | 0 | 0 / 96 | — | **85 / 96** |
| gradient, reading (A) | 300 | 0 | 14 / 96 | 0.2 | **1 / 96** |
| gradient, reading (B) | 300 | 0 | 95 / 96 | 78.7 | **84 / 96** |

**Reading (B) is binding** for every arm and both tasks, `repair` and `planning`. No frozen constant
moves: `τ = 0.5`, `lr = 0.1`, `β`, the 100 steps, the projection and the snap are all unchanged. What
changes is only which of two readings of one sentence the implementation must take — and the reading
that is discarded is the one under which C4, C5 and C6 would have measured a gradient arm that never
moved, and reported it as a property of the energy landscape.

This is what the fixed-task L2 pilot exists to catch, and it is the reason `PLAN.md` places that pilot
before the tag. It ran late; it still caught the defect before any claim depended on it.

**One further pilot observation, recorded because it bears on C5's interpretation and not on this
disambiguation.** On this cohort random search is as strong as the gradient arm (85/96 vs 84/96). The
cohort is the paired-corpus negatives, so `d_opt = 1` for all 288 runs by construction — §6.3 already
requires that experiment to be described as *finding one-edit repairs while searching a radius-three
ball*. With `|Σ| = 6` and horizons of 14–30, a radius-3 ball is small enough that 300 draws cover the
one-edit neighbourhood densely. This is a statement about the difficulty of this registry, not about
the landscape, and C5's comparison is scoped accordingly.

#### The planning prior `π_plan` (added 2026-08-08, closing `O5-PLAN-SEARCH`)

Everything above defines `task = repair`, where the instance supplies both an invalid start `a⁰` and
a radius `r = B_edit`. **`task = planning` supplies neither** — §6 says so explicitly — yet all three
arms need somewhere to start. Freezing the protocol without naming that starting law would have left
the random-search distribution, the gradient initialisation, and CEM's initialisation and projection
all undefined, and C5 compares those three arms to each other. **The gap was in the fairness of the
comparison, never in the task**: C6 itself is fully specified — FSM, initial state, specification,
goal, and `len_opt` from the exact product-automaton search, none of which need a start trace.

> **Discrete prior for `task = planning`, `π_plan`.** Start at the FSM's initial state — every FSM has
> one, so the prior is defined for every instance. At each step, draw uniformly among the events that
> are **both** defined at the current state **and** from which a legal completion of the remaining
> horizon exists. No start trace and no radius are referenced; there is no ball, and therefore **no
> projection step in any arm**.
>
> The viability condition is not a refinement. Without it a walk can enter a dead end and have to be
> discarded, which reintroduces a rejection loop and an undeclared bias over positions; with it the
> walk never blocks. The predicate is the same backward legal-suffix table the exact witness
> construction already uses (§1.6), so no new machinery and no new tolerance is introduced.
>
> - **Random**: 300 i.i.d. draws from `π_plan`.
> - **CEM**: population 30, 6 elites, 10 iterations, smoothing 0.5, no covariance, independent
>   per-step categoricals **initialised at the exact per-position marginals of `π_plan`**, computed by
>   forward dynamic programming over `(step, state)` — exactly, not by sampling. No projection.
> - **Gradient**: Adam, `lr = 0.1`, `β = (0.9, 0.999)`, on event logits **initialised at the log of
>   those same marginals**. Softmax renormalisation at `τ = 0.5` as above; the final snap is `argmax`.
>   No radius projection.
>
> Budget, arms, seed aggregation, bootstrap and stopping rule are identical to repair's (§6.1).

**Why this law and not a simpler one.** Three alternatives were considered and rejected on measured
grounds. A uniform draw over `Σ^T` is the most literal reading of §6, but the space is `6^14` to
`6^30` while `len_opt ≤ 10` always, and any draw that picks an event undefined at the current state
falls into the absorbing sink for the rest of the horizon: the random null collapses toward zero, and
C5 would then reward gradient for an initialisation artefact rather than for landscape quality.
Anchoring on a sampled legal trace reuses audited machinery but imports the safety-oriented bias that
sampler documents in its own docstring, so the "no constraint violated" half of C6 would be partly
pre-acquired by the search prior. Anchoring on a deterministic all-idle trace is well defined only
where the initial state has a self-loop — **measured at 49 % of generated roots**, so it is undefined
for half the corpus it would govern.

`π_plan` is defined for every instance, never sink-trapped, blind to the goal, and identical across
the three arms — which is the only property C5 actually requires. Its random null is also directly
interpretable: *how often does a uniformly random legal unrolling from the entry state reach the goal
without violating a constraint?*

**Success is unchanged**: the goal must be reached **and** no safety constraint violated **over the
whole trace**. Because `Reach.k ≤ K_MAX = 10` while horizons run to 30, the unrolling continues well
past the goal, and the suffix must stay legal and safe. `len_found` remains the index of first goal
attainment.

**What is and is not equalised — stated exactly, because the stronger version is false.** Every arm's
**final snapped candidate** lies in `H(a⁰, r)`, and every candidate *evaluated* by random and CEM is
discrete and inside the ball. The gradient arm's **intermediate soft iterates are not**: a
finite-logit position keeps non-zero mass on alternative symbols even after radius projection, so the
factorised rollout it scores puts weight on traces with more than `r` edits. That is inherent to
optimising a relaxation, and building a genuinely count-constrained differentiable DP to remove it
would cost far more than the claim is worth.

So the fairness claim is scoped to the **shared final hard domain**: all arms are judged on snapped
candidates from the same Hamming ball, under the same budget, the same start and the same stopping
rule. The claim that all arms *search* an identical effective space is **retracted** — it was not
true of the soft path, and C5 is worded to compare snapped outcomes, not search domains.
- **Selection is by the arm's own objective** (energy, `−logit(valid)`, or L2's `−log P`). **L1 is
  used only for final evaluation** — otherwise the sampling arms are covertly oracle-guided and C5 is
  meaningless.
- **Seed aggregation**: three independent `search_seed` values per instance × arm; the instance-level
  outcome is the **mean** success over search seeds. Instances are then averaged **within their
  specification**, then specifications within their `fsm_hash`; the per-FSM scalar is the unit
  entering the paired bootstrap (§3).
- **"Best of {random, CEM}"** in C5 is selected **per instance, inside each bootstrap resample**, so
  the comparison is not flattered by picking the better method after seeing the aggregate.

### 6.3 The C4 and C6 registries, and the failure convention

The **headline C4 registry contains only budget-feasible instances**: those for which the
minimum-Hamming product search proves an oracle-valid repair exists within `B_edit = 3`. Instances
whose optimum exceeds the budget are reported in a separate table and excluded from the headline
rate, since no method could succeed on them.

Edit quality is a **paired per-instance ratio** `d_found / d_opt`, defined only on successful repairs;
failures are counted in the success rate, never folded into the ratio as an arbitrary value. Both
numbers are always reported together — a high success rate with large edits is a different result
from a low rate with minimal edits, and neither is reported alone.

**The `d_opt` histogram is published, and the experiment is described by what it actually is.** If
repair starts are drawn from the paired-corpus negatives, each one has a known Hamming-distance-1
valid twin by construction, so `d_opt = 1` for that whole cohort. Describing such a run as "repair
within radius three" would overstate it: the honest description is **finding one-edit repairs while
searching a radius-three ball**, and the histogram of `d_opt` over the registry is reported so a
reader can see the difficulty distribution rather than take the radius as the difficulty.

**C6's registry follows the same rule**: it contains only **goal-feasible** instances — those for
which the exact product-automaton search proves a constraint-respecting goal-reaching plan exists
inside the horizon. Instances with no such plan are reported separately and excluded from the headline
rate, since no method could succeed on them. The plan-length ratio `len_found / len_opt` is defined
only on successes, counted by the **first goal-satisfaction index** defined in §6; failures count in
the success rate and never enter the ratio. Success rate and ratio are always reported together.

## 7. Result registries

- **Detection** (`results/detection.csv`): one row per
  `spec × tier × split × regime × arm × checkpoint_seed`. **`arm` is part of the key** — without it
  the full model and the event-only control overwrite each other while a schema check still passes.
  Every declared arm must be present in every evaluation cell.
- **Intervention** (`results/intervention.csv`): one row per
  `intervention_root_id × checkpoint_seed`,
  required by Rock 3's proof — without its own registry, the proof passes while C1-int is never
  measured. Completeness and provenance validated like every other registry.
- **Localisation / baselines**: one row per `instance × arm × checkpoint_seed`.
- **Repair and planning** (`results/synthesis.csv`): one row per
  `task × instance × objective × search × checkpoint_seed × search_seed`, with `task ∈ {repair,
  planning}` and `checkpoint_seed` **nullable** (the model-free L2 arm has no checkpoint).

Every registry is frozen before the runs; a missing or duplicate row is a non-zero exit.

**Provenance.** Each results file is accompanied by one `run_config.json` recording the git commit,
full config, frozen dataset-manifest hash, and checkpoint hash. Before a run, materialised-file hashes
must match §1.9's manifest and checkpoint training metadata must contain the exact train
`fsm_hash`/`near_cluster_id` sets. The run fails if an evaluation root or proximity cluster occurs in
training metadata, if a required provenance field is absent, or if any artifact hash disagrees.

## 8. Figure selection

Example ids for every qualitative figure are **committed before evaluation**, or selected by a
deterministic outcome-blind rule (lowest `instance_id` per stratum). No figure spec prescribes a
result: a flat per-cycle energy on a faulty cycle is plotted exactly as measured.

Figures are regenerated from the `results/` CSVs by one script. That regeneration is itself the
guarantee that a plotted value matches its source row — there is no separate manifest or validation
layer, because it would guard against a failure mode regeneration already rules out.
