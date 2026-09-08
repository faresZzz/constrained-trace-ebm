# Positioning: why a learned energy, and not something else

*Phase -1 deliverable. This document exists to answer, honestly and in one sentence each, the
objections that a reviewer who knows this literature will raise. Where an alternative is better, it
says so. Every citation was fetched during the review; the verification status of each is recorded at
the end.*

---

## 1. The three-level structure of this project

The single most important framing decision. There are three ways to score a trace against a
specification, and this repository builds and compares all three:

| Level | What it is | Cost | Generalises to a new spec? |
|---|---|---|---|
| **L1 — exact, non-differentiable** | the symbolic checker: walk the FSM, run the property monitor | linear in trace length | yes, but must *compile a monitor* per spec |
| **L2 — exact, differentiable** | relax events to distributions, propagate through the transition tensor, compute `−log P(spec satisfied)` exactly by the forward algorithm over the (state × monitor) product | polynomial | yes, but still must *compile a monitor* per spec |
| **L3 — learned, spec-conditioned** | `E_θ(spec, trace)`, with the transition table and the properties read as **inputs** | one forward/backward pass | **this is the object of study** |

L2 is the pivot of the whole design, and it was not in the original plan. It is
[semantic loss](https://arxiv.org/abs/1711.11157) (Xu et al. 2018) instantiated on our property
class: in general, computing the probability that a logical formula is satisfied requires weighted
model counting, which is #P-hard — but our properties are checkable by a *linear monitor*, so the
satisfaction probability under a factorised distribution over events is exactly computable by dynamic
programming over the product automaton. Polynomial, differentiable, decomposable per step.

Why this matters more than anything else in this document:

1. **L2 is an exact-objective control, not a skyline.** An earlier revision of this document called
   it "the best possible energy landscape". That was wrong: an exact objective is not the easiest
   objective to optimise, and a smoother learned surrogate can beat it at gradient descent. L2
   answers a different question — *what does gradient repair achieve when the objective is exactly
   right?* — under identical initialisation, optimiser, budget and stopping rule, and crossed with
   {gradient, random, CEM}. Failure on L2 is scoped to that mean-field relaxation and that protocol,
   never to "the problem geometry".
2. **L2 generalises across the whole grammar, and so does L1.** A second early error: claiming that
   only L3 handles unseen specifications. A *generic* monitor compiler covers every specification
   expressible in this fixed, small grammar — where "the grammar" always means the **`M_MAX`-accepted
   bounded** one: a specification whose compiled product monitor exceeds 128 states is outside what
   this project handles, and is rejected rather than truncated. What L3 offers is narrower — and
   narrower still than an earlier phrasing suggested: given an **exact dynamics rollout**, it
   **amortises the property monitoring and satisfaction computation** into one forward/backward pass
   from the raw property encoding, and **induces that part** from examples instead of being given the
   compiler. It does not amortise the whole computation, and it is not asked to induce FSM semantics.

Exactness also has bounds worth stating here: the satisfaction probability is exact under the
mean-field law `q(a₀..a_{T−1}) = ∏_t softmax(z_t)`, computed over the **joint** (FSM state ×
product-monitor state) law with an absorbing rejecting sink. Marginal state propagation is not exact,
and conjunctive satisfaction is not a product of per-property probabilities. Polynomial cost holds
only under declared bounds on property count and deadline length.

The research question, stated precisely:

> Can a learned, spec-conditioned energy induce from data what an exact monitor compiler plus dynamic
> program computes — and does the induced landscape support gradient-based **repair and goal-directed
> planning under constraints**?

Planning is not a separate mechanism here. A goal is written in the same property language as the
constraints — `Reach(props, k)`, "some state within `k` steps satisfies every prop in `props`" —
occupying one more slot flagged `goal`, and therefore entering the model through exactly the channel
the constraints use.
The finite-state machine is then a **known, exact world model**, the energy is the **cost**, and
gradient descent on the relaxed action sequence is the **planner**, with an exact product-automaton
search supplying the shortest valid plan as the optimality reference. That is the same loop §5 of this
document describes from the world-model literature — here in a form where every plan can be certified.

## 2. Why an EBM and not X

Adversarial by design: each entry states where the alternative genuinely wins.

**SAT/SMT and bounded model checking** ([Biere et al. 1999](https://doi.org/10.1007/3-540-49059-0_14),
[de Moura & Bjørner 2008](https://doi.org/10.1007/978-3-540-78800-3_24)). *Where it wins:* sound and
complete to the bound — an UNSAT answer **certifies absence**, which a learned energy can never do;
it also handles disjunctive global constraints whose energy landscapes are flat or riddled with local
minima. *Where the energy wins:* a differentiable repair *direction*, and no per-instance formula to
re-encode. *In this repo:* not implemented — at this scale it plays the same role as the exact
planner, for an extra dependency. Named here so the omission is deliberate, not accidental.

**Symbolic planner / product-automaton search** ([Vardi & Wolper 1986](http://lics.siglog.org/1986/VardiWolper-AnAutomataTheoretic.html)).
*Where it wins:* everywhere on correctness — it is exact and complete. *This is not a competitor: it
is the oracle.* The energy's only possible edge is computational amortisation across many similar
specs, plus a continuous "how far from valid" signal that a graph search does not produce.

**Autoregressive transformer trained on valid traces.** *Where it wins:* single-forward-pass
inference, no optimisation loop. *Where it loses, with evidence:* transformers solve compositional
tasks by pattern-matching linearised subgraphs rather than by systematic algorithm, and accuracy
collapses as constraint depth grows ([Dziri et al. 2023](https://arxiv.org/abs/2305.18654));
LLM plan generation falls short on automaton-style planning domains
([Valmeekam et al. 2023](https://arxiv.org/abs/2206.10498)). A rejected sample yields no
localisation and no repair. *In this repo:* **not implemented this cycle** — it tests a different
question (valid-trace modelling) and validates none of the claims, for substantial implementation and
tuning cost. Declared as an omission, with the failure mode taken from the literature rather than
re-demonstrated.

**GFlowNets** ([Bengio et al. 2021](https://arxiv.org/abs/2106.04399)). *Where it wins:* sampling
*diverse* valid traces proportionally to a reward, where energy descent collapses into one basin.
*Why it is not the right comparison:* it consumes a scalar reward — plausibly *our* energy. The
natural framing is "a GFlowNet using this energy as reward", i.e. future work, not a rival.

**Discrete diffusion and diffusion planners** ([D3PM, Austin et al. 2021](https://arxiv.org/abs/2107.03006),
[Diffuser, Janner et al. 2022](https://arxiv.org/abs/2205.09991)). *Where it wins:* this is the
closest architectural competitor — iterative, non-causal refinement of a whole sequence is
structurally very near gradient descent on a relaxed trace, and diffusion planners have demonstrated
globally consistent long-horizon synthesis at a scale these toy FSMs will never reach.
*Where the energy wins:* an explicit, interpretable scalar that is decomposable per step and
checkable by an exact oracle, rather than a black-box denoiser whose reverse steps carry no guarantee
of respecting the transition tensor. *In this repo:* **not implemented — declared as a limitation.**
Claiming otherwise would be dishonest.

**Neuro-symbolic differentiable constraint layers**
([SATNet, Wang et al. 2019](https://arxiv.org/abs/1905.12149);
[semantic loss, Xu et al. 2018](https://arxiv.org/abs/1711.11157);
[DeepProbLog, Manhaeve et al. 2018](https://arxiv.org/abs/1805.10872)). *Where it wins:* these
*are* differentiable surrogates for constraints, and semantic loss is a provably consistent
probabilistic relaxation rather than a learned scalar. This is the sharpest threat to the novelty of
"differentiable constraint scoring". *The honest resolution:* we do not compete with semantic loss —
**we build it, as L2, and use it as the exact-objective control** (§1). The learned energy's distinct job is to read
a *varying* specification as input, which none of these do: SATNet targets a fixed MAXSAT structure
per problem class, and DeepProbLog's exact inference does not survive growth of the logic program.

**Learned heuristics guiding exact search**
([Gasse et al. 2019](https://arxiv.org/abs/1906.01629),
[NeuroSAT, Selsam et al. 2018](https://arxiv.org/abs/1802.03685)). *Where it wins:* the strongest
form of the "why not just help the solver?" objection — it keeps the solver's soundness and
completeness *exactly*, and uses learning only for speed. *The honest answer:* it still needs a
symbolic encoding of the spec and a search loop per instance, and it produces no continuous
"how wrong, and where" signal that doubles as a repair objective. This objection is not defeated; it
is a different, also-valid research programme.

**And the plainest one: why not a classifier plus search?** Two claims that appeared in an earlier
revision of this document have been **retracted**, and the honest version is narrower.

*Retracted 1: "gradients with respect to the trace are unique to an energy."* False — a differentiable
classifier's logit yields trace gradients just as well. That is why the classifier logit is a
**control arm** in the repair experiment rather than a foil.

*Retracted 2: "summed per-step terms give fault localisation for free."* Also false: under global
supervision of the summed energy, the allocation across steps and property slots is mathematically
**unidentifiable**, and the compositional-energy literature does not make internal terms semantically
interpretable. Localisation is an **unsupervised diagnostic that must be measured**, against
a position-only baseline.

*Note, 2026-08-20: the "earlier revision" predates this file's first and only git commit
(`c7a53b0`, 2026-08-09), so these retractions are attested by this text alone — no earlier
version is recoverable from the repository's history.*

What survives: an unnormalised energy imposes no partition function and therefore no tractable
factorisation, so the score may depend on the whole trace at once; the move set at inference is
defined by the gradient rather than by hand-designed discrete edits; and the same object serves as
both the score and the repair objective. The cost is real — no calibrated probabilities and no
completeness guarantee — which is exactly why the symbolic checker verifies every output.

## 3. The two objections that can sink the project

### "A globally scored energy over a sequence is a CRF from 2001."

**The one-sentence answer.** A CRF is a *normalised, factorised* conditional distribution decoded
exactly by dynamic programming over a *fixed* graph; this is an *unnormalised, non-factorised* energy
minimised by gradient descent in a relaxed space, with the constraint system itself supplied as an
input rather than compiled into the graph.

[CRFs](https://dl.acm.org/doi/10.5555/645530.655813) (Lafferty et al. 2001) define
`p(y|x) = exp(−E(y,x)) / Z(x)`, and `Z(x)` is only computable because the energy decomposes over
low-treewidth cliques — which is what makes forward-backward and Viterbi exact.
[LeCun et al. 2006](https://cs.nyu.edu/~sumit/publications/assets/ebmtutorial.pdf) place CRFs
explicitly inside the EBM framework and mark the fork: energies need not be normalised, and
margin-based training sidesteps the partition function entirely. We are on the unnormalised side, and
the honest price is that we are **not** a calibrated probability model over traces.

**Do not overstate this rebuttal.** A tempting version — "a CRF cannot express a property spanning
non-adjacent steps" — is false, and a formal-methods reader would say so: a bounded-response property
*is* exactly expressible in a chain CRF whose label space is augmented with the property monitor's
state. That is literally how runtime monitors work. The correct, harder answer:

> Yes — a CRF over (state × monitor) solves this exactly. But **building that monitor is the symbolic
> verification we are using as ground truth.** The point is to learn a scorer that *reads* the
> specification, not one for which the monitor must first be compiled. And no CRF does gradient
> descent in a relaxed trace space.

### "This is Hopfield & Tank 1985 with a neural network."

**The one-sentence answer.** Hopfield & Tank hand-designed one energy per problem instance and
descended it with fixed weights; here the energy is *learned* and *conditioned on the instance*, so a
single trained network must generalise to constraint systems it never saw.

[Hopfield & Tank 1985](https://link.springer.com/article/10.1007/BF00339943) already did gradient
descent on a continuous relaxation of a discrete combinatorial problem — the *mechanism* is 40 years
old and we should say so first, before anyone else does.
[Boltzmann machines](https://onlinelibrary.wiley.com/doi/abs/10.1207/s15516709cog0901_7) (Ackley,
Hinton & Sejnowski 1985) made the energy stochastic and *learned*, but the weights encode one fixed
distribution.
[Modern Hopfield networks](https://arxiv.org/abs/2008.02217) (Ramsauer et al. 2020) generalise the
energy to continuous states and show the update rule is an attention step — still fixed associative
memory, not an instance-conditioned checker. What does not exist in this lineage is conditioning on a
*varying problem instance given as input at inference time*.

## 4. Prior art on the mechanism itself: SPEN

This must be stated up front rather than discovered by a reviewer.
[Structured Prediction Energy Networks](https://arxiv.org/abs/1511.06350) (Belanger & McCallum 2016)
already define this inference procedure: a deep network scores an energy over labels relaxed to the
continuous simplex, and prediction *is* gradient descent on those labels.
[End-to-end learning for SPENs](https://arxiv.org/abs/1703.05667) (2017) unrolls that inference loop
and backpropagates through it; [Deep Value Networks](https://arxiv.org/abs/1703.04363) apply the same
recipe to a learned task-loss surrogate; [input-convex networks](https://proceedings.mlr.press/v70/amos17b.html)
(Amos et al. 2017) are the architectural trick that makes such descent well-posed.

**Verdict.** If the only novelty were "learned energy plus gradient descent on a relaxed discrete
structure", this would be SPEN on a new domain, and a reviewer would be right to say so. What is
actually different, checkably: the relaxed object is a **sequential trace judged against temporal
properties** rather than a fixed-size label vector; the **specification is a per-instance input**;
and an **exact oracle** provides ground truth for both labels and fault location. None of
SPEN/DVN/ICNN do the middle one at all.

**This changes the experimental design, and it is the reason the C5 effort budget is credible.** A
margin loss trains the energy to *discriminate*, not to *be descendable*. So if gradient inference
later fails, the honest conclusion is not "gradient planning fails" but "the energy was trained for
something else". **C5 is therefore scoped explicitly to the margin-trained landscape** — that scope is
what makes a negative result interpretable rather than vague. What ships is margin-trained L3 crossed
with {gradient, random, CEM}, against the L2 exact-objective control and a classifier-logit control,
at equal forward-equivalent budget. End-to-end training through the unrolled optimiser
([Belanger et al. 2017](https://arxiv.org/abs/1703.05667)) and input-convex energies
([Amos et al. 2017](https://proceedings.mlr.press/v70/amos17b.html)) are **pre-declared rescue arms**:
named in advance so that trying them later is not post-hoc fishing, and excluded from
this cycle so that scope does not inflate past what one person can ship.

## 5. The world-model bridge

[LeCun 2022, *A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf)
is not a vision citation here; it is a structural one. Its "Mode-2" reasoning loop is: the actor
proposes an action sequence, the world model unrolls `s[t+1] = Pred(s[t], a[t])`, the cost module sums
**per-step energies**, and gradients of the cost are backpropagated to the action variables — named
there as reasoning by energy minimisation, with a fallback to search when the action-cost map is
discontinuous. Its latent-variable EBM formulation, `F(x,y) = min_z E(x,y,z)`, is inference by
optimisation.

Our pipeline is a literal instance of that loop — actor proposes an action sequence, world model
unrolls it, cost sums per-step energies, gradients flow back to the actions — with one deliberate
difference that is a **feature**:

- **the world model is exact, not learned.** The transition tensor is given, so soft rollout is exact.

And one addition that the toy makes possible and the referenced literature generally cannot offer: an
**exact optimality reference**. The product-automaton search returns the shortest constraint-respecting
plan, so a planning result is reported not only as "goal reached" but as *how far from optimal* — the
metric that separates a planning claim from a validity score.

That matters because of a documented failure mode. The MBRL literature chose sampling over gradients
deliberately — [PETS](https://arxiv.org/abs/1805.12114) cites simplicity and no gradients — and the
reasons are structural: [objective mismatch](https://arxiv.org/abs/2002.04523) between model fitting
and control performance, and model exploitation. Most precisely,
[GRASP](https://arxiv.org/abs/2602.00475) identifies state gradients through a *learned* model as
adversarially brittle off-manifold while action gradients stay well-behaved, with Jacobian
conditioning degrading as the horizon grows, and reports vanilla CEM beating vanilla gradient descent
at long horizon.

Two consequences, both pre-registered rather than discovered later:

1. **"Gradient beats sampling" is not the default expectation** — the literature's default is the
   opposite at long horizon. C5 must *show* it, against a real CEM baseline at equal budget.
2. **This setting is exempt from one documented cause, not from all of them.** With an exact
   transition tensor there is no *learned-dynamics* manifold to fall off, so model exploitation in
   the MBRL sense is removed. It does **not** follow that the landscape is well behaved: the learned
   *energy* has its own off-manifold behaviour, and training on hard tokens while optimising soft
   distributions is itself an input-distribution shift. The narrow, defensible statement is that a
   failure here cannot be blamed on learned dynamics. That is the toy's value: it isolates one of the
   two halves. The sibling project `structured-latent-dynamics` isolates the other — learned dynamics
   with structure.

On composing constraints by summing energies:
[Du & Mordatch 2019](https://proceedings.neurips.cc/paper/8619-implicit-generation-and-modeling-with-energy-based-models.pdf)
and the compositional-generation follow-ups show that conjunctions of *externally specified* energies
correspond to their sum. **That result does not transfer to internal terms of a single learned
energy**, and citing it as evidence that learned per-property terms identify the violated constraint
was an error. The energy here is still written `E = Σ_t Σ_p e_{t,p}`, but step localisation is
*measured* as a diagnostic against baselines, and property-axis localisation is out of scope this
cycle. [Implicit BC](https://arxiv.org/abs/2109.00137) (Florence et al. 2021) is the argument that
energy/implicit models fit discontinuous, set-valued mappings better than explicit regression.

## 6. Per-step scoring for error localisation: who did it first

Process supervision is well studied for language-model reasoning chains:
[Lightman et al. 2023](https://arxiv.org/abs/2305.20050) show per-step reward beats outcome-only
supervision, and ProcessBench targets first-error localisation specifically, finding that strong
models still struggle to locate the first faulty step even when given a gold solution.

**How this work differs, stated narrowly:** those are discriminative or generative *step classifiers*
over natural-language reasoning, evaluated against human or model-written labels. Here the per-step
score is a term of a **single global energy that is then descended to repair the trace**, and the
ground truth for both the label and the fault location is an **exact symbolic checker** rather than an
annotation. The nearest published hybrid of a learned energy with deterministic constraint penalties
is [arXiv:2605.18871](https://arxiv.org/abs/2605.18871), which does not frame itself around per-step
localisation.

## 7. The novelty claim, stated as weakly as it deserves

Searches for energy-based models applied to formal-methods artifacts — traces, automata, temporal
logic, model checking, hardware verification — returned no genuine intersection: hits were either
"energy automata"/energy games (an unrelated sense of the word), SMT-based verification *of* neural
networks, or physical power-anomaly detection.

The honest formulation, and the only one that goes in the README:

> We found no published work combining energy-based trajectory scoring with exact model-checking
> verification as ground truth.

Not "nobody has done this". Absence of evidence from a search is not proof of absence.

## 8. Verification status of citations

*Cycle 1-2 claims C1, C1-int, C3, and C6 are reworded after a structural audit — see [`docs/cycle3-reframing.md`](cycle3-reframing.md).*

**Fetched and verified.** Lafferty et al. 2001 (ACM record) · Hopfield & Tank 1985 (Springer) ·
Ackley/Hinton/Sejnowski 1985 (Wiley) · Ramsauer et al. 2020 · Belanger & McCallum 2016 ·
Belanger et al. 2017 · Gygli et al. 2017 · Amos et al. 2017 (PMLR) · Bengio et al. 2021 ·
Austin et al. 2021 · Janner et al. 2022 · Wang et al. 2019 · Xu et al. 2018 · Manhaeve et al. 2018 ·
Selsam et al. 2018 · Gasse et al. 2019 · Dziri et al. 2023 · Valmeekam et al. 2023 ·
Chua et al. 2018 · Lambert et al. 2020 · Du & Mordatch 2019 · Florence et al. 2021 ·
Lightman et al. 2023 · GRASP.

**Partially verified — re-check before quoting in public.** LeCun et al. 2006 tutorial (the PDF
fetch returned undecoded binary; its CRF framing was confirmed only via extracted snippets, so the
exact wording must be re-read before any quotation). LeCun 2022 (the OpenReview PDF serves a
bot-check page to automated fetches; content was verified against an identical mirrored copy, so the
section and equation numbers should be re-checked against the official PDF).
Biere et al. 1999 and de Moura & Bjørner 2008 (DOIs resolve and titles cross-check, but the body text
sits behind a paywall). Vardi & Wolper 1986 (no DOI exists; the LICS page confirms bibliographic
data only). ProcessBench and arXiv:2605.18871 (confirmed via search extraction, not a full fetch).

**Named from background knowledge, not fetched.** Tsochantaridis et al. structured SVM, cited only as
a link in the lineage chain.
