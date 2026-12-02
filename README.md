# constrained-trace-ebm

An energy-based model that learns to score execution traces of finite-state machines against a
temporal specification, with an exact symbolic checker as ground truth. Inspired by the public
framing of [Logical Intelligence's Kona](https://logicalintelligence.com/kona-ebms-energy-based-models)
energy-based reasoning model; nothing here reproduces Kona itself.

The learned energy `E_θ(spec, trace)` takes the machine's transition table and its temporal
properties as inputs and scores traces: low energy for valid ones, high for violations. Because the
energy is a sum of per-step terms, it can also point at *where* a trace went wrong; because it is
differentiable in a relaxed event space, a faulty trace can in principle be repaired by gradient
descent, with the exact checker verifying every candidate. The testbed is synthetic finite-state
machines produced by the repository's own constructive generator: 180 canonical roots, 7 to 10
minimal states each.

This is a research project in progress, not a finished artifact. What the measurements support so
far is narrower than the idea above. In the first architecture the temporal properties are an input
but never reach the trace encoder, so it cannot be said to read its specification
([`docs/cycle3-reframing.md`](docs/cycle3-reframing.md)); a later model (cycle 3) does read a
temporal rule on a sealed test, under a protocol rewritten after a first failure; and gradient
descent on a learned energy does not repair traces yet, only a greedy search does, partially. Each
of these is detailed below.

## Why this project exists

I wanted to study energy-based models on a terrain where the ground truth is exact. Most EBM
applications score images or text, where "correct" is a matter of taste. A state machine with a
temporal specification is the opposite: a symbolic oracle decides validity exactly, in linear time,
so every learned score can be checked against a hard answer, and claims about the model can
be measured instead of argued.

The project also connects to a question I care about in world-model research: when gradient-based
planning fails, is the model wrong or is the cost function wrong? Here the dynamics are known and
exact, so only the cost is learned. A sibling project, `structured-latent-dynamics`, isolates the
other half.

The third reason is methodological. I used this project to practice pre-registered measurement:
for the first two cycles, decision rules, thresholds and controls were frozen in a git-tagged commit
before the first training run, and results, including negative ones, are published as measured. The
third cycle is exploratory and says so. The discipline is part of what I wanted to learn, not
decoration around it.

## The idea in one diagram

There are three ways to score a trace against a specification:

- **L1** — the exact symbolic checker. Fast, exact, not differentiable.
- **L2** — the same semantics made differentiable: propagate the joint (FSM state × monitor state)
  distribution under a relaxed event sequence. Exact, polynomial, and a control for everything the
  learned model does.
- **L3** — the learned energy, the object of study. What it offers over L1/L2 is not generality
  (the exact methods cover the whole bounded grammar) but *amortisation*: it has to induce the
  property-checking computation from examples, in a single forward pass.

```
FSM family + properties  ──►  exact symbolic oracle (L1)  ──►  labels + violating step
        │                              ▲
        ├──► positive traces           │ verifies every generated negative
        └──► negatives, 3 hardness     │ and every attempted repair
             tiers (T1/T2/T3)          │
                     │                 │
                     ▼                 │
     soft rollout ──► (spec, trace) ──► E_θ = Σ_t Σ_p e_{t,p} ──► detection
          │                                      ├──────────────► argmax_t e_t   (localisation)
          └──► L2 exact differentiable  ─────────┴──────────────► ∇E_θ           (gradient repair)
               objective (control)
```

Negatives come in three graded tiers, and detection is reported per tier: T1 breaks the
transition table (a lookup catches it), T2 reaches a forbidden state through legal steps
(reachability), T3 misses a bounded-response deadline while every step stays legal: the tier built
to require reasoning over the whole trace, which is the point of the experiment.

## What is built so far

- **An exact oracle** for the trace semantics, at frozen bounds (up to 10 states, horizon 30,
  128 product-monitor states).
- **An exact differentiable monitor (L2)** that agrees with the oracle on every one-hot vertex
  tested and with brute-force enumeration on small instances, and serves as the exact-objective
  control for the learned model.
- **A frozen corpus**: 180 canonical FSM roots, 36,112 positive/negative trace pairs, built
  constructively rather than by rejection, split at the machine level so no test specification
  shares a machine with training. The build is byte-reproducible from a committed seed, and the
  test suite replays that proof.
- **The learned model**: a spec-conditioned Transformer energy with three arms — global,
  event-only (control), local-window (control) — under a million parameters each, trained
  contrastively with a margin loss.
- **A pre-registered evaluation**: decision rules and thresholds were frozen and git-tagged four
  days before the first training run (the gap is machine-checkable), and the cycle-1 detection
  verdicts are derived from committed result registries that `ctebm eval --claims-only` re-checks
  against the CSVs. The cycle-3 milestones have their own read scripts and reports.

## What is measured so far

Three cycles so far. Some of it works, some of it does not, and both halves are published with
the same weight. This section covers cycles 1 and 2; cycle 3 has its own section below.

**Detection on unseen machines passes its floor, narrowly, and a specification-blind classifier
does better.** On specifications whose minimal machine was never seen in training, the energy
separates valid from invalid traces with a bootstrap lower bound of 0.772 macro-AUROC against a
pre-registered floor of 0.75, and an event-only control stays at 0.54, so the model uses more than
event statistics. At the frozen training budget the model was still under-trained; an exploratory
tenfold-budget run raises detection to 0.92 while the control barely moves (unchanged on two seeds
of three). That control is the weak one, though: a classifier that never sees the properties at
all scores macro 0.9046, above the energy on every tier, so most of this number is carried by tiers
that can be decided without reading the specification; see
[`docs/cycle3-reframing.md`](docs/cycle3-reframing.md).

**A specification-channel ablation.** On the deadline tier, the tier built so that it should not be
decidable without the specification (the blind classifier still reaches 0.66 there), scrambling the
specification channel drops detection from
0.597 to 0.544 (the control's level), while scrambling the dynamics channel instead *raises* it.
What this result does and does not support is reframed in
[`docs/cycle3-reframing.md`](docs/cycle3-reframing.md) (see F1 there): the temporal properties never
reach the encoder — they reweight a trace summary computed without them — so the ablation shows that
the property channel changes the score, not that the trace representation is conditioned on the
specification.

**The finer-grained claims do not pass yet.** A within-specification ranking control (swap one
property, expect the ranking to flip) sits near zero against a 0.50 hurdle — a declared ablation
shows the energy reads the property channel but does not use it in a trace-specific way, and a
structural theorem shows this control can only ever probe one of the three tiers. Localisation
beats a positional prior significantly but by half the pre-registered effect size. And global
scoring shows no advantage over a local window at the frozen budget — a reading that the extended
run suggests was measuring the budget, not the architecture. None of these thresholds moved after
the fact.

**Repair and planning with this energy did not work (cycle 2).** Under the frozen protocol,
gradient descent on the learned energy repairs 15.7 % of faulty traces [13.6, 17.7] against a 50 %
bar, and does worse than the better of random search and CEM at equal budget (difference −0.171).
Goal-conditioned planning reaches 2.6 %, and the exact differentiable objective does not clear that
bar either (0.14). The audit that followed traced the repair failure to the learned landscape and
the planning failure to a goal that carries no training signal in the corpus, and reworded four
claims ([`docs/cycle3-reframing.md`](docs/cycle3-reframing.md)).

## Cycle 3: milestones 0 to 2 (November 2026)

Cycle 3 asks a narrower question: can a small learned energy read a temporal rule, then be descended to repair a
faulty trace? Each milestone has a protocol, a dated journal and a report in `docs/jalon0/`, `docs/jalon1/`,
`docs/jalon2/` (French for milestones 0 and 1). The headline numbers, and how to read them:

- **Milestone 1, read the rule.** The original protocol failed on 18/11: none of the six models (M1, M2 and their
  controls) beat a delay-only cheat (20.0 % at best, cheat 20 %). The protocol was then revised (R1, 23/11) and a new
  model family, M3, was introduced *after* that failure and chosen on dev. On the sealed `test_structural` part, read
  once, M3-S passes the three clauses (right switch point 98.6 %, lower bound 98.1; mean over traces within a
  machine, then over machines). Read it as the
  result of a second protocol written after a failed first one, not as a first-try success.
- **Milestone 2, descend.** On a new sealed set (10 023 faulty traces, 60 unseen machines, read once on 27/11), the
  milestone-1 energy A0, descended by a greedy solver (solver D: one gesture changed per round), reaches an optimal
  repair far from the valid set at a rate of 35.1 % [32.7, 37.6] (mean per machine), against 8.2 % with the rule
  hidden. With the gradient solver (B), no learned energy helps: 0.2 to 0.6 % (chance 0.1 %), against 100 % for the exact
  energy with the same code. It stays far below the exact energy (gap to the ceiling 64.9 points
  [62.4, 67.3]) and below a hand-written energy E_conf (80.5 %). Two other training arms (A1, A3) descend further
  than A0 on the sealed set; A0 was kept because the dev read could not separate them.
- **Audit of 30/11.** The gate function passed when a required G2 control was missing; it now fails, with a test that
  passes on the new code and fails on the old one. The sealed analysis no longer re-chooses an arm: it reports the
  arm declared on dev (A0), and `analysis.json` now holds A0's gap (0.649), not A1's (0.593). The gate verdict,
  G1 = 0.3507 and every other number are unchanged. The files behind each verdict are archived off this machine
  with their hashes (`evidence/README.md`).

## Repository structure

```text
src/constrained_trace_ebm/
  fsm.py, properties.py, oracle.py      the exact world: machines, temporal properties, checker
  monitors.py, soft.py, relaxation.py   product monitors and the exact differentiable rollout (L2)
  identity.py, canonical.py             canonical machine identities (Hopcroft + BLISS)
  generator.py, specs.py, census.py,    constructive corpus generation, certification,
  descriptors.py, witness.py, build.py    splits and byte-reproducible materialisation
  features.py, model.py, losses.py,     the spec-conditioned energy model and its
  pairs.py, dataset.py, train.py          contrastive training loop
  evaluation.py, claims.py, cli.py      pre-registered evaluation and the `ctebm` CLI
  search.py, intervention.py, ...       exact repair/planning references and controls

notebooks/       a five-part course (in French), 00 → 04
data/            corpus manifests (the payload rebuilds from the committed seed)
results/         result registries: every published number is derived from these
PROTOCOL.md      the frozen measurement contract the evaluation follows
PLAN.md          design notes: claims, model design, proof obligations
docs/            experiment write-ups: positioning, pre-registrations, ablation results,
                 and the cycle-3 milestones (jalon0/, jalon1/, jalon2/: protocol, journal, report)
evidence/        hashes of the result files behind each verdict (the files are archived off git)
```

## The notebooks

Five notebooks form a course (in French) that rebuilds the project's reasoning rather than
paraphrasing the code: `00` rewrites the oracle from its definition and cross-checks it against all
36,112 pairs; `01` goes from the exact verdict to a gradient; `02` shows how a corpus is built so
that it can prove something; `03` covers the learned energy and its training; `04` reads the first
results and what aggregates hide. They are written to be read without being run; running them
requires rebuilding the corpus payload (gitignored, reproducible from the committed manifest) and
registering the project venv as a Jupyter kernel.

## Quick start

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
pytest -m "not slow"      # fast loop; bare `pytest` also replays the corpus-reproducibility proof
ctebm eval --claims-only  # re-derive the measured verdicts from the committed registries
```

## Status

Work in progress. Done so far: the exact foundations, the frozen corpus, the learned energy with its
detection and localisation results (cycle 1), repair and planning with that energy (cycle 2, not
successful), and milestones 0 to 2 of cycle 3. Open: a learned energy that a gradient solver can
actually descend (today only the greedy solver gets anything out of it), the cohort that would test
the specification channel on the deadline tier (specified in
[`docs/cycle3-reframing.md`](docs/cycle3-reframing.md), not built), and summary figures.

An audit of the model architecture and of the cycle-2 repair experiments changed how several of the
claims above should be read: the specification-channel ablation, and the global-versus-local
comparison in "What is measured so far". See
[`docs/cycle3-reframing.md`](docs/cycle3-reframing.md) for the diagnosis and the reworded claims;
the cycle 1-2 verdicts above still stand under their own protocol.

## Limitations

- Toy scale by design: at most 10 minimal states, horizons up to 30, two property classes in the
  generated corpus.
- The exact methods cover the whole bounded grammar; the learned model's contribution is
  amortisation and induction from data, never capability the checker lacks.
- Gradient-descent inference over a learned energy is prior art (SPEN, 2016); what is new here is
  narrow — sequential traces under temporal properties, the specification as a per-instance input,
  and an exact oracle end to end.
- Under global supervision, the allocation of the summed energy across steps is not identifiable;
  localisation is measured as a diagnostic, not claimed as a property of the architecture.
- No diffusion or autoregressive baselines yet.

## AI use statement

AI coding assistants were used throughout this project: for much of the code and the tests, for
independent reviews, and for drafting and checking text. I chose the questions, made the decisions recorded in the protocols and journals,
and take full responsibility for the scientific claims and all written content.

## License

MIT — see [LICENSE](LICENSE).
