# pnp — an experiment loop for P vs NP

Not a theorem prover. A machine for turning beliefs into falsifiable claims and
running them until they die or survive.

> **Full Research Monograph (`PAPER.md`):** See [`PAPER.md`](PAPER.md) for the complete synthesis of Phase 1 (Cycles 1–110 empirical & causal SAT audit), Phase 2 (Generations 1–109 FunSearch circuit, Extended-Frege & operator-lifting discoveries), and Phase 3 ($n = 12 \dots 256$ asymptotic Dickson-rank scaling in `e34` + Lean 4 kernel-checked proofs in `lean/Proofs/Phase2.lean`).

## The three rules

1. **No claim without a falsifier.** Every assertion in the ledger must point at
   an experiment that could have returned something else. Prose is free; numbers
   are not.
2. **The ledger is the asset.** A single LLM call is worthless in isolation. The
   accumulated record of *what was tried and what died* is what compounds.
3. **The endgame is formal.** Computation gives intuition and counterexamples.
   Only a Lean-checked term settles anything. The loop should be pushing toward
   formalizable statements, not vibes.

## Why this can work at all

P vs NP has resisted 50 years of human attack, so an LLM will not one-shot it.
But the field has a strange property: the *empirical* landscape is barely mapped
relative to how much is provable. We know SAT is hard in the worst case and easy
almost everywhere. Nobody has a good quantitative theory of "where the hardness
actually lives." That is measurable, and measurement is what loops are good at.

## Layout

    experiments/    standalone scripts: `python eNN.py '{"param": 1}' -> JSON
    algorithms/     candidate solvers; every file with solve() is benchmarked by e07
    lean/           optional Lean 4 skeleton; `lake build` is itself an experiment
    core/sat.py     unified SAT interface (Glucose3 when installed, bundled DPLL fallback)
    core/llm.py     thin client for OpenRouter or a local OpenAI-compatible endpoint
    core/runner.py  subprocess isolation + timeout, so a bad experiment can't hang the loop
    core/ledger.py  append-only JSONL + digest for the prompt
    agent.py        Phase 1 worker loop: propose -> execute -> judge -> record
    orchestrator.py Phase 1 autonomous Carbon-4 PI driving multi-cycle research epochs
    discover.py     Phase 2 FunSearch / AlphaTensor-style exact circuit, EF & operator discovery engine
    discovery/      2^n bitset verifier, FWHT, RUP checker, 7 constructive tasks & verified champions
    state/          ledger.jsonl, stance.md, inbox.md, discovery_board.md, discovery_pop.jsonl

## The loop

    while True:
        digest   = ledger.digest()          # what is established, what failed
        action   = llm(digest + catalog)    # one of: run / write_experiment / claim
        result   = runner.run(action)       # deterministic, timeout-guarded
        ledger.append(result)               # verdict, numbers, and why it mattered

The model is allowed to write new experiment files. That is the "develops"
part: the loop's capability grows because `experiments/` grows, and every added
experiment is a permanent new instrument.

## Running

    # With OpenRouter (via .env or environment variable):
    export OPENROUTER_API_KEY="sk-or-v1-..."
    python3 agent.py --cycles 5
    python3 agent.py --cycles 3 --consolidate --model google/gemini-4-neon

    # Other commands:
    python3 agent.py --once
    python3 agent.py --report         # the Phase 1 results table, no model calls

    # Phase 2 FunSearch / Constructive Discovery Engine:
    python3 discover.py --board       # print current 7-task exact-verified leaderboard
    python3 discover.py --epochs 5    # run 5 Carbon-4 PI epochs (logs to state/discovery_latest.log)
    python3 discover.py --task t03_goldreich_p5_distinguisher --epochs 3 --stop-on-record

`python-sat` is preferred but optional: `core/sat.py` falls back to a bundled
DPLL, so the suite runs on a bare interpreter (`PNP_NO_PYSAT=1` forces it).
If `OPENROUTER_API_KEY` is set (in `.env` or environment), `core/llm.py`
automatically connects to `https://openrouter.ai/api/v1` (default model
`openrouter/auto`, overridable via `OPENROUTER_MODEL` or `--model`); otherwise
it falls back to `http://127.0.0.1:8789/v1`.

This machine's Python leaves `sys.executable` empty (which also breaks `venv`),
so install with `--break-system-packages`, and `core/runner.py` resolves the
interpreter explicitly rather than trusting `sys.executable`.

## What is actually being measured

None of these experiments can settle P vs NP. They measure three different things:

- **e01**: where cost concentrates. If solvers are near-linear almost everywhere
  and spike only in a narrow band, "hard" is a property of a thin slice of instance
  space, not of the problem.
- **e02**: exact structural complexity over a complete finite space. No sampling
  error, no heuristics — just the true distribution of OBDD size for n=4.
- **e03**: a real separation you can see. PHP is exponentially hard for resolution;
  random 3-SAT at matched size is trivial. The hardness in "NP-hard" is structural.
- **e07**: methods, not solvers. Every file in `algorithms/` is benchmarked, so the
  loop can hill-climb on algorithms instead of only describing existing ones.
- **e08**: one pooled fit per family with a bootstrap CI. Per-seed exponents drift
  because each run fits its own n-range; pooling, excluding censored tails, and
  reporting `span_decades` + `zero_conflicts` separates a real slope from artifacts.

That is the honest yield: not a proof, a map of where the difficulty physically sits.

## Lean

`lean/` is a Lake project with a pinned toolchain. If `lake` or `lean` is on PATH,
`experiments/e06_lean_check.py` runs the build and records the exit code as a
verdict; if not, it returns `{"available": false}` and the loop carries on. That
is the whole integration: a proof is a measurement with no confidence interval.

`lean/Proofs/Plan.lean` lists what to formalize, cheapest first. Hitting
`CookLevin` is the point at which the loop stops producing intuitions and starts
producing a library.

## The algorithm slot

`e01`–`e06` measure the cost of *existing* solvers. `e07` measures *methods*,
which is the only thing that can change the answer rather than describe it.

Add a candidate by dropping a file in `algorithms/`:

    NAME = "mymethod"
    def solve(clauses, nvars, timeout_s=3.0):
        return "sat" | "unsat" | "unknown", model_or_None

`e07` discovers it automatically and reports, per family, coverage, accuracy
against Glucose, and the *local* slope between consecutive sizes. Local slope is
the point: a polynomial method has a flat one, an exponential method has a slope
that grows with n. `slope_drift > 0` is the signature to watch for.

## Phase 2: Constructive Circuit, Proof & Operator-Lifting Discovery (`discover.py`)

Where Phase 1 (`agent.py` + `orchestrator.py`, Cycles 1–110) empirically mapped SAT hardness and explained practical industrial easiness (*Heuristica* vs worst-case P = NP), Phase 2 (`discover.py`, Generations 1–109, 130 evaluated programs) evolves **100%-exact-verified Python constructors and operator-lifting analyzers** across 7 tasks with zero possibility of unsoundness (`2^10..2^21` bitset truth tables, Fast Walsh–Hadamard Transform, Glucose4 1-step RUP proof checking, and forward-evaluated $2^{27}$-input preimages):

| Task | Baseline | Champion (`discovery/champions/`) | Verified Constructive Result |
|---|---|---|---|
| `t01_clique_xor_and` | `-163.16` | **`-100.14`** | `100` nonlinear gates for exact $K_3$ on $N=6,7$ (`59->36`, `104->64`) via $2\times m$ free-XOR wedge sharing `(x&y)\|(z&w) ^ (x&z)\|(y&w) = (x^w)&(y^z)` |
| `t02_bool_matmul_3x3` | `-45.05` | **`-45.05`** | `45` nonlinear gates across 15 algebraic/Boyar–Peralta syntheses, confirming the 27-monomial $\mathbb{F}_2$ quartic independence barrier on asymmetric $C = A \cdot B$ |
| `t03_goldreich_p5_distinguisher` | `0.0058` | **`0.5491`** | **`54.91%` exact TVD advantage** (`95x` over seed; `61.7%` at $n=10$, `47.7%` at $n=14$) via **Affine-Subspace Vertex-Cover Dickson Rank-1/2 Reduction** (`x_u & x_v ^ x_u = x_u & ~x_v`) |
| `t04_ef_extension_synthesizer` | `1.15x` | **`675.80x`** | `0`-conflict RUP Extended-Frege empty-clause refutations on permuted `PHP(8,7)` (`~7,410x`) and **Clique-Coloring `CC(7,5,4)` (`~29,250x`)**, plus ISD nullspace RUP on `P5` |
| `t05_ptf_interference_clique` | `-595.0` | **`-526.5`** | `266` signed Walsh–Hadamard characters (`R5=37, R6=83, R7=146` vs `306` exact `#K_3`) via Dual-KKT $2K_2 / C_4$ destructive Fourier interference across `2.13M` graphs |
| `t06_blind_circuit_lift` | `0.2500` | **`0.9062`** | **`21/24` solved, `0` errors** (`12/12` rare-witness SATs of density $\le 2^{-27}$, `9/12` UNSATs) on wire-scrambled $n=32..36$ DAGs via COI + GF(2) RREF + FRAIG + XOR-CDCL |
| `t07_amortized_circuit_inversion` | `0.0499` | **`1.1000`** | **`480/480` (`100%`) exact preimages** across all 3 hidden $2^{27} = 134\text{M}$-input bijection families (`0.55s` one-time precompute, `0.27ms`/target) via **formal gate-level $\mathbb{F}_2$ Leibniz AD** + MeatAxe + Kipnis–Shamir + Hensel filtration |
