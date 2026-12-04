# pnp — an experiment loop for P vs NP

Not a theorem prover. A machine for turning beliefs into falsifiable claims and
running them until they die or survive.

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
    discover.py     Phase 2 FunSearch / AlphaTensor-style exact circuit & EF discovery engine
    discovery/      2^n bitset circuit verifier, RUP checker, 4 constructive tasks & champions
    state/          ledger.jsonl, stance.md, inbox.md, discovery_board.md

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
    python3 agent.py --report         # the results table, no model calls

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
