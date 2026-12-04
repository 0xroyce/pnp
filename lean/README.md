# lean/

Optional. The rest of the loop runs without Lean installed.

    cd lean && lake build

First build fetches the toolchain pinned in `lean-toolchain` via elan.
`experiments/e06_lean_check.py` shells out to `lake build` and records the exit
code in the ledger, so proof state is a measurement like any other.
