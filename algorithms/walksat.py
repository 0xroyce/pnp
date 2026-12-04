"""WalkSAT: local search, cannot prove unsatisfiability.

Cheap per step, so it is the interesting baseline for "hardness is an artifact
of the proof system" — it ignores resolution entirely.
"""
import random
import time

NAME = "walksat"


def solve(clauses, nvars, timeout_s=3.0, p_noise=0.45, seed=0, **kw):
    rng = random.Random(seed)
    deadline = time.perf_counter() + timeout_s
    occ = {}
    for i, cl in enumerate(clauses):
        for lit in cl:
            occ.setdefault(lit, []).append(i)

    def satisfied(i, assign):
        return sum(1 for lit in clauses[i] if (assign[abs(lit)] > 0) == (lit > 0))

    def unsat_list(assign):
        return [i for i in range(len(clauses)) if satisfied(i, assign) == 0]

    def break_count(v, assign):
        """Clauses that lose their only true literal if v flips."""
        t = v if assign[v] > 0 else -v
        return sum(1 for j in occ.get(t, []) if satisfied(j, assign) == 1)

    while True:
        assign = [0] + [1 if rng.random() < 0.5 else -1 for _ in range(nvars)]
        unsat = unsat_list(assign)
        flips = 0
        while unsat:
            if time.perf_counter() > deadline:
                return "unknown", None
            if flips > 50 * max(nvars, 1):
                break  # restart
            i = rng.choice(unsat)
            cl = clauses[i]
            if rng.random() < p_noise:
                v = abs(rng.choice(cl))
            else:
                v = min((abs(l) for l in cl), key=lambda x: break_count(x, assign))
            assign[v] = -assign[v]
            flips += 1
            unsat = unsat_list(assign)
        if not unsat:
            return "sat", [v * assign[v] for v in range(1, nvars + 1)]
