"""One solver interface, two backends.

python-sat is fast and reports conflicts; a bundled DPLL keeps the project
runnable when it is not installed (it is the usual failure mode: a fresh
container, a missing wheel). Set PNP_NO_PYSAT=1 to force the fallback.
"""
import os
import time

HAVE_PYSAT = False
if os.environ.get("PNP_NO_PYSAT") != "1":
    try:
        from pysat.solvers import Glucose3  # noqa: F401
        HAVE_PYSAT = True
    except ImportError:
        pass


def solve_clauses(clauses, timeout_s=None, nvars=None, conflict_budget=None):
    """-> (sat: bool | None, conflicts: int | None).

    sat is None when stopped early by conflict_budget or timeout_s (censored).
    """
    if HAVE_PYSAT:
        with Glucose3(bootstrap_with=clauses) as s:
            if conflict_budget and conflict_budget > 0:
                s.conf_budget(int(conflict_budget))
                sat = s.solve_limited(expect_interrupt=True)
            else:
                sat = s.solve()
            conf = None
            for attr in ("nof_conflicts", "conflicts", "accum_stats"):
                try:
                    val = getattr(s, attr)
                    conf = int(val()["conflicts"]) if callable(val) else int(val)
                    break
                except Exception:
                    pass
        return sat, conf
    return _dpll(clauses, timeout_s=timeout_s, nvars=nvars, conflict_budget=conflict_budget)


def _dpll(clauses, timeout_s=None, nvars=None, conflict_budget=None):
    if nvars is None:
        nvars = max((abs(l) for c in clauses for l in c), default=0)
    deadline = None if timeout_s is None else time.perf_counter() + timeout_s
    assign = {}
    conflicts = 0

    def propagate():
        nonlocal conflicts
        changed = True
        while changed:
            changed = False
            if deadline and time.perf_counter() > deadline:
                raise TimeoutError
            if conflict_budget and conflicts >= conflict_budget:
                raise TimeoutError
            for cl in clauses:
                unassigned, satisfied = [], False
                for lit in cl:
                    val = assign.get(abs(lit))
                    if val is None:
                        unassigned.append(lit)
                    elif (val > 0) == (lit > 0):
                        satisfied = True
                        break
                if satisfied:
                    continue
                if not unassigned:
                    conflicts += 1
                    return False
                if len(unassigned) == 1:
                    lit = unassigned[0]
                    assign[abs(lit)] = 1 if lit > 0 else -1
                    changed = True
        return True

    def pick():
        score = {}
        for cl in clauses:
            un = [l for l in cl if abs(l) not in assign]
            if not un:
                continue
            w = 2.0 ** -len(un)
            for lit in un:
                score[lit] = score.get(lit, 0.0) + w
        return abs(max(score, key=score.get)) if score else None

    def search():
        if not propagate():
            return False
        v = pick()
        if v is None:
            return True
        for val in (1, -1):
            trail = dict(assign)
            assign[v] = val
            if search():
                return True
            assign.clear()
            assign.update(trail)
        return False

    try:
        return (True if search() else False), conflicts
    except (TimeoutError, RecursionError):
        return None, conflicts
