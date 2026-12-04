"""Pure-python DPLL: unit propagation + Jeroslow-Wang branching.

Contract every algorithm in this directory implements:

    NAME                              short identifier
    solve(clauses, nvars, timeout_s) -> (status, model)

    clauses   list[list[int]], 1-indexed literals, each clause a disjunction
    status    "sat" | "unsat" | "unknown"
    model     list[int] of nvars signed literals when status == "sat", else None

"unknown" is honest: the budget ran out. Accuracy is scored only on decided
instances, so a slow algorithm is not penalised twice.
"""
import time

NAME = "dpll"


def solve(clauses, nvars, timeout_s=3.0, **kw):
    deadline = time.perf_counter() + timeout_s
    assign = {}

    def propagate():
        changed = True
        while changed:
            changed = False
            if time.perf_counter() > deadline:
                raise TimeoutError
            for cl in clauses:
                unassigned = []
                satisfied = False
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
                    return False
                if len(unassigned) == 1:
                    lit = unassigned[0]
                    assign[abs(lit)] = 1 if lit > 0 else -1
                    changed = True
        return True

    def pick():
        score = {}
        for cl in clauses:
            unassigned = [l for l in cl if abs(l) not in assign]
            if not unassigned:
                continue
            w = 2.0 ** -len(unassigned)
            for lit in unassigned:
                score[lit] = score.get(lit, 0.0) + w
        if not score:
            return None
        lit = max(score, key=score.get)
        return abs(lit)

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
            if time.perf_counter() > deadline:
                raise TimeoutError
        return False

    try:
        if search():
            model = [v if assign.get(v, 1) > 0 else -v for v in range(1, nvars + 1)]
            return "sat", model
        return "unsat", None
    except TimeoutError:
        return "unknown", None
    except RecursionError:
        return "unknown", None
