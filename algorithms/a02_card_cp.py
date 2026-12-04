"""Cutting-Planes / At-Most-One clique extraction + Hall matching bound + JW-DPLL.

Tests whether integer cardinality / matching reasoning breaks resolution's exponential
lower bound on permuted Pigeonhole-like obstructions without variable-name hints:
  - Builds the binary mutual-exclusion graph on signed literals: clause (-l1 v -l2)
    implies l1 + l2 <= 1 (invariant under variable permutation and polarity flips).
  - Extracts literal-disjoint At-Most-One (AMO) cliques Q_1..Q_H (sum_{l in Q_h} l <= 1).
  - Checks Hall's Marriage / Cutting-Planes capacity bound against literal-disjoint
    positive demand clauses C_1..C_P contained in union(Q_h): in any satisfying
    assignment, each C_p chooses a distinct true literal from a distinct clique Q_h,
    requiring a bipartite matching of size P. If max_matching < P, certifies UNSAT
    in polynomial time with zero resolution steps.
  - Falls back to AMO-propagating Jeroslow-Wang DPLL on satisfiable / unstructured CNFs.
"""
import time

NAME = "a02_card_cp"


def _find_hall_contradiction(clauses, nvars, deadline):
    """Sound Cutting-Planes / Hall matching UNSAT check over signed literals."""
    adj = {}  # signed lit -> set of mutually exclusive signed lits
    pos_clauses = []
    for cl in clauses:
        # Deduplicate literals; ignore tautologies
        s = set(cl)
        if any(-l in s for l in s):
            continue
        dedup = tuple(s)
        if len(dedup) == 2:
            a, b = dedup
            # (a v b) <=> (-a) + (-b) <= 1
            la, lb = -a, -b
            adj.setdefault(la, set()).add(lb)
            adj.setdefault(lb, set()).add(la)
        if len(dedup) >= 2:
            pos_clauses.append(dedup)

    if not adj or not pos_clauses:
        return False, []

    # Greedy partition of high-degree literals into literal-disjoint mutex cliques Q_h
    used_lits = set()
    cliques = []
    # Sort candidate literals by mutex degree descending
    for seed in sorted(adj, key=lambda x: len(adj[x]), reverse=True):
        if time.perf_counter() > deadline:
            raise TimeoutError
        if seed in used_lits:
            continue
        nbrs = adj[seed] - used_lits
        if not nbrs:
            continue
        clique = [seed]
        # Order candidates by intersection with nbrs
        cands = sorted(nbrs, key=lambda u: len(adj[u] & nbrs), reverse=True)
        for u in cands:
            if all(u in adj[w] for w in clique):
                clique.append(u)
        if len(clique) >= 2:
            used_lits.update(clique)
            cliques.append(clique)

    if not cliques:
        return False, []

    lit_to_clique = {}
    for h_idx, q in enumerate(cliques):
        for l in q:
            lit_to_clique[l] = h_idx

    # Collect literal-disjoint demand clauses whose literals all lie in covered cliques
    demand = []
    claimed_demand_lits = set()
    # Prefer shorter clauses first to maximize disjoint packing
    for cl in sorted(pos_clauses, key=len):
        if all(l in lit_to_clique and l not in claimed_demand_lits for l in cl):
            demand.append(cl)
            claimed_demand_lits.update(cl)

    if len(demand) <= 1:
        return False, cliques

    # Immediate global pigeonhole check: P literal-disjoint clauses inside H AMO cliques
    touched_cliques = {lit_to_clique[l] for cl in demand for l in cl}
    if len(demand) > len(touched_cliques):
        return True, cliques

    # Localized Hall check via bipartite matching: each demand clause p must claim a
    # distinct AMO clique h containing at least one literal of C_p.
    p_edges = [sorted({lit_to_clique[l] for l in cl}) for cl in demand]
    match_h = {}

    def dfs(p_idx, seen):
        for h in p_edges[p_idx]:
            if h in seen:
                continue
            seen.add(h)
            if h not in match_h or dfs(match_h[h], seen):
                match_h[h] = p_idx
                return True
        return False

    for p_idx in range(len(demand)):
        if time.perf_counter() > deadline:
            raise TimeoutError
        if not dfs(p_idx, set()):
            return True, cliques

    return False, cliques


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    for cl in clauses:
        if not cl:
            return "unsat", None

    try:
        unsat_cp, cliques = _find_hall_contradiction(clauses, nvars, deadline)
    except TimeoutError:
        return "unknown", None
    if unsat_cp:
        return "unsat", None

    # Build AMO peer lookup so setting l=True immediately propagates all peers False
    amo_peers = {}
    for q in cliques:
        if len(q) >= 3:
            for l in q:
                amo_peers.setdefault(l, []).extend(x for x in q if x != l)

    assign = {}

    def assign_lit(lit):
        v = abs(lit)
        val = 1 if lit > 0 else -1
        cur = assign.get(v)
        if cur is not None:
            return cur == val
        assign[v] = val
        for peer in amo_peers.get(lit, ()):
            pv = abs(peer)
            pval = -1 if peer > 0 else 1
            pcur = assign.get(pv)
            if pcur is not None:
                if pcur != pval:
                    return False
            else:
                assign[pv] = pval
        return True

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
                    if not assign_lit(unassigned[0]):
                        return False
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
            if assign_lit(v if val > 0 else -v) and search():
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
    except (TimeoutError, RecursionError):
        return "unknown", None
