"""ANF/Quadratic-Linearization + Incremental GF(2) RREF + Disjoint-ALO AM1 Hall + DPLL."""
import time
from collections import defaultdict

NAME = "a13_anf_gf2"


def _verify(clauses, model):
    pos = set(model)
    for cl in clauses:
        if not any(l in pos for l in cl):
            return False
    return True


def _extract_xor_and_guarded(clauses):
    """Sound extraction of exact unconditional XORs, Tseitin AND gates, and 1/2-guarded XORs."""
    uncond_xors = []
    and_gates = []       # (z_lit, l1, l2) meaning z <-> (l1 & l2)
    guarded_xors = []    # (guard_lits_tuple, xor_mask)

    cl_sets = [frozenset(cl) for cl in clauses if cl]
    cl_lookup = set(cl_sets)
    # Group clauses by variable-set for exact unconditional XOR blocks (k=2..5)
    by_vars = defaultdict(list)
    bin_by_lit = defaultdict(set)
    tri_clauses = []
    for cs in cl_sets:
        k = len(cs)
        if k == 2:
            a, b = tuple(cs)
            bin_by_lit[a].add(b)
            bin_by_lit[b].add(a)
        elif k == 3:
            tri_clauses.append(tuple(cs))
        if 2 <= k <= 5:
            vs = tuple(sorted(abs(l) for l in cs))
            if len(set(vs)) == k:
                by_vars[vs].append(cs)

    seen_xors = set()
    for vs, group in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(group) < need:
            continue
        by_par = {0: set(), 1: set()}
        for cs in group:
            neg = sum(1 for l in cs if l < 0)
            by_par[neg & 1].add(cs)
        for p in (0, 1):
            if len(by_par[p]) == need:
                mask = p ^ 1
                for v in vs:
                    mask |= (1 << v)
                if mask not in seen_xors:
                    seen_xors.add(mask)
                    uncond_xors.append(mask)

    # Exact Tseitin AND-gates: (-z v l1), (-z v l2), (z v -l1 v -l2)
    seen_and = set()
    for a, b, c in tri_clauses:
        for z, u, v in ((a, b, c), (b, a, c), (c, a, b)):
            l1, l2 = -u, -v
            if l1 in bin_by_lit.get(-z, ()) and l2 in bin_by_lit.get(-z, ()):
                key = (z, min(l1, l2), max(l1, l2))
                if key not in seen_and:
                    seen_and.add(key)
                    and_gates.append((z, l1, l2))

    # Exact 1-guarded XOR blocks (clauses of length 4..5 with 1 shared guard literal)
    by_guard_vars = defaultdict(list)
    for cs in cl_sets:
        k = len(cs)
        if 4 <= k <= 5:
            lits = tuple(cs)
            if len({abs(l) for l in lits}) != k:
                continue
            for g in lits:
                rest = tuple(l for l in lits if l != g)
                vs = tuple(sorted(abs(l) for l in rest))
                by_guard_vars[(g, vs)].append(rest)
    for (g, vs), rests in by_guard_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(rests) < need:
            continue
        by_par = {0: set(), 1: set()}
        for r in rests:
            neg = sum(1 for l in r if l < 0)
            by_par[neg & 1].add(frozenset(r))
        for p in (0, 1):
            if len(by_par[p]) == need:
                mask = p ^ 1
                for v in vs:
                    mask |= (1 << v)
                if mask not in seen_xors:
                    guarded_xors.append(((g,), mask))

    return uncond_xors, and_gates, guarded_xors


def _hall_am1_unsat(clauses):
    """100% sound Disjoint-ALO vs AM1-clique Hall bound."""
    mutex = defaultdict(set)
    alos = []
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl
            if a != b and a != -b:
                mutex[-a].add(-b)
                mutex[-b].add(-a)
        elif len(cl) >= 2:
            alos.append(cl)
    if not mutex or len(alos) < 2:
        return False
    # Pick pairwise literal-disjoint ALOs whose literals all appear in mutex
    used_lits = set()
    disj_alos = []
    for cl in sorted(alos, key=len):
        s = set(cl)
        if not (s & used_lits) and all(l in mutex for l in s):
            disj_alos.append(s)
            used_lits |= s
    if len(disj_alos) < 2:
        return False
    # Partition used_lits into verified AM1 cliques
    rem = set(used_lits)
    cliques = []
    while rem:
        seed = max(rem, key=lambda l: len(mutex[l] & rem))
        c = [seed]
        cands = sorted(mutex[seed] & rem, key=lambda l: len(mutex[l] & rem), reverse=True)
        for l in cands:
            if all(l in mutex[x] for x in c):
                c.append(l)
        cs = set(c)
        cliques.append(cs)
        rem -= cs
    if len(cliques) < len(disj_alos):
        return True
    # Bipartite max matching between disj_alos and cliques
    lit_to_c = {}
    for j, cs in enumerate(cliques):
        for l in cs:
            lit_to_c[l] = j
    adj = [list({lit_to_c[l] for l in alo}) for alo in disj_alos]
    match_c = [-1] * len(cliques)
    matched = 0
    for i in range(len(disj_alos)):
        seen = [False] * len(cliques)
        stack = [(i, 0)]
        # Standard DFS augmenting path
        def dfs(u):
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    if match_c[v] == -1 or dfs(match_c[v]):
                        match_c[v] = u
                        return True
            return False
        if dfs(i):
            matched += 1
    return matched < len(disj_alos)


def _lit_eq_mask(l1, l2):
    """Return GF(2) bitmask for l1 <-> l2."""
    v1, v2 = abs(l1), abs(l2)
    rhs = 1 if (l1 < 0) != (l2 < 0) else 0
    if v1 == v2:
        return rhs
    return (1 << v1) | (1 << v2) | rhs


def solve(clauses, nvars, timeout_s=1.0, **kw):
    t0 = time.perf_counter()
    deadline = t0 + timeout_s

    clean = []
    for cl in clauses:
        s = set(cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return "unsat", None
        clean.append(tuple(s))
    if not clean:
        return "sat", list(range(1, nvars + 1))

    if _hall_am1_unsat(clean):
        return "unsat", None

    uncond_xors, and_gates, guarded_xors = _extract_xor_and_guarded(clean)
    has_algebra = bool(uncond_xors or and_gates or guarded_xors)

    # Build occurrence lists for fast UP
    pos_occ = [[] for _ in range(nvars + 1)]
    neg_occ = [[] for _ in range(nvars + 1)]
    for ci, cl in enumerate(clean):
        for l in cl:
            (pos_occ if l > 0 else neg_occ)[abs(l)].append(ci)

    # Index nonlinear constraints by variable for linearization branching
    nl_deg = [0] * (nvars + 1)
    for z, l1, l2 in and_gates:
        nl_deg[abs(l1)] += 2
        nl_deg[abs(l2)] += 2
    for gs, _ in guarded_xors:
        for g in gs:
            nl_deg[abs(g)] += 3

    def propagate_and_rref(val, queue, xors_in):
        """Sound UP + dynamic AND/guarded-XOR linearization + GF(2) RREF fixpoint."""
        while True:
            # 1. Unit propagation
            while queue:
                lit = queue.pop()
                v = abs(lit)
                b = 1 if lit > 0 else 0
                if val[v] != -1:
                    if val[v] != b:
                        return False, None
                    continue
                val[v] = b
                occ = neg_occ[v] if b == 1 else pos_occ[v]
                for ci in occ:
                    cl = clean[ci]
                    sat = False
                    unass = 0
                    last_u = 0
                    for l in cl:
                        lv = val[abs(l)]
                        if lv == -1:
                            unass += 1
                            last_u = l
                            if unass > 1:
                                break
                        elif (l > 0 and lv == 1) or (l < 0 and lv == 0):
                            sat = True
                            break
                    if not sat:
                        if unass == 0:
                            return False, None
                        if unass == 1:
                            queue.append(last_u)

            if not has_algebra:
                return True, ()

            # 2. Collect active GF(2) equations (unconditional + linearized AND/guarded)
            eqs = list(xors_in)
            for z, l1, l2 in and_gates:
                v1, v2 = val[abs(l1)], val[abs(l2)]
                if v1 != -1 and ((l1 > 0 and v1 == 1) or (l1 < 0 and v1 == 0)):
                    eqs.append(_lit_eq_mask(z, l2))
                elif v2 != -1 and ((l2 > 0 and v2 == 1) or (l2 < 0 and v2 == 0)):
                    eqs.append(_lit_eq_mask(z, l1))
            for gs, mask in guarded_xors:
                # Active iff every guard literal is False
                act = True
                for g in gs:
                    gv = val[abs(g)]
                    if gv == -1 or (g > 0 and gv == 1) or (g < 0 and gv == 0):
                        act = False
                        break
                if act:
                    eqs.append(mask)

            if not eqs:
                return True, ()

            # 3. Substitute assigned vars and run full RREF
            basis = {}
            for eq in eqs:
                vm = eq >> 1
                while vm:
                    lsb = vm & -vm
                    v = lsb.bit_length()
                    bv = val[v]
                    if bv != -1:
                        eq ^= (1 << v)
                        if bv == 1:
                            eq ^= 1
                    vm ^= lsb
                while eq > 1:
                    p = (eq >> 1).bit_length()
                    if p in basis:
                        eq ^= basis[p]
                    else:
                        for bp in list(basis.keys()):
                            if (basis[bp] >> p) & 1:
                                basis[bp] ^= eq
                        basis[p] = eq
                        break
                if eq == 1:
                    return False, None

            new_units = []
            for row in basis.values():
                vm = row >> 1
                if vm and (vm & (vm - 1)) == 0:
                    v = vm.bit_length()
                    b = row & 1
                    new_units.append(v if b == 1 else -v)
            if not new_units:
                return True, tuple(basis.values())
            queue.extend(new_units)

    # Initial unit clauses
    init_val = [-1] * (nvars + 1)
    init_q = [cl[0] for cl in clean if len(cl) == 1]
    ok, init_basis = propagate_and_rref(init_val, init_q, uncond_xors)
    if not ok:
        return "unsat", None

    timed_out = [False]
    nodes = [0]

    def pick_var(val):
        scores = defaultdict(float)
        all_sat = True
        for cl in clean:
            sat = False
            unass = []
            for l in cl:
                lv = val[abs(l)]
                if lv == -1:
                    unass.append(l)
                elif (l > 0 and lv == 1) or (l < 0 and lv == 0):
                    sat = True
                    break
            if not sat:
                all_sat = False
                w = 2.0 ** (-len(unass))
                for l in unass:
                    scores[l] += w
        if all_sat:
            return 0
        best_lit = 0
        best_sc = -1.0
        vars_seen = {abs(l) for l in scores}
        for v in vars_seen:
            sp = scores.get(v, 0.0)
            sn = scores.get(-v, 0.0)
            sc = sp + sn + 0.35 * nl_deg[v]
            if sc > best_sc:
                best_sc = sc
                best_lit = v if sp >= sn else -v
        return best_lit

    def search(val, basis):
        nodes[0] += 1
        if (nodes[0] & 63) == 0 and time.perf_counter() > deadline:
            timed_out[0] = True
            return None
        lit = pick_var(val)
        if lit == 0:
            return [v if val[v] != 0 else -v for v in range(1, nvars + 1)]
        for branch in (lit, -lit):
            v2 = val[:]
            ok2, b2 = propagate_and_rref(v2, [branch], basis)
            if ok2:
                res = search(v2, b2)
                if res is not None:
                    return res
            if timed_out[0]:
                return None
        return None

    model = search(init_val, init_basis)
    if timed_out[0]:
        return "unknown", None
    if model is not None:
        if _verify(clauses, model):
            return "sat", model
        return "unknown", None
    return "unsat", None
