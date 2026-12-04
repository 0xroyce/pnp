import time
from collections import defaultdict

NAME = "a20_quad_gf2_dpll"


def _verify_model(clauses, model):
    s = set(model)
    for cl in clauses:
        if not any(l in s for l in cl):
            return False
    return True


def _extract_xors(clauses):
    by_vars = defaultdict(list)
    for cl in clauses:
        k = len(cl)
        if 2 <= k <= 6:
            vs = tuple(sorted(abs(l) for l in cl))
            if len(set(vs)) == k:
                by_vars[vs].append(cl)
    xors = []
    for vs, cls in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(cls) < need:
            continue
        by_par = (set(), set())
        for cl in cls:
            neg_bits = 0
            par = 0
            for l in cl:
                if l < 0:
                    par ^= 1
                    neg_bits |= 1 << abs(l)
            by_par[par].add(neg_bits)
        for par in (0, 1):
            if len(by_par[par]) == need:
                mask = 1 - par
                for v in vs:
                    mask |= 1 << v
                xors.append(mask)
    return xors


def _extract_and_gates(clauses):
    bin_set = set()
    tern = []
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl
            if a != b and a != -b:
                bin_set.add((a, b) if a < b else (b, a))
        elif len(cl) == 3:
            a, b, c = cl
            if abs(a) != abs(b) and abs(b) != abs(c) and abs(a) != abs(c):
                tern.append((a, b, c))
    gates = []
    seen = set()
    for a, b, c in tern:
        for t, u, v in ((a, b, c), (b, a, c), (c, a, b)):
            # t <-> (-u & -v) iff (-t | -u), (-t | -v), (t | u | v)
            p1 = (-t, -u) if -t < -u else (-u, -t)
            p2 = (-t, -v) if -t < -v else (-v, -t)
            if p1 in bin_set and p2 in bin_set:
                l1, l2 = -u, -v
                key = (abs(t), min(abs(l1), abs(l2)), max(abs(l1), abs(l2)))
                if key not in seen:
                    seen.add(key)
                    # (x_vt ^ nt) == (x_v1 ^ n1) & (x_v2 ^ n2)
                    gates.append((
                        abs(t), 1 if t < 0 else 0,
                        abs(l1), 1 if l1 < 0 else 0,
                        abs(l2), 1 if l2 < 0 else 0,
                    ))
                break
    return gates


def _hall_unsat(clauses):
    adj = defaultdict(set)
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl
            if a != b and a != -b:
                adj[-a].add(-b)
                adj[-b].add(-a)
    if not adj:
        return False
    # Build greedy cliques covering literals in conflict graph
    lits = sorted(adj.keys(), key=lambda x: -len(adj[x]))
    cliques = []
    lit_to_cliques = defaultdict(list)
    covered = set()
    for u in lits:
        if u in covered:
            continue
        c = [u]
        cands = sorted(adj[u], key=lambda x: -len(adj[x]))
        for v in cands:
            if all(v in adj[w] for w in c):
                c.append(v)
        if len(c) >= 2:
            cid = len(cliques)
            cliques.append(c)
            for w in c:
                covered.add(w)
                lit_to_cliques[w].append(cid)
    if not cliques:
        return False
    # Select pairwise literal-disjoint ALO clauses fully covered by cliques
    alos = []
    used_lits = set()
    for cl in sorted(clauses, key=len):
        if len(cl) < 2:
            continue
        if all((l in lit_to_cliques) and (l not in used_lits) for l in cl):
            alos.append(cl)
            for l in cl:
                used_lits.add(l)
    if len(alos) <= 1:
        return False
    # Bipartite max matching: left = alos, right = cliques
    left_adj = []
    for cl in alos:
        cs = set()
        for l in cl:
            cs.update(lit_to_cliques[l])
        left_adj.append(list(cs))
    match_r = {}
    for i in range(len(alos)):
        seen = set()
        def _dfs(u):
            for r in left_adj[u]:
                if r in seen:
                    continue
                seen.add(r)
                if r not in match_r or _dfs(match_r[r]):
                    match_r[r] = u
                    return True
            return False
        if not _dfs(i):
            return True
    return False


def _gf2_rref(eqs, val):
    true_m = 0
    ass_m = 0
    for v, s in enumerate(val):
        if s != 0:
            ass_m |= 1 << v
            if s == 1:
                true_m |= 1 << v
    inv_ass = ~ass_m
    basis = {}
    for eq in eqs:
        par = (eq & true_m).bit_count() & 1
        row = (eq & inv_ass) ^ par
        if row == 0:
            continue
        if row == 1:
            return None, None
        # Reduce row using existing RREF basis
        if basis:
            rem = row >> 1
            while rem:
                lsb = rem & -rem
                q = lsb.bit_length()
                if q in basis:
                    row ^= basis[q]
                rem ^= lsb
        if row == 0:
            continue
        if row == 1:
            return None, None
        p = (row >> 1).bit_length()
        for k, b in list(basis.items()):
            if (b >> p) & 1:
                basis[k] = b ^ row
        basis[p] = row
    units = []
    for p, row in basis.items():
        vm = row >> 1
        if (vm & (vm - 1)) == 0:
            units.append(p if (row & 1) else -p)
    return basis, units


def solve(clauses, nvars, timeout_s=1.0, **kw):
    t0 = time.perf_counter()
    deadline = t0 + timeout_s

    # Clean clauses and check trivial cases
    clean = []
    for cl in clauses:
        if not cl:
            return ("unsat", None)
        s = set(cl)
        if any(-l in s for l in s):
            continue
        clean.append(tuple(s))
    if not clean:
        return ("sat", list(range(1, nvars + 1)))

    if _hall_unsat(clean):
        return ("unsat", None)

    base_xors = _extract_xors(clean)
    and_gates = _extract_and_gates(clean)
    xor_vars = set()
    for m in base_xors:
        rem = m >> 1
        while rem:
            lsb = rem & -rem
            xor_vars.add(lsb.bit_length())
            rem ^= lsb
    # Keep only AND gates whose output interacts with XORs
    active_gates = [g for g in and_gates if g[0] in xor_vars]

    val = [0] * (nvars + 1)
    timed_out = [False]
    nodes = [0]

    def _propagate_and_gf2(trail):
        while True:
            # CNF unit propagation
            changed = True
            while changed:
                changed = False
                for cl in clean:
                    sat = False
                    unass = 0
                    ucnt = 0
                    for l in cl:
                        v = val[abs(l)]
                        if v == 0:
                            unass = l
                            ucnt += 1
                            if ucnt > 1:
                                break
                        elif (l > 0 and v == 1) or (l < 0 and v == -1):
                            sat = True
                            break
                    if sat:
                        continue
                    if ucnt == 0:
                        return False
                    if ucnt == 1:
                        vv = abs(unass)
                        val[vv] = 1 if unass > 0 else -1
                        trail.append(vv)
                        changed = True
            if not base_xors:
                return True
            eqs = list(base_xors)
            if active_gates:
                for vt, nt, v1, n1, v2, n2 in active_gates:
                    s1 = val[v1]
                    if s1 != 0 and ((1 if s1 == 1 else 0) ^ n1) == 1:
                        eqs.append((1 << vt) | (1 << v2) | (nt ^ n2))
                    s2 = val[v2]
                    if s2 != 0 and ((1 if s2 == 1 else 0) ^ n2) == 1:
                        eqs.append((1 << vt) | (1 << v1) | (nt ^ n1))
            basis, units = _gf2_rref(eqs, val)
            if basis is None:
                return False
            if not units:
                return True
            for lit in units:
                vv = abs(lit)
                want = 1 if lit > 0 else -1
                if val[vv] == -want:
                    return False
                if val[vv] == 0:
                    val[vv] = want
                    trail.append(vv)

    def _pick_branch():
        if active_gates:
            qdeg = defaultdict(int)
            for vt, nt, v1, n1, v2, n2 in active_gates:
                if val[vt] == 0 and val[v1] == 0 and val[v2] == 0:
                    qdeg[v1] += 1
                    qdeg[v2] += 1
            if qdeg:
                best_v = max(qdeg.items(), key=lambda kv: kv[1])[0]
                return best_v, -1
        scores = defaultdict(float)
        all_sat = True
        for cl in clean:
            sat = False
            unass = []
            for l in cl:
                v = val[abs(l)]
                if v == 0:
                    unass.append(l)
                elif (l > 0 and v == 1) or (l < 0 and v == -1):
                    sat = True
                    break
            if sat:
                continue
            all_sat = False
            w = 2.0 ** (-len(unass))
            for l in unass:
                scores[l] += w
        if all_sat:
            return 0, 0
        best_v = 0
        best_s = -1.0
        best_pol = 1
        seen_v = set()
        for l in scores:
            v = abs(l)
            if v in seen_v:
                continue
            seen_v.add(v)
            sp = scores.get(v, 0.0)
            sn = scores.get(-v, 0.0)
            tot = sp + sn
            if tot > best_s:
                best_s = tot
                best_v = v
                best_pol = 1 if sp >= sn else -1
        return best_v, best_pol

    def _dfs():
        nodes[0] += 1
        if (nodes[0] & 31) == 0 and time.perf_counter() > deadline:
            timed_out[0] = True
            return False
        trail = []
        if not _propagate_and_gf2(trail):
            for v in trail:
                val[v] = 0
            return False
        bv, pol = _pick_branch()
        if bv == 0:
            return True
        for p in (pol, -pol):
            if timed_out[0]:
                break
            val[bv] = p
            trail.append(bv)
            if _dfs():
                return True
            val[bv] = 0
            trail.pop()
        for v in trail:
            val[v] = 0
        return False

    ok = _dfs()
    if ok:
        model = [v if val[v] >= 0 else -v for v in range(1, nvars + 1)]
        if _verify_model(clauses, model):
            return ("sat", model)
        return ("unknown", None)
    if timed_out[0]:
        return ("unknown", None)
    return ("unsat", None)
