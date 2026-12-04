import math
import time
from collections import defaultdict

NAME = "a24_zring_miter_clean"


def _verify_model(clauses, model, nvars):
    if model is None or len(model) != nvars:
        return False
    val = {}
    for lit in model:
        v = abs(lit)
        if v < 1 or v > nvars or v in val:
            return False
        val[v] = lit > 0
    for c in clauses:
        ok = False
        for l in c:
            if val[abs(l)] == (l > 0):
                ok = True
                break
        if not ok:
            return False
    return True


def _up(clauses, assign):
    """Iterative unit propagation. Returns (status, simplified_clauses)."""
    cur = clauses
    while True:
        nxt = []
        changed = False
        for c in cur:
            sat = False
            rem = []
            for l in c:
                v = abs(l)
                if v in assign:
                    if assign[v] == (l > 0):
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return "unsat", []
            if len(rem) == 1:
                l = rem[0]
                v = abs(l)
                b = l > 0
                if v in assign:
                    if assign[v] != b:
                        return "unsat", []
                else:
                    assign[v] = b
                    changed = True
            else:
                nxt.append(rem)
        if not changed:
            return ("sat", []) if not nxt else ("open", nxt)
        cur = nxt


def _extract_xors(clauses):
    """Extract 2-, 3-, and 4-variable XOR constraints (mask, rhs)."""
    by_vars = defaultdict(list)
    for c in clauses:
        k = len(c)
        if 2 <= k <= 4:
            vs = tuple(sorted(abs(l) for l in c))
            if len(set(vs)) == k:
                by_vars[vs].append(c)
    xors = []
    for vs, clist in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(clist) < need:
            continue
        seen_p = [set(), set()]
        for c in clist:
            neg = 0
            sig = []
            for l in c:
                if l < 0:
                    neg += 1
                sig.append(l)
            sig.sort(key=abs)
            seen_p[neg & 1].add(tuple(sig))
        for p in (0, 1):
            if len(seen_p[p]) == need:
                mask = 0
                for v in vs:
                    mask |= 1 << v
                xors.append((vs, mask, 1 - p))
    return xors


def _gf2_rref(xors, deadline):
    """Exact bitmask GF(2) RREF. Returns (unsat, basis, units, eqs)."""
    basis = {}
    for _, mask, rhs in xors:
        if time.perf_counter() >= deadline:
            return False, basis, [], []
        m, r = mask, rhs
        while m:
            msb = m.bit_length() - 1
            if msb in basis:
                bm, br = basis[msb]
                m ^= bm
                r ^= br
            else:
                basis[msb] = (m, r)
                break
        if m == 0 and r == 1:
            return True, basis, [], []
    # Back-substitute for RREF
    pivs = sorted(basis.keys())
    for p in pivs:
        if time.perf_counter() >= deadline:
            break
        pm, pr = basis[p]
        for q in pivs:
            if q > p:
                qm, qr = basis[q]
                if (qm >> p) & 1:
                    basis[q] = (qm ^ pm, qr ^ pr)
    units = []
    eqs = []
    for m, r in basis.values():
        bc = m.bit_count()
        if bc == 1:
            v = m.bit_length() - 1
            units.append(v if r == 1 else -v)
        elif bc == 2:
            v1 = m.bit_length() - 1
            m2 = m ^ (1 << v1)
            v2 = m2.bit_length() - 1
            if r == 0:
                eqs.append((-v1, v2))
                eqs.append((v1, -v2))
            else:
                eqs.append((v1, v2))
                eqs.append((-v1, -v2))
    return False, basis, units, eqs


def _hall_am1_check(clauses, deadline):
    """100% sound signed-literal Disjoint-ALO AM1 Hall check."""
    adj = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = c[0], c[1]
            if a != b and a != -b:
                # (a | b) means at most one of (-a, -b) can be true
                adj[-a].add(-b)
                adj[-b].add(-a)
    if not adj:
        return False
    # Greedy maximal cliques on exclusion graph
    lits = sorted(adj.keys(), key=lambda x: -len(adj[x]))
    cliques = []
    lit_to_cliques = defaultdict(list)
    covered_edges = set()
    for u in lits:
        if time.perf_counter() >= deadline:
            return False
        # Only start a new clique if u has an uncovered neighbor
        nbrs = adj[u]
        has_uncov = False
        for w in nbrs:
            e = (u, w) if u < w else (w, u)
            if e not in covered_edges:
                has_uncov = True
                break
        if not has_uncov:
            continue
        cand = sorted(nbrs, key=lambda x: -len(adj[x]))
        clq = [u]
        for w in cand:
            if all(w in adj[x] for x in clq):
                clq.append(w)
        if len(clq) >= 2:
            cid = len(cliques)
            cliques.append(clq)
            for x in clq:
                lit_to_cliques[x].append(cid)
            for i in range(len(clq)):
                for j in range(i + 1, len(clq)):
                    a, b = clq[i], clq[j]
                    covered_edges.add((a, b) if a < b else (b, a))
    if not cliques:
        return False
    # Select pairwise literal-disjoint ALO clauses fully covered by cliques
    alos = []
    for c in clauses:
        if len(c) >= 2 and all(l in lit_to_cliques for l in c):
            alos.append(c)
    alos.sort(key=len)
    used_lits = set()
    disjoint_alos = []
    for c in alos:
        if not any(l in used_lits for l in c):
            disjoint_alos.append(c)
            used_lits.update(c)
    if len(disjoint_alos) <= 1:
        return False
    # Build bipartite graph: left = disjoint_alos, right = cliques
    left_adj = []
    for c in disjoint_alos:
        cids = set()
        for l in c:
            cids.update(lit_to_cliques[l])
        left_adj.append(list(cids))
    # Maximum bipartite matching (Kuhn's augmenting paths)
    match_r = {}
    matched = 0
    for u in range(len(disjoint_alos)):
        if time.perf_counter() >= deadline:
            return False
        visited = set()
        stack_dfs = None

        def dfs(i):
            for r in left_adj[i]:
                if r in visited:
                    continue
                visited.add(r)
                if r not in match_r or dfs(match_r[r]):
                    match_r[r] = i
                    return True
            return False

        if dfs(u):
            matched += 1
        else:
            return True
    return matched < len(disjoint_alos)


def _add_lit(eq, lit, mult):
    v = abs(lit)
    if lit > 0:
        eq[v] = eq.get(v, 0) + mult
    else:
        eq[v] = eq.get(v, 0) - mult
        eq[0] = eq.get(0, 0) - mult
    if eq[v] == 0:
        del eq[v]


def _zring_miter_pass(clauses, xors, basis, deadline, max_eq_len=4096):
    """Sign-invariant Z-ring Markowitz RREF + mod-2 peeling.
    Returns (unsat, derived_units, derived_binaries).
    """
    bin_set = set()
    imp = defaultdict(set)
    tri_clauses = []
    tri_set = set()
    for c in clauses:
        if len(c) == 2:
            a, b = c[0], c[1]
            if a != b and a != -b:
                p = (a, b) if a < b else (b, a)
                bin_set.add(p)
                imp[-a].add(b)
                imp[-b].add(a)
        elif len(c) == 3:
            t = tuple(sorted(c))
            tri_clauses.append(t)
            tri_set.add(t)

    def has_bin(a, b):
        return ((a, b) if a < b else (b, a)) in bin_set

    # 1. Extract AND gates: z = a & b  (also covers OR: -y = -u & -v)
    and_by_pair = defaultdict(list)  # (min(a,b), max(a,b)) -> [z, ...]
    and_by_vars = defaultdict(list)  # (min(|a|,|b|), max(|a|,|b|)) -> [(z, a, b)]
    and_gates = []  # (z, a, b)
    for c in tri_clauses:
        l0, l1, l2 = c
        for z, na, nb in ((l0, l1, l2), (l1, l0, l2), (l2, l0, l1)):
            a, b = -na, -nb
            if has_bin(-z, a) and has_bin(-z, b):
                pa = (a, b) if a < b else (b, a)
                and_by_pair[pa].append(z)
                va, vb = abs(a), abs(b)
                vp = (va, vb) if va < vb else (vb, va)
                and_by_vars[vp].append((z, a, b))
                and_gates.append((z, a, b))

    raw_eqs = []
    derived_units = []
    derived_bins = []

    # 2. Shared-AND congruence: z1 = a & b and z2 = a & b => z1 - z2 = 0
    for pa, zs in and_by_pair.items():
        if len(zs) >= 2:
            z0 = zs[0]
            for zk in zs[1:]:
                if zk == -z0:
                    return True, [], []
                if zk != z0:
                    eq = {0: 0}
                    _add_lit(eq, z0, 1)
                    _add_lit(eq, zk, -1)
                    raw_eqs.append(eq)
                    derived_bins.append((-z0, zk))
                    derived_bins.append((z0, -zk))

    # 3. Half Adders from 3-XOR + AND on same var pair
    for vs, _, rhs in xors:
        if len(vs) != 3:
            continue
        v0, v1, v2 = vs
        for u, w, s in ((v0, v1, v2), (v0, v2, v1), (v1, v2, v0)):
            vp = (u, w) if u < w else (w, u)
            if vp not in and_by_vars:
                continue
            for c_lit, la, lb in and_by_vars[vp]:
                fa = 1 if la < 0 else 0
                fb = 1 if lb < 0 else 0
                fs = rhs ^ fa ^ fb
                ls = s if fs == 0 else -s
                # ls + 2*c_lit - la - lb = 0
                eq = {0: 0}
                _add_lit(eq, ls, 1)
                _add_lit(eq, c_lit, 2)
                _add_lit(eq, la, -1)
                _add_lit(eq, lb, -1)
                raw_eqs.append(eq)
                # Sound implication: c_lit -> -ls
                imp[c_lit].add(-ls)
                imp[ls].add(-c_lit)

    # 4. Disjoint-OR gates: y = u | v (i.e. -y = -u & -v) where u & v = 0
    for z, a, b in and_gates:
        y, u, v = -z, -a, -b
        disjoint = has_bin(-u, -v)
        if not disjoint:
            iu = imp.get(u)
            iv = imp.get(v)
            if iu and iv:
                for w in iu:
                    if -w in iv:
                        disjoint = True
                        break
        if disjoint:
            eq = {0: 0}
            _add_lit(eq, y, 1)
            _add_lit(eq, u, -1)
            _add_lit(eq, v, -1)
            raw_eqs.append(eq)

    # 5. Direct MAJ3 + GF(2) Full Adders
    if basis and tri_clauses:
        maj_pairs = defaultdict(set)
        for c in tri_clauses:
            l0, l1, l2 = c
            for out_neg, x, y in ((l0, l1, l2), (l1, l0, l2), (l2, l0, l1)):
                cout = -out_neg
                dual = tuple(sorted((cout, -x, -y)))
                if dual in tri_set:
                    p = (x, y) if x < y else (y, x)
                    maj_pairs[cout].add(p)
        for cout, pairs in maj_pairs.items():
            if len(pairs) < 3:
                continue
            nbr = defaultdict(set)
            for x, y in pairs:
                nbr[x].add(y)
                nbr[y].add(x)
            seen_tri = set()
            for x, y in pairs:
                for z in nbr[x].intersection(nbr[y]):
                    tri = tuple(sorted((x, y, z)))
                    if tri in seen_tri:
                        continue
                    seen_tri.add(tri)
                    # Reduce x ^ y ^ z in GF(2) basis
                    m = (1 << abs(x)) ^ (1 << abs(y)) ^ (1 << abs(z))
                    r = (1 if x < 0 else 0) ^ (1 if y < 0 else 0) ^ (1 if z < 0 else 0)
                    while m:
                        msb = m.bit_length() - 1
                        if msb in basis:
                            bm, br = basis[msb]
                            m ^= bm
                            r ^= br
                        else:
                            break
                    if m.bit_count() == 1:
                        sv = m.bit_length() - 1
                        ls = sv if r == 0 else -sv
                        eq = {0: 0}
                        _add_lit(eq, ls, 1)
                        _add_lit(eq, cout, 2)
                        _add_lit(eq, x, -1)
                        _add_lit(eq, y, -1)
                        _add_lit(eq, z, -1)
                        raw_eqs.append(eq)

    if not raw_eqs:
        return False, derived_units, derived_bins

    # Deduplicate & store in Markowitz structure
    eqs = {}
    var_eqs = defaultdict(set)
    next_eid = 0
    dirty = set()

    def add_eq(eq):
        nonlocal next_eid
        if len(eq) - 1 > max_eq_len:
            return
        eid = next_eid
        next_eid += 1
        eqs[eid] = eq
        for v in eq:
            if v != 0:
                var_eqs[v].add(eid)
        dirty.add(eid)

    for eq in raw_eqs:
        add_eq(eq)

    def remove_eq(eid):
        if eid not in eqs:
            return
        eq = eqs.pop(eid)
        dirty.discard(eid)
        for v in eq:
            if v != 0:
                var_eqs[v].discard(eid)

    def subst_unit(u, val):
        derived_units.append(u if val == 1 else -u)
        for eid in list(var_eqs.get(u, ())):
            if eid not in eqs:
                continue
            eq = eqs[eid]
            cu = eq.pop(u, 0)
            if cu and val == 1:
                eq[0] -= cu
            dirty.add(eid)
        var_eqs.pop(u, None)

    def subst_equiv(u, v, neg):
        # x_u = x_v (if not neg) else 1 - x_v
        if u == v:
            return neg  # True => contradiction
        if neg:
            derived_bins.append((u, v))
            derived_bins.append((-u, -v))
        else:
            derived_bins.append((-u, v))
            derived_bins.append((u, -v))
        for eid in list(var_eqs.get(u, ())):
            if eid not in eqs:
                continue
            eq = eqs[eid]
            cu = eq.pop(u, 0)
            if not cu:
                continue
            if neg:
                eq[0] -= cu
                nv = eq.get(v, 0) - cu
            else:
                nv = eq.get(v, 0) + cu
            if nv == 0:
                if v in eq:
                    del eq[v]
                    var_eqs[v].discard(eid)
            else:
                eq[v] = nv
                var_eqs[v].add(eid)
            dirty.add(eid)
        var_eqs.pop(u, None)
        return False

    def simplify_dirty():
        while dirty:
            if time.perf_counter() >= deadline:
                return False
            eid = dirty.pop()
            if eid not in eqs:
                continue
            eq = eqs[eid]
            rhs = eq[0]
            nvars_eq = len(eq) - 1
            if nvars_eq == 0:
                if rhs != 0:
                    return True
                remove_eq(eid)
                continue
            # Normalize by GCD
            g = abs(rhs)
            for v, c in eq.items():
                if v != 0:
                    g = math.gcd(g, abs(c))
                    if g == 1:
                        break
            if g > 1:
                for k in list(eq.keys()):
                    eq[k] //= g
                rhs = eq[0]
            # Bounds check
            lo = 0
            hi = 0
            for v, c in eq.items():
                if v != 0:
                    if c > 0:
                        hi += c
                    else:
                        lo += c
            if rhs < lo or rhs > hi:
                return True
            if rhs == lo or rhs == hi:
                forced = []
                for v, c in eq.items():
                    if v != 0:
                        val = (1 if c < 0 else 0) if rhs == lo else (1 if c > 0 else 0)
                        forced.append((v, val))
                remove_eq(eid)
                for v, val in forced:
                    subst_unit(v, val)
                continue
            # Mod-2 peeling
            odd = [v for v, c in eq.items() if v != 0 and (c & 1)]
            if len(odd) == 0:
                if rhs & 1:
                    return True
            elif len(odd) == 1:
                subst_unit(odd[0], rhs & 1)
                continue
            elif len(odd) == 2:
                u, v = odd[0], odd[1]
                if len(var_eqs[u]) > len(var_eqs[v]):
                    u, v = v, u
                if subst_equiv(u, v, bool(rhs & 1)):
                    return True
                continue
        return False

    # Markowitz elimination loop
    while time.perf_counter() < deadline:
        if simplify_dirty():
            return True, derived_units, derived_bins
        best = None
        for v, eids in list(var_eqs.items()):
            d = len(eids)
            if d < 2:
                continue
            if d == 2:
                e1, e2 = eids
                if e1 not in eqs or e2 not in eqs:
                    continue
                c1 = abs(eqs[e1][v])
                c2 = abs(eqs[e2][v])
                l1 = len(eqs[e1])
                l2 = len(eqs[e2])
                if l1 + l2 - 3 > max_eq_len:
                    continue
                score = (0 if min(c1, c2) == 1 else 1, l1 + l2, max(c1, c2))
                if best is None or score < best[0]:
                    best = (score, v, e1, e2)
                    if score[0] == 0 and score[1] <= 8:
                        break
        if best is None:
            break
        _, v, e1, e2 = best
        eq1, eq2 = eqs[e1], eqs[e2]
        c1, c2 = eq1[v], eq2[v]
        g = math.gcd(abs(c1), abs(c2))
        m1 = c2 // g
        m2 = c1 // g
        # Combine: m1 * eq1 - m2 * eq2 eliminates v
        new_eq = {0: m1 * eq1[0] - m2 * eq2[0]}
        for k, val in eq1.items():
            if k != 0 and k != v:
                nv = m1 * val
                if nv:
                    new_eq[k] = nv
        for k, val in eq2.items():
            if k != 0 and k != v:
                nv = new_eq.get(k, 0) - m2 * val
                if nv:
                    new_eq[k] = nv
                elif k in new_eq:
                    del new_eq[k]
        remove_eq(e1)
        remove_eq(e2)
        var_eqs.pop(v, None)
        if len(new_eq) - 1 <= max_eq_len:
            add_eq(new_eq)

    if simplify_dirty():
        return True, derived_units, derived_bins
    return False, derived_units, derived_bins


def _dpll(clauses, assign, nvars, deadline):
    if time.perf_counter() >= deadline:
        return "unknown", None
    st, clauses = _up(clauses, assign)
    if st == "unsat":
        return "unsat", None
    if st == "sat":
        return "sat", assign
    # Jeroslow-Wang branching
    scores = defaultdict(float)
    for c in clauses:
        w = 2.0 ** (-len(c))
        for l in c:
            scores[l] += w
    best_lit = max(scores.items(), key=lambda kv: kv[1])[0]
    for lit in (best_lit, -best_lit):
        a2 = assign.copy()
        a2[abs(lit)] = lit > 0
        res, sol = _dpll(clauses, a2, nvars, deadline)
        if res == "sat":
            return "sat", sol
        if res == "unknown":
            return "unknown", None
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + float(timeout_s)
    assign = {}
    cur = [list(c) for c in clauses]
    st, cur = _up(cur, assign)
    if st == "unsat":
        return "unsat", None
    if st == "sat":
        model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify_model(clauses, model, nvars) else ("unknown", None)

    # Root algebraic / structural passes
    for _ in range(3):
        if time.perf_counter() >= deadline:
            return "unknown", None
        xors = _extract_xors(cur)
        unsat_gf2, basis, gf2_u, gf2_b = _gf2_rref(xors, deadline)
        if unsat_gf2:
            return "unsat", None
        unsat_z, z_u, z_b = _zring_miter_pass(cur, xors, basis, deadline, max_eq_len=4096)
        if unsat_z:
            return "unsat", None
        added = False
        for u in gf2_u + z_u:
            v, b = abs(u), u > 0
            if v in assign:
                if assign[v] != b:
                    return "unsat", None
            else:
                assign[v] = b
                added = True
        if gf2_b or z_b:
            seen_b = set()
            for a, b in gf2_b + z_b:
                p = (a, b) if a < b else (b, a)
                if p not in seen_b:
                    seen_b.add(p)
                    cur.append([a, b])
                    added = True
        if not added:
            break
        st, cur = _up(cur, assign)
        if st == "unsat":
            return "unsat", None
        if st == "sat":
            model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
            return ("sat", model) if _verify_model(clauses, model, nvars) else ("unknown", None)

    if time.perf_counter() >= deadline:
        return "unknown", None
    if _hall_am1_check(cur, deadline):
        return "unsat", None

    res, sol = _dpll(cur, assign, nvars, deadline)
    if res == "sat":
        model = [v if sol.get(v, False) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify_model(clauses, model, nvars) else ("unknown", None)
    if res == "unsat":
        return "unsat", None
    return "unknown", None
