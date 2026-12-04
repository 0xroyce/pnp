"""Sign-invariant Z-ring Adder-Network Markowitz RREF + GF(2) RREF + AM1 Hall + JW-DPLL."""
import math
import time
from collections import defaultdict, deque

NAME = "a19_zring_poly_miter"


def _verify(clauses, model):
    vals = {abs(l): (l > 0) for l in model}
    for c in clauses:
        if not any(vals.get(abs(l), False) == (l > 0) for l in c):
            return False
    return True


def _unit_prop(clauses, assign):
    """Return (status, new_clauses) where status is 'ok' or 'unsat'."""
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
                val = l > 0
                if v in assign:
                    if assign[v] != val:
                        return "unsat", []
                else:
                    assign[v] = val
                    changed = True
            else:
                nxt.append(rem)
        cur = nxt
        if not changed:
            return "ok", cur


def _extract_xors_gf2(clauses):
    """Extract 2-var and 3-var XOR equations as (mask_int, rhs_bit)."""
    by_vars2 = defaultdict(set)
    by_vars3 = defaultdict(set)
    for c in clauses:
        k = len(c)
        if k == 2:
            v1, v2 = abs(c[0]), abs(c[1])
            if v1 == v2:
                continue
            if v1 > v2:
                v1, v2 = v2, v1
                s = (1 if c[1] > 0 else 0) | ((1 if c[0] > 0 else 0) << 1)
            else:
                s = (1 if c[0] > 0 else 0) | ((1 if c[1] > 0 else 0) << 1)
            by_vars2[(v1, v2)].add(s)
        elif k == 3:
            vs = sorted((abs(l), 1 if l > 0 else 0) for l in c)
            if vs[0][0] == vs[1][0] or vs[1][0] == vs[2][0]:
                continue
            key = (vs[0][0], vs[1][0], vs[2][0])
            s = vs[0][1] | (vs[1][1] << 1) | (vs[2][1] << 2)
            by_vars3[key].add(s)
    eqs = []
    xors3 = []  # (v1, v2, v3, rhs)
    for (v1, v2), ss in by_vars2.items():
        if 0 in ss and 3 in ss:
            eqs.append(((1 << v1) | (1 << v2), 1))
        if 1 in ss and 2 in ss:
            eqs.append(((1 << v1) | (1 << v2), 0))
    even3 = {0, 3, 5, 6}
    odd3 = {1, 2, 4, 7}
    for (v1, v2, v3), ss in by_vars3.items():
        if even3.issubset(ss):
            eqs.append(((1 << v1) | (1 << v2) | (1 << v3), 0))
            xors3.append((v1, v2, v3, 0))
        if odd3.issubset(ss):
            eqs.append(((1 << v1) | (1 << v2) | (1 << v3), 1))
            xors3.append((v1, v2, v3, 1))
    return eqs, xors3


def _gf2_rref(eqs, assign):
    """Gaussian elimination over GF(2). Returns 'unsat' or 'ok' (updates assign)."""
    basis = {}
    for mask, rhs in eqs:
        # substitute known assignments
        m = mask
        r = rhs
        while m:
            lb = m & -m
            v = lb.bit_length() - 1
            if v in assign:
                if assign[v]:
                    r ^= 1
                mask ^= lb
            m ^= lb
        m = mask
        while m:
            piv = m.bit_length() - 1
            if piv in basis:
                bm, br = basis[piv]
                m ^= bm
                r ^= br
            else:
                basis[piv] = (m, r)
                break
        else:
            if r:
                return "unsat"
    # Back-substitute for singletons
    changed = True
    while changed:
        changed = False
        for piv in sorted(basis.keys()):
            m, r = basis[piv]
            other = m ^ (1 << piv)
            while other:
                lb = other & -other
                v = lb.bit_length() - 1
                if v in basis:
                    bm, br = basis[v]
                    m ^= bm
                    r ^= br
                other ^= lb
            basis[piv] = (m, r)
            if m == (1 << piv):
                val = bool(r)
                if piv in assign:
                    if assign[piv] != val:
                        return "unsat"
                else:
                    assign[piv] = val
                    changed = True
    return "ok"


def _am1_hall_check(clauses, deadline):
    """Disjoint-ALO + AM1 clique Hall bound (solves PHP in poly time)."""
    neg_adj = defaultdict(set)
    pos_clauses = []
    for c in clauses:
        if len(c) == 2 and c[0] < 0 and c[1] < 0:
            u, v = -c[0], -c[1]
            if u != v:
                neg_adj[u].add(v)
                neg_adj[v].add(u)
        elif len(c) >= 2 and all(l > 0 for l in c):
            pos_clauses.append(c)
    if not neg_adj or not pos_clauses:
        return "ok"
    # Greedy disjoint ALO selection
    used = set()
    alos = []
    for c in sorted(pos_clauses, key=len):
        if any(l in used for l in c):
            continue
        alos.append(c)
        used.update(c)
    if len(alos) < 2:
        return "ok"
    # Partition used vars into AM1 cliques
    rem = set(used)
    cliques = []
    while rem:
        if time.perf_counter() > deadline:
            return "ok"
        u = max(rem, key=lambda x: len(neg_adj[x] & rem))
        clq = [u]
        cands = neg_adj[u] & rem
        while cands:
            w = max(cands, key=lambda x: len(neg_adj[x] & cands))
            clq.append(w)
            cands = cands & neg_adj[w]
        cliques.append(clq)
        rem.difference_update(clq)
    # Check Hall via Hopcroft-Karp / augmenting paths on ALO -> cliques
    var_to_clq = {}
    for ci, clq in enumerate(cliques):
        for v in clq:
            var_to_clq[v] = ci
    adj = []
    for c in alos:
        nbrs = set()
        for v in c:
            if v in var_to_clq:
                nbrs.add(var_to_clq[v])
        adj.append(list(nbrs))
    if len(alos) > len(cliques):
        return "unsat"
    match_c = [-1] * len(cliques)
    matched = 0
    for ai in range(len(alos)):
        seen = [False] * len(cliques)
        stack = [(ai, 0)]
        # DFS augmenting path
        def dfs(u):
            for ci in adj[u]:
                if not seen[ci]:
                    seen[ci] = True
                    if match_c[ci] == -1 or dfs(match_c[ci]):
                        match_c[ci] = u
                        return True
            return False
        if dfs(ai):
            matched += 1
        else:
            return "unsat"
    return "ok"


def _lit_expr(lit):
    """Return (var, coeff, const) for literal in {0,1}: v -> (v,1,0), -v -> (v,-1,1)."""
    if lit > 0:
        return lit, 1, 0
    return -lit, -1, 1


def _add_term(row, rhs, lit, mult):
    v, c, k = _lit_expr(lit)
    nc = row.get(v, 0) + mult * c
    if nc:
        row[v] = nc
    else:
        row.pop(v, None)
    return rhs - mult * k


def _zring_miter_check(clauses, xors3, assign, deadline):
    """Sign-invariant Z-ring adder-network RREF + mod-2 superincreasing peeling."""
    if len(xors3) < 2:
        return "ok", []
    bin_set = set()
    c3_list = []
    protected = set()
    for c in clauses:
        k = len(c)
        if k == 2:
            a, b = c[0], c[1]
            bin_set.add((a, b) if a < b else (b, a))
        elif k == 3:
            c3_list.append(c)
        elif k >= 4:
            for l in c:
                protected.add(abs(l))
    # Extract all 2-input AND gates: lz = la & lb
    # Needs (-lz v la), (-lz v lb), (lz v -la v -lb)
    ands_by_pair = defaultdict(list)
    and_def = {}  # lz -> (la, lb)
    for c in c3_list:
        for idx in range(3):
            lz = c[idx]
            la = -c[(idx + 1) % 3]
            lb = -c[(idx + 2) % 3]
            vz, va, vb = abs(lz), abs(la), abs(lb)
            if vz == va or vz == vb or va == vb:
                continue
            p1 = (-lz, la) if -lz < la else (la, -lz)
            p2 = (-lz, lb) if -lz < lb else (lb, -lz)
            if p1 in bin_set and p2 in bin_set:
                pair = (la, lb) if la < lb else (lb, la)
                ands_by_pair[pair].append(lz)
                and_def[lz] = pair
    # Build XOR lookup by variable pair -> (v_other, rhs)
    xor_by_pair = defaultdict(list)
    for v1, v2, v3, rhs in xors3:
        xor_by_pair[(v1, v2)].append((v3, rhs))
        xor_by_pair[(v1, v3)].append((v2, rhs))
        xor_by_pair[(v2, v3)].append((v1, rhs))
        if v1 in protected or v2 in protected or v3 in protected:
            protected.add(v1)
            protected.add(v2)
            protected.add(v3)
    # Extract HA equations: la + lb - ls - 2*lc = 0
    rows = []
    ha_xor_map = {}  # lc -> (ls, la, lb)
    for (la, lb), lcs in ands_by_pair.items():
        va, vb = abs(la), abs(lb)
        key = (va, vb) if va < vb else (vb, va)
        if key not in xor_by_pair:
            continue
        sa = 0 if la > 0 else 1
        sb = 0 if lb > 0 else 1
        for v3, rhs in xor_by_pair[key]:
            ss = rhs ^ sa ^ sb
            ls = v3 if ss == 0 else -v3
            lc = lcs[0]
            row, r = {}, 0
            r = _add_term(row, r, la, 1)
            r = _add_term(row, r, lb, 1)
            r = _add_term(row, r, ls, -1)
            r = _add_term(row, r, lc, -2)
            rows.append((row, r))
            ha_xor_map[lc] = (ls, la, lb)
    if len(rows) < 2:
        return "ok", []
    # Shared-AND congruence: lz1 = lz2
    for pair, lzs in ands_by_pair.items():
        if len(lzs) >= 2:
            z0 = lzs[0]
            for z1 in lzs[1:]:
                if z1 == z0:
                    continue
                row, r = {}, 0
                r = _add_term(row, r, z0, 1)
                r = _add_term(row, r, z1, -1)
                rows.append((row, r))
    # Disjoint-OR from 2-HA Full Adders: y = u | w where u & w = 0 => y - u - w = 0
    for lz, (l1, l2) in and_def.items():
        u, w, y = -l1, -l2, -lz
        disjoint = ((-u, -w) if -u < -w else (-w, -u)) in bin_set
        if not disjoint and u in ha_xor_map and w in and_def:
            ls1 = ha_xor_map[u][0]
            if ls1 in and_def[w]:
                disjoint = True
        if not disjoint and w in ha_xor_map and u in and_def:
            ls2 = ha_xor_map[w][0]
            if ls2 in and_def[u]:
                disjoint = True
        if disjoint:
            row, r = {}, 0
            r = _add_term(row, r, y, 1)
            r = _add_term(row, r, u, -1)
            r = _add_term(row, r, w, -1)
            rows.append((row, r))
    # Direct MAJ3 Full Adders: lc = MAJ3(la,lb,ld)
    # Check 3-clauses grouped by 3-var triples? Only if needed; HA+disjoint-OR covers Array & Wallace.
    # Normalize rows and build column index
    active = {}
    col_rows = defaultdict(set)
    for idx, (row, r) in enumerate(rows):
        if not row:
            if r != 0:
                return "unsat", []
            continue
        g = 0
        for c in row.values():
            g = math.gcd(g, abs(c))
        if r % g != 0:
            return "unsat", []
        if g > 1:
            row = {v: c // g for v, c in row.items()}
            r //= g
        active[idx] = [row, r]
        for v in row:
            col_rows[v].add(idx)
    # Markowitz elimination of unprotected variables
    unprot = [v for v in col_rows if v not in protected]
    while unprot:
        if time.perf_counter() > deadline:
            return "ok", []
        # Pick variable with unit pivot and minimum fill-in
        best_v = None
        best_r = None
        best_score = None
        next_unprot = []
        for v in unprot:
            rset = col_rows.get(v)
            if not rset or len(rset) <= 1:
                continue
            next_unprot.append(v)
            deg = len(rset)
            for ri in rset:
                row = active[ri][0]
                av = abs(row[v])
                sc = (0 if av == 1 else 1, (deg - 1) * (len(row) - 1), av)
                if best_score is None or sc < best_score:
                    best_score = sc
                    best_v = v
                    best_r = ri
                    if sc[0] == 0 and sc[1] <= 2:
                        break
            if best_score is not None and best_score[0] == 0 and best_score[1] <= 2:
                break
        if best_v is None:
            break
        unprot = next_unprot
        prow, prhs = active.pop(best_r)
        pv = prow[best_v]
        for v in prow:
            col_rows[v].discard(best_r)
        targets = list(col_rows[best_v])
        for ti in targets:
            trow, trhs = active[ti]
            tv = trow[best_v]
            g = math.gcd(abs(pv), abs(tv))
            m1 = pv // g
            m2 = tv // g
            if len(trow) + len(prow) > 250:
                continue
            new_row = {}
            for v, c in trow.items():
                nc = m1 * c
                if nc:
                    new_row[v] = nc
            for v, c in prow.items():
                nc = new_row.get(v, 0) - m2 * c
                if nc:
                    new_row[v] = nc
                else:
                    new_row.pop(v, None)
            new_rhs = m1 * trhs - m2 * prhs
            # Update col_rows
            for v in trow:
                col_rows[v].discard(ti)
            if not new_row:
                active.pop(ti)
                if new_rhs != 0:
                    return "unsat", []
                continue
            rg = 0
            maxc = 0
            for c in new_row.values():
                ac = abs(c)
                rg = math.gcd(rg, ac)
                if ac > maxc:
                    maxc = ac
            if new_rhs % rg != 0:
                return "unsat", []
            if rg > 1:
                new_row = {v: c // rg for v, c in new_row.items()}
                new_rhs //= rg
            if maxc > 10**60:
                active.pop(ti)
                continue
            active[ti] = [new_row, new_rhs]
            for v in new_row:
                col_rows[v].add(ti)
        unprot.remove(best_v)
    # Mod-2 superincreasing peeling + bounds check on remaining rows
    extra_clauses = []
    for ri, (row, rhs) in list(active.items()):
        r = dict(row)
        b = rhs
        for _ in range(len(r) + 2):
            if not r:
                if b != 0:
                    return "unsat", []
                break
            # Bounds check
            lo = sum(c for c in r.values() if c < 0)
            hi = sum(c for c in r.values() if c > 0)
            if b < lo or b > hi:
                return "unsat", []
            if b == lo:
                for v, c in r.items():
                    extra_clauses.append([v if c < 0 else -v])
                break
            if b == hi:
                for v, c in r.items():
                    extra_clauses.append([v if c > 0 else -v])
                break
            g = 0
            for c in r.values():
                g = math.gcd(g, abs(c))
            if b % g != 0:
                return "unsat", []
            if g > 1:
                r = {v: c // g for v, c in r.items()}
                b //= g
            odds = [v for v, c in r.items() if c & 1]
            if len(odds) == 1:
                v = odds[0]
                val = b & 1
                extra_clauses.append([v if val else -v])
                c = r.pop(v)
                if val:
                    b -= c
            elif len(odds) == 2:
                v1, v2 = odds[0], odds[1]
                c1, c2 = r.pop(v1), r.pop(v2)
                if (b & 1) == 0:
                    # v1 == v2
                    extra_clauses.append([-v1, v2])
                    extra_clauses.append([v1, -v2])
                    if c1 + c2:
                        r[v1] = c1 + c2
                else:
                    # v2 == 1 - v1
                    extra_clauses.append([v1, v2])
                    extra_clauses.append([-v1, -v2])
                    b -= c2
                    if c1 - c2:
                        r[v1] = c1 - c2
            else:
                break
    return "ok", extra_clauses


def _dpll(clauses, assign, nvars, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    st, cur = _unit_prop(clauses, assign)
    if st == "unsat":
        return "unsat", None
    if not cur:
        return "sat", assign
    # Jeroslow-Wang branching
    scores = defaultdict(float)
    for c in cur:
        w = 2.0 ** (-len(c))
        for l in c:
            scores[l] += w
    best_l = max(scores, key=scores.get)
    v = abs(best_l)
    for val in (best_l > 0, best_l < 0):
        a2 = dict(assign)
        a2[v] = val
        res, mod = _dpll(cur, a2, nvars, deadline)
        if res != "unsat":
            return res, mod
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + float(timeout_s)
    orig = [list(c) for c in clauses]
    assign = {}
    st, cur = _unit_prop(orig, assign)
    if st == "unsat":
        return "unsat", None
    if not cur:
        model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify(orig, model) else ("unknown", None)
    # 1. GF(2) RREF
    eqs, xors3 = _extract_xors_gf2(cur)
    if eqs:
        if _gf2_rref(eqs, assign) == "unsat":
            return "unsat", None
        st, cur = _unit_prop(cur, assign)
        if st == "unsat":
            return "unsat", None
        if not cur:
            model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
            return ("sat", model) if _verify(orig, model) else ("unknown", None)
    # 2. AM1 Hall
    if _am1_hall_check(cur, deadline) == "unsat":
        return "unsat", None
    # 3. Z-ring adder-network RREF (gated on >=2 3-XORs)
    if len(xors3) >= 2 and time.perf_counter() < deadline:
        eqs2, xors3_now = _extract_xors_gf2(cur)
        zst, extra = _zring_miter_check(cur, xors3_now, assign, deadline)
        if zst == "unsat":
            return "unsat", None
        if extra:
            cur = cur + extra
            st, cur = _unit_prop(cur, assign)
            if st == "unsat":
                return "unsat", None
            if not cur:
                model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
                return ("sat", model) if _verify(orig, model) else ("unknown", None)
            # Re-run GF(2) with new equivalences from Z-ring peeling!
            eqs3, _ = _extract_xors_gf2(cur)
            if eqs3:
                if _gf2_rref(eqs3, assign) == "unsat":
                    return "unsat", None
                st, cur = _unit_prop(cur, assign)
                if st == "unsat":
                    return "unsat", None
                if not cur:
                    model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
                    return ("sat", model) if _verify(orig, model) else ("unknown", None)
    # 4. JW-DPLL fallback
    res, mod = _dpll(cur, assign, nvars, deadline)
    if res == "sat":
        model = [v if mod.get(v, False) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify(orig, model) else ("unknown", None)
    return res, None
