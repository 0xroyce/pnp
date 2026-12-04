"""Exact Linear Z-Ring Adder-Network RREF + GF(2) RREF + Disjoint-ALO AM1 Hall + JW-DPLL."""
import math
import time
from collections import defaultdict, deque

NAME = "a17_linear_zring_miter"


def _unit_prop(clauses, assign):
    """Sound unit propagation on a list of clauses; returns (ok, simplified_clauses)."""
    clauses = [list(c) for c in clauses]
    while True:
        changed = False
        new_cl = []
        for cl in clauses:
            sat = False
            rem = []
            for l in cl:
                v = abs(l)
                val = assign.get(v)
                if val is not None:
                    if (l > 0) == val:
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return False, []
            if len(rem) == 1:
                l = rem[0]
                v, val = abs(l), (l > 0)
                if v in assign:
                    if assign[v] != val:
                        return False, []
                else:
                    assign[v] = val
                    changed = True
            else:
                new_cl.append(rem)
        clauses = new_cl
        if not changed:
            return True, clauses


def _norm_eq(coeffs, rhs):
    d = {v: c for v, c in coeffs.items() if c != 0}
    if not d:
        return None, rhs
    g = abs(rhs)
    for c in d.values():
        g = math.gcd(g, abs(c))
        if g == 1:
            break
    if g > 1:
        d = {v: c // g for v, c in d.items()}
        rhs //= g
    mv = min(d)
    if d[mv] < 0:
        d = {v: -c for v, c in d.items()}
        rhs = -rhs
    return d, rhs


def _add_lit(coeffs, rhs, lit, mult):
    if lit > 0:
        coeffs[lit] = coeffs.get(lit, 0) + mult
        return rhs
    v = -lit
    coeffs[v] = coeffs.get(v, 0) - mult
    return rhs - mult


def _zring_deduce(clauses, nvars, deadline):
    """Extract sound linear Z-ring gate identities (AND/HA/FA/disjoint-OR) and eliminate internal wires."""
    bin_set = set()
    tri_set = set()
    tri_by_vars = defaultdict(list)
    quad_by_vars = defaultdict(list)
    for cl in clauses:
        k = len(cl)
        if k == 2:
            a, b = cl
            if a == -b:
                continue
            bin_set.add((a, b) if a < b else (b, a))
        elif k == 3:
            s = frozenset(cl)
            if len(s) == 3:
                tri_set.add(s)
                vs = tuple(sorted(abs(x) for x in cl))
                if len(set(vs)) == 3:
                    tri_by_vars[vs].append(cl)
        elif k == 4:
            vs = tuple(sorted(abs(x) for x in cl))
            if len(set(vs)) == 4:
                quad_by_vars[vs].append(cl)

    def has_bin(a, b):
        return ((a, b) if a < b else (b, a)) in bin_set

    # 1. Extract 2-AND/OR gates: out = a & b
    and_by_in = defaultdict(list)
    and_by_out = {}
    for cl in tri_set:
        l0, l1, l2 = tuple(cl)
        for out, x, y in ((l0, -l1, -l2), (l1, -l0, -l2), (l2, -l0, -l1)):
            if has_bin(-out, x) and has_bin(-out, y):
                key = (x, y) if x < y else (y, x)
                and_by_in[key].append(out)
                and_by_out[out] = key

    if not and_by_in:
        return "ok", []

    # 2. Extract 2-XOR gates: s = a ^ b
    xor_by_in = defaultdict(list)
    xor3_list = []
    for vs, cls in tri_by_vars.items():
        if len(cls) < 4:
            continue
        seen = set()
        odd, even = set(), set()
        for cl in cls:
            t = tuple(sorted(cl, key=abs))
            if t in seen:
                continue
            seen.add(t)
            negs = sum(1 for x in t if x < 0)
            (odd if negs & 1 else even).add(t)
        for par, grp in ((0, odd), (1, even)):
            if len(grp) == 4:
                v1, v2, v3 = vs
                xor3_list.append((v1, v2, v3, par))
                for s, a, b in ((v1, v2, v3), (v2, v1, v3), (v3, v1, v2)):
                    s0 = s if par == 0 else -s
                    for sa, sb, ss in ((a, b, s0), (-a, b, -s0), (a, -b, -s0), (-a, -b, s0)):
                        key = (sa, sb) if sa < sb else (sb, sa)
                        xor_by_in[key].append(ss)

    # 3. Extract 3-XOR (4-var) and 3-MAJ gates for direct Full Adders
    xor4_by_triple = defaultdict(list)
    for vs, cls in quad_by_vars.items():
        if len(cls) < 8:
            continue
        odd, even = set(), set()
        for cl in cls:
            t = tuple(sorted(cl, key=abs))
            negs = sum(1 for x in t if x < 0)
            (odd if negs & 1 else even).add(t)
        for par, grp in ((0, odd), (1, even)):
            if len(grp) == 8:
                for i in range(4):
                    s = vs[i]
                    rest = tuple(vs[j] for j in range(4) if j != i)
                    xor4_by_triple[rest].append((s if par == 0 else -s))

    # Build linear equations
    raw_eqs = []
    eq_sigs = set()

    def push_eq(coeffs, rhs):
        d, r = _norm_eq(coeffs, rhs)
        if d is None:
            return r == 0
        sig = (tuple(sorted(d.items())), r)
        if sig not in eq_sigs:
            eq_sigs.add(sig)
            raw_eqs.append((d, r))
        return True

    # (a) Identical AND gates: o1 - o2 = 0
    for key, outs in and_by_in.items():
        if len(outs) > 1:
            o0 = outs[0]
            for o in outs[1:]:
                if o == o0:
                    continue
                c, r = {}, 0
                r = _add_lit(c, r, o0, 1)
                r = _add_lit(c, r, o, -1)
                if not push_eq(c, r):
                    return "unsat", []

    # (b) Half Adders: s + 2c - a - b = 0, and track HA mutex (c=1 => s=0)
    mutex_pairs = set()
    and_using_lit = defaultdict(list)
    for (a, b), outs in and_by_in.items():
        for o in outs:
            and_using_lit[a].append(o)
            and_using_lit[b].append(o)

    for key, c_outs in and_by_in.items():
        s_outs = xor_by_in.get(key)
        if not s_outs:
            continue
        a, b = key
        for c_lit in c_outs:
            for s_lit in s_outs:
                eq, r = {}, 0
                r = _add_lit(eq, r, s_lit, 1)
                r = _add_lit(eq, r, c_lit, 2)
                r = _add_lit(eq, r, a, -1)
                r = _add_lit(eq, r, b, -1)
                if not push_eq(eq, r):
                    return "unsat", []
                # Any c2 = s_lit & d is mutually exclusive with c_lit
                for c2 in and_using_lit.get(s_lit, ()):
                    mutex_pairs.add((c_lit, c2) if c_lit < c2 else (c2, c_lit))

    # (c) Disjoint OR gates: cout = c1 | c2 (i.e. -cout = -c1 & -c2) with c1 & c2 = 0
    for (na, nb), nouts in and_by_in.items():
        c1, c2 = -na, -nb
        pair = (c1, c2) if c1 < c2 else (c2, c1)
        if pair in mutex_pairs or has_bin(-c1, -c2):
            for nout in nouts:
                cout = -nout
                eq, r = {}, 0
                r = _add_lit(eq, r, cout, 1)
                r = _add_lit(eq, r, c1, -1)
                r = _add_lit(eq, r, c2, -1)
                if not push_eq(eq, r):
                    return "unsat", []

    # (d) Direct MAJ + 3-XOR Full Adders
    tri_by_lit = defaultdict(list)
    for s in tri_set:
        for l in s:
            tri_by_lit[l].append(s)
    for v in range(1, nvars + 1):
        neg_tris = tri_by_lit.get(-v)
        if not neg_tris or len(neg_tris) < 3:
            continue
        pos_tris = tri_by_lit.get(v)
        if not pos_tris or len(pos_tris) < 3:
            continue
        adj = defaultdict(set)
        for cl in neg_tris:
            a, b = [x for x in cl if x != -v]
            adj[a].add(b)
            adj[b].add(a)
        checked = set()
        for a, nbs in adj.items():
            if len(nbs) < 2:
                continue
            nbs_l = list(nbs)
            for i in range(len(nbs_l)):
                b = nbs_l[i]
                for j in range(i + 1, len(nbs_l)):
                    d = nbs_l[j]
                    if d not in adj[b]:
                        continue
                    trip = tuple(sorted((a, b, d)))
                    if trip in checked:
                        continue
                    checked.add(trip)
                    if (frozenset((v, -a, -b)) in tri_set and
                        frozenset((v, -a, -d)) in tri_set and
                        frozenset((v, -b, -d)) in tri_set):
                        # v = MAJ(a, b, d); look for s = a ^ b ^ d
                        va, vb, vd = sorted((abs(a), abs(b), abs(d)))
                        neg_cnt = (a < 0) + (b < 0) + (d < 0)
                        s_cands = []
                        for s_lit in xor4_by_triple.get((va, vb, vd), ()):
                            s_cands.append(-s_lit if (neg_cnt & 1) else s_lit)
                        # Also check 2-step XOR: t = a ^ b, s = t ^ d
                        for x1, x2, x3 in ((a, b, d), (a, d, b), (b, d, a)):
                            k12 = (x1, x2) if x1 < x2 else (x2, x1)
                            for t in xor_by_in.get(k12, ()):
                                k3 = (t, x3) if t < x3 else (x3, t)
                                s_cands.extend(xor_by_in.get(k3, ()))
                        for s_lit in set(s_cands):
                            eq, r = {}, 0
                            r = _add_lit(eq, r, s_lit, 1)
                            r = _add_lit(eq, r, v, 2)
                            r = _add_lit(eq, r, a, -1)
                            r = _add_lit(eq, r, b, -1)
                            r = _add_lit(eq, r, d, -1)
                            if not push_eq(eq, r):
                                return "unsat", []

    if not raw_eqs:
        return "ok", []

    # Sparse exact integer elimination (degree-2 first, then bounded low-degree)
    eqs = {i: raw_eqs[i] for i in range(len(raw_eqs))}
    next_id = len(raw_eqs)
    var_eqs = defaultdict(set)
    for eid, (d, _) in eqs.items():
        for v in d:
            var_eqs[v].add(eid)

    q = deque(v for v, s in var_eqs.items() if len(s) == 2)
    in_q = set(q)
    max_eq_len = 256

    def combine(e1, e2, piv):
        d1, r1 = eqs[e1]
        d2, r2 = eqs[e2]
        c1, c2 = d1[piv], d2[piv]
        g = math.gcd(abs(c1), abs(c2))
        m1, m2 = c2 // g, -c1 // g
        nd = {}
        for v, c in d1.items():
            if v != piv:
                nd[v] = m1 * c
        for v, c in d2.items():
            if v != piv:
                val = nd.get(v, 0) + m2 * c
                if val:
                    nd[v] = val
                else:
                    nd.pop(v, None)
        nr = m1 * r1 + m2 * r2
        return _norm_eq(nd, nr)

    def remove_eq(eid):
        d, _ = eqs.pop(eid)
        for v in d:
            var_eqs[v].discard(eid)
            if len(var_eqs[v]) == 2 and v not in in_q:
                q.append(v)
                in_q.add(v)

    def add_eq(d, r):
        nonlocal next_id
        eid = next_id
        next_id += 1
        eqs[eid] = (d, r)
        for v in d:
            var_eqs[v].add(eid)
            if len(var_eqs[v]) == 2 and v not in in_q:
                q.append(v)
                in_q.add(v)
        return eid

    while q:
        if time.perf_counter() > deadline:
            break
        v = q.popleft()
        in_q.discard(v)
        s = var_eqs.get(v)
        if not s or len(s) != 2:
            continue
        e1, e2 = tuple(s)
        nd, nr = combine(e1, e2, v)
        if nd is None:
            if nr != 0:
                return "unsat", []
            remove_eq(e1)
            remove_eq(e2)
            continue
        if len(nd) > max_eq_len:
            continue
        remove_eq(e1)
        remove_eq(e2)
        add_eq(nd, nr)

    # Deduce units and binary equivalences from reduced equations
    extra = []
    for d, r in eqs.values():
        if time.perf_counter() > deadline:
            break
        lo = sum(c for c in d.values() if c < 0)
        hi = sum(c for c in d.values() if c > 0)
        if r < lo or r > hi:
            return "unsat", []
        if r == lo:
            for v, c in d.items():
                extra.append([v if c < 0 else -v])
            continue
        if r == hi:
            for v, c in d.items():
                extra.append([v if c > 0 else -v])
            continue
        # Group +w and -w into difference terms y = u - v in {-1, 0, 1}
        pos_by_w = defaultdict(list)
        neg_by_w = defaultdict(list)
        for v, c in d.items():
            if c > 0:
                pos_by_w[c].append(v)
            else:
                neg_by_w[-c].append(v)
        items = []
        for w in set(pos_by_w) | set(neg_by_w):
            ps = pos_by_w[w]
            ns = neg_by_w[w]
            k = min(len(ps), len(ns))
            for i in range(k):
                items.append((w, 1, ps[i], ns[i]))  # diff u - v in [-1, 1]
            for u in ps[k:]:
                items.append((w, 2, u, 0))          # +w * u in [0, w]
            for u in ns[k:]:
                items.append((w, 3, u, 0))          # -w * u in [-w, 0]
        items.sort(key=lambda x: x[0], reverse=True)
        # Suffix bounds
        m = len(items)
        suf_lo = [0] * (m + 1)
        suf_hi = [0] * (m + 1)
        for i in range(m - 1, -1, -1):
            w, kind, _, _ = items[i]
            if kind == 1:
                suf_lo[i] = suf_lo[i + 1] - w
                suf_hi[i] = suf_hi[i + 1] + w
            elif kind == 2:
                suf_lo[i] = suf_lo[i + 1]
                suf_hi[i] = suf_hi[i + 1] + w
            else:
                suf_lo[i] = suf_lo[i + 1] - w
                suf_hi[i] = suf_hi[i + 1]
        cur_r = r
        for i in range(m):
            w, kind, u, v = items[i]
            rlo, rhi = suf_lo[i + 1], suf_hi[i + 1]
            if kind == 1:
                feas = [val for val in (-1, 0, 1) if rlo <= cur_r - w * val <= rhi]
                if not feas:
                    return "unsat", []
                if len(feas) == 1:
                    val = feas[0]
                    if val == 0:
                        extra.append([u, -v])
                        extra.append([-u, v])
                    elif val == 1:
                        extra.append([u])
                        extra.append([-v])
                    else:
                        extra.append([-u])
                        extra.append([v])
                    cur_r -= w * val
                else:
                    break
            elif kind == 2:
                feas = [val for val in (0, 1) if rlo <= cur_r - w * val <= rhi]
                if not feas:
                    return "unsat", []
                if len(feas) == 1:
                    extra.append([u if feas[0] == 1 else -u])
                    cur_r -= w * feas[0]
                else:
                    break
            else:
                feas = [val for val in (0, 1) if rlo <= cur_r + w * val <= rhi]
                if not feas:
                    return "unsat", []
                if len(feas) == 1:
                    extra.append([u if feas[0] == 1 else -u])
                    cur_r += w * feas[0]
                else:
                    break
    return "ok", extra


def _gf2_rref(clauses, assign):
    """Extract 2-XOR (equivalences) and 3-XOR blocks and run bitmask GF(2) RREF."""
    rows = []
    bin_set = set()
    tri_by_vars = defaultdict(list)
    for cl in clauses:
        k = len(cl)
        if k == 2:
            a, b = cl
            bin_set.add((a, b) if a < b else (b, a))
        elif k == 3:
            vs = tuple(sorted(abs(x) for x in cl))
            if len(set(vs)) == 3:
                tri_by_vars[vs].append(cl)
    # Binary equivalences (a, -b) & (-a, b) => a ^ b = 0; (a, b) & (-a, -b) => a ^ b = 1
    seen_p = set()
    for a, b in bin_set:
        va, vb = abs(a), abs(b)
        if va == vb:
            continue
        pair = (va, vb) if va < vb else (vb, va)
        if pair in seen_p:
            continue
        seen_p.add(pair)
        u, v = pair
        if ((-u, v) in bin_set or (v, -u) in bin_set) and ((u, -v) in bin_set or (-v, u) in bin_set):
            rows.append((1 << u) | (1 << v))
        if ((u, v) in bin_set) and ((-v, -u) in bin_set):
            rows.append((1 << u) | (1 << v) | 1)
    # 3-XOR blocks
    for vs, cls in tri_by_vars.items():
        if len(cls) < 4:
            continue
        odd, even = set(), set()
        for cl in cls:
            t = tuple(sorted(cl, key=abs))
            negs = sum(1 for x in t if x < 0)
            (odd if negs & 1 else even).add(t)
        mask = (1 << vs[0]) | (1 << vs[1]) | (1 << vs[2])
        if len(odd) == 4:
            rows.append(mask)
        if len(even) == 4:
            rows.append(mask | 1)
    if not rows:
        return True, []
    pivots = {}
    for r in rows:
        while r > 1:
            p = r.bit_length() - 1
            if p in pivots:
                r ^= pivots[p]
            else:
                pivots[p] = r
                break
        if r == 1:
            return False, []
    # Back-substitute for unit equations
    ordered = sorted(pivots.keys())
    for p in ordered:
        r = pivots[p]
        m = r >> 1
        # Clear lower pivots
        tmp = m ^ (1 << (p - 1))
        while tmp:
            lsb = tmp & -tmp
            q = lsb.bit_length()
            if q in pivots:
                r ^= pivots[q]
            tmp ^= lsb
        pivots[p] = r
    units = []
    for p, r in pivots.items():
        if (r & ~1) == (1 << p):
            val = bool(r & 1)
            if p in assign and assign[p] != val:
                return False, []
            assign[p] = val
            units.append(p if val else -p)
    return True, units


def _hall_am1_unsat(clauses, deadline):
    """Sound Disjoint-ALO AM1 Hall matching refutation (handles PHP)."""
    bin_neg = defaultdict(set)
    pos_clauses = []
    for cl in clauses:
        if len(cl) == 2 and cl[0] < 0 and cl[1] < 0:
            u, v = -cl[0], -cl[1]
            bin_neg[u].add(v)
            bin_neg[v].add(u)
        elif all(l > 0 for l in cl):
            pos_clauses.append(cl)
    if len(pos_clauses) < 2 or not bin_neg:
        return False
    # Extract greedy disjoint positive ALO clauses
    used = set()
    alos = []
    for cl in sorted(pos_clauses, key=len):
        if any(v in used for v in cl):
            continue
        alos.append(cl)
        used.update(cl)
    if len(alos) < 2:
        return False
    # Greedy clique cover of AM1 graph on `used`
    rem = set(used)
    cliques = []
    while rem:
        if time.perf_counter() > deadline:
            return False
        v = max(rem, key=lambda x: len(bin_neg[x] & rem))
        clq = [v]
        cands = bin_neg[v] & rem
        while cands:
            u = max(cands, key=lambda x: len(bin_neg[x] & cands))
            clq.append(u)
            cands = cands & bin_neg[u]
        cliques.append(clq)
        rem.difference_update(clq)
    # Bipartite matching: each ALO needs 1 clique; if max matching < len(alos) => UNSAT
    var_to_clq = {}
    for ci, clq in enumerate(cliques):
        for v in clq:
            var_to_clq[v] = ci
    adj = [list({var_to_clq[v] for v in al}) for al in alos]
    match_c = {}
    for i in range(len(alos)):
        seen = set()
        def aug(u):
            for c in adj[u]:
                if c in seen:
                    continue
                seen.add(c)
                if c not in match_c or aug(match_c[c]):
                    match_c[c] = u
                    return True
            return False
        if not aug(i):
            return True
    return False


def _dpll(clauses, assign, nvars, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    ok, clauses = _unit_prop(clauses, assign)
    if not ok:
        return "unsat", None
    if not clauses:
        model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
        return "sat", model
    # Jeroslow-Wang branching
    scores = defaultdict(float)
    for cl in clauses:
        w = 2.0 ** (-len(cl))
        for l in cl:
            scores[l] += w
    lit = max(scores, key=scores.get)
    for branch in (lit, -lit):
        a2 = dict(assign)
        a2[abs(branch)] = (branch > 0)
        st, mod = _dpll(clauses, a2, nvars, deadline)
        if st == "sat":
            return "sat", mod
        if st == "unknown":
            return "unknown", None
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    assign = {}
    ok, cl = _unit_prop(clauses, assign)
    if not ok:
        return "unsat", None
    if not cl:
        return "sat", [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]

    # 1. Exact Linear Z-Ring Adder-Network Elimination
    z_st, extra = _zring_deduce(cl, nvars, deadline)
    if z_st == "unsat":
        return "unsat", None
    if extra:
        cl = cl + extra
        ok, cl = _unit_prop(cl, assign)
        if not ok:
            return "unsat", None
        if not cl:
            return "sat", [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]

    # 2. GF(2) RREF (iterated once with unit prop)
    for _ in range(3):
        ok_g, units = _gf2_rref(cl, assign)
        if not ok_g:
            return "unsat", None
        if not units:
            break
        ok, cl = _unit_prop(cl, assign)
        if not ok:
            return "unsat", None
        if not cl:
            return "sat", [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]

    # 3. Disjoint-ALO AM1 Hall check
    if _hall_am1_unsat(cl, deadline):
        return "unsat", None

    # 4. Sound JW-DPLL fallback
    return _dpll(cl, assign, nvars, deadline)
