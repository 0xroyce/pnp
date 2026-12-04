"""Exact Linear Z-Ring Adder-Network Markowitz RREF + GF(2) RREF + Disjoint-ALO AM1 Hall + JW-DPLL."""
from collections import defaultdict
import math
import time

NAME = "a18_exact_zring_miter"


def _verify_model(clauses, assign):
    for cl in clauses:
        sat = False
        for lit in cl:
            v = abs(lit)
            val = assign.get(v, False)
            if (lit > 0 and val) or (lit < 0 and not val):
                sat = True
                break
        if not sat:
            return False
    return True


def _simplify_up(clauses, assign):
    """Unit propagation on clause list. Returns (new_clauses, assign, ok)."""
    assign = dict(assign)
    cur = clauses
    while True:
        nxt = []
        new_unit = False
        for cl in cur:
            sat = False
            rem = []
            for lit in cl:
                v = abs(lit)
                if v in assign:
                    if (lit > 0) == assign[v]:
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return [], assign, False
            if len(rem) == 1:
                u = rem[0]
                uv, uval = abs(u), (u > 0)
                if uv in assign:
                    if assign[uv] != uval:
                        return [], assign, False
                else:
                    assign[uv] = uval
                    new_unit = True
            else:
                nxt.append(rem)
        cur = nxt
        if not new_unit:
            return cur, assign, True


def _am1_hall_unsat(clauses):
    """100% sound Disjoint-ALO AM1 Hall deficiency check."""
    bin_adj = defaultdict(set)
    alos = []
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl[0], cl[1]
            bin_adj[-a].add(-b)
            bin_adj[-b].add(-a)
        elif len(cl) >= 2:
            alos.append(cl)
    if not alos or not bin_adj:
        return False
    # Greedily select pairwise literal-disjoint ALO clauses (shortest first)
    alos.sort(key=len)
    used_lits = set()
    disjoint = []
    for cl in alos:
        if any(l in used_lits for l in cl):
            continue
        if not any(l in bin_adj for l in cl):
            continue
        disjoint.append(cl)
        used_lits.update(cl)
    if len(disjoint) < 2:
        return False
    # Partition used_lits into AM1 cliques
    cliques = []
    lit_to_clique = {}
    unassigned = set(used_lits)
    while unassigned:
        seed = max(unassigned, key=lambda l: len(bin_adj[l] & unassigned))
        comp = [seed]
        unassigned.remove(seed)
        cand = sorted(bin_adj[seed] & unassigned, key=lambda l: len(bin_adj[l] & unassigned), reverse=True)
        for u in cand:
            if all(u in bin_adj[w] for w in comp):
                comp.append(u)
                unassigned.remove(u)
        cid = len(cliques)
        cliques.append(comp)
        for l in comp:
            lit_to_clique[l] = cid
    p = len(disjoint)
    q = len(cliques)
    if q < p:
        return True
    # Bipartite max matching: left=0..p-1, right=0..q-1
    adj = []
    for cl in disjoint:
        adj.append(list({lit_to_clique[l] for l in cl}))
    match_r = [-1] * q
    matched = 0
    for i in range(p):
        seen = [False] * q
        stack_res = False

        def dfs(u):
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    if match_r[v] == -1 or dfs(match_r[v]):
                        match_r[v] = u
                        return True
            return False

        if dfs(i):
            matched += 1
        else:
            return True
    return matched < p


def _extract_xor_and_equivs(clauses):
    """Extract 2-XOR, 3-XOR, and binary equivalences from CNF."""
    bin_set = set()
    triples = defaultdict(set)
    quads = defaultdict(set)
    for cl in clauses:
        L = len(cl)
        if L == 2:
            a, b = cl[0], cl[1]
            bin_set.add((a, b) if a < b else (b, a))
        elif L == 3:
            vs = tuple(sorted((abs(cl[0]), abs(cl[1]), abs(cl[2]))))
            if len(set(vs)) == 3:
                sign = tuple(1 if x < 0 else 0 for _, x in sorted((abs(x), x) for x in cl))
                triples[vs].add(sign)
        elif L == 4:
            vs = tuple(sorted((abs(cl[0]), abs(cl[1]), abs(cl[2]), abs(cl[3]))))
            if len(set(vs)) == 4:
                sign = tuple(1 if x < 0 else 0 for _, x in sorted((abs(x), x) for x in cl))
                quads[vs].add(sign)
    eqs = []  # (mask_of_vars, rhs_0_or_1)
    xor2 = {}  # (v1,v2,v3) -> parity (v1^v2^v3 = parity)
    xor3 = {}  # (v1,v2,v3,v4) -> parity
    seen_eq = set()
    for a, b in bin_set:
        na, nb = -a, -b
        pair = (na, nb) if na < nb else (nb, na)
        if pair in bin_set:
            va, vb = abs(a), abs(b)
            if va != vb:
                key = (va, vb) if va < vb else (vb, va)
                if key not in seen_eq:
                    seen_eq.add(key)
                    # (a|b) & (-a|-b) => a = -b => va ^ vb = 1 if same sign else 0
                    rhs = 1 if (a > 0) == (b > 0) else 0
                    eqs.append(((1 << va) | (1 << vb), rhs))
    for vs, signs in triples.items():
        if len(signs) == 4:
            parities = {sum(s) & 1 for s in signs}
            if len(parities) == 1:
                # forbidden parity is p_forb => allowed parity is 1 - p_forb
                p = 1 - next(iter(parities))
                xor2[vs] = p
                eqs.append(((1 << vs[0]) | (1 << vs[1]) | (1 << vs[2]), p))
    for vs, signs in quads.items():
        if len(signs) == 8:
            parities = {sum(s) & 1 for s in signs}
            if len(parities) == 1:
                p = 1 - next(iter(parities))
                xor3[vs] = p
                eqs.append(((1 << vs[0]) | (1 << vs[1]) | (1 << vs[2]) | (1 << vs[3]), p))
    return eqs, xor2, xor3, bin_set


def _gf2_rref(eqs, assign):
    """Bitmask GF(2) RREF. Returns (status, units_dict, pivots)."""
    pivots = {}  # msb -> (varmask << 1) | rhs
    for vmask, rhs in eqs:
        # substitute known assignments
        m = vmask
        r = rhs
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            if v in assign:
                if assign[v]:
                    r ^= 1
                vmask ^= lsb
            m ^= lsb
        row = (vmask << 1) | r
        while row > 1:
            msb = row.bit_length() - 1
            if msb in pivots:
                row ^= pivots[msb]
            else:
                pivots[msb] = row
                break
        if row == 1:
            return "unsat", {}, pivots
    # Back-substitute for RREF
    for msb in sorted(pivots.keys()):
        prow = pivots[msb]
        bit = 1 << msb
        for k in list(pivots.keys()):
            if k > msb and (pivots[k] & bit):
                pivots[k] ^= prow
    units = {}
    for msb, row in pivots.items():
        vmask = row >> 1
        if vmask and (vmask & (vmask - 1)) == 0:
            v = vmask.bit_length() - 1
            val = bool(row & 1)
            if v in units and units[v] != val:
                return "unsat", {}, pivots
            units[v] = val
    return "ok", units, pivots


def _add_lit(d, lit, coeff, rhs):
    """Add coeff * lit to linear equation sum(d[v]*v) = rhs."""
    v = abs(lit)
    if lit > 0:
        d[v] = d.get(v, 0) + coeff
    else:
        d[v] = d.get(v, 0) - coeff
        rhs -= coeff
    if d[v] == 0:
        del d[v]
    return rhs


def _norm_eq(d, rhs):
    """Normalize sparse integer linear equation. Returns (d, rhs, ok)."""
    if not d:
        return d, rhs, (rhs == 0)
    g = 0
    for c in d.values():
        g = math.gcd(g, abs(c))
        if g == 1:
            break
    if g > 1:
        if rhs % g != 0:
            return {}, 1, False
        for k in list(d.keys()):
            d[k] //= g
        rhs //= g
    return d, rhs, True


def _peel_and_deduce(d, rhs):
    """Sound bound-tightening + mod-2 superincreasing peeling on sum(d[v]*v)=rhs.
    Returns (ok, units_dict, eq_pairs) where eq_pairs is list of (v1, v2, same_bool)."""
    d = dict(d)
    units = {}
    eqs = []
    while True:
        d, rhs, ok = _norm_eq(d, rhs)
        if not ok:
            return False, units, eqs
        if not d:
            return True, units, eqs
        mn = sum(c for c in d.values() if c < 0)
        mx = sum(c for c in d.values() if c > 0)
        if rhs < mn or rhs > mx:
            return False, units, eqs
        if rhs == mn:
            for v, c in d.items():
                units[v] = (c < 0)
            return True, units, eqs
        if rhs == mx:
            for v, c in d.items():
                units[v] = (c > 0)
            return True, units, eqs
        # Mod-2 peeling
        odds = [v for v, c in d.items() if c & 1]
        if len(odds) == 1:
            u = odds[0]
            val = bool(rhs & 1)
            units[u] = val
            if val:
                rhs -= d[u]
            del d[u]
        elif len(odds) == 2:
            u, w = odds[0], odds[1]
            same = ((rhs & 1) == 0)
            eqs.append((u, w, same))
            cw = d.pop(w)
            if same:
                d[u] = d.get(u, 0) + cw
            else:
                rhs -= cw
                d[u] = d.get(u, 0) - cw
            if d.get(u, 0) == 0:
                d.pop(u, None)
        else:
            return True, units, eqs


def _zring_miter_deduce(clauses, xor2, xor3, bin_set, deadline):
    """Sign-invariant HA/FA/MAJ3/disjoint-OR Z-ring Markowitz RREF + mod-2 peeling."""
    def has_bin(a, b):
        return (a, b) in bin_set if a < b else (b, a) in bin_set

    and_by_inp = defaultdict(list)  # frozenset((l1, l2)) -> [z, ...]
    and_by_out = {}  # z -> (l1, l2)
    maj_pairs = defaultdict(set)  # c -> set of frozenset((l1, l2))

    for cl in clauses:
        if len(cl) != 3:
            continue
        a, b, c = cl[0], cl[1], cl[2]
        # Check 2-AND: (z | -l1 | -l2) with (-z | l1) and (-z | l2)
        for z, x, y in ((a, b, c), (b, a, c), (c, a, b)):
            l1, l2 = -x, -y
            if has_bin(-z, l1) and has_bin(-z, l2):
                key = (l1, l2) if l1 < l2 else (l2, l1)
                and_by_inp[key].append(z)
                and_by_out[z] = key
            # Check MAJ3 pair: (-l1 | -l2 | z) and (l1 | l2 | -z)
            # Here cl is (z | x | y) = (z | -l1 | -l2); need (-z | l1 | l2)
        # Store normalized 3-clauses for MAJ3
    tri3_set = set()
    for cl in clauses:
        if len(cl) == 3:
            tri3_set.add(tuple(sorted(cl)))
    for cl in tri3_set:
        a, b, c = cl
        for z, x, y in ((a, b, c), (b, a, c), (c, a, b)):
            opp = tuple(sorted((-z, -x, -y)))
            if opp in tri3_set:
                l1, l2 = -x, -y
                maj_pairs[z].add((l1, l2) if l1 < l2 else (l2, l1))

    if not and_by_out and not maj_pairs:
        return "ok", {}, []

    # Index xor2 by variable pair and xor3 by variable triple
    xor2_pair = defaultdict(list)
    for (v1, v2, v3), p in xor2.items():
        xor2_pair[(v1, v2)].append((v3, p))
        xor2_pair[(v1, v3)].append((v2, p))
        xor2_pair[(v2, v3)].append((v1, p))
    xor3_trip = defaultdict(list)
    for (v1, v2, v3, v4), p in xor3.items():
        xor3_trip[(v1, v2, v3)].append((v4, p))
        xor3_trip[(v1, v2, v4)].append((v3, p))
        xor3_trip[(v1, v3, v4)].append((v2, p))
        xor3_trip[(v2, v3, v4)].append((v1, p))

    lin_eqs = []  # list of (dict, rhs)
    # 1. Structural hashing of identical 2-AND gates
    for key, outs in and_by_inp.items():
        if len(outs) >= 2:
            z0 = outs[0]
            for zi in outs[1:]:
                if zi != z0:
                    d = {}
                    r = _add_lit(d, z0, 1, 0)
                    r = _add_lit(d, zi, -1, r)
                    d, r, ok = _norm_eq(d, r)
                    if not ok:
                        return "unsat", {}, []
                    if d:
                        lin_eqs.append((d, r))
    # 2. Binary equivalences
    seen_be = set()
    for a, b in bin_set:
        na, nb = -a, -b
        if has_bin(na, nb):
            k = (abs(a), abs(b)) if abs(a) < abs(b) else (abs(b), abs(a))
            if k not in seen_be:
                seen_be.add(k)
                # a = -b => a + b = 1
                d = {}
                r = _add_lit(d, a, 1, 1)
                r = _add_lit(d, b, 1, r)
                d, r, ok = _norm_eq(d, r)
                if not ok:
                    return "unsat", {}, []
                if d:
                    lin_eqs.append((d, r))
    # 3. Half Adders: c = l1 & l2, s = l1 ^ l2 => s + 2*c - l1 - l2 = 0
    ha_carry_to_sum = {}  # c_lit -> s_lit
    for c_lit, (l1, l2) in and_by_out.items():
        v1, v2 = abs(l1), abs(l2)
        pair = (v1, v2) if v1 < v2 else (v2, v1)
        b1, b2 = (1 if l1 < 0 else 0), (1 if l2 < 0 else 0)
        for s_v, p in xor2_pair.get(pair, ()):
            s_lit = -s_v if (p ^ b1 ^ b2) else s_v
            ha_carry_to_sum[c_lit] = s_lit
            d = {}
            r = _add_lit(d, s_lit, 1, 0)
            r = _add_lit(d, c_lit, 2, r)
            r = _add_lit(d, l1, -1, r)
            r = _add_lit(d, l2, -1, r)
            d, r, ok = _norm_eq(d, r)
            if not ok:
                return "unsat", {}, []
            if d:
                lin_eqs.append((d, r))
    # 4. Direct Full Adders: c = maj(l1,l2,l3), s = l1^l2^l3 => s + 2*c - l1 - l2 - l3 = 0
    for c_lit, pairs in maj_pairs.items():
        if len(pairs) < 3:
            continue
        lits_in = sorted({l for pr in pairs for l in pr})
        adj_m = defaultdict(set)
        for x, y in pairs:
            adj_m[x].add(y)
            adj_m[y].add(x)
        seen_t = set()
        for x in lits_in:
            for y in adj_m[x]:
                if y <= x:
                    continue
                for z in (adj_m[x] & adj_m[y]):
                    if z <= y:
                        continue
                    trip = (x, y, z)
                    if trip in seen_t:
                        continue
                    seen_t.add(trip)
                    vs = tuple(sorted((abs(x), abs(y), abs(z))))
                    if len(set(vs)) != 3:
                        continue
                    bx = 1 if x < 0 else 0
                    by = 1 if y < 0 else 0
                    bz = 1 if z < 0 else 0
                    for s_v, p in xor3_trip.get(vs, ()):
                        s_lit = -s_v if (p ^ bx ^ by ^ bz) else s_v
                        d = {}
                        r = _add_lit(d, s_lit, 1, 0)
                        r = _add_lit(d, c_lit, 2, r)
                        r = _add_lit(d, x, -1, r)
                        r = _add_lit(d, y, -1, r)
                        r = _add_lit(d, z, -1, r)
                        d, r, ok = _norm_eq(d, r)
                        if not ok:
                            return "unsat", {}, []
                        if d:
                            lin_eqs.append((d, r))
    # 5. Disjoint OR gates (decomposed FA carry): nc = (-c1) & (-c2) => c = c1 | c2
    for nc, (nl1, nl2) in and_by_out.items():
        c, c1, c2 = -nc, -nl1, -nl2
        mutex = has_bin(-c1, -c2)
        if not mutex and c1 in ha_carry_to_sum and c2 in and_by_out:
            s1 = ha_carry_to_sum[c1]
            if s1 in and_by_out[c2]:
                mutex = True
        if not mutex and c2 in ha_carry_to_sum and c1 in and_by_out:
            s2 = ha_carry_to_sum[c2]
            if s2 in and_by_out[c1]:
                mutex = True
        if mutex:
            d = {}
            r = _add_lit(d, c, 1, 0)
            r = _add_lit(d, c1, -1, r)
            r = _add_lit(d, c2, -1, r)
            d, r, ok = _norm_eq(d, r)
            if not ok:
                return "unsat", {}, []
            if d:
                lin_eqs.append((d, r))

    if not lin_eqs:
        return "ok", {}, []

    # Identify miter output variables (protected from elimination)
    xor2_by_v = defaultdict(list)
    for vs in xor2:
        for v in vs:
            xor2_by_v[v].append(vs)
    protected = set()
    for cl in clauses:
        if len(cl) >= 4:
            # Check if literals are 2-XOR outputs
            cand = set()
            hits = 0
            for lit in cl:
                v = abs(lit)
                if v in xor2_by_v:
                    hits += 1
                    for vs in xor2_by_v[v]:
                        for u in vs:
                            if u != v:
                                cand.add(u)
            if hits == len(cl):
                protected.update(cand)
    # Also walk backwards from 2-OR trees if no long clause matched
    if not protected:
        # Any 2-XOR variable not appearing as an HA sum
        ha_sum_vars = {abs(s) for s in ha_carry_to_sum.values()}
        for vs in xor2:
            for v in vs:
                if v not in ha_sum_vars and v not in and_by_out and (-v) not in and_by_out:
                    for u in vs:
                        if u != v:
                            protected.add(u)

    # Sparse Markowitz elimination over Z for non-protected variables
    rows = [d for d, _ in lin_eqs]
    rhss = [r for _, r in lin_eqs]
    active = set(range(len(rows)))
    col_rows = defaultdict(set)
    for i, d in enumerate(rows):
        for v in d:
            col_rows[v].add(i)

    all_vars = [v for v in col_rows if v not in protected]
    while time.perf_counter() < deadline:
        # Pick internal variable with minimum degree >= 1
        best_v = None
        best_score = None
        for v in list(col_rows.keys()):
            if v in protected:
                continue
            rset = col_rows[v]
            deg = len(rset)
            if deg == 0:
                del col_rows[v]
                continue
            if deg == 1:
                # Retire the unique row containing v (v cannot cancel elsewhere)
                ri = next(iter(rset))
                active.discard(ri)
                for u in rows[ri]:
                    col_rows[u].discard(ri)
                del col_rows[v]
                best_v = -1
                break
            min_len = min(len(rows[ri]) for ri in rset)
            score = (deg - 1) * (min_len - 1)
            if best_score is None or score < best_score:
                best_score = score
                best_v = v
                if score <= 2:
                    break
        if best_v == -1:
            continue
        if best_v is None:
            break
        rset = col_rows[best_v]
        piv = min(rset, key=lambda ri: (len(rows[ri]), abs(rows[ri][best_v])))
        prow = rows[piv]
        prhs = rhss[piv]
        a = prow[best_v]
        others = [ri for ri in rset if ri != piv]
        # Retire pivot row first
        active.discard(piv)
        for u in prow:
            col_rows[u].discard(piv)
        for ri in others:
            rrow = rows[ri]
            b = rrow.get(best_v, 0)
            if b == 0:
                continue
            g = math.gcd(abs(a), abs(b))
            mr = a // g
            mp = b // g
            nd = {}
            for u, c in rrow.items():
                nv = mr * c
                if nv:
                    nd[u] = nv
            for u, c in prow.items():
                nv = nd.get(u, 0) - mp * c
                if nv:
                    nd[u] = nv
                else:
                    nd.pop(u, None)
            nrhs = mr * rhss[ri] - mp * prhs
            if len(nd) > 256:
                continue
            nd, nrhs, ok = _norm_eq(nd, nrhs)
            if not ok:
                return "unsat", {}, []
            if nd and max(abs(c).bit_length() for c in nd.values()) > 2048:
                continue
            # Update col_rows for ri
            for u in rrow:
                col_rows[u].discard(ri)
            rows[ri] = nd
            rhss[ri] = nrhs
            if not nd:
                active.discard(ri)
            else:
                for u in nd:
                    col_rows[u].add(ri)

    units = {}
    eq_pairs = []
    for ri in active:
        ok, u_d, eq_l = _peel_and_deduce(rows[ri], rhss[ri])
        if not ok:
            return "unsat", {}, []
        for v, val in u_d.items():
            if v in units and units[v] != val:
                return "unsat", {}, []
            units[v] = val
        eq_pairs.extend(eq_l)
    return "ok", units, eq_pairs


def _dpll(clauses, assign, deadline):
    clauses, assign, ok = _simplify_up(clauses, assign)
    if not ok:
        return "unsat", None
    if not clauses:
        return "sat", assign
    if time.perf_counter() > deadline:
        return "unknown", None
    # Jeroslow-Wang branching
    scores = defaultdict(float)
    for cl in clauses:
        w = 2.0 ** (-len(cl))
        for lit in cl:
            scores[lit] += w
    best_v = None
    best_s = -1.0
    for lit, sc in scores.items():
        v = abs(lit)
        tot = sc + scores.get(-lit, 0.0)
        if tot > best_s:
            best_s = tot
            best_v = v
    first_val = scores.get(best_v, 0.0) >= scores.get(-best_v, 0.0)
    for val in (first_val, not first_val):
        na = dict(assign)
        na[best_v] = val
        st, mod = _dpll(clauses, na, deadline)
        if st == "sat":
            return "sat", mod
        if st == "unknown":
            return "unknown", None
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    t0 = time.perf_counter()
    deadline = t0 + max(0.05, float(timeout_s))
    orig_clauses = [list(cl) for cl in clauses]
    assign = {}
    cur, assign, ok = _simplify_up(orig_clauses, assign)
    if not ok:
        return "unsat", None
    if not cur:
        model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify_model(orig_clauses, assign) else ("unknown", None)

    # Root reasoning loop: UP + AM1 Hall + GF(2) RREF + Z-Ring Miter RREF
    extra_xor_eqs = []
    zring_done = False
    for _ in range(4):
        if time.perf_counter() > deadline:
            return "unknown", None
        if _am1_hall_unsat(cur):
            return "unsat", None
        xor_eqs, xor2, xor3, bin_set = _extract_xor_and_equivs(cur)
        all_xor = xor_eqs + extra_xor_eqs
        changed = False
        if all_xor:
            st, units, _ = _gf2_rref(all_xor, assign)
            if st == "unsat":
                return "unsat", None
            for v, val in units.items():
                if v in assign:
                    if assign[v] != val:
                        return "unsat", None
                else:
                    assign[v] = val
                    changed = True
        if changed:
            cur, assign, ok = _simplify_up(cur, assign)
            if not ok:
                return "unsat", None
            if not cur:
                model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
                return ("sat", model) if _verify_model(orig_clauses, assign) else ("unknown", None)
            continue
        if not zring_done and (xor2 or xor3):
            zring_done = True
            st, z_units, z_eqs = _zring_miter_deduce(cur, xor2, xor3, bin_set, deadline)
            if st == "unsat":
                return "unsat", None
            for v, val in z_units.items():
                if v in assign:
                    if assign[v] != val:
                        return "unsat", None
                else:
                    assign[v] = val
                    changed = True
            for u, w, same in z_eqs:
                rhs = 0 if same else 1
                extra_xor_eqs.append(((1 << u) | (1 << w), rhs))
                changed = True
            if changed:
                cur, assign, ok = _simplify_up(cur, assign)
                if not ok:
                    return "unsat", None
                if not cur:
                    model = [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]
                    return ("sat", model) if _verify_model(orig_clauses, assign) else ("unknown", None)
                continue
        break

    st, mod = _dpll(cur, assign, deadline)
    if st == "sat":
        if _verify_model(orig_clauses, mod):
            return "sat", [v if mod.get(v, False) else -v for v in range(1, nvars + 1)]
        return "unknown", None
    return st, None
