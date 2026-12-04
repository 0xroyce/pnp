import time
from collections import defaultdict, deque

NAME = "a16_zring_groebner"


def _poly_add(p, q, scale=1):
    if scale == 0:
        return
    for m, c in q.items():
        nc = p.get(m, 0) + scale * c
        if nc == 0:
            p.pop(m, None)
        else:
            p[m] = nc


def _poly_mul(p, q):
    res = {}
    for m1, c1 in p.items():
        for m2, c2 in q.items():
            if not m1:
                m = m2
            elif not m2:
                m = m1
            elif m1 == m2:
                m = m1
            else:
                m = tuple(sorted(set(m1) | set(m2)))
            nc = res.get(m, 0) + c1 * c2
            if nc == 0:
                res.pop(m, None)
            else:
                res[m] = nc
    return res


def _lit_poly(lit):
    return {(lit,): 1} if lit > 0 else {(): 1, (-lit,): -1}


def _lit_val(lit, env):
    return env[lit] if lit > 0 else 1 - env[-lit]


def _simplify(clauses, assign):
    out = []
    for cl in clauses:
        sat = False
        nc = []
        for lit in cl:
            v = abs(lit)
            val = assign.get(v)
            if val is not None:
                if (lit > 0) == val:
                    sat = True
                    break
            else:
                nc.append(lit)
        if not sat:
            if not nc:
                return None
            out.append(nc)
    return out


def _unit_prop(clauses, assign):
    while True:
        units = [cl[0] for cl in clauses if len(cl) == 1]
        if not units:
            return clauses
        for lit in units:
            v = abs(lit)
            val = lit > 0
            if v in assign:
                if assign[v] != val:
                    return None
            else:
                assign[v] = val
        clauses = _simplify(clauses, assign)
        if clauses is None:
            return None


def _extract_gates(clauses):
    bin_set = set()
    c3 = []
    c3_by_vars = defaultdict(list)
    c4_by_vars = defaultdict(list)
    for cl in clauses:
        k = len(cl)
        if k == 2:
            a, b = cl
            bin_set.add((a, b) if a < b else (b, a))
        elif k == 3:
            c3.append(cl)
            vs = tuple(sorted((abs(cl[0]), abs(cl[1]), abs(cl[2]))))
            if len(set(vs)) == 3:
                c3_by_vars[vs].append(cl)
        elif k == 4:
            vs = tuple(sorted((abs(x) for x in cl)))
            if len(set(vs)) == 4:
                c4_by_vars[vs].append(cl)

    and_gates = {}  # out_var -> (out_lit, l1, l2) meaning L(out_lit) = L(l1) * L(l2)
    for a, b, c in c3:
        if len({abs(a), abs(b), abs(c)}) < 3:
            continue
        for out, u, v in ((a, b, c), (b, a, c), (c, a, b)):
            p1 = (-out, -u) if -out < -u else (-u, -out)
            p2 = (-out, -v) if -out < -v else (-v, -out)
            if p1 in bin_set and p2 in bin_set:
                ov = abs(out)
                if ov not in and_gates:
                    and_gates[ov] = (out, -u, -v)
                break

    xor2_gates = []  # (v1, v2, v3, rhs) meaning v1 ^ v2 ^ v3 = rhs
    for vs, cls in c3_by_vars.items():
        if len(cls) < 4:
            continue
        even_s, odd_s = set(), set()
        for cl in cls:
            key = tuple(sorted(cl, key=abs))
            neg = sum(1 for x in key if x < 0)
            (even_s if neg % 2 == 0 else odd_s).add(key)
        if len(even_s) == 4:
            xor2_gates.append((vs[0], vs[1], vs[2], 1))
        if len(odd_s) == 4:
            xor2_gates.append((vs[0], vs[1], vs[2], 0))

    xor3_gates = []
    for vs, cls in c4_by_vars.items():
        if len(cls) < 8:
            continue
        even_s, odd_s = set(), set()
        for cl in cls:
            key = tuple(sorted(cl, key=abs))
            neg = sum(1 for x in key if x < 0)
            (even_s if neg % 2 == 0 else odd_s).add(key)
        if len(even_s) == 8:
            xor3_gates.append((vs[0], vs[1], vs[2], vs[3], 1))
        if len(odd_s) == 8:
            xor3_gates.append((vs[0], vs[1], vs[2], vs[3], 0))

    return bin_set, and_gates, xor2_gates, xor3_gates


def _verify_linear_ha(s_v, c_v, x_v, y_v, xor_rhs, and_gate):
    out_lit, l1, l2 = and_gate
    vals = []
    for xv in (0, 1):
        for yv in (0, 1):
            env = {x_v: xv, y_v: yv}
            sv = xv ^ yv ^ xor_rhs
            cv_lit = _lit_val(l1, env) * _lit_val(l2, env)
            cv = cv_lit if out_lit > 0 else 1 - cv_lit
            vals.append((xv, yv, sv, cv))
    for a_s, a_c in ((1, 2), (1, -2), (-1, 2), (-1, -2)):
        f = [a_s * sv + a_c * cv for _, _, sv, cv in vals]
        b0 = f[0]
        bx = f[2] - b0
        by = f[1] - b0
        if bx in (-1, 1) and by in (-1, 1) and f[3] == b0 + bx + by:
            return (a_s, a_c, b0, ((x_v, bx), (y_v, by)))
    return None


def _verify_linear_fa(s_v, c_v, x_v, y_v, z_v, ha1, ha2, merge_fn):
    # ha1: (s1, c1, x, y, xor1_rhs, and1), ha2: (s2, c2, s1, z, xor2_rhs, and2)
    s1_v, c1_v, _, _, r1, a1 = ha1
    _, c2_v, _, _, r2, a2 = ha2
    vals = []
    for xv in (0, 1):
        for yv in (0, 1):
            for zv in (0, 1):
                env = {x_v: xv, y_v: yv, z_v: zv}
                s1 = xv ^ yv ^ r1
                env[s1_v] = s1
                c1l = _lit_val(a1[1], env) * _lit_val(a1[2], env)
                c1 = c1l if a1[0] > 0 else 1 - c1l
                env[c1_v] = c1
                s2 = s1 ^ zv ^ r2
                c2l = _lit_val(a2[1], env) * _lit_val(a2[2], env)
                c2 = c2l if a2[0] > 0 else 1 - c2l
                env[c2_v] = c2
                co = merge_fn(env)
                vals.append((xv, yv, zv, s2, co))
    for a_s, a_c in ((1, 2), (1, -2), (-1, 2), (-1, -2)):
        f = [a_s * sv + a_c * cv for _, _, _, sv, cv in vals]
        b0 = f[0]
        bx = f[4] - b0
        by = f[2] - b0
        bz = f[1] - b0
        if bx in (-1, 1) and by in (-1, 1) and bz in (-1, 1):
            ok = True
            for idx, (xv, yv, zv, _, _) in enumerate(vals):
                if f[idx] != b0 + bx * xv + by * yv + bz * zv:
                    ok = False
                    break
            if ok:
                return (a_s, a_c, b0, ((x_v, bx), (y_v, by), (z_v, bz)))
    return None


def _zring_miter_unsat(clauses, and_gates, xor2_gates, deadline):
    if len(xor2_gates) < 4:
        return False
    xor_by_var = defaultdict(list)
    xor_by_pair = defaultdict(list)
    for idx, (v1, v2, v3, rhs) in enumerate(xor2_gates):
        xor_by_var[v1].append(idx)
        xor_by_var[v2].append(idx)
        xor_by_var[v3].append(idx)
        xor_by_pair[frozenset((v1, v2))].append((v3, rhs))
        xor_by_pair[frozenset((v1, v3))].append((v2, rhs))
        xor_by_pair[frozenset((v2, v3))].append((v1, rhs))

    and_by_pair = defaultdict(list)
    for ov, g in and_gates.items():
        pair = frozenset((abs(g[1]), abs(g[2])))
        and_by_pair[pair].append((ov, g))

    # Find miter clause: clause of len >= 2 where every literal is a 2-XOR output
    miter_lits = None
    for cl in sorted(clauses, key=len, reverse=True):
        if len(cl) < 2:
            break
        if all(len(xor_by_var[abs(lit)]) >= 1 for lit in cl):
            # Ensure each literal has a xor2 where it is not used elsewhere in HA/AND
            ok = True
            for lit in cl:
                if abs(lit) in and_gates:
                    ok = False
                    break
            if ok:
                miter_lits = cl
                break
    if miter_lits is None:
        return False

    miter_vars = {abs(lit) for lit in miter_lits}
    # Extract HAs
    has = []  # (s_v, c_v, x_v, y_v, xor_rhs, and_g, lin_rule)
    for v1, v2, v3, rhs in xor2_gates:
        if v1 in miter_vars or v2 in miter_vars or v3 in miter_vars:
            continue
        for s_v, x_v, y_v in ((v1, v2, v3), (v2, v1, v3), (v3, v1, v2)):
            for c_v, and_g in and_by_pair.get(frozenset((x_v, y_v)), ()):
                if c_v == s_v:
                    continue
                lin = _verify_linear_ha(s_v, c_v, x_v, y_v, rhs, and_g)
                if lin is not None:
                    has.append((s_v, c_v, x_v, y_v, rhs, and_g, lin))
                    break
            else:
                continue
            break

    if not has:
        return False

    # Compose FAs from HA1 + HA2 + (OR or XOR carry merge)
    ha_by_s = {h[0]: i for i, h in enumerate(has)}
    absorbed = set()
    macros = []  # (s_v, c_v, a_s, a_c, b0, inputs_tuple)
    for i2, h2 in enumerate(has):
        s2, c2, u, v, r2, a2, _ = h2
        for s1_cand, z_v in ((u, v), (v, u)):
            i1 = ha_by_s.get(s1_cand)
            if i1 is None or i1 == i2 or i1 in absorbed or i2 in absorbed:
                continue
            h1 = has[i1]
            s1, c1, x_v, y_v, r1, a1, _ = h1
            if z_v in (x_v, y_v, c1, c2, s2):
                continue
            cpair = frozenset((c1, c2))
            found_fa = None
            for co, ag in and_by_pair.get(cpair, ()):
                if co in (x_v, y_v, z_v, s1, s2, c1, c2):
                    continue
                def _m_and(env, ag=ag):
                    vl = _lit_val(ag[1], env) * _lit_val(ag[2], env)
                    return vl if ag[0] > 0 else 1 - vl
                lin = _verify_linear_fa(s2, co, x_v, y_v, z_v, (s1, c1, x_v, y_v, r1, a1), (s2, c2, s1, z_v, r2, a2), _m_and)
                if lin is not None:
                    found_fa = (s2, co, lin)
                    break
            if found_fa is None:
                for co, xr in xor_by_pair.get(cpair, ()):
                    if co in (x_v, y_v, z_v, s1, s2, c1, c2):
                        continue
                    def _m_xor(env, c1=c1, c2=c2, xr=xr):
                        return env[c1] ^ env[c2] ^ xr
                    lin = _verify_linear_fa(s2, co, x_v, y_v, z_v, (s1, c1, x_v, y_v, r1, a1), (s2, c2, s1, z_v, r2, a2), _m_xor)
                    if lin is not None:
                        found_fa = (s2, co, lin)
                        break
            if found_fa is not None:
                absorbed.add(i1)
                absorbed.add(i2)
                s_out, c_out, (a_s, a_c, b0, inps) = found_fa
                macros.append((s_out, c_out, a_s, a_c, b0, inps))
                break

    for i, h in enumerate(has):
        if i not in absorbed:
            s_v, c_v, _, _, _, _, (a_s, a_c, b0, inps) = h
            macros.append((s_v, c_v, a_s, a_c, b0, inps))

    # Build weight graph on macro outputs and non-primary inputs
    defined_vars = set(and_gates.keys())
    for s_v, c_v, *_ in macros:
        defined_vars.add(s_v)
        defined_vars.add(c_v)
    wadj = defaultdict(list)
    for s_v, c_v, _, _, _, inps in macros:
        wadj[s_v].append((c_v, 1))
        wadj[c_v].append((s_v, -1))
        for iv, _ in inps:
            if iv in defined_vars:
                wadj[s_v].append((iv, 0))
                wadj[iv].append((s_v, 0))

    comp_id = {}
    exp_rel = {}
    cid = 0
    for v in list(wadj.keys()):
        if v in comp_id:
            continue
        q = deque([v])
        comp_id[v] = cid
        exp_rel[v] = 0
        while q:
            u = q.popleft()
            eu = exp_rel[u]
            for w, de in wadj[u]:
                if w not in comp_id:
                    comp_id[w] = cid
                    exp_rel[w] = eu + de
                    q.append(w)
        cid += 1

    # Parse miter XORs: for each lit in miter_lits, find (p_v, q_v, flip)
    # where lit == 0 iff (p_v == q_v if not flip else p_v == 1 - q_v)
    miter_pairs = []
    for lit in miter_lits:
        dv = abs(lit)
        idxs = xor_by_var[dv]
        if len(idxs) != 1:
            return False
        v1, v2, v3, rhs = xor2_gates[idxs[0]]
        others = [x for x in (v1, v2, v3) if x != dv]
        p_v, q_v = others[0], others[1]
        # lit == 0 means dv == (0 if lit > 0 else 1)
        dv_zero = 0 if lit > 0 else 1
        flip = (dv_zero ^ rhs) == 1
        miter_pairs.append((p_v, q_v, flip))

    # Separate direct pairs (not in macro weight graph) vs weighted sum pairs
    direct_pairs = []
    weighted = []
    comp_pair = None
    for p_v, q_v, flip in miter_pairs:
        cp = comp_id.get(p_v)
        cq = comp_id.get(q_v)
        if cp is None and cq is None:
            direct_pairs.append((p_v, q_v, flip))
        elif cp is not None and cq is not None and cp != cq:
            if comp_pair is None:
                comp_pair = (cp, cq)
            if (cp, cq) == comp_pair:
                weighted.append((p_v, q_v, flip, exp_rel[p_v], exp_rel[q_v]))
            elif (cq, cp) == comp_pair:
                weighted.append((q_v, p_v, flip, exp_rel[q_v], exp_rel[p_v]))
            else:
                return False
        else:
            return False

    # Check consistent offset and strictly distinct exponents
    if weighted:
        delta = weighted[0][3] - weighted[0][4]
        exps = [w[3] for w in weighted]
        if any(w[3] - w[4] != delta for w in weighted) or len(set(exps)) != len(exps):
            return False
        min_e = min(exps)
        R = {}
        for p_v, q_v, flip, ep, _ in weighted:
            w = 1 << (ep - min_e)
            _poly_add(R, {(p_v,): 1}, w)
            if flip:
                _poly_add(R, {(): 1, (q_v,): -1}, -w)
            else:
                _poly_add(R, {(q_v,): 1}, -w)
    else:
        R = {}

    # Topological depths for reverse-topological macro & AND rewriting
    depth = {}
    deps = defaultdict(list)
    for s_v, c_v, _, _, _, inps in macros:
        ivars = [iv for iv, _ in inps]
        deps[s_v] = ivars
        deps[c_v] = ivars
    for ov, (_, l1, l2) in and_gates.items():
        if ov not in deps:
            deps[ov] = [abs(l1), abs(l2)]

    def _get_depth(v):
        if v in depth:
            return depth[v]
        stack = [(v, False)]
        vis = set()
        while stack:
            u, done = stack.pop()
            if u in depth:
                continue
            if done:
                d = 0
                for ch in deps.get(u, ()):
                    d = max(d, depth.get(ch, 0) + 1)
                depth[u] = d
            else:
                if u in vis:
                    depth[u] = 0
                    continue
                vis.add(u)
                stack.append((u, True))
                for ch in deps.get(u, ()):
                    if ch not in depth:
                        stack.append((ch, False))
        return depth[v]

    for v in list(deps.keys()):
        _get_depth(v)

    # Reverse-topological linear HA/FA reduction
    macros_sorted = sorted(macros, key=lambda m: max(depth.get(m[0], 0), depth.get(m[1], 0)), reverse=True)
    for s_v, c_v, a_s, a_c, b0, inps in macros_sorted:
        if time.perf_counter() > deadline:
            return False
        cs = R.get((s_v,), 0)
        cc = R.get((c_v,), 0)
        if cs == 0 and cc == 0:
            continue
        if cs * a_c == cc * a_s:
            scale = cs // a_s
            R.pop((s_v,), None)
            R.pop((c_v,), None)
            if b0:
                _poly_add(R, {(): b0}, scale)
            for iv, bi in inps:
                _poly_add(R, {(iv,): bi}, scale)

    # Expand remaining AND gates (partial products) in decreasing depth
    def _expand_ands(poly):
        and_vars = sorted([v for v in and_gates if v in {x for m in poly for x in m}], key=lambda v: depth.get(v, 0), reverse=True)
        # Iteratively expand highest-depth AND var present in poly
        cur = dict(poly)
        while True:
            if time.perf_counter() > deadline or len(cur) > 8000:
                return None
            present = {v for m in cur for v in m if v in and_gates}
            if not present:
                return cur
            v = max(present, key=lambda x: depth.get(x, 0))
            out_lit, l1, l2 = and_gates[v]
            prod = _poly_mul(_lit_poly(l1), _lit_poly(l2))
            if out_lit < 0:
                sub = {(): 1}
                _poly_add(sub, prod, -1)
            else:
                sub = prod
            nxt = {}
            for m, c in cur.items():
                if v in m:
                    rem = tuple(x for x in m if x != v)
                    base = {rem: c}
                    _poly_add(nxt, _poly_mul(base, sub), 1)
                else:
                    _poly_add(nxt, {m: c}, 1)
            cur = nxt

    R = _expand_ands(R)
    if R is None or len(R) != 0:
        return False

    for p_v, q_v, flip in direct_pairs:
        P = {(p_v,): 1}
        if flip:
            _poly_add(P, {(): 1, (q_v,): -1}, -1)
        else:
            _poly_add(P, {(q_v,): 1}, -1)
        P = _expand_ands(P)
        if P is None or len(P) != 0:
            return False
    return True


def _gf2_rref(clauses, assign):
    eqs = []
    bin_set = set()
    c3 = defaultdict(list)
    c4 = defaultdict(list)
    for cl in clauses:
        k = len(cl)
        if k == 2:
            a, b = cl
            bin_set.add((a, b) if a < b else (b, a))
        elif k == 3:
            vs = tuple(sorted((abs(cl[0]), abs(cl[1]), abs(cl[2]))))
            if len(set(vs)) == 3:
                c3[vs].append(cl)
        elif k == 4:
            vs = tuple(sorted((abs(x) for x in cl)))
            if len(set(vs)) == 4:
                c4[vs].append(cl)
    seen_p = set()
    for a, b in bin_set:
        va, vb = abs(a), abs(b)
        if va == vb:
            continue
        pair = (va, vb) if va < vb else (vb, va)
        if pair in seen_p:
            continue
        if ((-a, -b) if -a < -b else (-b, -a)) in bin_set:
            seen_p.add(pair)
            rhs = 1 if (a > 0) == (b > 0) else 0
            eqs.append((1 << va) | (1 << vb) | rhs)
    for vs, cls in c3.items():
        if len(cls) < 4:
            continue
        ev, od = set(), set()
        for cl in cls:
            key = tuple(sorted(cl, key=abs))
            (ev if sum(1 for x in key if x < 0) % 2 == 0 else od).add(key)
        m = (1 << vs[0]) | (1 << vs[1]) | (1 << vs[2])
        if len(ev) == 4:
            eqs.append(m | 1)
        if len(od) == 4:
            eqs.append(m)
    for vs, cls in c4.items():
        if len(cls) < 8:
            continue
        ev, od = set(), set()
        for cl in cls:
            key = tuple(sorted(cl, key=abs))
            (ev if sum(1 for x in key if x < 0) % 2 == 0 else od).add(key)
        m = (1 << vs[0]) | (1 << vs[1]) | (1 << vs[2]) | (1 << vs[3])
        if len(ev) == 8:
            eqs.append(m | 1)
        if len(od) == 8:
            eqs.append(m)
    if not eqs:
        return False, False
    pivots = {}
    for row in eqs:
        while row > 1:
            p = row.bit_length() - 1
            if p in pivots:
                row ^= pivots[p]
            else:
                pivots[p] = row
                break
        if row == 1:
            return True, False
    # Back-substitute
    for p in sorted(pivots.keys()):
        r = pivots[p]
        for op in list(pivots.keys()):
            if op > p and ((pivots[op] >> p) & 1):
                pivots[op] ^= r
    changed = False
    for p, r in pivots.items():
        vbits = r >> 1
        if vbits == (1 << (p - 1)):
            val = bool(r & 1)
            if p in assign:
                if assign[p] != val:
                    return True, False
            else:
                assign[p] = val
                changed = True
    return False, changed


def _hall_am1_unsat(clauses):
    am1 = defaultdict(set)
    alos = []
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl
            if a != b and a != -b:
                am1[-a].add(-b)
                am1[-b].add(-a)
        elif len(cl) >= 3:
            alos.append(cl)
    if not am1 or len(alos) < 2:
        return False
    # Greedily select pairwise literal-disjoint ALOs whose literals all have AM1 degree >= 1
    alos.sort(key=len)
    sel_alos = []
    used_lits = set()
    for cl in alos:
        if all(u in am1 and u not in used_lits for u in cl):
            sel_alos.append(cl)
            used_lits.update(cl)
    if len(sel_alos) < 2:
        return False
    # Partition used_lits into AM1 cliques
    cliques = []
    rem = set(used_lits)
    while rem:
        u = max(rem, key=lambda x: len(am1[x] & rem))
        clq = {u}
        cands = list(am1[u] & rem)
        cands.sort(key=lambda x: len(am1[x] & rem), reverse=True)
        for w in cands:
            if clq.issubset(am1[w]):
                clq.add(w)
        rem -= clq
        cliques.append(clq)
    if len(cliques) < len(sel_alos):
        return True
    lit_to_clq = {}
    for ci, clq in enumerate(cliques):
        for u in clq:
            lit_to_clq[u] = ci
    adj = [[lit_to_clq[u] for u in cl] for cl in sel_alos]
    match_r = [-1] * len(cliques)
    matched = 0
    for i in range(len(sel_alos)):
        seen = [False] * len(cliques)
        def _dfs(u):
            for v in adj[u]:
                if not seen[v]:
                    seen[v] = True
                    if match_r[v] == -1 or _dfs(match_r[v]):
                        match_r[v] = u
                        return True
            return False
        if _dfs(i):
            matched += 1
        else:
            return True
    return matched < len(sel_alos)


def _dpll(clauses, assign, nvars, deadline, depth=0):
    if time.perf_counter() > deadline:
        return "unknown", None
    clauses = _unit_prop(clauses, assign)
    if clauses is None:
        return "unsat", None
    if not clauses:
        model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
        return "sat", model
    if depth % 3 == 0:
        unsat, changed = _gf2_rref(clauses, assign)
        if unsat:
            return "unsat", None
        if changed:
            clauses = _simplify(clauses, assign)
            if clauses is None:
                return "unsat", None
            return _dpll(clauses, assign, nvars, deadline, depth)
    if depth == 0 or depth % 6 == 0:
        if _hall_am1_unsat(clauses):
            return "unsat", None
    # Jeroslow-Wang branching
    scores = defaultdict(float)
    for cl in clauses:
        w = 2.0 ** (-len(cl))
        for lit in cl:
            scores[lit] += w
    best_lit = max(scores, key=scores.get)
    for lit in (best_lit, -best_lit):
        na = dict(assign)
        na[abs(lit)] = lit > 0
        nc = _simplify(clauses, na)
        if nc is None:
            continue
        st, mod = _dpll(nc, na, nvars, deadline, depth + 1)
        if st != "unsat":
            return st, mod
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    assign = {}
    cur = [list(cl) for cl in clauses]
    cur = _unit_prop(cur, assign)
    if cur is None:
        return "unsat", None
    if not cur:
        return "sat", [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
    _, and_gates, xor2_gates, _ = _extract_gates(cur)
    if _zring_miter_unsat(cur, and_gates, xor2_gates, deadline):
        return "unsat", None
    return _dpll(cur, assign, nvars, deadline, 0)
