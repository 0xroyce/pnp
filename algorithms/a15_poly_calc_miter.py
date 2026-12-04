import time
from collections import defaultdict, deque

NAME = "a15_poly_calc_miter"


def _tt_to_poly(inputs, tt):
    k = len(inputs)
    coef = list(tt)
    for i in range(k):
        bit = 1 << i
        for m in range(1 << k):
            if m & bit:
                coef[m] -= coef[m ^ bit]
    poly = {}
    for m, c in enumerate(coef):
        if c:
            mon = tuple(inputs[i] for i in range(k) if (m >> i) & 1)
            poly[mon] = c
    return poly


def _eval_gate_clauses(v, inp, clist):
    k = len(inp)
    pos = {x: i for i, x in enumerate(inp)}
    tt = []
    for m in range(1 << k):
        f0 = False
        f1 = False
        for cl in clist:
            v_sign = 0
            sat = False
            for lit in cl:
                u = abs(lit)
                if u == v:
                    v_sign = 1 if lit > 0 else -1
                else:
                    val = (m >> pos[u]) & 1
                    if (lit > 0 and val == 1) or (lit < 0 and val == 0):
                        sat = True
                        break
            if not sat:
                if v_sign == 1:
                    f1 = True
                elif v_sign == -1:
                    f0 = True
                else:
                    return None
        if f0 == f1:
            return None
        tt.append(1 if f1 else 0)
    return tuple(tt)


def _extract_gates(clauses, nvars, deadline):
    # Map var -> clauses of len <= 4 containing var
    v_cl = defaultdict(list)
    bin_mutex = defaultdict(set)
    for cl in clauses:
        ln = len(cl)
        if ln == 2:
            a, b = cl
            if a < 0 and b < 0:
                bin_mutex[-a].add(-b)
                bin_mutex[-b].add(-a)
        if ln <= 4:
            for lit in cl:
                v_cl[abs(lit)].append(cl)

    # Candidate gates: var -> list of (inputs_tuple, tt, poly, kind)
    # kind: 'xor2', 'and2', 'or2', 'xor3', 'maj3', 'other'
    cand = defaultdict(list)
    for v, clist in v_cl.items():
        if time.perf_counter() > deadline:
            return None, None
        # Group clauses by other vars
        by_vars = defaultdict(list)
        co2 = defaultdict(set)
        pairs = set()
        triples = set()
        for cl in clist:
            ovs = tuple(sorted(abs(l) for l in cl if abs(l) != v))
            by_vars[ovs].append(cl)
            if len(ovs) == 2:
                pairs.add(ovs)
                co2[ovs[0]].add(ovs[1])
                co2[ovs[1]].add(ovs[0])
            elif len(ovs) == 3:
                triples.add(ovs)

        # 2-input gates
        for a, b in pairs:
            sub = by_vars[(a, b)] + by_vars[(a,)] + by_vars[(b,)]
            if len(sub) < 3:
                continue
            tt = _eval_gate_clauses(v, (a, b), sub)
            if tt is not None:
                if tt in ((0, 1, 1, 0), (1, 0, 0, 1)):
                    kind = 'xor2'
                elif tt.count(1) == 1:
                    kind = 'and2'
                elif tt.count(0) == 1:
                    kind = 'or2'
                else:
                    kind = 'other'
                cand[v].append(((a, b), tt, _tt_to_poly((a, b), tt), kind))

        # 3-input gates: explicit 4-clauses or triangles in 3-clauses (MAJ3)
        for u, nbrs in co2.items():
            if len(nbrs) < 2 or len(nbrs) > 12:
                continue
            nl = sorted(x for x in nbrs if x > u)
            for i in range(len(nl)):
                a = nl[i]
                for j in range(i + 1, len(nl)):
                    b = nl[j]
                    if b in co2[a]:
                        triples.add((u, a, b))
        for a, b, c in triples:
            sub = (by_vars[(a, b, c)] + by_vars[(a, b)] + by_vars[(a, c)] +
                   by_vars[(b, c)] + by_vars[(a,)] + by_vars[(b,)] + by_vars[(c,)])
            if len(sub) < 6:
                continue
            tt = _eval_gate_clauses(v, (a, b, c), sub)
            if tt is not None:
                if tt in ((0, 1, 1, 0, 1, 0, 0, 1), (1, 0, 0, 1, 0, 1, 1, 0)):
                    kind = 'xor3'
                elif tt in ((0, 0, 0, 1, 0, 1, 1, 1), (1, 1, 1, 0, 1, 0, 0, 0)):
                    kind = 'maj3'
                else:
                    kind = 'other'
                cand[v].append(((a, b, c), tt, _tt_to_poly((a, b, c), tt), kind))
    return cand, bin_mutex


def _poly_sub(poly, v, v_poly, mutex, cap):
    out = {}
    for mon, coeff in poly.items():
        if v not in mon:
            out[mon] = out.get(mon, 0) + coeff
            if out[mon] == 0:
                del out[mon]
            continue
        rest = [x for x in mon if x != v]
        for m2, c2 in v_poly.items():
            comb = set(rest)
            comb.update(m2)
            # Check pairwise mutual exclusion
            zero = False
            if len(comb) >= 2:
                cl = list(comb)
                for i in range(len(cl)):
                    mi = mutex.get(cl[i])
                    if mi:
                        for j in range(i + 1, len(cl)):
                            if cl[j] in mi:
                                zero = True
                                break
                    if zero:
                        break
            if zero:
                continue
            nmon = tuple(sorted(comb))
            nv = out.get(nmon, 0) + coeff * c2
            if nv:
                out[nmon] = nv
            elif nmon in out:
                del out[nmon]
            if len(out) > cap:
                return None
    return out


def _reduce_poly(poly, gates, level, mutex, cap, deadline):
    # Substitute variables in decreasing topological level
    p = dict(poly)
    while p:
        if time.perf_counter() > deadline:
            return None
        # Pick variable in p with highest level that has a gate
        best_v = None
        best_lv = -1
        for mon in p:
            for u in mon:
                if u in gates:
                    lv = level.get(u, 0)
                    if lv > best_lv:
                        best_lv = lv
                        best_v = u
        if best_v is None:
            return p
        p = _poly_sub(p, best_v, gates[best_v][2], mutex, cap)
        if p is None:
            return None
    return p


def _try_poly_calc_miter(clauses, nvars, deadline):
    # Quick filter: look for candidate miter clauses of len >= 4
    cand_miters = [cl for cl in clauses if len(cl) >= 4]
    if not cand_miters or len(clauses) < 20:
        return False
    cand, mutex = _extract_gates(clauses, nvars, deadline)
    if cand is None or not cand:
        return False

    # Find a miter clause where every literal is an xor2 gate
    miter_cl = None
    miter_pairs = None
    for cl in cand_miters:
        pairs = []
        ok = True
        for lit in cl:
            v = abs(lit)
            g = None
            for item in cand.get(v, ()):
                if item[3] == 'xor2':
                    g = item
                    break
            if g is None:
                ok = False
                break
            (a, b), tt, _, _ = g
            # We need: p_lit == q_lit => lit is FALSE
            # lit>0 => need v=0; lit<0 => need v=1
            need_v = 0 if lit > 0 else 1
            is_xor = (tt == (0, 1, 1, 0))
            # For XOR: a==b => v=0, a!=b => v=1
            # For XNOR: a==b => v=1, a!=b => v=0
            if (is_xor and need_v == 0) or ((not is_xor) and need_v == 1):
                pairs.append((v, a, b))
            else:
                pairs.append((v, a, -b))
        if ok:
            miter_cl = cl
            miter_pairs = pairs
            break
    if miter_cl is None:
        return False

    miter_vars = {abs(l) for l in miter_cl}
    # Orient gates: lock unambiguous (non-xor) gates first
    gates = {}
    for v, items in cand.items():
        if v in miter_vars:
            continue
        for it in items:
            if it[3] in ('and2', 'or2', 'maj3', 'other'):
                gates[v] = it
                break

    # Build available set starting from primary inputs (vars with no non-xor gate
    # and not xor-only outputs that depend on defined gates)
    # Any var that appears as input to a locked gate and is not itself locked might be PI or XOR
    # Iteratively orient xor2/xor3 gates whose inputs are all already known/PI
    # First identify clear PIs: vars with NO candidate gate at all
    known = set()
    all_vars = set()
    for cl in clauses:
        for l in cl:
            all_vars.add(abs(l))
    for v in all_vars:
        if v not in cand:
            known.add(v)
    # Also, vars that only have xor candidates where one of the inputs is a locked gate
    # Wait: if v = a ^ b and a = v ^ b, both v and a are in cand, neither in known.
    # Key: in a multiplier, primary inputs appear in AND gates (locked), so any var that
    # has NO locked gate AND appears in >= 2 locked gates is a PI!
    locked_in_cnt = defaultdict(int)
    for v, it in gates.items():
        for u in it[0]:
            locked_in_cnt[u] += 1
    for v, cnt in locked_in_cnt.items():
        if v not in gates and cnt >= 2:
            known.add(v)

    # Propagate known forward through locked gates and orient xor gates
    changed = True
    level = {v: 0 for v in known}
    while changed:
        changed = False
        for v, it in gates.items():
            if v not in known and all(u in known for u in it[0]):
                known.add(v)
                level[v] = 1 + max(level[u] for u in it[0])
                changed = True
        for v, items in cand.items():
            if v in known or v in miter_vars:
                continue
            for it in items:
                if it[3] in ('xor2', 'xor3') and all(u in known for u in it[0]):
                    gates[v] = it
                    known.add(v)
                    level[v] = 1 + max(level[u] for u in it[0])
                    changed = True
                    break

    # Record mutually exclusive pairs from 2-input gates sharing the same inputs
    by_inp2 = defaultdict(list)
    for v, it in gates.items():
        if len(it[0]) == 2:
            by_inp2[it[0]].append((v, it[1]))
    for inp, glist in by_inp2.items():
        if len(glist) >= 2:
            for i in range(len(glist)):
                v1, tt1 = glist[i]
                for j in range(i + 1, len(glist)):
                    v2, tt2 = glist[j]
                    if all((tt1[k] & tt2[k]) == 0 for k in range(4)):
                        mutex[v1].add(v2)
                        mutex[v2].add(v1)

    def lit_poly(l):
        return {(l,): 1} if l > 0 else {(): 1, (-l,): -1}

    def sub_polys(p1, p2):
        res = dict(p1)
        for m, c in p2.items():
            nv = res.get(m, 0) - c
            if nv:
                res[m] = nv
            elif m in res:
                del res[m]
        return res

    # Step 1: eliminate trivial miter pairs (e.g. bit 0) individually
    rem_pairs = []
    for v, p_lit, q_lit in miter_pairs:
        diff = sub_polys(lit_poly(p_lit), lit_poly(q_lit))
        red = _reduce_poly(diff, gates, level, mutex, 64, deadline)
        if red is not None and len(red) == 0:
            continue
        rem_pairs.append((v, p_lit, q_lit))
    if not rem_pairs:
        return True

    # Step 2: HA/FA/OR weight propagation (log2 weights) to find relative bit weights
    # Graph edges: u -> (w, delta_exp) meaning exp(w) = exp(u) + delta_exp
    wgraph = defaultdict(list)
    def add_edge(u, w, d):
        wgraph[u].append((w, d))
        wgraph[w].append((u, -d))

    # Half-adders: xor2 + and2 on same 2 inputs
    ha_carries = set()
    for inp, glist in by_inp2.items():
        xors = [v for v, tt in glist if tt in ((0, 1, 1, 0), (1, 0, 0, 1))]
        ands = [v for v, tt in glist if tt.count(1) == 1]
        if xors and ands:
            a, b = inp
            s = xors[0]
            c = ands[0]
            ha_carries.add(c)
            add_edge(a, b, 0)
            add_edge(a, s, 0)
            add_edge(s, c, 1)

    # Full-adders: xor3 + maj3 on same 3 inputs
    by_inp3 = defaultdict(list)
    for v, it in gates.items():
        if len(it[0]) == 3:
            by_inp3[it[0]].append((v, it[3]))
    for inp, glist in by_inp3.items():
        xors = [v for v, kd in glist if kd == 'xor3']
        majs = [v for v, kd in glist if kd == 'maj3']
        if xors and majs:
            a, b, c_in = inp
            s = xors[0]
            co = majs[0]
            add_edge(a, b, 0)
            add_edge(a, c_in, 0)
            add_edge(a, s, 0)
            add_edge(s, co, 1)

    # OR gates combining two HA carries
    for v, it in gates.items():
        if it[3] == 'or2':
            a, b = it[0]
            if a in ha_carries or b in ha_carries:
                add_edge(a, b, 0)
                add_edge(a, v, 0)

    # Connected components of wgraph
    comp_id = {}
    rel_exp = {}
    cid = 0
    for start in wgraph:
        if start in comp_id:
            continue
        q = deque([start])
        comp_id[start] = cid
        rel_exp[start] = 0
        consistent = True
        nodes = [start]
        while q:
            u = q.popleft()
            eu = rel_exp[u]
            for w, d in wgraph[u]:
                if w not in comp_id:
                    comp_id[w] = cid
                    rel_exp[w] = eu + d
                    nodes.append(w)
                    q.append(w)
                elif rel_exp[w] != eu + d:
                    consistent = False
        if not consistent:
            for u in nodes:
                comp_id[u] = -1
        cid += 1

    # Normalize exponents per component so min exp among miter outputs is 0
    # Partition rem_pairs into consistent (comp_A, comp_B) signs
    pair_comps = []
    for v, p_lit, q_lit in rem_pairs:
        cp = comp_id.get(abs(p_lit), -1)
        cq = comp_id.get(abs(q_lit), -1)
        if cp < 0 or cq < 0 or cp == cq:
            return False
        pair_comps.append((cp, cq, p_lit, q_lit))

    # Pick the two dominant components
    c0, c1 = pair_comps[0][0], pair_comps[0][1]
    norm_pairs = []
    for cp, cq, p_lit, q_lit in pair_comps:
        if cp == c0 and cq == c1:
            norm_pairs.append((p_lit, q_lit))
        elif cp == c1 and cq == c0:
            norm_pairs.append((q_lit, p_lit))
        else:
            return False

    min_e0 = min(rel_exp[abs(p)] for p, _ in norm_pairs)
    min_e1 = min(rel_exp[abs(q)] for _, q in norm_pairs)
    exps_seen = set()
    weighted_poly = {}
    for p_lit, q_lit in norm_pairs:
        e0 = rel_exp[abs(p_lit)] - min_e0
        e1 = rel_exp[abs(q_lit)] - min_e1
        if e0 != e1 or e0 < 0 or e0 in exps_seen:
            return False
        exps_seen.add(e0)
        w = 1 << e0
        diff = sub_polys(lit_poly(p_lit), lit_poly(q_lit))
        for m, c in diff.items():
            nv = weighted_poly.get(m, 0) + w * c
            if nv:
                weighted_poly[m] = nv
            elif m in weighted_poly:
                del weighted_poly[m]

    # Step 3: reverse-topological polynomial reduction over Z
    res = _reduce_poly(weighted_poly, gates, level, mutex, 4096, deadline)
    return res is not None and len(res) == 0


# --- Sound GF(2) RREF + AM1 Hall + JW-DPLL fallback ---
def _unit_prop(clauses, assign):
    changed = True
    while changed:
        changed = False
        for cl in clauses:
            unset = 0
            sat = False
            for lit in cl:
                v = abs(lit)
                if v in assign:
                    if assign[v] == (lit > 0):
                        sat = True
                        break
                else:
                    if unset == 0:
                        unset = lit
                    else:
                        unset = -999999999
                        break
            if sat:
                continue
            if unset == 0:
                return False
            if unset != -999999999:
                assign[abs(unset)] = (unset > 0)
                changed = True
    return True


def _gf2_check(clauses, assign):
    by_vars = defaultdict(list)
    for cl in clauses:
        rem = []
        sat = False
        for lit in cl:
            v = abs(lit)
            if v in assign:
                if assign[v] == (lit > 0):
                    sat = True
                    break
            else:
                rem.append(lit)
        if sat or not (2 <= len(rem) <= 4):
            continue
        vs = tuple(sorted(abs(l) for l in rem))
        if len(set(vs)) != len(rem):
            continue
        by_vars[vs].append(rem)

    eqs = []
    for vs, clist in by_vars.items():
        k = len(vs)
        if len(clist) < (1 << (k - 1)):
            continue
        par0 = set()
        par1 = set()
        for rem in clist:
            mask = 0
            neg = 0
            for lit in rem:
                idx = vs.index(abs(lit))
                if lit < 0:
                    mask |= (1 << idx)
                    neg += 1
            if neg & 1:
                par1.add(mask)
            else:
                par0.add(mask)
        need = 1 << (k - 1)
        if len(par0) == need:
            # all even-neg clauses present => sum(vs) = 1 mod 2
            eqs.append((vs, 1))
        if len(par1) == need:
            eqs.append((vs, 0))
    if not eqs:
        return True

    # Bitmask RREF
    basis = {}
    for vs, rhs in eqs:
        mask = 0
        for v in vs:
            mask |= (1 << v)
        r = rhs
        while mask:
            piv = mask.bit_length() - 1
            if piv in basis:
                bm, br = basis[piv]
                mask ^= bm
                r ^= br
            else:
                basis[piv] = (mask, r)
                break
        if mask == 0 and r == 1:
            return False
    # Back-substitute for unit equations
    for piv in sorted(basis.keys()):
        bm, br = basis[piv]
        rem = bm ^ (1 << piv)
        while rem:
            p2 = rem.bit_length() - 1
            if p2 in basis:
                m2, r2 = basis[p2]
                bm ^= m2
                br ^= r2
                rem = bm ^ (1 << piv)
            else:
                break
        basis[piv] = (bm, br)
        if bm == (1 << piv):
            v = piv
            val = bool(br)
            if v in assign and assign[v] != val:
                return False
            assign[v] = val
    return True


def _hall_am1_check(clauses, assign):
    # Extract binary AM1 edges (~a v ~b) and ALO positive clauses
    adj = defaultdict(set)
    alos = []
    for cl in clauses:
        rem = []
        sat = False
        for lit in cl:
            v = abs(lit)
            if v in assign:
                if assign[v] == (lit > 0):
                    sat = True
                    break
            else:
                rem.append(lit)
        if sat:
            continue
        if len(rem) == 2 and rem[0] < 0 and rem[1] < 0:
            u, w = -rem[0], -rem[1]
            adj[u].add(w)
            adj[w].add(u)
        elif len(rem) >= 2 and all(l > 0 for l in rem):
            alos.append(rem)
    if not alos or not adj:
        return True
    # Partition vars into AM1 cliques greedily
    cliques = []
    var_clq = {}
    nodes = sorted(adj.keys(), key=lambda x: -len(adj[x]))
    for u in nodes:
        if u in var_clq:
            continue
        clq = [u]
        for w in sorted(adj[u], key=lambda x: -len(adj[x])):
            if w not in var_clq and all(w in adj[x] for x in clq):
                clq.append(w)
        if len(clq) >= 2:
            cid = len(cliques)
            cliques.append(clq)
            for x in clq:
                var_clq[x] = cid
    if not cliques:
        return True
    # Build bipartite graph: ALO clauses -> cliques
    # Filter ALOs whose vars are all in cliques (disjoint ALOs)
    valid_alos = []
    used_vars = set()
    for cl in alos:
        if all(v in var_clq for v in cl) and not any(v in used_vars for v in cl):
            cset = list({var_clq[v] for v in cl})
            valid_alos.append(cset)
            used_vars.update(cl)
    if len(valid_alos) <= 1:
        return True
    # Max bipartite matching: if < len(valid_alos), UNSAT!
    match_r = {}
    for i, nbrs in enumerate(valid_alos):
        seen = set()
        def dfs(u):
            for c in valid_alos[u]:
                if c in seen:
                    continue
                seen.add(c)
                if c not in match_r or dfs(match_r[c]):
                    match_r[c] = u
                    return True
            return False
        if not dfs(i):
            return False
    return True


def _dpll(clauses, nvars, assign, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    if not _unit_prop(clauses, assign):
        return "unsat", None
    prev_len = len(assign)
    if not _gf2_check(clauses, assign):
        return "unsat", None
    if len(assign) > prev_len:
        if not _unit_prop(clauses, assign):
            return "unsat", None
    if not _hall_am1_check(clauses, assign):
        return "unsat", None

    # Check if satisfied & pick JW branch var
    scores = defaultdict(float)
    unsat_found = False
    for cl in clauses:
        rem = []
        sat = False
        for lit in cl:
            v = abs(lit)
            if v in assign:
                if assign[v] == (lit > 0):
                    sat = True
                    break
            else:
                rem.append(lit)
        if sat:
            continue
        if not rem:
            return "unsat", None
        unsat_found = True
        w = 2.0 ** (-len(rem))
        for lit in rem:
            scores[lit] += w
    if not unsat_found:
        model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
        return "sat", model

    best_lit = max(scores.items(), key=lambda kv: kv[1])[0]
    v = abs(best_lit)
    val = best_lit > 0
    for b in (val, not val):
        a2 = dict(assign)
        a2[v] = b
        st, mod = _dpll(clauses, nvars, a2, deadline)
        if st == "sat":
            return "sat", mod
        if st == "unknown":
            return "unknown", None
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    clean = []
    for cl in clauses:
        s = set(cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return "unsat", None
        clean.append(list(s))
    assign = {}
    if not _unit_prop(clean, assign):
        return "unsat", None
    if _try_poly_calc_miter(clean, nvars, deadline):
        return "unsat", None
    return _dpll(clean, nvars, assign, deadline)
