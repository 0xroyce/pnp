"""Polynomial Calculus / integer Groebner gate rewriting over Z + GF(2) RREF + AM1 Hall + JW-DPLL."""
from collections import defaultdict, deque
import time

NAME = "a14_poly_calc_z"


def _unit_prop(clauses, nvars, assign=None):
    a = {} if assign is None else dict(assign)
    cls = [list(c) for c in clauses]
    while True:
        changed = False
        nxt = []
        for c in cls:
            sat = False
            rem = []
            for lit in c:
                v = abs(lit)
                if v in a:
                    if (lit > 0 and a[v] == 1) or (lit < 0 and a[v] == 0):
                        sat = True
                        break
                else:
                    rem.append(lit)
            if sat:
                continue
            if not rem:
                return None, None
            if len(rem) == 1:
                lit = rem[0]
                v = abs(lit)
                val = 1 if lit > 0 else 0
                if v in a:
                    if a[v] != val:
                        return None, None
                else:
                    a[v] = val
                    changed = True
            else:
                nxt.append(rem)
        cls = nxt
        if not changed:
            return a, cls


def _tt_to_poly(inp, tt):
    k = len(inp)
    n = 1 << k
    poly = {}
    for s in range(n):
        coeff = 0
        sb = s.bit_count()
        t = s
        while True:
            if (tt >> t) & 1:
                coeff += 1 if ((sb - t.bit_count()) & 1) == 0 else -1
            if t == 0:
                break
            t = (t - 1) & s
        if coeff:
            mon = tuple(inp[i] for i in range(k) if (s >> i) & 1)
            poly[mon] = coeff
    return poly


def _extract_gates(clauses):
    by_var = defaultdict(list)
    for c in clauses:
        if 2 <= len(c) <= 4:
            vs = tuple(sorted(abs(x) for x in c))
            if len(vs) != len(c):
                continue
            for lit in c:
                by_var[abs(lit)].append((c, vs))
    all_defs = defaultdict(list)
    for v, clist in by_var.items():
        cand_inputs = set()
        for _, vs in clist:
            inp = tuple(x for x in vs if x != v)
            if 1 <= len(inp) <= 3:
                cand_inputs.add(inp)
        for inp in cand_inputs:
            iset = set(inp)
            k = len(inp)
            pos_idx = {x: i for i, x in enumerate(inp)}
            f0 = 0
            f1 = 0
            for c, vs in clist:
                if not (set(vs) - {v}).issubset(iset):
                    continue
                v_pos = False
                req_val = 0
                req_mask = 0
                for lit in c:
                    u = abs(lit)
                    if u == v:
                        v_pos = lit > 0
                    else:
                        bit = 1 << pos_idx[u]
                        req_mask |= bit
                        if lit < 0:
                            req_val |= bit
                for t in range(1 << k):
                    if (t & req_mask) == req_val:
                        if v_pos:
                            f0 |= 1 << t
                        else:
                            f1 |= 1 << t
            full = (1 << (1 << k)) - 1
            if (f0 | f1) == full and (f0 & f1) == 0:
                all_defs[v].append((inp, f0))
    # Classify directed vs symmetric (XOR/NOT) definitions
    def_sets = {v: {inp for inp, _ in ds} for v, ds in all_defs.items()}
    directed = {}
    sym_groups = []
    seen_sym = set()
    directed_inp_sets = set()
    for v, ds in all_defs.items():
        for inp, tt in ds:
            is_sym = True
            for x in inp:
                other = tuple(sorted((set(inp) - {x}) | {v}))
                if other not in def_sets.get(x, ()):
                    is_sym = False
                    break
            if not is_sym:
                if v not in directed or len(inp) < len(directed[v][0]):
                    directed[v] = (inp, tt)
                directed_inp_sets.add(inp)
            else:
                grp = tuple(sorted(set(inp) | {v}))
                if grp not in seen_sym:
                    seen_sym.add(grp)
                    sym_groups.append(grp)
    return all_defs, directed, sym_groups, directed_inp_sets


def _poly_subst(poly, v, pv, cap=4000):
    nxt = {}
    for mon, coeff in poly.items():
        if v not in mon:
            c = nxt.get(mon, 0) + coeff
            if c:
                nxt[mon] = c
            else:
                nxt.pop(mon, None)
        else:
            rest = [x for x in mon if x != v]
            rset = set(rest)
            for m2, c2 in pv.items():
                m_new = tuple(sorted(rset.union(m2)))
                c = nxt.get(m_new, 0) + coeff * c2
                if c:
                    nxt[m_new] = c
                else:
                    nxt.pop(m_new, None)
                if len(nxt) > cap:
                    return None
    return nxt


def _poly_calc_miter_unsat(clauses, deadline):
    all_defs, directed, sym_groups, dir_inps = _extract_gates(clauses)
    if not directed and not sym_groups:
        return False
    # Find miter clauses: clauses of length >= 2 where every literal is a XOR/XNOR diff
    xor2_map = {}
    for v, ds in all_defs.items():
        for inp, tt in ds:
            if len(inp) == 2 and tt in (0x6, 0x9):
                xor2_map[v] = (inp, tt)
    miter_candidates = []
    for c in clauses:
        if len(c) < 2:
            continue
        pairs = []
        ok = True
        for lit in c:
            v = abs(lit)
            info = xor2_map.get(v)
            if info is None:
                ok = False
                break
            inp, tt = info
            if (lit > 0 and tt == 0x6) or (lit < 0 and tt == 0x9):
                pairs.append((v, inp[0], inp[1]))
            else:
                ok = False
                break
        if ok:
            miter_candidates.append(pairs)
    if not miter_candidates:
        return False
    miter_vars = {v for ps in miter_candidates for v, _, _ in ps}
    # Orient DAG: start with directed gates, then orient XOR/NOT gates
    gate_def = dict(directed)
    # Rule 1: if a symmetric group has (grp - {v}) as inputs of a directed gate, v is output
    rem_sym = []
    for grp in sym_groups:
        oriented = False
        for v in grp:
            if v in gate_def:
                continue
            inp = tuple(x for x in grp if x != v)
            if inp in dir_inps or v in miter_vars:
                for d_inp, tt in all_defs[v]:
                    if d_inp == inp:
                        gate_def[v] = (inp, tt)
                        oriented = True
                        break
            if oriented:
                break
        if not oriented:
            rem_sym.append(grp)
    # Rule 2: orient remaining symmetric groups when |grp|-1 members already have definitions
    changed = True
    while changed and rem_sym:
        changed = False
        nxt_rem = []
        for grp in rem_sym:
            undef = [x for x in grp if x not in gate_def]
            if len(undef) == 1:
                v = undef[0]
                inp = tuple(x for x in grp if x != v)
                for d_inp, tt in all_defs[v]:
                    if d_inp == inp:
                        gate_def[v] = (inp, tt)
                        changed = True
                        break
            else:
                nxt_rem.append(grp)
        rem_sym = nxt_rem
    # Topological order of gate_def
    indeg = {v: 0 for v in gate_def}
    adj = defaultdict(list)
    for v, (inp, _) in gate_def.items():
        for x in inp:
            if x in gate_def:
                adj[x].append(v)
                indeg[v] += 1
    q = deque(v for v, d in indeg.items() if d == 0)
    topo = []
    while q:
        u = q.popleft()
        topo.append(u)
        for w in adj[u]:
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
    topo_pos = {v: i for i, v in enumerate(topo)}
    valid_gates = {v: _tt_to_poly(gate_def[v][0], gate_def[v][1]) for v in topo}
    # Connected components of internal gates to separate the two miter circuits
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[rx] = ry
    for v in topo:
        if v in miter_vars:
            continue
        for x in gate_def[v][0]:
            if x in valid_gates:
                union(v, x)
    # Try proving each miter clause UNSAT via weighted polynomial cancellation
    for pairs in miter_candidates:
        if time.perf_counter() > deadline:
            return False
        # Partition each pair (u, w) consistently into side A and side B using components
        comp_a = None
        side_a, side_b = [], []
        for _, u, w in pairs:
            cu = find(u) if u in valid_gates else None
            cw = find(w) if w in valid_gates else None
            if comp_a is None and cu is not None and cu != cw:
                comp_a = cu
            if comp_a is not None and cw == comp_a and cu != comp_a:
                side_a.append(w)
                side_b.append(u)
            else:
                side_a.append(u)
                side_b.append(w)
        m = len(pairs)
        orders = [list(range(m)), list(range(m - 1, -1, -1))]
        for exps in orders:
            if time.perf_counter() > deadline:
                return False
            poly = {}
            for i in range(m):
                wgt = 1 << exps[i]
                u, w = side_a[i], side_b[i]
                if u != w:
                    poly[(u,)] = poly.get((u,), 0) + wgt
                    poly[(w,)] = poly.get((w,), 0) - wgt
                    if poly.get((u,), 0) == 0:
                        poly.pop((u,), None)
                    if poly.get((w,), 0) == 0:
                        poly.pop((w,), None)
            while poly:
                if time.perf_counter() > deadline:
                    return False
                best_v = None
                best_p = -1
                for mon in poly:
                    for x in mon:
                        p = topo_pos.get(x, -1)
                        if p > best_p:
                            best_p = p
                            best_v = x
                if best_v is None:
                    break
                poly = _poly_subst(poly, best_v, valid_gates[best_v], cap=5000)
                if poly is None:
                    break
            if poly == {}:
                return True
    return False


def _gf2_rref_unsat(clauses):
    by_vars = defaultdict(set)
    for c in clauses:
        if 2 <= len(c) <= 4:
            vs = tuple(sorted(abs(x) for x in c))
            if len(vs) != len(c):
                continue
            mask = 0
            for i, v in enumerate(vs):
                if -v in c:
                    mask |= 1 << i
            by_vars[vs].add(mask)
    eqs = []
    for vs, masks in by_vars.items():
        k = len(vs)
        if len(masks) != (1 << (k - 1)):
            continue
        pars = {bin(m).count("1") & 1 for m in masks}
        if len(pars) == 1:
            par = next(iter(pars))
            rhs = (k - 1 + par) & 1
            row = 0
            for v in vs:
                row |= 1 << v
            eqs.append((row, rhs))
    if not eqs:
        return False
    pivots = {}
    for row, rhs in eqs:
        while row:
            p = row.bit_length() - 1
            if p in pivots:
                prow, prhs = pivots[p]
                row ^= prow
                rhs ^= prhs
            else:
                pivots[p] = (row, rhs)
                break
        else:
            if rhs:
                return True
    return False


def _am1_hall_unsat(clauses):
    adj = defaultdict(set)
    pos_clauses = []
    for c in clauses:
        if len(c) == 2 and c[0] < 0 and c[1] < 0:
            u, v = -c[0], -c[1]
            adj[u].add(v)
            adj[v].add(u)
        elif len(c) >= 2 and all(x > 0 for x in c):
            pos_clauses.append(c)
    if not adj or not pos_clauses:
        return False
    # Disjoint ALO clauses over positive literals
    used = set()
    alos = []
    for c in sorted(pos_clauses, key=len):
        if not any(x in used for x in c):
            alos.append(c)
            used.update(c)
    if len(alos) < 2:
        return False
    # Greedy clique partition of AM1 edges on used vars
    rem = set(used)
    cliques = []
    while rem:
        v = max(rem, key=lambda x: len(adj[x] & rem))
        clq = [v]
        cand = adj[v] & rem
        while cand:
            u = max(cand, key=lambda x: len(adj[x] & cand))
            clq.append(u)
            cand = cand & adj[u]
        cliques.append(set(clq))
        rem -= set(clq)
    # Maximum bipartite matching between ALOs and cliques
    var_to_clq = {v: i for i, clq in enumerate(cliques) for v in clq}
    alo_adj = [list({var_to_clq[v] for v in c}) for c in alos]
    match_c = {}
    def dfs(u, vis):
        for ci in alo_adj[u]:
            if ci in vis:
                continue
            vis.add(ci)
            if ci not in match_c or dfs(match_c[ci], vis):
                match_c[ci] = u
                return True
        return False
    matched = 0
    for i in range(len(alos)):
        if dfs(i, set()):
            matched += 1
    return matched < len(alos)


def _dpll(clauses, nvars, assign, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    a, cls = _unit_prop(clauses, nvars, assign)
    if a is None:
        return "unsat", None
    if not cls:
        model = [v if a.get(v, 0) == 1 else -v for v in range(1, nvars + 1)]
        return "sat", model
    scores = defaultdict(float)
    for c in cls:
        w = 2.0 ** (-len(c))
        for lit in c:
            scores[lit] += w
    best_v = max({abs(lit) for lit in scores}, key=lambda v: scores[v] + scores[-v])
    first = 1 if scores[best_v] >= scores[-best_v] else 0
    for val in (first, 1 - first):
        a2 = dict(a)
        a2[best_v] = val
        st, mod = _dpll(cls, nvars, a2, deadline)
        if st != "unsat":
            return st, mod
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    a, cls = _unit_prop(clauses, nvars)
    if a is None:
        return "unsat", None
    if not cls:
        model = [v if a.get(v, 0) == 1 else -v for v in range(1, nvars + 1)]
        return "sat", model
    if _poly_calc_miter_unsat(cls, deadline):
        return "unsat", None
    if _gf2_rref_unsat(cls):
        return "unsat", None
    if _am1_hall_unsat(cls):
        return "unsat", None
    return _dpll(cls, nvars, a, deadline)
