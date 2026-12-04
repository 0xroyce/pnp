import time
from collections import defaultdict

NAME = "a09_sound_cp_bridge"


def _max_matching(n_left, adj_left):
    match_r = {}

    def dfs(u, seen):
        for v in adj_left[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or dfs(match_r[v], seen):
                match_r[v] = u
                return True
        return False

    res = 0
    for u in range(n_left):
        if dfs(u, set()):
            res += 1
    return res


def _unit_prop(clauses, assign):
    assign = dict(assign)
    cur = clauses
    while True:
        nxt = []
        unit = None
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
                return None, None
            if len(rem) == 1:
                l = rem[0]
                v = abs(l)
                val = l > 0
                if v in assign:
                    if assign[v] != val:
                        return None, None
                else:
                    assign[v] = val
                    unit = True
            else:
                nxt.append(rem)
        cur = nxt
        if not unit:
            break
    return cur, assign


def _gf2_rref(clauses, deadline):
    by_vars = defaultdict(set)
    for c in clauses:
        if 2 <= len(c) <= 4:
            vs = tuple(sorted({abs(l) for l in c}))
            if len(vs) != len(c):
                continue
            mask = 0
            for i, v in enumerate(vs):
                for l in c:
                    if abs(l) == v and l < 0:
                        mask |= (1 << i)
                        break
            by_vars[vs].add(mask)
    eqs = []
    for vs, masks in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(masks) < need:
            continue
        for parity in (0, 1):
            ok = True
            for m in range(1 << k):
                if (bin(m).count("1") & 1) == parity and m not in masks:
                    ok = False
                    break
            if ok:
                # Forbidden parity => sum(x_i) == 1 - parity (mod 2)
                # Wait: clause mask bit=1 means literal is -v (falsified when v=1).
                # Clause falsified iff v_mask == mask. So allowed iff sum(v_i) != parity.
                rhs = 1 - parity
                row = 0
                for v in vs:
                    row |= (1 << v)
                eqs.append((row, rhs))
                break
    if not eqs:
        return False, []
    pivots = {}
    for row, rhs in eqs:
        if time.perf_counter() > deadline:
            return False, []
        while row:
            p = row.bit_length() - 1
            if p in pivots:
                prow, prhs = pivots[p]
                row ^= prow
                rhs ^= prhs
            else:
                pivots[p] = (row, rhs)
                break
        if row == 0 and rhs == 1:
            return True, []
    # Back-substitute for unit equations
    units = []
    keys = sorted(pivots.keys())
    for p in keys:
        row, rhs = pivots[p]
        rem = row ^ (1 << p)
        while rem:
            q = rem.bit_length() - 1
            rem ^= (1 << q)
            if q in pivots:
                qrow, qrhs = pivots[q]
                row ^= qrow
                rhs ^= qrhs
        pivots[p] = (row, rhs)
        if row == (1 << p):
            units.append(p if rhs == 1 else -p)
    return False, units


def _am1_hall_unsat(clauses, deadline):
    adj = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = c
            if a != b and a != -b:
                adj[-a].add(-b)
                adj[-b].add(-a)
    if not adj:
        return False
    verts = sorted(adj.keys(), key=lambda x: len(adj[x]), reverse=True)
    covered = set()
    cliques = []
    for u in verts:
        if time.perf_counter() > deadline:
            return False
        if u in covered:
            continue
        q = [u]
        cands = sorted(adj[u], key=lambda x: (x in covered, -len(adj[x])))
        for w in cands:
            if all(w in adj[x] for x in q):
                q.append(w)
        for x in q:
            covered.add(x)
        cliques.append(q)
    lit_to_q = defaultdict(list)
    for qi, q in enumerate(cliques):
        for x in q:
            lit_to_q[x].append(qi)
    alo_adj = []
    for c in clauses:
        if len(c) >= 2 and all(l in lit_to_q for l in c):
            qs = set()
            for l in c:
                qs.update(lit_to_q[l])
            alo_adj.append(list(qs))
    if len(alo_adj) >= 2 and _max_matching(len(alo_adj), alo_adj) < len(alo_adj):
        return True
    return False


def _bridge_cc_unsat(clauses, deadline):
    bin_set = set()
    pos_imp = defaultdict(set)
    pair_to_z = defaultdict(list)
    for c in clauses:
        lc = len(c)
        if lc == 2:
            a, b = c
            bin_set.add((a, b) if a < b else (b, a))
        elif lc == 3:
            a, b, d = c
            for z, x, y in ((a, -b, -d), (b, -a, -d), (d, -a, -b)):
                p = (x, y) if x < y else (y, x)
                if p not in pos_imp[z]:
                    pos_imp[z].add(p)
                    pair_to_z[p].append(z)
    bridges = [z for z in pos_imp if (-z) in pos_imp]
    if not bridges:
        return False
    v_neg = {}
    lit_to_z = defaultdict(list)
    for z in bridges:
        s = set()
        for x, y in pos_imp[-z]:
            s.add(x)
            s.add(y)
        v_neg[z] = s
        seen_l = set()
        for x, y in pos_imp[z]:
            if x not in seen_l:
                seen_l.add(x)
                lit_to_z[x].append(z)
            if y not in seen_l:
                seen_l.add(y)
                lit_to_z[y].append(z)
    # Index clauses by literal for fast subset lookup
    lit_clauses = defaultdict(list)
    clause_sets = []
    for idx, c in enumerate(clauses):
        cs = frozenset(c)
        clause_sets.append(cs)
        if 2 <= len(c) <= 40:
            for l in c:
                lit_clauses[l].append(idx)
    c_of = {}
    for x, zs in lit_to_z.items():
        if time.perf_counter() > deadline:
            return False
        if len(zs) < 2:
            continue
        inter = set(v_neg[zs[0]])
        for z in zs[1:]:
            inter &= v_neg[z]
            if len(inter) < 2:
                break
        if len(inter) < 2:
            continue
        # Find a clause C in clauses with C <= inter
        seed = min(inter, key=lambda l: len(lit_clauses[l]))
        for ci in lit_clauses[seed]:
            cs = clause_sets[ci]
            if len(cs) <= len(inter) and cs <= inter:
                c_of[x] = clauses[ci]
                break
    if not c_of:
        return False
    cand_alos = [c for c in clauses if 2 <= len(c) <= 40 and all(x in c_of for x in c)]
    if len(cand_alos) < 2:
        return False
    if len(cand_alos) > 60:
        cand_alos = cand_alos[:60]
    # Build slot equivalence classes via Union-Find over pos_imp[-z] for used bridges
    used_z = set()
    for c in cand_alos:
        for x in c:
            used_z.update(lit_to_z[x])
    parent = {}

    def find(u):
        while parent.get(u, u) != u:
            parent[u] = parent.get(parent[u], parent[u])
            u = parent[u]
        return u

    for z in used_z:
        for s, t in pos_imp[-z]:
            rs, rt = find(s), find(t)
            if rs != rt:
                parent[rs] = rt
    # Pre-group C(x) literals by slot
    cx_slots = {}
    for x, cx in c_of.items():
        d = defaultdict(list)
        for s in cx:
            d[find(s)].append(s)
        cx_slots[x] = d
    # Verify Pairwise Slot Exclusion between candidate ALOs
    m = len(cand_alos)
    g_alo = [set() for _ in range(m)]

    def pair_impossible(a, b):
        if a == -b:
            return True
        na, nb = -a, -b
        return (na, nb) in bin_set if na < nb else (nb, na) in bin_set

    for i in range(m):
        Li = cand_alos[i]
        for j in range(i + 1, m):
            if time.perf_counter() > deadline:
                return False
            Lj = cand_alos[j]
            ok = True
            for x in Li:
                sx_map = cx_slots[x]
                for y in Lj:
                    if pair_impossible(x, y):
                        continue
                    pxy = (x, y) if x < y else (y, x)
                    zs = pair_to_z.get(pxy, ())
                    sy_map = cx_slots[y]
                    for slot, s_list in sx_map.items():
                        t_list = sy_map.get(slot)
                        if not t_list:
                            continue
                        for s in s_list:
                            for t in t_list:
                                if (pair_impossible(s, t) or pair_impossible(x, s) or
                                        pair_impossible(x, t) or pair_impossible(y, s) or
                                        pair_impossible(y, t)):
                                    continue
                                pst = (s, t) if s < t else (t, s)
                                if any(pst in pos_imp[-z] for z in zs):
                                    continue
                                ok = False
                                break
                            if not ok:
                                break
                        if not ok:
                            break
                    if not ok:
                        break
                if not ok:
                    break
            if ok:
                g_alo[i].add(j)
                g_alo[j].add(i)
    # Check greedy cliques in g_alo
    order = sorted(range(m), key=lambda u: len(g_alo[u]), reverse=True)
    for seed in order:
        if not g_alo[seed]:
            continue
        clique = [seed]
        for w in order:
            if w != seed and all(w in g_alo[u] for u in clique):
                clique.append(w)
        adj_left = []
        for a in clique:
            slots = set()
            for x in cand_alos[a]:
                slots.update(cx_slots[x].keys())
            adj_left.append(list(slots))
        if _max_matching(len(clique), adj_left) < len(clique):
            return True
    return False


def _bit_block_hall_unsat(clauses, deadline):
    # 1. Candidate blocks from exact clause-incidence signature
    var_inc = defaultdict(list)
    tri_set = set()
    for idx, c in enumerate(clauses):
        for l in c:
            var_inc[abs(l)].append(idx)
        if len(c) == 3:
            tri_set.add(tuple(sorted(c)))
    sig_groups = defaultdict(list)
    for v, inc in var_inc.items():
        sig_groups[tuple(inc)].append(v)
    cands_by_b = defaultdict(set)
    for vs in sig_groups.values():
        if 2 <= len(vs) <= 5:
            cands_by_b[len(vs)].add(tuple(sorted(vs)))
    # 2. Diff-pair Tseitin detection: (-l, x, y) and (-l, -x, -y) => (x == y => not l)
    diff_pair = {}
    for a, b, d in tri_set:
        for neg_l, x, y in ((a, b, d), (b, a, d), (d, a, b)):
            if abs(x) == abs(y):
                continue
            if tuple(sorted((neg_l, -x, -y))) in tri_set:
                cx, cy = (x, y) if abs(x) < abs(y) else (y, x)
                if cx < 0:
                    cx, cy = -cx, -cy
                diff_pair[-neg_l] = (cx, cy)
    diff_clauses = defaultdict(list)
    if diff_pair:
        for c in clauses:
            lc = len(c)
            if 2 <= lc <= 5 and all(l in diff_pair for l in c):
                s = frozenset(abs(v) for l in c for v in diff_pair[l])
                if len(s) == 2 * lc:
                    diff_clauses[lc].append((c, s))
        for b, dcs in diff_clauses.items():
            by_v = defaultdict(list)
            for i, (_, s) in enumerate(dcs):
                for v in s:
                    by_v[v].append(i)
            checked = 0
            for idxs in by_v.values():
                if len(idxs) < 2:
                    continue
                s0 = dcs[idxs[0]][1]
                for j in idxs[1:]:
                    inter = s0 & dcs[j][1]
                    if len(inter) == b:
                        cands_by_b[b].add(tuple(sorted(inter)))
                    checked += 1
                    if checked > 500:
                        break
    # 3. For each block size b, test Block-Cube AM1 Hall
    for b, block_set in cands_by_b.items():
        if time.perf_counter() > deadline:
            return False
        # Pick maximal disjoint set of blocks
        used_v = set()
        blocks = []
        for blk in sorted(block_set):
            if not any(v in used_v for v in blk):
                blocks.append(blk)
                used_v.update(blk)
        if len(blocks) < 2:
            continue
        p_cnt = len(blocks)
        v2b = {v: (bi, pos) for bi, blk in enumerate(blocks) for pos, v in enumerate(blk)}
        doms = [set(range(1 << b)) for _ in range(p_cnt)]
        pair_clauses = []
        for c in clauses:
            if not all(abs(l) in v2b for l in c):
                continue
            blks = {v2b[abs(l)][0] for l in c}
            if len(blks) == 1:
                bi = next(iter(blks))
                req_m = 0
                req_v = 0
                taut = False
                for l in c:
                    pos = v2b[abs(l)][1]
                    bit = 1 << pos
                    need = 0 if l > 0 else bit
                    if (req_m & bit) and ((req_v & bit) != need):
                        taut = True
                        break
                    req_m |= bit
                    req_v |= need
                if not taut:
                    doms[bi] = {m for m in doms[bi] if (m & req_m) != req_v}
                    if not doms[bi]:
                        return True
            elif len(blks) == 2:
                pair_clauses.append((c, blks))
        adj = defaultdict(set)
        # Direct 2-block clauses
        for c, blks in pair_clauses:
            bi, bj = sorted(blks)
            rm_i = rv_i = rm_j = rv_j = 0
            taut = False
            for l in c:
                bk, pos = v2b[abs(l)]
                bit = 1 << pos
                need = 0 if l > 0 else bit
                if bk == bi:
                    if (rm_i & bit) and ((rv_i & bit) != need):
                        taut = True
                        break
                    rm_i |= bit
                    rv_i |= need
                else:
                    if (rm_j & bit) and ((rv_j & bit) != need):
                        taut = True
                        break
                    rm_j |= bit
                    rv_j |= need
            if taut:
                continue
            m_is = [m for m in doms[bi] if (m & rm_i) == rv_i]
            m_js = [m for m in doms[bj] if (m & rm_j) == rv_j]
            for ci in m_is:
                u = (bi, ci)
                for cj in m_js:
                    v = (bj, cj)
                    adj[u].add(v)
                    adj[v].add(u)
        # Tseitin diff-clauses
        for c, s in diff_clauses.get(b, ()):
            if not all(v in v2b for v in s):
                continue
            blks = {v2b[v][0] for v in s}
            if len(blks) != 2:
                continue
            bi, bj = sorted(blks)
            pairs = []
            ok_p = True
            for l in c:
                x, y = diff_pair[l]
                bx, px = v2b[abs(x)]
                by, py = v2b[abs(y)]
                if bx == by:
                    ok_p = False
                    break
                if bx == bj:
                    x, y = y, x
                    px, py = py, px
                flip = 1 if (x > 0) != (y > 0) else 0
                pairs.append((px, py, flip))
            if not ok_p:
                continue
            for ci in doms[bi]:
                u = (bi, ci)
                for cj in doms[bj]:
                    if all((((ci >> px) & 1) ^ ((cj >> py) & 1)) == flip for px, py, flip in pairs):
                        v = (bj, cj)
                        adj[u].add(v)
                        adj[v].add(u)
        if not adj:
            continue
        verts = [(bi, c) for bi in range(p_cnt) for c in doms[bi]]
        verts.sort(key=lambda u: len(adj[u]), reverse=True)
        covered = set()
        cliques = []
        for u in verts:
            if time.perf_counter() > deadline:
                return False
            if u in covered:
                continue
            q = [u]
            cands = sorted(adj[u], key=lambda w: (w in covered, -len(adj[w])))
            for w in cands:
                if all((w in adj[x]) or (w[0] == x[0] and w[1] != x[1]) for x in q):
                    q.append(w)
            for x in q:
                covered.add(x)
            cliques.append(q)
        adj_left = [set() for _ in range(p_cnt)]
        for qi, q in enumerate(cliques):
            for bi, _ in q:
                adj_left[bi].add(qi)
        if _max_matching(p_cnt, [list(s) for s in adj_left]) < p_cnt:
            return True
    return False


def _verify_model(clauses, model, nvars):
    for c in clauses:
        if not any(model[abs(l)] == (l > 0) for l in c):
            return False
    return True


def _dpll(clauses, assign, nvars, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    cur, assign = _unit_prop(clauses, assign)
    if cur is None:
        return "unsat", None
    if not cur:
        model = {v: assign.get(v, False) for v in range(1, nvars + 1)}
        return "sat", model
    # Jeroslow-Wang heuristic
    scores = defaultdict(float)
    for c in cur:
        w = 2.0 ** (-len(c))
        for l in c:
            scores[l] += w
    best_l = max(scores, key=scores.get)
    v = abs(best_l)
    for val in (best_l > 0, best_l < 0):
        na = dict(assign)
        na[v] = val
        st, mod = _dpll(cur, na, nvars, deadline)
        if st != "unsat":
            return st, mod
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    orig = [list(c) for c in clauses]
    cur, assign = _unit_prop(orig, {})
    if cur is None:
        return "unsat", None
    if not cur:
        model = {v: assign.get(v, False) for v in range(1, nvars + 1)}
        return ("sat", model) if _verify_model(orig, model, nvars) else ("unknown", None)
    # Iterative GF(2) RREF + UP
    for _ in range(4):
        if time.perf_counter() > deadline:
            return "unknown", None
        unsat, units = _gf2_rref(cur, deadline)
        if unsat:
            return "unsat", None
        if not units:
            break
        for l in units:
            v, val = abs(l), l > 0
            if v in assign and assign[v] != val:
                return "unsat", None
            assign[v] = val
        cur, assign = _unit_prop(cur, assign)
        if cur is None:
            return "unsat", None
        if not cur:
            model = {v: assign.get(v, False) for v in range(1, nvars + 1)}
            return ("sat", model) if _verify_model(orig, model, nvars) else ("unknown", None)
    if _am1_hall_unsat(cur, deadline):
        return "unsat", None
    if _bridge_cc_unsat(cur, deadline):
        return "unsat", None
    if _bit_block_hall_unsat(cur, deadline):
        return "unsat", None
    st, mod = _dpll(cur, assign, nvars, deadline)
    if st == "sat":
        if _verify_model(orig, mod, nvars):
            return "sat", mod
        return "unknown", None
    return st, mod
