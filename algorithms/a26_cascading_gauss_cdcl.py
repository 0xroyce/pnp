import time
from collections import defaultdict

NAME = "a26_cascading_gauss_cdcl"

_MOBIUS_MASKS = (0x55555555, 0x33333333, 0x0F0F0F0F, 0x00FF00FF, 0x0000FFFF)


def _verify_model(clauses, nvars, model):
    if model is None or len(model) != nvars:
        return False
    val = [0] * (nvars + 1)
    for lit in model:
        v = abs(lit)
        if v < 1 or v > nvars or val[v] != 0:
            return False
        val[v] = 1 if lit > 0 else -1
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            if v <= nvars and ((lit > 0 and val[v] == 1) or (lit < 0 and val[v] == -1)):
                ok = True
                break
        if not ok:
            return False
    return True


def _clean_clauses(clauses):
    out = []
    for cl in clauses:
        s = set()
        taut = False
        for l in cl:
            if -l in s:
                taut = True
                break
            s.add(l)
        if taut:
            continue
        if not s:
            return None
        out.append(list(s))
    return out


def _extract_algebra(clauses, nvars, deadline):
    bin_set = set()
    by_vars = defaultdict(list)
    ternaries = []
    for cl in clauses:
        k = len(cl)
        if k == 2:
            a, b = cl[0], cl[1]
            bin_set.add((a, b) if a < b else (b, a))
        elif k == 3:
            ternaries.append(cl)
        if 2 <= k <= 5:
            vs = tuple(sorted(abs(l) for l in cl))
            if len(vs) == k:
                by_vars[vs].append(cl)
    lin_eqs = []
    quad_eqs = []
    explained = set()
    seen_quad = set()
    for vs, cls in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(cls) < need:
            continue
        vpos = {v: i for i, v in enumerate(vs)}
        ev, od = set(), set()
        for cl in cls:
            am = 0
            p = 0
            for l in cl:
                if l < 0:
                    am |= 1 << vpos[-l]
                    p ^= 1
            (od if p else ev).add(am)
        if len(ev) == need and len(od) == need:
            return True, [], []
        if len(ev) == need:
            m = 0
            for v in vs:
                m |= 1 << v
            lin_eqs.append((m, 1))
            explained.add(vs)
        elif len(od) == need:
            m = 0
            for v in vs:
                m |= 1 << v
            lin_eqs.append((m, 0))
            explained.add(vs)
    for cl in ternaries:
        c0, c1, c2 = cl[0], cl[1], cl[2]
        for y, a, b in ((c0, -c1, -c2), (c1, -c0, -c2), (c2, -c0, -c1)):
            p1 = (-y, a) if -y < a else (a, -y)
            if p1 not in bin_set:
                continue
            p2 = (-y, b) if -y < b else (b, -y)
            if p2 not in bin_set:
                continue
            vy, v1, v2 = abs(y), abs(a), abs(b)
            if vy == v1 or vy == v2 or v1 == v2:
                continue
            sy = 1 if y < 0 else 0
            s1 = 1 if a < 0 else 0
            s2 = 1 if b < 0 else 0
            lm = (1 << vy) ^ ((1 << v1) if s2 else 0) ^ ((1 << v2) if s1 else 0)
            rhs = (s1 & s2) ^ sy
            u, v = (v1, v2) if v1 < v2 else (v2, v1)
            key = (u, v, lm, rhs)
            if key not in seen_quad:
                seen_quad.add(key)
                quad_eqs.append(key)
            explained.add(tuple(sorted((vy, v1, v2))))
            break
    checked = 0
    for vs, cls in by_vars.items():
        if vs in explained:
            continue
        k = len(vs)
        if k < 3 or len(cls) < 3:
            continue
        checked += 1
        if checked > 2000 or (checked & 63 == 0 and time.perf_counter() > deadline):
            break
        vpos = {v: i for i, v in enumerate(vs)}
        tt = 0
        for cl in cls:
            am = 0
            for l in cl:
                if l < 0:
                    am |= 1 << vpos[-l]
            tt |= 1 << am
        full = (1 << (1 << k)) - 1
        if tt == full:
            return True, [], []
        anf = tt
        for i in range(k):
            anf ^= (anf & (_MOBIUS_MASKS[i] & full)) << (1 << i)
        anf &= full
        rhs = anf & 1
        anf >>= 1
        lm = 0
        qpair = None
        bad = False
        idx = 1
        while anf:
            lsb = anf & -anf
            s = lsb.bit_length()
            anf ^= lsb
            bc = s.bit_count()
            if bc == 1:
                lm |= 1 << vs[s.bit_length() - 1]
            elif bc == 2:
                if qpair is not None:
                    bad = True
                    break
                b1 = s & -s
                b2 = s ^ b1
                u = vs[b1.bit_length() - 1]
                v = vs[b2.bit_length() - 1]
                qpair = (u, v) if u < v else (v, u)
            else:
                bad = True
                break
        if bad:
            continue
        if qpair is None:
            if lm == 0:
                if rhs:
                    return True, [], []
            else:
                lin_eqs.append((lm, rhs))
        else:
            key = (qpair[0], qpair[1], lm, rhs)
            if key not in seen_quad:
                seen_quad.add(key)
                quad_eqs.append(key)
    return False, lin_eqs, quad_eqs


def _hall_am1_unsat(clauses, deadline):
    adj = defaultdict(set)
    for cl in clauses:
        if len(cl) == 2:
            a, b = -cl[0], -cl[1]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
    if not adj:
        return False
    cands = [cl for cl in clauses if len(cl) >= 2 and all(l in adj for l in cl)]
    if len(cands) <= 1:
        return False
    cands.sort(key=len)
    used = set()
    alos = []
    for cl in cands:
        if not any(l in used for l in cl):
            alos.append(cl)
            used.update(cl)
    p = len(alos)
    if p <= 1:
        return False
    rem = set(used)
    cliques = []
    while rem:
        if time.perf_counter() > deadline:
            return False
        seed = max(rem, key=lambda l: len(adj[l] & rem))
        cq = [seed]
        cand = adj[seed] & rem
        while cand:
            nxt = max(cand, key=lambda l: len(adj[l] & cand))
            cq.append(nxt)
            cand &= adj[nxt]
        cliques.append(cq)
        rem.difference_update(cq)
    q = len(cliques)
    if q < p:
        return True
    lit_to_cq = {}
    for j, cq in enumerate(cliques):
        for l in cq:
            lit_to_cq[l] = j
    graph = []
    for cl in alos:
        nbrs = list({lit_to_cq[l] for l in cl})
        graph.append(nbrs)
    match_r = [-1] * q
    matched = 0
    for i in range(p):
        if time.perf_counter() > deadline:
            return False
        vis = [False] * q
        stack = [(i, 0)]
        path = []
        found = False
        def _dfs(u):
            for v in graph[u]:
                if not vis[v]:
                    vis[v] = True
                    if match_r[v] == -1 or _dfs(match_r[v]):
                        match_r[v] = u
                        return True
            return False
        if _dfs(i):
            matched += 1
        else:
            return True
    return matched < p


def _bva_compress(clauses, nvars, deadline, min_gain=5, max_add=48):
    if len(clauses) < 30:
        return clauses, nvars, 0
    bva_end = min(deadline, time.perf_counter() + 0.012)
    cls = [tuple(sorted(c)) for c in clauses]
    alive = [True] * len(cls)
    occ = defaultdict(set)
    for i, c in enumerate(cls):
        for l in c:
            occ[l].add(i)
    added = 0
    tried = set()
    while added < max_add and time.perf_counter() < bva_end:
        best_l = None
        best_cnt = 5
        for l, s in occ.items():
            if l not in tried and len(s) > best_cnt:
                best_cnt = len(s)
                best_l = l
        if best_l is None:
            break
        tried.add(best_l)
        rem_map = {}
        for ci in occ[best_l]:
            r = tuple(x for x in cls[ci] if x != best_l)
            if r:
                rem_map[r] = ci
        if len(rem_map) < 3:
            continue
        M = [best_l]
        P = set(rem_map.keys())
        cand_lits = defaultdict(int)
        for r in P:
            l0 = min(r, key=lambda x: len(occ[x]))
            for ci in occ[l0]:
                c = cls[ci]
                if len(c) == len(r) + 1:
                    diff = None
                    ok = True
                    rset = set(r)
                    for x in c:
                        if x not in rset:
                            if diff is None:
                                diff = x
                            else:
                                ok = False
                                break
                    if ok and diff is not None and abs(diff) != abs(best_l):
                        cand_lits[diff] += 1
        if not cand_lits:
            continue
        for l2, cnt in sorted(cand_lits.items(), key=lambda kv: -kv[1])[:8]:
            if cnt < 2 or any(abs(l2) == abs(m) for m in M):
                continue
            P2 = set()
            for ci in occ[l2]:
                r = tuple(x for x in cls[ci] if x != l2)
                if r in P:
                    P2.add(r)
            cur_gain = len(M) * len(P) - (len(M) + len(P))
            new_gain = (len(M) + 1) * len(P2) - (len(M) + 1 + len(P2))
            if new_gain > cur_gain and len(P2) >= 2:
                M.append(l2)
                P = P2
        gain = len(M) * len(P) - (len(M) + len(P))
        if gain < min_gain:
            continue
        to_del = []
        ok = True
        for m in M:
            for r in P:
                if m in r or -m in r:
                    ok = False
                    break
                target = tuple(sorted(r + (m,)))
                found_ci = -1
                for ci in occ[m]:
                    if cls[ci] == target:
                        found_ci = ci
                        break
                if found_ci == -1:
                    ok = False
                    break
                to_del.append(found_ci)
            if not ok:
                break
        if not ok:
            continue
        for ci in to_del:
            if alive[ci]:
                alive[ci] = False
                for x in cls[ci]:
                    occ[x].discard(ci)
        nvars += 1
        nv = nvars
        for m in M:
            nc = (nv, m) if nv < m else (m, nv)
            ci = len(cls)
            cls.append(nc)
            alive.append(True)
            occ[nv].add(ci)
            occ[m].add(ci)
        for r in P:
            nc = tuple(sorted(r + (-nv,)))
            ci = len(cls)
            cls.append(nc)
            alive.append(True)
            for x in nc:
                occ[x].add(ci)
        added += 1
    out = [list(c) for c, a in zip(cls, alive) if a]
    return out, nvars, added


def _luby(i):
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    if i == (1 << k) - 1:
        return 1 << (k - 1)
    return _luby(i - (1 << (k - 1)) + 1)


def _bits_to_lits(gmask, val):
    res = []
    while gmask:
        lsb = gmask & -gmask
        v = lsb.bit_length() - 1
        gmask ^= lsb
        res.append(-v if val[v] == 1 else v)
    return res


def _run_cascading_gauss(lin_eqs, quad_eqs, nvars, val, assigned_mask, true_mask, deadline):
    pivots = {}
    known_val = {}
    uf_parent = {}
    derived_units = []

    def uf_find(v):
        if v not in uf_parent:
            return v, 0, 0
        p, c, g = uf_parent[v]
        r, cp, gp = uf_find(p)
        c ^= cp
        g |= gp
        uf_parent[v] = (r, c, g)
        return r, c, g

    def uf_union(a, b, c, g):
        ra, pa, ga = uf_find(a)
        rb, pb, gb = uf_find(b)
        if ra == rb:
            if (pa ^ pb) != c:
                return ga | gb | g
            return None
        if ra < rb:
            ra, rb = rb, ra
            pa, pb = pb, pa
            ga, gb = gb, ga
        uf_parent[ra] = (rb, pa ^ pb ^ c, ga | gb | g)
        return None

    new_short = []

    def add_row(mask, rhs, guard):
        fixed = mask & assigned_mask
        if fixed:
            rhs ^= (fixed & true_mask).bit_count() & 1
            guard |= fixed
            mask ^= fixed
        while mask:
            p = mask.bit_length() - 1
            row = pivots.get(p)
            if row is not None:
                mask ^= row[0]
                rhs ^= row[1]
                guard |= row[2]
            else:
                break
        if mask == 0:
            if rhs:
                return guard
            return None
        p = mask.bit_length() - 1
        for q in list(pivots.keys()):
            qm, qr, qg = pivots[q]
            if (qm >> p) & 1:
                qm ^= mask
                qr ^= rhs
                qg |= guard
                pivots[q] = (qm, qr, qg)
                bc = qm.bit_count()
                if bc <= 2:
                    new_short.append((qm, qr, qg))
        pivots[p] = (mask, rhs, guard)
        if mask.bit_count() <= 2:
            new_short.append((mask, rhs, guard))
        return None

    def process_short():
        nonlocal new_short
        changed = False
        while new_short:
            batch = new_short
            new_short = []
            for m, r, g in batch:
                bc = m.bit_count()
                if bc == 1:
                    u = m.bit_length() - 1
                    prev = known_val.get(u)
                    if prev is None:
                        known_val[u] = (r, g)
                        derived_units.append((u, r, g))
                        changed = True
                    elif prev[0] != r:
                        return True, prev[1] | g
                elif bc == 2:
                    b1 = m & -m
                    b2 = m ^ b1
                    v1 = b1.bit_length() - 1
                    v2 = b2.bit_length() - 1
                    cfl = uf_union(v1, v2, r, g)
                    if cfl is not None:
                        return True, cfl
                    changed = True
        return False, changed

    for m, r in lin_eqs:
        cfl = add_row(m, r, 0)
        if cfl is not None:
            return _bits_to_lits(cfl, val), [], {}
    is_cfl, _ = process_short()
    if is_cfl:
        return _bits_to_lits(_, val), [], {}

    quad_deg = {}
    if quad_eqs:
        active = list(quad_eqs)
        for _pass in range(6):
            if time.perf_counter() > deadline:
                break
            quad_map = {}
            next_active = []
            progress = False
            for u, v, lm, rhs in active:
                if val[u] != 0:
                    u_is_c, u_c, u_r, u_g = True, 1 if val[u] == 1 else 0, 0, 1 << u
                elif u in known_val:
                    u_is_c, u_c, u_r, u_g = True, known_val[u][0], 0, known_val[u][1]
                else:
                    ru, pu, gu = uf_find(u)
                    if val[ru] != 0:
                        u_is_c, u_c, u_r, u_g = True, (1 if val[ru] == 1 else 0) ^ pu, 0, gu | (1 << ru)
                    elif ru in known_val:
                        u_is_c, u_c, u_r, u_g = True, known_val[ru][0] ^ pu, 0, gu | known_val[ru][1]
                    else:
                        u_is_c, u_c, u_r, u_g = False, pu, ru, gu
                if val[v] != 0:
                    v_is_c, v_c, v_r, v_g = True, 1 if val[v] == 1 else 0, 0, 1 << v
                elif v in known_val:
                    v_is_c, v_c, v_r, v_g = True, known_val[v][0], 0, known_val[v][1]
                else:
                    rv, pv, gv = uf_find(v)
                    if val[rv] != 0:
                        v_is_c, v_c, v_r, v_g = True, (1 if val[rv] == 1 else 0) ^ pv, 0, gv | (1 << rv)
                    elif rv in known_val:
                        v_is_c, v_c, v_r, v_g = True, known_val[rv][0] ^ pv, 0, gv | known_val[rv][1]
                    else:
                        v_is_c, v_c, v_r, v_g = False, pv, rv, gv
                if u_is_c or v_is_c:
                    if u_is_c and v_is_c:
                        ql, qr, qg = 0, u_c & v_c, u_g | v_g
                    elif u_is_c:
                        if u_c == 0:
                            ql, qr, qg = 0, 0, u_g
                        else:
                            ql, qr, qg = 1 << v_r, v_c, u_g | v_g
                    else:
                        if v_c == 0:
                            ql, qr, qg = 0, 0, v_g
                        else:
                            ql, qr, qg = 1 << u_r, u_c, u_g | v_g
                    cfl = add_row(lm ^ ql, rhs ^ qr, qg)
                    if cfl is not None:
                        return _bits_to_lits(cfl, val), [], {}
                    progress = True
                elif u_r == v_r:
                    ql = (1 << u_r) if (1 ^ u_c ^ v_c) else 0
                    qr = u_c & v_c
                    cfl = add_row(lm ^ ql, rhs ^ qr, u_g | v_g)
                    if cfl is not None:
                        return _bits_to_lits(cfl, val), [], {}
                    progress = True
                else:
                    r1, r2 = (u_r, v_r) if u_r < v_r else (v_r, u_r)
                    ql = lm ^ ((1 << u_r) if v_c else 0) ^ ((1 << v_r) if u_c else 0)
                    qr = rhs ^ (u_c & v_c)
                    qg = u_g | v_g
                    prev = quad_map.get((r1, r2))
                    if prev is None:
                        quad_map[(r1, r2)] = (ql, qr, qg)
                        next_active.append((u, v, lm, rhs))
                    else:
                        cfl = add_row(prev[0] ^ ql, prev[1] ^ qr, prev[2] | qg)
                        if cfl is not None:
                            return _bits_to_lits(cfl, val), [], {}
                        progress = True
            is_cfl, chg = process_short()
            if is_cfl:
                return _bits_to_lits(chg, val), [], {}
            active = next_active
            if not chg:
                break
        for r1, r2 in quad_map:
            quad_deg[r1] = quad_deg.get(r1, 0) + 1
            quad_deg[r2] = quad_deg.get(r2, 0) + 1
    return None, derived_units, quad_deg


def solve_with_stats(clauses, nvars, budget_s=1.0, enable_bva=True, enable_gauss=True, **kw):
    if "timeout_s" in kw:
        budget_s = kw["timeout_s"]
    t0 = time.perf_counter()
    deadline = t0 + max(0.001, float(budget_s))
    stats = {"prep_ms": 0.0, "search_ms": 0.0, "conflicts": 0, "decisions": 0, "gauss_learnts": 0, "n_lin": 0, "n_quad": 0, "bva_added": 0}
    orig_clauses = clauses
    if not orig_clauses:
        return "sat", list(range(1, nvars + 1)), stats
    cleaned = _clean_clauses(orig_clauses)
    if cleaned is None:
        stats["prep_ms"] = (time.perf_counter() - t0) * 1000.0
        return "unsat", None, stats
    if not cleaned:
        stats["prep_ms"] = (time.perf_counter() - t0) * 1000.0
        return "sat", list(range(1, nvars + 1)), stats
    if _hall_am1_unsat(cleaned, deadline):
        stats["prep_ms"] = (time.perf_counter() - t0) * 1000.0
        return "unsat", None, stats
    lin_eqs, quad_eqs = [], []
    if enable_gauss:
        unsat_alg, lin_eqs, quad_eqs = _extract_algebra(cleaned, nvars, deadline)
        if unsat_alg:
            stats["prep_ms"] = (time.perf_counter() - t0) * 1000.0
            return "unsat", None, stats
        stats["n_lin"] = len(lin_eqs)
        stats["n_quad"] = len(quad_eqs)
    work_clauses = cleaned
    total_vars = nvars
    if enable_bva and time.perf_counter() < deadline:
        work_clauses, total_vars, bva_add = _bva_compress(work_clauses, nvars, deadline)
        stats["bva_added"] = bva_add
    t_search = time.perf_counter()
    stats["prep_ms"] = (t_search - t0) * 1000.0

    cls = []
    watches = defaultdict(list)
    val = [0] * (total_vars + 1)
    level = [0] * (total_vars + 1)
    reason = [None] * (total_vars + 1)
    trail = []
    trail_lim = []
    qhead = 0
    assigned_mask = 0
    true_mask = 0
    activity = [0.0] * (total_vars + 1)
    var_inc = 1.0
    phase = [1] * (total_vars + 1)

    def enqueue(lit, rsn):
        nonlocal assigned_mask, true_mask
        v = abs(lit)
        s = 1 if lit > 0 else -1
        if val[v] != 0:
            return val[v] == s
        val[v] = s
        level[v] = len(trail_lim)
        reason[v] = rsn
        phase[v] = s
        trail.append(lit)
        if v <= nvars:
            assigned_mask |= 1 << v
            if s == 1:
                true_mask |= 1 << v
        return True

    def backtrack(lvl):
        nonlocal qhead, assigned_mask, true_mask
        while len(trail_lim) > lvl:
            lim = trail_lim.pop()
            while len(trail) > lim:
                lit = trail.pop()
                v = abs(lit)
                val[v] = 0
                reason[v] = None
                if v <= nvars:
                    bit = 1 << v
                    assigned_mask &= ~bit
                    true_mask &= ~bit
        qhead = len(trail)

    for c in work_clauses:
        if len(c) == 1:
            if not enqueue(c[0], None):
                stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                return "unsat", None, stats
        else:
            ci = len(cls)
            cls.append(list(c))
            watches[c[0]].append(ci)
            watches[c[1]].append(ci)
            for l in c:
                activity[abs(l)] += 0.5

    def propagate():
        nonlocal qhead
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            fl = -p
            wl = watches[fl]
            i = 0
            while i < len(wl):
                ci = wl[i]
                c = cls[ci]
                if c[0] == fl:
                    c[0], c[1] = c[1], c[0]
                l0 = c[0]
                v0 = val[abs(l0)]
                if (l0 > 0 and v0 == 1) or (l0 < 0 and v0 == -1):
                    i += 1
                    continue
                found = False
                for k in range(2, len(c)):
                    lk = c[k]
                    vk = val[abs(lk)]
                    if vk == 0 or (lk > 0 and vk == 1) or (lk < 0 and vk == -1):
                        c[1], c[k] = lk, fl
                        watches[lk].append(ci)
                        wl[i] = wl[-1]
                        wl.pop()
                        found = True
                        break
                if found:
                    continue
                i += 1
                if v0 != 0:
                    return cls[ci]
                enqueue(l0, ci)
        return None

    def analyze(confl_lits):
        nonlocal var_inc
        if not confl_lits:
            return None, -1
        max_lvl = 0
        for l in confl_lits:
            lv = level[abs(l)]
            if lv > max_lvl:
                max_lvl = lv
        if max_lvl == 0:
            return None, -1
        if max_lvl < len(trail_lim):
            backtrack(max_lvl)
        dlvl = len(trail_lim)
        seen = set()
        learnt = [0]
        back_lvl = 0
        path_c = 0
        cur = confl_lits
        idx = len(trail) - 1
        while True:
            for l in cur:
                v = abs(l)
                if v not in seen and level[v] > 0:
                    seen.add(v)
                    activity[v] += var_inc
                    if activity[v] > 1e100:
                        for j in range(1, total_vars + 1):
                            activity[j] *= 1e-100
                        var_inc *= 1e-100
                    if level[v] == dlvl:
                        path_c += 1
                    else:
                        learnt.append(l)
                        if level[v] > back_lvl:
                            back_lvl = level[v]
            while abs(trail[idx]) not in seen:
                idx -= 1
            p = trail[idx]
            idx -= 1
            path_c -= 1
            if path_c == 0:
                learnt[0] = -p
                break
            rsn = reason[abs(p)]
            if rsn is None:
                learnt[0] = -p
                break
            cur = cls[rsn]
        var_inc *= 1.05
        return learnt, back_lvl

    use_gauss = enable_gauss and (len(lin_eqs) > 0 or len(quad_eqs) > 0)
    restart_idx = 1
    next_restart = 100
    step = 0
    quad_deg = {}

    while True:
        step += 1
        if (step & 31 == 0) and time.perf_counter() > deadline:
            stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
            return "unknown", None, stats
        confl = propagate()
        if confl is not None:
            stats["conflicts"] += 1
            if len(trail_lim) == 0:
                stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                return "unsat", None, stats
            learnt, back_lvl = analyze(confl)
            if learnt is None:
                stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                return "unsat", None, stats
            backtrack(back_lvl)
            if len(learnt) == 1:
                if not enqueue(learnt[0], None):
                    stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                    return "unsat", None, stats
            else:
                best_i = 1
                for k in range(2, len(learnt)):
                    if level[abs(learnt[k])] > level[abs(learnt[best_i])]:
                        best_i = k
                learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
                ci = len(cls)
                cls.append(learnt)
                watches[learnt[0]].append(ci)
                watches[learnt[1]].append(ci)
                enqueue(learnt[0], ci)
            if stats["conflicts"] >= next_restart:
                restart_idx += 1
                next_restart = stats["conflicts"] + 100 * _luby(restart_idx)
                backtrack(0)
            continue

        if use_gauss:
            gcfl, gunits, quad_deg = _run_cascading_gauss(lin_eqs, quad_eqs, nvars, val, assigned_mask, true_mask, deadline)
            if gcfl is not None:
                stats["conflicts"] += 1
                if len(trail_lim) == 0 or not gcfl:
                    stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                    return "unsat", None, stats
                learnt, back_lvl = analyze(gcfl)
                if learnt is None:
                    stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                    return "unsat", None, stats
                backtrack(back_lvl)
                if len(learnt) == 1:
                    if not enqueue(learnt[0], None):
                        stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                        return "unsat", None, stats
                else:
                    best_i = 1
                    for k in range(2, len(learnt)):
                        if level[abs(learnt[k])] > level[abs(learnt[best_i])]:
                            best_i = k
                    learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
                    ci = len(cls)
                    cls.append(learnt)
                    watches[learnt[0]].append(ci)
                    watches[learnt[1]].append(ci)
                    enqueue(learnt[0], ci)
                continue
            if gunits:
                did_prop = False
                for u, r, g in gunits:
                    ulit = u if r else -u
                    glits = _bits_to_lits(g, val)
                    if not glits:
                        if len(trail_lim) > 0:
                            backtrack(0)
                        if not enqueue(ulit, None):
                            stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
                            return "unsat", None, stats
                        stats["gauss_learnts"] += 1
                        did_prop = True
                        break
                    if val[u] == 0:
                        best_i = 0
                        for k in range(1, len(glits)):
                            if level[abs(glits[k])] > level[abs(glits[best_i])]:
                                best_i = k
                        glits[0], glits[best_i] = glits[best_i], glits[0]
                        cl = [ulit] + glits
                        ci = len(cls)
                        cls.append(cl)
                        watches[cl[0]].append(ci)
                        watches[cl[1]].append(ci)
                        enqueue(ulit, ci)
                        stats["gauss_learnts"] += 1
                        did_prop = True
                if did_prop:
                    continue

        best_v = 0
        if quad_deg:
            best_qd = -1
            best_act = -1.0
            for v, qd in quad_deg.items():
                if val[v] == 0 and (qd > best_qd or (qd == best_qd and activity[v] > best_act)):
                    best_qd = qd
                    best_act = activity[v]
                    best_v = v
        if best_v == 0:
            best_act = -1.0
            for v in range(1, total_vars + 1):
                if val[v] == 0 and activity[v] > best_act:
                    best_act = activity[v]
                    best_v = v
        if best_v == 0:
            model = [v if val[v] == 1 else -v for v in range(1, nvars + 1)]
            stats["search_ms"] = (time.perf_counter() - t_search) * 1000.0
            if _verify_model(orig_clauses, nvars, model):
                return "sat", model, stats
            return "unknown", None, stats
        stats["decisions"] += 1
        trail_lim.append(len(trail))
        enqueue(best_v if phase[best_v] > 0 else -best_v, None)


def solve(clauses, nvars, timeout_s=1.0, **kw):
    verdict, model, _ = solve_with_stats(clauses, nvars, budget_s=timeout_s, **kw)
    return verdict, model
