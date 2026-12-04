import time
from collections import defaultdict
from itertools import combinations

NAME = "a25_bva_dynxor_cdcl"


def _verify_model(clauses, model):
    vals = {abs(l): (l > 0) for l in model}
    for c in clauses:
        if not any((l > 0) == vals.get(abs(l), False) for l in c):
            return False
    return True


def _normalize(clauses):
    out = []
    for c in clauses:
        s = set()
        taut = False
        for l in c:
            if -l in s:
                taut = True
                break
            s.add(l)
        if taut:
            continue
        if not s:
            return None
        out.append(sorted(s, key=lambda x: (abs(x), x)))
    return out


def _am1_hall_unsat(clauses):
    adj = defaultdict(set)
    alos = []
    for c in clauses:
        if len(c) == 2:
            u, v = -c[0], -c[1]
            if u != v:
                adj[u].add(v)
                adj[v].add(u)
        elif len(c) >= 3:
            alos.append(c)
    if not alos or not adj:
        return False
    alo_lits = set()
    for c in alos:
        for l in c:
            if l in adj:
                alo_lits.add(l)
    if not alo_lits:
        return False
    order = sorted(alo_lits, key=lambda l: len(adj[l]), reverse=True)
    covered = set()
    cliques = []
    lit_to_clq = {}
    for u in order:
        if u in covered:
            continue
        clq = [u]
        cand = sorted(adj[u] & alo_lits, key=lambda x: len(adj[x]), reverse=True)
        for v in cand:
            if v not in covered and all(v in adj[w] for w in clq):
                clq.append(v)
        if len(clq) >= 2:
            cid = len(cliques)
            cliques.append(clq)
            for w in clq:
                covered.add(w)
                lit_to_clq[w] = cid
    if not cliques:
        return False
    used_lits = set()
    sel_alos = []
    for c in sorted(alos, key=len):
        if all(l in lit_to_clq and l not in used_lits for l in c):
            sel_alos.append(c)
            used_lits.update(c)
    if len(sel_alos) <= 1:
        return False
    clq_to_alos = defaultdict(list)
    for ai, c in enumerate(sel_alos):
        for l in c:
            clq_to_alos[lit_to_clq[l]].append(ai)
    seen_a = set()
    for ai in range(len(sel_alos)):
        if ai in seen_a:
            continue
        stack = [ai]
        comp_a = set()
        comp_c = set()
        while stack:
            cur = stack.pop()
            if cur in comp_a:
                continue
            comp_a.add(cur)
            for l in sel_alos[cur]:
                cid = lit_to_clq[l]
                if cid not in comp_c:
                    comp_c.add(cid)
                    for nxt in clq_to_alos[cid]:
                        if nxt not in comp_a:
                            stack.append(nxt)
        seen_a.update(comp_a)
        if len(comp_a) > len(comp_c):
            return True
    return False


def _extract_anf(clauses, deadline):
    by_vars = defaultdict(list)
    for c in clauses:
        if 2 <= len(c) <= 5:
            vs = tuple(sorted({abs(l) for l in c}))
            if 2 <= len(vs) <= 5:
                by_vars[vs].append(c)
    lin_set = set()
    quad_set = set()
    buckets = [vs for vs, cs in by_vars.items() if (len(vs) == 2 and len(cs) >= 2) or (3 <= len(vs) <= 5 and len(cs) >= 3)]
    buckets.sort(key=len, reverse=True)
    for vs in buckets:
        if time.perf_counter() > deadline:
            return None, None, False
        k = len(vs)
        sub_clauses = []
        for r in range(2, k + 1):
            for comb in combinations(vs, r):
                if comb in by_vars:
                    sub_clauses.extend(by_vars[comb])
        pos = {v: i for i, v in enumerate(vs)}
        compiled = []
        for c in sub_clauses:
            pm = 0
            nm = 0
            for l in c:
                bit = 1 << pos[abs(l)]
                if l > 0:
                    pm |= bit
                else:
                    nm |= bit
            compiled.append((pm, nm))
        pairs = [(i, j) for i in range(k) for j in range(i + 1, k)]
        m_cnt = 1 + k + len(pairs)
        piv = {}
        sat_cnt = 0
        for a in range(1 << k):
            ok = True
            for pm, nm in compiled:
                if not ((a & pm) or ((~a) & nm)):
                    ok = False
                    break
            if not ok:
                continue
            sat_cnt += 1
            row = 1 | (a << 1)
            bit_i = 1 + k
            for i, j in pairs:
                if ((a >> i) & 1) and ((a >> j) & 1):
                    row |= (1 << bit_i)
                bit_i += 1
            while row:
                c = (row & -row).bit_length() - 1
                if c in piv:
                    row ^= piv[c]
                else:
                    piv[c] = row
                    break
        if sat_cnt == 0:
            return None, None, True
        if len(piv) == m_cnt:
            continue
        piv_cols = sorted(piv.keys(), reverse=True)
        for idx, c in enumerate(piv_cols):
            rc = piv[c]
            for c2 in piv_cols[idx + 1:]:
                if (piv[c2] >> c) & 1:
                    piv[c2] ^= rc
        null_vecs = []
        for f in range(m_cnt):
            if f in piv:
                continue
            vec = 1 << f
            for c, rc in piv.items():
                if (rc >> f) & 1:
                    vec |= (1 << c)
            null_vecs.append(vec)
        npiv = {}
        for vec in null_vecs:
            while vec:
                p = vec.bit_length() - 1
                if p in npiv:
                    vec ^= npiv[p]
                else:
                    npiv[p] = vec
                    break
        np_cols = sorted(npiv.keys())
        for idx, p in enumerate(np_cols):
            vp = npiv[p]
            for p2 in np_cols[idx + 1:]:
                if (npiv[p2] >> p) & 1:
                    npiv[p2] ^= vp
        for vec in npiv.values():
            rhs = vec & 1
            lmask = 0
            for i in range(k):
                if (vec >> (1 + i)) & 1:
                    lmask |= (1 << vs[i])
            qpairs = []
            bit_i = 1 + k
            for i, j in pairs:
                if (vec >> bit_i) & 1:
                    u, v = vs[i], vs[j]
                    qpairs.append((u, v) if u < v else (v, u))
                bit_i += 1
            if not qpairs:
                if lmask == 0:
                    if rhs == 1:
                        return None, None, True
                else:
                    lin_set.add((lmask, rhs))
            elif len(qpairs) <= 2:
                quad_set.add((lmask, tuple(qpairs), rhs))
    return list(lin_set), list(quad_set), False


def _root_gf2(lin_eqs):
    basis = {}
    for m, r in lin_eqs:
        while m:
            p = m.bit_length() - 1
            if p in basis:
                bm, br = basis[p]
                m ^= bm
                r ^= br
            else:
                basis[p] = (m, r)
                break
        if m == 0 and r == 1:
            return None, None, True
    pivs = sorted(basis.keys())
    for i, p in enumerate(pivs):
        pm, pr = basis[p]
        for p2 in pivs[i + 1:]:
            m2, r2 = basis[p2]
            if (m2 >> p) & 1:
                basis[p2] = (m2 ^ pm, r2 ^ pr)
    units = []
    kept = []
    for m, r in basis.values():
        if (m & (m - 1)) == 0:
            v = m.bit_length() - 1
            units.append(v if r == 1 else -v)
        else:
            kept.append((m, r))
    return kept, units, False


def _bva_compress(clauses, nvars, deadline, max_new=24):
    if len(clauses) > 3500:
        return clauses, nvars
    work = [list(c) for c in clauses]
    for _ in range(max_new):
        if time.perf_counter() > deadline:
            break
        pair_cnt = defaultdict(int)
        for c in work:
            L = len(c)
            if 3 <= L <= 12:
                for i in range(L):
                    a = c[i]
                    for j in range(i + 1, L):
                        b = c[j]
                        if abs(a) != abs(b):
                            pair_cnt[(a, b) if a < b else (b, a)] += 1
        if not pair_cnt:
            break
        best_p, best_c = max(pair_cnt.items(), key=lambda kv: kv[1])
        if best_c < 8:
            break
        l1, l2 = best_p
        nvars += 1
        z = nvars
        for idx, c in enumerate(work):
            if l1 in c and l2 in c:
                nc = [x for x in c if x != l1 and x != l2]
                nc.append(z)
                work[idx] = nc
        work.append([-z, l1, l2])
        work.append([z, -l1])
        work.append([z, -l2])
    return work, nvars


def _guard_clause(gmask, val):
    cc = []
    while gmask:
        lb = gmask & -gmask
        v = lb.bit_length() - 1
        gmask ^= lb
        cc.append(-v if val[v] == 1 else v)
    return cc


def _cdcl_solve(clauses, nvars, lin_eqs, quad_eqs, deadline):
    val = [-1] * (nvars + 1)
    level = [0] * (nvars + 1)
    reason = [None] * (nvars + 1)
    phase = [0] * (nvars + 1)
    trail = []
    trail_lim = []
    qhead = 0
    watches = [[] for _ in range(2 * (nvars + 1))]
    vsids = [0.0] * (nvars + 1)
    var_inc = 1.0

    def lidx(l):
        return (abs(l) << 1) | (0 if l > 0 else 1)

    def lval(l):
        v = val[abs(l)]
        if v == -1:
            return -1
        return v if l > 0 else 1 - v

    def enqueue(lit, rsn):
        v = abs(lit)
        b = 1 if lit > 0 else 0
        if val[v] != -1:
            return val[v] == b
        val[v] = b
        level[v] = len(trail_lim)
        reason[v] = rsn
        phase[v] = b
        trail.append(lit)
        return True

    def backtrack(target):
        nonlocal qhead
        while len(trail_lim) > target:
            lim = trail_lim.pop()
            while len(trail) > lim:
                p = trail.pop()
                v = abs(p)
                val[v] = -1
                reason[v] = None
        qhead = len(trail)

    def bump(v):
        nonlocal var_inc
        vsids[v] += var_inc
        if vsids[v] > 1e100:
            for i in range(1, nvars + 1):
                vsids[i] *= 1e-100
            var_inc *= 1e-100

    db = []
    for c in clauses:
        if not c:
            return "unsat", None
        if len(c) == 1:
            if not enqueue(c[0], None):
                return "unsat", None
        else:
            cid = len(db)
            nc = list(c)
            db.append(nc)
            watches[lidx(nc[0])].append(cid)
            watches[lidx(nc[1])].append(cid)
            for l in nc:
                vsids[abs(l)] += 1.0 / len(nc)

    def propagate():
        nonlocal qhead
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            fl = -p
            wl = watches[lidx(fl)]
            i = 0
            j = 0
            nwl = len(wl)
            while i < nwl:
                cid = wl[i]
                i += 1
                c = db[cid]
                if c[0] == fl:
                    c[0], c[1] = c[1], c[0]
                first = c[0]
                if lval(first) == 1:
                    wl[j] = cid
                    j += 1
                    continue
                moved = False
                for k in range(2, len(c)):
                    if lval(c[k]) != 0:
                        c[1], c[k] = c[k], c[1]
                        watches[lidx(c[1])].append(cid)
                        moved = True
                        break
                if moved:
                    continue
                wl[j] = cid
                j += 1
                if lval(first) == 0:
                    while i < nwl:
                        wl[j] = wl[i]
                        j += 1
                        i += 1
                    del wl[j:]
                    return cid
                enqueue(first, cid)
            del wl[j:]
        return None

    def gf2_step():
        basis = {}
        active = []
        for m, r in lin_eqs:
            active.append((m, r, 0))
        for lm, qps, r in quad_eqs:
            em = lm
            gm = 0
            ok = True
            for u, v in qps:
                vu = val[u]
                if vu == 0:
                    gm |= (1 << u)
                elif vu == 1:
                    gm |= (1 << u)
                    em ^= (1 << v)
                else:
                    vv = val[v]
                    if vv == 0:
                        gm |= (1 << v)
                    elif vv == 1:
                        gm |= (1 << v)
                        em ^= (1 << u)
                    else:
                        ok = False
                        break
            if ok:
                active.append((em, r, gm))
        if not active:
            return None, None
        for m, r, g in active:
            tmp = m
            while tmp:
                lb = tmp & -tmp
                v = lb.bit_length() - 1
                tmp ^= lb
                vv = val[v]
                if vv != -1:
                    m ^= lb
                    r ^= vv
                    g |= lb
            while m:
                p = m.bit_length() - 1
                if p in basis:
                    bm, br, bg = basis[p]
                    m ^= bm
                    r ^= br
                    g |= bg
                else:
                    basis[p] = (m, r, g)
                    break
            if m == 0 and r == 1:
                return "conflict", _guard_clause(g, val)
        pivs = sorted(basis.keys())
        for i, p in enumerate(pivs):
            pm, pr, pg = basis[p]
            for p2 in pivs[i + 1:]:
                m2, r2, g2 = basis[p2]
                if (m2 >> p) & 1:
                    basis[p2] = (m2 ^ pm, r2 ^ pr, g2 | pg)
        for m, r, g in basis.values():
            if (m & (m - 1)) == 0:
                w = m.bit_length() - 1
                lit = w if r == 1 else -w
                return "unit", [lit] + _guard_clause(g, val)
        return None, None

    def analyze(confl_c):
        dl = len(trail_lim)
        learnt = [0]
        seen = set()
        cnt = 0
        idx_t = len(trail) - 1
        p = None
        c = confl_c
        while True:
            for lit in c:
                if lit == p:
                    continue
                v = abs(lit)
                if v not in seen:
                    seen.add(v)
                    bump(v)
                    lv = level[v]
                    if lv == dl:
                        cnt += 1
                    elif lv > 0:
                        learnt.append(lit)
            while True:
                p = trail[idx_t]
                idx_t -= 1
                if abs(p) in seen:
                    break
            seen.remove(abs(p))
            cnt -= 1
            if cnt == 0:
                learnt[0] = -p
                break
            c = db[reason[abs(p)]]
        if len(learnt) == 1:
            return learnt, 0
        bi = 1
        blv = level[abs(learnt[1])]
        for k in range(2, len(learnt)):
            lv = level[abs(learnt[k])]
            if lv > blv:
                blv = lv
                bi = k
        learnt[1], learnt[bi] = learnt[bi], learnt[1]
        return learnt, blv

    use_gf2 = bool(lin_eqs or quad_eqs)
    conflicts = 0
    restart_lim = 100
    steps = 0
    while True:
        steps += 1
        if (steps & 63) == 0 and time.perf_counter() > deadline:
            return "unknown", None
        confl_cid = propagate()
        confl_c = db[confl_cid] if confl_cid is not None else None
        if confl_c is None and use_gf2:
            kind, payload = gf2_step()
            if kind == "unit":
                rc = payload
                if len(rc) == 1:
                    backtrack(0)
                    if not enqueue(rc[0], None):
                        return "unsat", None
                else:
                    bi = 1
                    blv = level[abs(rc[1])]
                    for k in range(2, len(rc)):
                        lv = level[abs(rc[k])]
                        if lv > blv:
                            blv = lv
                            bi = k
                    rc[1], rc[bi] = rc[bi], rc[1]
                    cid = len(db)
                    db.append(rc)
                    watches[lidx(rc[0])].append(cid)
                    watches[lidx(rc[1])].append(cid)
                    enqueue(rc[0], cid)
                continue
            elif kind == "conflict":
                cc = payload
                if not cc:
                    return "unsat", None
                if len(cc) == 1:
                    backtrack(0)
                    if not enqueue(cc[0], None):
                        return "unsat", None
                    continue
                mlv = max(level[abs(l)] for l in cc)
                if mlv == 0:
                    return "unsat", None
                if mlv < len(trail_lim):
                    backtrack(mlv)
                confl_c = cc
        if confl_c is not None:
            conflicts += 1
            if len(trail_lim) == 0:
                return "unsat", None
            learnt, blv = analyze(confl_c)
            var_inc /= 0.95
            backtrack(blv)
            if len(learnt) == 1:
                if not enqueue(learnt[0], None):
                    return "unsat", None
            else:
                cid = len(db)
                db.append(learnt)
                watches[lidx(learnt[0])].append(cid)
                watches[lidx(learnt[1])].append(cid)
                enqueue(learnt[0], cid)
            if conflicts >= restart_lim:
                restart_lim = int(restart_lim * 1.4) + 50
                backtrack(0)
        else:
            best_v = 0
            if quad_eqs:
                qdeg = defaultdict(int)
                for _, qps, _ in quad_eqs:
                    for u, v in qps:
                        if val[u] == -1 and val[v] == -1:
                            qdeg[u] += 1
                            qdeg[v] += 1
                if qdeg:
                    best_v = max(qdeg.keys(), key=lambda v: (qdeg[v], vsids[v]))
            if best_v == 0:
                best_s = -1.0
                for v in range(1, nvars + 1):
                    if val[v] == -1 and vsids[v] > best_s:
                        best_s = vsids[v]
                        best_v = v
            if best_v == 0:
                model = [v if val[v] == 1 else -v for v in range(1, nvars + 1)]
                return "sat", model
            trail_lim.append(len(trail))
            dec = best_v if phase[best_v] == 1 else -best_v
            enqueue(dec, None)


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + float(timeout_s)
    norm = _normalize(clauses)
    if norm is None:
        return "unsat", None
    if not norm:
        return "sat", list(range(1, nvars + 1))
    if _am1_hall_unsat(norm):
        return "unsat", None
    lin_eqs, quad_eqs, is_unsat = _extract_anf(norm, deadline)
    if is_unsat:
        return "unsat", None
    if lin_eqs is None:
        return "unknown", None
    work = [list(c) for c in norm]
    if lin_eqs:
        lin_eqs, units, is_unsat = _root_gf2(lin_eqs)
        if is_unsat:
            return "unsat", None
        for u in units:
            work.append([u])
    work, ext_nvars = _bva_compress(work, nvars, deadline)
    status, model = _cdcl_solve(work, ext_nvars, lin_eqs, quad_eqs, deadline)
    if status == "sat":
        if model is None:
            return "unknown", None
        orig_model = [l for l in model if abs(l) <= nvars]
        if _verify_model(clauses, orig_model):
            return "sat", orig_model
        return "unknown", None
    return status, None
