import time
from collections import defaultdict

NAME = "a21_xl_gf2_groebner"


def _verify_model(clauses, assign, nvars):
    for cl in clauses:
        sat = False
        for lit in cl:
            v = abs(lit)
            val = assign.get(v, True)
            if (lit > 0 and val) or (lit < 0 and not val):
                sat = True
                break
        if not sat:
            return None
    return [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]


def _extract_xor_eqs(clauses, max_k=6):
    by_vars = defaultdict(list)
    for cl in clauses:
        k = len(cl)
        if 1 <= k <= max_k:
            vs = tuple(sorted({abs(l) for l in cl}))
            if len(vs) == k:
                by_vars[vs].append(cl)
    eqs = []
    for vs, cls in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(cls) < need:
            continue
        seen0 = set()
        seen1 = set()
        for cl in cls:
            neg = 0
            bits = 0
            for idx, v in enumerate(vs):
                for l in cl:
                    if abs(l) == v:
                        if l < 0:
                            neg += 1
                            bits |= (1 << idx)
                        break
            if neg & 1:
                seen1.add(bits)
            else:
                seen0.add(bits)
        mask = 0
        for v in vs:
            mask |= (1 << (v - 1))
        if len(seen0) == need:
            eqs.append((mask, 1))
        if len(seen1) == need:
            eqs.append((mask, 0))
    return eqs


def _extract_and_gates(clauses):
    bin_set = set()
    tern = []
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl
            bin_set.add((a, b) if a < b else (b, a))
        elif len(cl) == 3:
            tern.append(cl)
    quads = []
    seen = set()
    for cl in tern:
        for i in range(3):
            z = cl[i]
            n1 = cl[(i + 1) % 3]
            n2 = cl[(i + 2) % 3]
            l1, l2 = -n1, -n2
            p1 = (-z, l1) if -z < l1 else (l1, -z)
            p2 = (-z, l2) if -z < l2 else (l2, -z)
            if p1 in bin_set and p2 in bin_set:
                zv = abs(z) - 1
                sz = 1 if z < 0 else 0
                a = abs(l1) - 1
                s1 = 1 if l1 < 0 else 0
                b = abs(l2) - 1
                s2 = 1 if l2 < 0 else 0
                key = (zv, sz, min(a, b), max(a, b), s1 if a < b else s2, s2 if a < b else s1)
                if key in seen:
                    continue
                seen.add(key)
                # (x_z ^ sz) = (x_a ^ s1)(x_b ^ s2)
                lmask = (1 << zv)
                if s2:
                    lmask ^= (1 << a)
                if s1:
                    lmask ^= (1 << b)
                rhs = sz ^ (s1 & s2)
                if a == b:
                    lmask ^= (1 << a)
                    qset = frozenset()
                else:
                    qset = frozenset([(a, b) if a < b else (b, a)])
                quads.append((qset, lmask, rhs))
    return quads


def _gf2_rref(rows):
    pivs = {}
    piv_bits = 0
    for m, r in rows:
        while True:
            rem = m & piv_bits
            if not rem:
                break
            pb = rem.bit_length() - 1
            pm, pr = pivs[pb]
            m ^= pm
            r ^= pr
        if m == 0:
            if r:
                return None
            continue
        b = m.bit_length() - 1
        bit_b = 1 << b
        for pb, (pm, pr) in list(pivs.items()):
            if pm & bit_b:
                pivs[pb] = (pm ^ m, pr ^ r)
        pivs[b] = (m, r)
        piv_bits |= bit_b
    return pivs


def _am1_hall_unsat(clauses, assign):
    alos = []
    adj = defaultdict(set)
    for cl in clauses:
        sat = False
        rem = []
        for l in cl:
            v = abs(l)
            if v in assign:
                if (l > 0 and assign[v]) or (l < 0 and not assign[v]):
                    sat = True
                    break
            else:
                rem.append(l)
        if sat:
            continue
        if not rem:
            return True
        if len(rem) == 2:
            a, b = rem
            adj[-a].add(-b)
            adj[-b].add(-a)
        elif len(rem) >= 3:
            alos.append(rem)
    if not alos or not adj:
        return False
    # Extract disjoint ALOs
    alos.sort(key=len)
    used_lits = set()
    disj_alos = []
    for cl in alos:
        if not any(l in used_lits for l in cl):
            disj_alos.append(cl)
            used_lits.update(cl)
    if len(disj_alos) < 2:
        return False
    # Greedy clique cover of negations (AM1 groups) on used_lits
    rem_nodes = [l for l in used_lits if l in adj]
    rem_nodes.sort(key=lambda x: len(adj[x]), reverse=True)
    cliques = []
    covered = set()
    for u in rem_nodes:
        if u in covered:
            continue
        clq = [u]
        cands = [w for w in adj[u] if w in used_lits and w not in covered]
        cands.sort(key=lambda x: len(adj[x]), reverse=True)
        for w in cands:
            if all(w in adj[c] for c in clq):
                clq.append(w)
        if len(clq) >= 2:
            cliques.append(clq)
            covered.update(clq)
    if not cliques:
        return False
    lit_to_clq = {}
    for cid, clq in enumerate(cliques):
        for l in clq:
            lit_to_clq[l] = cid
    # Check bipartite matching from fully-covered disjoint ALOs to AM1 cliques
    left_adj = []
    for cl in disj_alos:
        cids = set()
        ok = True
        for l in cl:
            if l not in lit_to_clq:
                ok = False
                break
            cids.add(lit_to_clq[l])
        if ok:
            left_adj.append(list(cids))
    if len(left_adj) <= len(cliques):
        if len(left_adj) < 2:
            return False
    match_r = {}
    for u in range(len(left_adj)):
        seen = set()
        def dfs(x):
            for c in left_adj[x]:
                if c in seen:
                    continue
                seen.add(c)
                if c not in match_r or dfs(match_r[c]):
                    match_r[c] = x
                    return True
            return False
        if not dfs(u):
            return True
    return False


def _xl_macaulay_reduce(lin_rows, quad_eqs, assign, deadline):
    rows = list(lin_rows)
    for v, val in assign.items():
        rows.append((1 << (v - 1), 1 if val else 0))
    cur_quads = quad_eqs
    for _ in range(8):
        if time.perf_counter() > deadline:
            return None, None, True
        pivs = _gf2_rref(rows)
        if pivs is None:
            return False, None, False
        units = {}
        equiv = {}  # hi_idx -> (lo_idx, c)
        for pb, (pm, pr) in pivs.items():
            bc = pm.bit_count()
            if bc == 1:
                units[pb] = pr
            elif bc == 2:
                lo = (pm ^ (1 << pb)).bit_length() - 1
                equiv[pb] = (lo, pr)
        if not cur_quads:
            return pivs, [], False
        new_lin = []
        next_quads = []
        for qset, lmask, rhs in cur_quads:
            # Substitute units and 2-var equivalences
            nl = 0
            nr = rhs
            # linear part
            tmp = lmask
            while tmp:
                lsb = tmp & -tmp
                idx = lsb.bit_length() - 1
                tmp ^= lsb
                if idx in units:
                    nr ^= units[idx]
                elif idx in equiv:
                    lo, c = equiv[idx]
                    nl ^= (1 << lo)
                    nr ^= c
                else:
                    nl ^= lsb
            # quadratic part
            nq = set()
            for a, b in qset:
                if a in units:
                    ra, ca = -1, units[a]
                elif a in equiv:
                    ra, ca = equiv[a]
                else:
                    ra, ca = a, 0
                if b in units:
                    rb, cb = -1, units[b]
                elif b in equiv:
                    rb, cb = equiv[b]
                else:
                    rb, cb = b, 0
                if ca & cb:
                    nr ^= 1
                if cb and ra >= 0:
                    nl ^= (1 << ra)
                if ca and rb >= 0:
                    nl ^= (1 << rb)
                if ra >= 0 and rb >= 0:
                    if ra == rb:
                        nl ^= (1 << ra)
                    else:
                        p = (ra, rb) if ra < rb else (rb, ra)
                        if p in nq:
                            nq.remove(p)
                        else:
                            nq.add(p)
            if not nq:
                if nl == 0:
                    if nr:
                        return False, None, False
                else:
                    new_lin.append((nl, nr))
            else:
                next_quads.append((frozenset(nq), nl, nr))
        cur_quads = next_quads
        if new_lin:
            rows = list(pivs.values()) + new_lin
            continue
        # Macaulay degree-2 GF(2) RREF on quadratic monomials
        if len(cur_quads) >= 2 and len(cur_quads) <= 260:
            pair_id = {}
            id_pair = []
            qrows = []
            for qset, nl, nr in cur_quads:
                qm = 0
                for p in qset:
                    pid = pair_id.get(p)
                    if pid is None:
                        pid = len(id_pair)
                        pair_id[p] = pid
                        id_pair.append(p)
                    qm |= (1 << pid)
                qrows.append((qm, nl, nr))
            qpivs = {}
            qpiv_bits = 0
            do_rref = len(qrows) <= 140
            for qm, nl, nr in qrows:
                if do_rref:
                    while True:
                        rem = qm & qpiv_bits
                        if not rem:
                            break
                        pb = rem.bit_length() - 1
                        pqm, pnl, pnr = qpivs[pb]
                        qm ^= pqm
                        nl ^= pnl
                        nr ^= pnr
                else:
                    while qm:
                        pb = qm.bit_length() - 1
                        if pb in qpivs:
                            pqm, pnl, pnr = qpivs[pb]
                            qm ^= pqm
                            nl ^= pnl
                            nr ^= pnr
                        else:
                            break
                if qm == 0:
                    if nl == 0:
                        if nr:
                            return False, None, False
                    else:
                        new_lin.append((nl, nr))
                    continue
                pb = qm.bit_length() - 1
                if do_rref:
                    bit_pb = 1 << pb
                    for opb, (oqm, onl, onr) in list(qpivs.items()):
                        if oqm & bit_pb:
                            qpivs[opb] = (oqm ^ qm, onl ^ nl, onr ^ nr)
                qpivs[pb] = (qm, nl, nr)
                qpiv_bits |= (1 << pb)
            # Check single-monomial quadratic factoring: (x_i ^ a)(x_j ^ b) = ab ^ c
            for qm, nl, nr in qpivs.values():
                if qm.bit_count() == 1:
                    pid = qm.bit_length() - 1
                    i, j = id_pair[pid]
                    if (nl & ~((1 << i) | (1 << j))) == 0:
                        bi = (nl >> i) & 1
                        aj = (nl >> j) & 1
                        if (aj & bi) ^ nr:
                            new_lin.append((1 << i, 1 ^ aj))
                            new_lin.append((1 << j, 1 ^ bi))
            if new_lin:
                rows = list(pivs.values()) + new_lin
                continue
        return pivs, cur_quads, False
    pivs = _gf2_rref(rows)
    if pivs is None:
        return False, None, False
    return pivs, cur_quads, False


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    clean = []
    for cl in clauses:
        s = set(cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return ("unsat", None)
        clean.append(tuple(s))
    if not clean:
        return ("sat", list(range(1, nvars + 1)))

    base_lin = _extract_xor_eqs(clean)
    base_quads = _extract_and_gates(clean)
    use_alg = bool(base_lin or base_quads)
    timed_out = [False]

    def unit_prop(assign):
        changed = True
        while changed:
            changed = False
            for cl in clean:
                sat = False
                unass = 0
                last = 0
                for l in cl:
                    v = abs(l)
                    if v in assign:
                        if (l > 0 and assign[v]) or (l < 0 and not assign[v]):
                            sat = True
                            break
                    else:
                        unass += 1
                        last = l
                        if unass > 1:
                            break
                if sat:
                    continue
                if unass == 0:
                    return False
                if unass == 1:
                    assign[abs(last)] = last > 0
                    changed = True
        return True

    def dpll(assign, lin_rows, quad_eqs, depth):
        if time.perf_counter() > deadline:
            timed_out[0] = True
            return None
        if not unit_prop(assign):
            return False
        cur_lin = lin_rows
        cur_quads = quad_eqs
        if use_alg:
            pivs, cur_quads, to = _xl_macaulay_reduce(cur_lin, cur_quads, assign, deadline)
            if to:
                timed_out[0] = True
                return None
            if pivs is False:
                return False
            cur_lin = list(pivs.values())
            added = False
            for pb, (pm, pr) in pivs.items():
                if pm.bit_count() == 1:
                    v = pb + 1
                    val = bool(pr)
                    if v in assign:
                        if assign[v] != val:
                            return False
                    else:
                        assign[v] = val
                        added = True
            if added:
                return dpll(assign, cur_lin, cur_quads, depth)
        if depth == 0 or (depth <= 2 and not cur_quads):
            if _am1_hall_unsat(clean, assign):
                return False
        # Check satisfaction & compute JW + quadratic score
        jw = defaultdict(float)
        all_sat = True
        for cl in clean:
            sat = False
            rem = []
            for l in cl:
                v = abs(l)
                if v in assign:
                    if (l > 0 and assign[v]) or (l < 0 and not assign[v]):
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return False
            all_sat = False
            w = 2.0 ** (-len(rem))
            for l in rem:
                jw[l] += w
        if all_sat:
            m = _verify_model(clauses, assign, nvars)
            if m is not None:
                return m
            return False
        if cur_quads:
            qscore = defaultdict(float)
            for qset, _, _ in cur_quads:
                w = 1.0 / len(qset)
                for a, b in qset:
                    if (a + 1) not in assign:
                        qscore[a + 1] += w
                    if (b + 1) not in assign:
                        qscore[b + 1] += w
            if qscore:
                best_v = max(qscore, key=lambda v: (qscore[v], jw[v] + jw[-v]))
                first_val = jw[best_v] >= jw[-best_v]
            else:
                best_l = max(jw, key=jw.get)
                best_v, first_val = abs(best_l), best_l > 0
        else:
            best_l = max(jw, key=jw.get)
            best_v, first_val = abs(best_l), best_l > 0

        a1 = assign.copy()
        a1[best_v] = first_val
        r1 = dpll(a1, cur_lin, cur_quads, depth + 1)
        if r1:
            return r1
        if timed_out[0]:
            return None
        a2 = assign.copy()
        a2[best_v] = not first_val
        return dpll(a2, cur_lin, cur_quads, depth + 1)

    res = dpll({}, base_lin, base_quads, 0)
    if timed_out[0]:
        return ("unknown", None)
    if res is False or res is None:
        return ("unsat", None)
    return ("sat", res)
