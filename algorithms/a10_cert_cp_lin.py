import time
from collections import defaultdict, deque

NAME = "a10_cert_cp_lin"


def _verify_model(orig_clauses, assign):
    for c in orig_clauses:
        sat = False
        for l in c:
            v = assign.get(abs(l), True)
            if (l > 0 and v) or (l < 0 and not v):
                sat = True
                break
        if not sat:
            return False
    return True


def _up(clauses, assign):
    assign = dict(assign)
    cur = clauses
    while True:
        nxt = []
        units = []
        for c in cur:
            nc = []
            sat = False
            for l in c:
                v = abs(l)
                if v in assign:
                    if (l > 0) == assign[v]:
                        sat = True
                        break
                else:
                    nc.append(l)
            if sat:
                continue
            if not nc:
                return "unsat", [], assign
            if len(nc) == 1:
                units.append(nc[0])
            else:
                nxt.append(tuple(nc))
        if not units:
            return ("sat" if not nxt else "open"), nxt, assign
        for u in units:
            v = abs(u)
            val = u > 0
            if v in assign:
                if assign[v] != val:
                    return "unsat", [], assign
            else:
                assign[v] = val
        cur = nxt


def _gf2_rref(clauses):
    by_vars = defaultdict(lambda: [set(), set()])
    for c in clauses:
        k = len(c)
        if 2 <= k <= 4:
            vs = tuple(sorted(abs(l) for l in c))
            if len(vs) == k:
                neg_p = sum(1 for l in c if l < 0) & 1
                by_vars[vs][neg_p].add(tuple(sorted(c)))
    eqs = []
    for vs, (ev, od) in by_vars.items():
        need = 1 << (len(vs) - 1)
        if len(ev) == need:
            eqs.append((vs, 1))
        if len(od) == need:
            eqs.append((vs, 0))
    if not eqs:
        return False, [], []
    vlist = sorted({v for vs, _ in eqs for v in vs})
    v2i = {v: i for i, v in enumerate(vlist)}
    pivots = {}
    for vs, rhs in eqs:
        mask = 0
        for v in vs:
            mask |= 1 << v2i[v]
        while mask:
            lsb = mask & -mask
            if lsb in pivots:
                pm, pr = pivots[lsb]
                mask ^= pm
                rhs ^= pr
            else:
                for pl, (pm, pr) in list(pivots.items()):
                    if pm & lsb:
                        pivots[pl] = (pm ^ mask, pr ^ rhs)
                pivots[lsb] = (mask, rhs)
                break
        else:
            if rhs:
                return True, [], []
    units = []
    bins = []
    for mask, rhs in pivots.values():
        pc = mask.bit_count()
        if pc == 1:
            v = vlist[mask.bit_length() - 1]
            units.append(v if rhs else -v)
        elif pc == 2:
            b1 = mask & -mask
            b2 = mask ^ b1
            v1 = vlist[b1.bit_length() - 1]
            v2 = vlist[b2.bit_length() - 1]
            if rhs == 0:
                bins.append((-v1, v2))
                bins.append((v1, -v2))
            else:
                bins.append((v1, v2))
                bins.append((-v1, -v2))
    return False, units, bins


def _max_matching(n_left, adj_left):
    match_r = {}
    for u in range(n_left):
        seen = set()
        def dfs(x):
            for y in adj_left[x]:
                if y in seen:
                    continue
                seen.add(y)
                if y not in match_r or dfs(match_r[y]):
                    match_r[y] = x
                    return True
            return False
        dfs(u)
    return len(match_r)


def _am1_hall_unsat(clauses):
    adj = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = c
            adj[-a].add(-b)
            adj[-b].add(-a)
    if not adj:
        return False
    by_len = defaultdict(list)
    for c in clauses:
        if len(c) >= 2:
            by_len[len(c)].append(c)
    groups = [by_len[k] for k in sorted(by_len) if len(by_len[k]) >= 2]
    groups.append([c for c in clauses if len(c) >= 2])
    for cand in groups:
        scored = sorted(cand, key=lambda c: -sum(len(adj[l]) for l in c))
        S = []
        used = set()
        for c in scored:
            if not any(l in used for l in c):
                S.append(c)
                used.update(c)
        if len(S) < 2:
            continue
        for l in used:
            if -l in used:
                adj[l].add(-l)
                adj[-l].add(l)
        lits = sorted(used, key=lambda l: -len(adj[l] & used))
        cliques = []
        lit2q = {}
        for l in lits:
            placed = False
            for qi, q in enumerate(cliques):
                if all(x in adj[l] for x in q):
                    q.append(l)
                    lit2q[l] = qi
                    placed = True
                    break
            if not placed:
                lit2q[l] = len(cliques)
                cliques.append([l])
        if len(cliques) < len(S):
            return True
        adj_l = [{lit2q[l] for l in c} for c in S]
        if _max_matching(len(S), adj_l) < len(S):
            return True
    return False


def _bridge_hall_unsat(clauses):
    bin_c = defaultdict(set)
    tri_p = defaultdict(set)
    for c in clauses:
        k = len(c)
        if k == 2:
            a, b = c
            bin_c[-a].add(-b)
            bin_c[-b].add(-a)
        elif k == 3:
            a, b, d = c
            tri_p[(-a, -b)].add(d); tri_p[(-b, -a)].add(d)
            tri_p[(-a, -d)].add(b); tri_p[(-d, -a)].add(b)
            tri_p[(-b, -d)].add(a); tri_p[(-d, -b)].add(a)
    if not tri_p:
        return False
    by_len = defaultdict(list)
    for c in clauses:
        if len(c) >= 2:
            by_len[len(c)].append(c)
    for n_len in sorted(by_len, reverse=True):
        if n_len < 3 or len(by_len[n_len]) < 3:
            continue
        A_list = []
        used = set()
        for c in by_len[n_len]:
            if not any(l in used for l in c):
                A_list.append(c)
                used.update(c)
        k = len(A_list)
        if k < 3:
            continue
        pos_b = {}
        ok = True
        for i, Ai in enumerate(A_list):
            others = [l2 for j, Aj in enumerate(A_list) if j != i for l2 in Aj]
            for l in Ai:
                es = set()
                for l2 in others:
                    es.update(tri_p.get((l, l2), ()))
                if not es:
                    ok = False
                    break
                pos_b[l] = frozenset(es)
            if not ok:
                break
        if not ok:
            continue
        all_b = set().union(*pos_b.values())
        forb_v = {abs(l) for l in used} | {abs(e) for e in all_b}
        for c_len in range(2, k):
            B_cands = [c for c in by_len.get(c_len, ()) if not any(abs(x) in forb_v for x in c)]
            if len(B_cands) < n_len:
                continue
            b_lits = [x for B in B_cands for x in B]
            neg_b = {}
            b_by_sig = {}
            for B in B_cands:
                es = set()
                for x in B:
                    for y in b_lits:
                        if y in B:
                            continue
                        for ne in tri_p.get((x, y), ()):
                            if -ne in all_b:
                                es.add(-ne)
                fs = frozenset(es)
                neg_b[B] = fs
                if fs:
                    b_by_sig[fs] = B
            l2B = {}
            for l in used:
                B = b_by_sig.get(pos_b[l])
                if B is None:
                    for cand_B, fs in neg_b.items():
                        if pos_b[l].issubset(fs):
                            B = cand_B
                            break
                if B is None:
                    break
                l2B[l] = B
            if len(l2B) != len(used):
                continue
            matched_Bs = list(dict.fromkeys(l2B.values()))
            lit2col = {}
            for ci, x in enumerate(matched_Bs[0]):
                lit2col[x] = ci
            q = deque([matched_Bs[0]])
            seen_B = {matched_Bs[0]}
            while q:
                B1 = q.popleft()
                for B2 in matched_Bs:
                    if B2 in seen_B:
                        continue
                    mapped = {}
                    for x in B1:
                        for y in B2:
                            if any(-e in tri_p.get((x, y), ()) for e in all_b):
                                mapped[y] = lit2col[x]
                    if len(mapped) == len(B2):
                        lit2col.update(mapped)
                        seen_B.add(B2)
                        q.append(B2)
            if len(seen_B) != len(matched_Bs):
                continue
            cert_ok = True
            for i in range(k):
                for j in range(i + 1, k):
                    for l1 in A_list[i]:
                        B1 = l2B[l1]
                        for l2 in A_list[j]:
                            if l2 == -l1 or l2 in bin_c.get(l1, ()):
                                continue
                            E12 = tri_p.get((l1, l2), ())
                            B2 = l2B[l2]
                            for x in B1:
                                cx = lit2col[x]
                                for y in B2:
                                    if lit2col[y] != cx:
                                        continue
                                    if y == -x or y in bin_c.get(x, ()):
                                        continue
                                    if not any(-e in tri_p.get((x, y), ()) for e in E12):
                                        cert_ok = False
                                        break
                                if not cert_ok:
                                    break
                            if not cert_ok:
                                break
                        if not cert_ok:
                            break
                    if not cert_ok:
                        break
                if not cert_ok:
                    break
            if cert_ok:
                return True
    return False


def _bit_block_hall_unsat(clauses):
    var_cls = defaultdict(list)
    for ci, c in enumerate(clauses):
        for l in c:
            var_cls[abs(l)].append(ci)
    sig_groups = defaultdict(list)
    for v, cis in var_cls.items():
        sig_groups[tuple(cis)].append(v)
    cand_sets = defaultdict(list)
    for vs in sig_groups.values():
        b = len(vs)
        if 2 <= b <= 6:
            cand_sets[b].append(tuple(sorted(vs)))
    by_v3 = defaultdict(lambda: [set(), set()])
    for c in clauses:
        if len(c) == 3:
            vs = tuple(sorted(abs(l) for l in c))
            if len(vs) == 3:
                by_v3[vs][sum(1 for l in c if l < 0) & 1].add(tuple(sorted(c)))
    xor3_def = defaultdict(list)
    for vs, (ev, od) in by_v3.items():
        if len(ev) == 4 or len(od) == 4:
            for idx in range(3):
                d = vs[idx]
                o1, o2 = vs[(idx + 1) % 3], vs[(idx + 2) % 3]
                xor3_def[d].append((o1, o2))
    if xor3_def:
        for c in clauses:
            b = len(c)
            if 2 <= b <= 6 and all(abs(l) in xor3_def and len(xor3_def[abs(l)]) == 1 for l in c):
                b1 = tuple(sorted(xor3_def[abs(l)][0][0] for l in c))
                b2 = tuple(sorted(xor3_def[abs(l)][0][1] for l in c))
                if len(set(b1)) == b and len(set(b2)) == b and not (set(b1) & set(b2)):
                    cand_sets[b].append(b1)
                    cand_sets[b].append(b2)
    for b, raw_blocks in cand_sets.items():
        blocks = []
        used_v = set()
        for blk in dict.fromkeys(raw_blocks):
            if not any(v in used_v for v in blk):
                blocks.append(blk)
                used_v.update(blk)
        p = len(blocks)
        if p < 3:
            continue
        cls_by_pair = defaultdict(list)
        blk_of = {v: i for i, blk in enumerate(blocks) for v in blk}
        for c in clauses:
            bs = {blk_of[abs(l)] for l in c if abs(l) in blk_of}
            if len(bs) <= 2 and all(abs(l) in blk_of for l in c):
                key = tuple(sorted(bs))
                cls_by_pair[key].append(c)
        def _falsifies(clist, asg):
            for c in clist:
                if all((l > 0) != asg[abs(l)] for l in c):
                    return True
            return False
        def _blk_asg(i, mask):
            blk = blocks[i]
            return {blk[t]: bool((mask >> t) & 1) for t in range(b)}
        domains = []
        for i in range(p):
            d = []
            own_c = cls_by_pair.get((i,), ())
            for m in range(1 << b):
                asg = _blk_asg(i, m)
                if _falsifies(own_c, asg):
                    continue
                st, _, _ = _up(clauses, asg)
                if st != "unsat":
                    d.append(m)
            if not d:
                return True
            domains.append(d)
        if len(domains[0]) >= p:
            continue
        def _pair_refuted(i, m1, j, m2):
            asg = _blk_asg(i, m1)
            asg.update(_blk_asg(j, m2))
            key = (i, j) if i < j else (j, i)
            if _falsifies(cls_by_pair.get(key, ()), asg):
                return True
            st, _, _ = _up(clauses, asg)
            return st == "unsat"
        inv_psi = [defaultdict(list) for _ in range(p)]
        for m0 in domains[0]:
            inv_psi[0][m0].append(m0)
        holes = set(domains[0])
        next_h = 1 << b
        for j in range(1, p):
            for mj in domains[j]:
                hits = [m0 for m0 in domains[0] if _pair_refuted(0, m0, j, mj)]
                if len(hits) == 1:
                    h = hits[0]
                else:
                    h = next_h
                    next_h += 1
                    holes.add(h)
                inv_psi[j][h].append(mj)
        if len(holes) >= p:
            continue
        cert_ok = True
        for h in holes:
            for i in range(p):
                ms1 = inv_psi[i].get(h)
                if not ms1:
                    continue
                for j in range(i + 1, p):
                    ms2 = inv_psi[j].get(h)
                    if not ms2:
                        continue
                    for m1 in ms1:
                        for m2 in ms2:
                            if not _pair_refuted(i, m1, j, m2):
                                cert_ok = False
                                break
                        if not cert_ok:
                            break
                    if not cert_ok:
                        break
                if not cert_ok:
                    break
            if not cert_ok:
                break
        if cert_ok:
            return True
    return False


def _dpll(clauses, assign, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    st, cur, asg = _up(clauses, assign)
    if st == "unsat":
        return "unsat", None
    if st == "sat":
        return "sat", asg
    scores = defaultdict(float)
    for c in cur:
        w = 2.0 ** (-len(c))
        for l in c:
            scores[l] += w
    best = max(scores, key=scores.get)
    v = abs(best)
    first = best > 0
    asg1 = dict(asg)
    asg1[v] = first
    res, mod = _dpll(cur, asg1, deadline)
    if res != "unsat":
        return res, mod
    asg2 = dict(asg)
    asg2[v] = not first
    return _dpll(cur, asg2, deadline)


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    orig = [tuple(c) for c in clauses]
    clean = []
    for c in orig:
        s = set(c)
        if not s:
            return "unsat", None
        if any(-l in s for l in s):
            continue
        clean.append(tuple(sorted(s)))
    if not clean:
        return "sat", list(range(1, nvars + 1))
    st, cur, asg = _up(clean, {})
    while st == "open":
        if time.perf_counter() > deadline:
            return "unknown", None
        is_u, units, bins = _gf2_rref(cur)
        if is_u:
            return "unsat", None
        if not units and not bins:
            break
        changed = False
        for u in units:
            v, val = abs(u), u > 0
            if v in asg:
                if asg[v] != val:
                    return "unsat", None
            else:
                asg[v] = val
                changed = True
        cur_set = set(cur)
        for b in bins:
            bt = tuple(sorted(b))
            if bt not in cur_set:
                cur.append(bt)
                cur_set.add(bt)
                changed = True
        if not changed:
            break
        st, cur, asg = _up(cur, asg)
    if st == "unsat":
        return "unsat", None
    if st == "sat":
        if _verify_model(orig, asg):
            return "sat", [v if asg.get(v, True) else -v for v in range(1, nvars + 1)]
        return "unknown", None
    if _am1_hall_unsat(cur) or _bridge_hall_unsat(cur) or _bit_block_hall_unsat(cur):
        return "unsat", None
    res, mod = _dpll(cur, asg, deadline)
    if res == "sat":
        if _verify_model(orig, mod):
            return "sat", [v if mod.get(v, True) else -v for v in range(1, nvars + 1)]
        return "unknown", None
    return res, None
