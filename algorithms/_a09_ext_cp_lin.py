"""a09_ext_cp_lin: UP + GF(2) RREF + AM1 Hall + Bridge-Composed Hall + Bit-Block Hall + JW-DPLL."""
import time
from collections import defaultdict

NAME = "a09_ext_cp_lin"


def _max_matching(n_left, adj):
    match_r = {}
    for u in range(n_left):
        seen = set()
        def dfs(x):
            for y in adj[x]:
                if y in seen:
                    continue
                seen.add(y)
                if y not in match_r or dfs(match_r[y]):
                    match_r[y] = x
                    return True
            return False
        dfs(u)
    return len(match_r)


def _simplify(clauses, assign):
    out = []
    for cl in clauses:
        sat = False
        new_cl = []
        for l in cl:
            v = abs(l)
            if v in assign:
                if (l > 0) == assign[v]:
                    sat = True
                    break
            else:
                new_cl.append(l)
        if not sat:
            if not new_cl:
                return None
            out.append(new_cl)
    return out


def _unit_prop(clauses, assign):
    cur = clauses
    while True:
        cur = _simplify(cur, assign)
        if cur is None:
            return None
        units = [cl[0] for cl in cur if len(cl) == 1]
        if not units:
            return cur
        for u in units:
            v, val = abs(u), u > 0
            if v in assign:
                if assign[v] != val:
                    return None
            else:
                assign[v] = val


def _extract_xors(clauses):
    by_vars = defaultdict(set)
    for cl in clauses:
        k = len(cl)
        if 2 <= k <= 4:
            vs = tuple(sorted(abs(l) for l in cl))
            if len(set(vs)) == k:
                mask = 0
                for i, v in enumerate(vs):
                    if -v in cl:
                        mask |= (1 << i)
                by_vars[vs].add(mask)
    xors = []
    for vs, masks in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(masks) < need:
            continue
        even = {m for m in range(1 << k) if bin(m).count("1") % 2 == 0}
        odd = {m for m in range(1 << k) if bin(m).count("1") % 2 == 1}
        if even.issubset(masks):
            xors.append((vs, 1))
        if odd.issubset(masks):
            xors.append((vs, 0))
    return xors


def _gf2_rref(xors, assign):
    if not xors:
        return True, False
    basis = {}
    for vs, rhs in xors:
        row = 0
        r = rhs
        for v in vs:
            if v in assign:
                r ^= int(assign[v])
            else:
                row |= (1 << v)
        while row:
            piv = row.bit_length() - 1
            if piv in basis:
                brow, br = basis[piv]
                row ^= brow
                r ^= br
            else:
                basis[piv] = (row, r)
                break
        if row == 0 and r == 1:
            return False, False
    # Back-substitute for unit propagation
    pivs = sorted(basis.keys())
    for p in pivs:
        row, r = basis[p]
        rem = row ^ (1 << p)
        while rem:
            q = rem.bit_length() - 1
            rem ^= (1 << q)
            if q in basis:
                brow, br = basis[q]
                row ^= brow
                r ^= br
        basis[p] = (row, r)
    changed = False
    for p, (row, r) in basis.items():
        if row == (1 << p):
            val = bool(r)
            if p in assign:
                if assign[p] != val:
                    return False, False
            else:
                assign[p] = val
                changed = True
    return True, changed


def _am1_hall_unsat(clauses, deadline):
    bin_adj = defaultdict(set)
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl
            bin_adj[-a].add(-b)
            bin_adj[-b].add(-a)
    if not bin_adj:
        return False
    lits = sorted(bin_adj.keys(), key=lambda x: -len(bin_adj[x]))
    cliques = []
    lit_to_clq = defaultdict(list)
    used = set()
    for l in lits:
        if time.perf_counter() > deadline:
            return False
        if l in used:
            continue
        c = [l]
        cands = sorted(bin_adj[l], key=lambda x: -len(bin_adj[x]))
        for w in cands:
            if all(w in bin_adj[x] for x in c):
                c.append(w)
        if len(c) >= 2:
            cid = len(cliques)
            cliques.append(c)
            for x in c:
                used.add(x)
                lit_to_clq[x].append(cid)
    if not cliques:
        return False
    alo = [cl for cl in clauses if len(cl) >= 2 and all(l in lit_to_clq for l in cl)]
    if len(alo) <= 1:
        return False
    # Greedy unique clique per literal (pick first clique containing it)
    adj = []
    for cl in alo:
        adj.append(list({lit_to_clq[l][0] for l in cl}))
    return _max_matching(len(alo), adj) < len(alo)


def _bridge_composed_unsat(clauses, deadline):
    pos_pairs = defaultdict(list)
    bin_mutex = set()
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl
            bin_mutex.add((-a, -b))
            bin_mutex.add((-b, -a))
        elif len(cl) == 3:
            a, b, c = cl
            pos_pairs[c].append((-a, -b))
            pos_pairs[b].append((-a, -c))
            pos_pairs[a].append((-b, -c))
    if not pos_pairs:
        return False
    bridges = []
    seen_v = set()
    for e in list(pos_pairs.keys()):
        v = abs(e)
        if v in seen_v:
            continue
        seen_v.add(v)
        p_pos = pos_pairs.get(v)
        p_neg = pos_pairs.get(-v)
        if not p_pos or not p_neg or len(p_pos) < 2 or len(p_neg) < 2:
            continue
        deg_pos = defaultdict(int)
        for x, y in p_pos:
            deg_pos[x] += 1
            deg_pos[y] += 1
        deg_neg = defaultdict(int)
        for x, y in p_neg:
            deg_neg[x] += 1
            deg_neg[y] += 1
        mp, mn = max(deg_pos.values()), max(deg_neg.values())
        if mn == 1 and mp >= 2:
            bridges.append((v, -v))
        elif mp == 1 and mn >= 2:
            bridges.append((-v, v))
    if len(bridges) < 3:
        return False
    col_adj = defaultdict(set)
    clq_lits = set()
    for e_clq, e_col in bridges:
        for x, y in pos_pairs[e_col]:
            col_adj[x].add(y)
            col_adj[y].add(x)
        for x, y in pos_pairs[e_clq]:
            clq_lits.add(x)
            clq_lits.add(y)
    # Connected components of col_adj -> color classes
    color = {}
    n_colors = 0
    for u in col_adj:
        if u in color:
            continue
        stack = [u]
        color[u] = n_colors
        while stack:
            x = stack.pop()
            for y in col_adj[x]:
                if y not in color:
                    color[y] = n_colors
                    stack.append(y)
        n_colors += 1
    if n_colors == 0:
        return False
    col_clauses = [cl for cl in clauses if len(cl) >= 2 and all(l in color for l in cl)]
    if len(col_clauses) < 3:
        return False
    lit_to_cu = defaultdict(list)
    for idx, cl in enumerate(col_clauses):
        for l in cl:
            lit_to_cu[l].append(idx)
    # Map each bridge to the pair of coloring clauses it connects
    bridge_uv = {}
    q_cands = defaultdict(list)
    for e_clq, e_col in bridges:
        us = set()
        for x, y in pos_pairs[e_col]:
            if len(lit_to_cu[x]) == 1 and len(lit_to_cu[y]) == 1:
                us.add(lit_to_cu[x][0])
                us.add(lit_to_cu[y][0])
        if len(us) == 2:
            bridge_uv[e_clq] = us
            qls = set()
            for x, y in pos_pairs[e_clq]:
                qls.add(x)
                qls.add(y)
            for q in qls:
                q_cands[q].append(us)
    item = {}
    for q, sets in q_cands.items():
        if len(sets) >= 2:
            inter = set.intersection(*sets)
            if len(inter) == 1:
                item[q] = next(iter(inter))
    q_clauses = [cl for cl in clauses if len(cl) >= 2 and all(l in item for l in cl)]
    if len(q_clauses) <= n_colors:
        return False
    # Fast bridge-pair lookup for exact soundness verification
    clq_pair_to_e = defaultdict(set)
    col_pair_to_e = defaultdict(set)
    for e_clq, e_col in bridges:
        for x, y in pos_pairs[e_clq]:
            clq_pair_to_e[(x, y)].add(e_clq)
            clq_pair_to_e[(y, x)].add(e_clq)
        for x, y in pos_pairs[e_col]:
            col_pair_to_e[(x, y)].add(e_clq)
            col_pair_to_e[(y, x)].add(e_clq)
    cu_by_col = [defaultdict(list) for _ in range(len(col_clauses))]
    for idx, cl in enumerate(col_clauses):
        for c in cl:
            cu_by_col[idx][color[c]].append(c)
    k = len(q_clauses)
    for i in range(k):
        if time.perf_counter() > deadline:
            return False
        for j in range(i + 1, k):
            for q1 in q_clauses[i]:
                u1 = item[q1]
                for q2 in q_clauses[j]:
                    if q1 == -q2 or (q1, q2) in bin_mutex:
                        continue
                    u2 = item[q2]
                    es = clq_pair_to_e.get((q1, q2))
                    for r in range(n_colors):
                        cs1 = cu_by_col[u1].get(r)
                        cs2 = cu_by_col[u2].get(r)
                        if not cs1 or not cs2:
                            continue
                        for c1 in cs1:
                            for c2 in cs2:
                                if c1 == -c2 or (c1, c2) in bin_mutex:
                                    continue
                                ces = col_pair_to_e.get((c1, c2))
                                if not es or not ces or es.isdisjoint(ces):
                                    return False
    return True


def _bit_block_unsat(clauses, xors, deadline):
    # Method 1: repeated clause variable-sets of even size 2b (2<=b<=6)
    vset_counts = defaultdict(int)
    for cl in clauses:
        k = len(cl)
        if 4 <= k <= 12 and k % 2 == 0:
            vs = frozenset(abs(l) for l in cl)
            if len(vs) == k:
                vset_counts[vs] += 1
    pair_sets_by_b = defaultdict(list)
    for vs, cnt in vset_counts.items():
        if cnt >= 2:
            pair_sets_by_b[len(vs) // 2].append(vs)
    # Method 2: 3-XOR defined difference clauses
    xor3_by_var = defaultdict(list)
    for vs, rhs in xors:
        if len(vs) == 3:
            for v in vs:
                xor3_by_var[v].append((vs, rhs))
    xor_defs = {}
    for v, lst in xor3_by_var.items():
        if len(lst) == 1:
            vs, rhs = lst[0]
            others = [u for u in vs if u != v]
            xor_defs[v] = (others[0], others[1], rhs)
    virt_clauses = []
    for cl in clauses:
        b = len(cl)
        if 2 <= b <= 6 and all(abs(l) in xor_defs for l in cl):
            pairs = []
            vset = set()
            ok = True
            for l in cl:
                x, y, rhs = xor_defs[abs(l)]
                if x in vset or y in vset:
                    ok = False
                    break
                vset.add(x)
                vset.add(y)
                # l == 0 iff x ^ y == (rhs ^ (1 if l < 0 else 0))
                pairs.append((x, y, rhs ^ (1 if l < 0 else 0)))
            if ok:
                fvs = frozenset(vset)
                pair_sets_by_b[b].append(fvs)
                virt_clauses.append((fvs, pairs))
    for b in sorted(pair_sets_by_b.keys()):
        if time.perf_counter() > deadline:
            return False
        sets = list(set(pair_sets_by_b[b]))
        if len(sets) < 3:
            continue
        cand_blocks = set()
        for i in range(len(sets)):
            si = sets[i]
            for j in range(i + 1, len(sets)):
                inter = si & sets[j]
                if len(inter) == b:
                    cand_blocks.add(inter)
        blocks = []
        used_v = set()
        for blk in sorted(cand_blocks, key=lambda s: sorted(s)):
            if used_v.isdisjoint(blk):
                blocks.append(tuple(sorted(blk)))
                used_v.update(blk)
        p = len(blocks)
        if p < 3:
            continue
        var_to_blk = {}
        for bi, blk in enumerate(blocks):
            for pos, v in enumerate(blk):
                var_to_blk[v] = (bi, pos)
        doms = [set(range(1 << b)) for _ in range(p)]
        pair_clauses = defaultdict(list)
        for cl in clauses:
            if not all(abs(l) in var_to_blk for l in cl):
                continue
            bset = {var_to_blk[abs(l)][0] for l in cl}
            if len(bset) == 1:
                bi = next(iter(bset))
                fmask = 0
                fval = 0
                for l in cl:
                    _, pos = var_to_blk[abs(l)]
                    fmask |= (1 << pos)
                    if l < 0:
                        fval |= (1 << pos)
                doms[bi] = {m for m in doms[bi] if (m & fmask) != fval}
                if not doms[bi]:
                    return True
            elif len(bset) == 2:
                b1, b2 = sorted(bset)
                pair_clauses[(b1, b2)].append(cl)
        adj = defaultdict(set)
        for (b1, b2), cls in pair_clauses.items():
            if time.perf_counter() > deadline:
                return False
            for cl in cls:
                m1 = v1 = m2 = v2 = 0
                for l in cl:
                    bi, pos = var_to_blk[abs(l)]
                    if bi == b1:
                        m1 |= (1 << pos)
                        if l < 0:
                            v1 |= (1 << pos)
                    else:
                        m2 |= (1 << pos)
                        if l < 0:
                            v2 |= (1 << pos)
                bad1 = [x for x in doms[b1] if (x & m1) == v1]
                bad2 = [y for y in doms[b2] if (y & m2) == v2]
                for x in bad1:
                    for y in bad2:
                        adj[(b1, x)].add((b2, y))
                        adj[(b2, y)].add((b1, x))
        for fvs, pairs in virt_clauses:
            if not all(v in var_to_blk for v in fvs):
                continue
            bset = {var_to_blk[v][0] for v in fvs}
            if len(bset) != 2:
                continue
            b1, b2 = sorted(bset)
            aligned = []
            ok = True
            for x, y, eqp in pairs:
                bx, px = var_to_blk[x]
                by, py = var_to_blk[y]
                if bx == b1 and by == b2:
                    aligned.append((px, py, eqp))
                elif bx == b2 and by == b1:
                    aligned.append((py, px, eqp))
                else:
                    ok = False
                    break
            if not ok or len(aligned) != b:
                continue
            for m1 in doms[b1]:
                m2 = 0
                for px, py, eqp in aligned:
                    if (((m1 >> px) & 1) ^ eqp):
                        m2 |= (1 << py)
                if m2 in doms[b2]:
                    adj[(b1, m1)].add((b2, m2))
                    adj[(b2, m2)].add((b1, m1))
        # Partition conflict graph into verified cliques
        nodes = [(bi, m) for bi in range(p) for m in doms[bi]]
        seen = set()
        cliques = []
        for u in nodes:
            if u in seen:
                continue
            comp = []
            stack = [u]
            seen.add(u)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            # Check if comp is a verified clique across distinct blocks
            is_clq = True
            for i in range(len(comp)):
                bi = comp[i][0]
                ai = adj[comp[i]]
                for j in range(i + 1, len(comp)):
                    if comp[j][0] != bi and comp[j] not in ai:
                        is_clq = False
                        break
                if not is_clq:
                    break
            if is_clq:
                cliques.append(comp)
            else:
                sub = []
                for x in comp:
                    placed = False
                    for sc in sub:
                        if all(y[0] == x[0] or y in adj[x] for y in sc):
                            sc.append(x)
                            placed = True
                            break
                    if not placed:
                        sub.append([x])
                cliques.extend(sub)
        if len(cliques) < p:
            return True
        b_adj = [[] for _ in range(p)]
        for cid, comp in enumerate(cliques):
            for bi, _ in comp:
                b_adj[bi].append(cid)
        if _max_matching(p, b_adj) < p:
            return True
    return False


def _dpll(clauses, assign, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    cur = _unit_prop(clauses, assign)
    if cur is None:
        return "unsat", None
    if not cur:
        return "sat", assign
    scores = defaultdict(float)
    for cl in cur:
        w = 2.0 ** (-len(cl))
        for l in cl:
            scores[l] += w
    lit = max(scores.items(), key=lambda kv: kv[1])[0]
    v, val = abs(lit), lit > 0
    a1 = dict(assign)
    a1[v] = val
    st, mod = _dpll(cur, a1, deadline)
    if st != "unsat":
        return st, mod
    a2 = dict(assign)
    a2[v] = not val
    return _dpll(cur, a2, deadline)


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
    cur = _unit_prop(clean, assign)
    if cur is None:
        return "unsat", None
    if not cur:
        return "sat", [assign.get(v, False) for v in range(1, nvars + 1)]
    xors = _extract_xors(cur)
    ok, changed = _gf2_rref(xors, assign)
    if not ok:
        return "unsat", None
    if changed:
        cur = _unit_prop(cur, assign)
        if cur is None:
            return "unsat", None
        if not cur:
            return "sat", [assign.get(v, False) for v in range(1, nvars + 1)]
    if _am1_hall_unsat(cur, deadline):
        return "unsat", None
    if _bridge_composed_unsat(cur, deadline):
        return "unsat", None
    if _bit_block_unsat(cur, xors, deadline):
        return "unsat", None
    st, mod = _dpll(cur, assign, deadline)
    if st == "sat":
        return "sat", [mod.get(v, False) for v in range(1, nvars + 1)]
    return st, None
