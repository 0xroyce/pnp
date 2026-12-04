import sys
import time
from collections import defaultdict

NAME = "a11_flp_lookahead"


class _Timeout(Exception):
    pass


def _gf2_rref(clauses, nvars):
    by_vars = defaultdict(list)
    for c in clauses:
        k = len(c)
        if 2 <= k <= 4:
            vs = tuple(sorted(abs(l) for l in c))
            if len(set(vs)) == k:
                by_vars[vs].append(c)
    eqs = []
    for vs, clist in by_vars.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(clist) < need:
            continue
        uniq = {tuple(sorted(c, key=abs)) for c in clist}
        if len(uniq) != need:
            continue
        parities = {sum(1 for l in c if l < 0) & 1 for c in uniq}
        if len(parities) != 1:
            continue
        p = next(iter(parities))
        rhs = 1 - p
        mask = 0
        for v in vs:
            mask |= (1 << v)
        eqs.append((mask << 1) | rhs)
    if not eqs:
        return True, []
    basis = {}
    for row in eqs:
        while row > 1:
            piv = row.bit_length() - 1
            if piv in basis:
                row ^= basis[piv]
            else:
                basis[piv] = row
                break
        if row == 1:
            return False, []
    # Back-substitute for unit equations
    pivs = sorted(basis.keys())
    for p in pivs:
        row = basis[p]
        for q in pivs:
            if q < p and (row >> q) & 1:
                row ^= basis[q]
        basis[p] = row
    units = []
    for p, row in basis.items():
        vmask = row >> 1
        if vmask and (vmask & (vmask - 1)) == 0:
            v = vmask.bit_length() - 1
            rhs = row & 1
            units.append(v if rhs == 1 else -v)
    return True, units


def _am1_hall_unsat(clauses):
    adj = defaultdict(set)
    alos = []
    for c in clauses:
        if len(c) == 2:
            a, b = -c[0], -c[1]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
        elif len(c) >= 3:
            alos.append(c)
    if not adj or not alos:
        return False
    # Greedy verified AM1 cliques
    nodes = sorted(adj.keys(), key=lambda x: len(adj[x]), reverse=True)
    covered = set()
    cliques = []
    lit_to_cliques = defaultdict(list)
    for u in nodes:
        if u in covered:
            continue
        clq = [u]
        cands = sorted(adj[u], key=lambda x: len(adj[x]), reverse=True)
        for w in cands:
            if all(w in adj[m] for m in clq):
                clq.append(w)
        if len(clq) >= 2:
            cid = len(cliques)
            cliques.append(set(clq))
            for m in clq:
                covered.add(m)
                lit_to_cliques[m].append(cid)
    if not cliques:
        return False
    # Select pairwise-disjoint ALO clauses whose literals are all covered by AM1 cliques
    alos.sort(key=len)
    used_lits = set()
    sel_edges = []
    for c in alos:
        if all((l in lit_to_cliques and l not in used_lits) for l in c):
            cids = set()
            for l in c:
                used_lits.add(l)
                cids.update(lit_to_cliques[l])
            sel_edges.append(list(cids))
    p = len(sel_edges)
    if p <= 1:
        return False
    # Max bipartite matching via DFS augmenting paths
    match_r = {}
    matched = 0
    for i in range(p):
        seen = set()
        stack = [(i, 0)]
        # Recursive DFS
        def dfs(u):
            for r in sel_edges[u]:
                if r in seen:
                    continue
                seen.add(r)
                if r not in match_r or dfs(match_r[r]):
                    match_r[r] = u
                    return True
            return False
        if dfs(i):
            matched += 1
    return matched < p


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + float(timeout_s)
    sys.setrecursionlimit(max(5000, nvars + 500))
    orig_clauses = clauses

    clean = []
    init_units = []
    for c in clauses:
        s = set(c)
        if not s:
            return ("unsat", None)
        if any(-l in s for l in s):
            continue
        if len(s) == 1:
            init_units.append(next(iter(s)))
        else:
            clean.append(list(s))

    ok_gf2, gf2_units = _gf2_rref(clean, nvars)
    if not ok_gf2:
        return ("unsat", None)
    init_units.extend(gf2_units)

    if _am1_hall_unsat(clean):
        return ("unsat", None)

    val = [0] * (nvars + 1)
    trail = []
    watches = defaultdict(list)
    occ = defaultdict(list)
    for cid, c in enumerate(clean):
        watches[c[0]].append(cid)
        watches[c[1]].append(cid)
        for l in c:
            occ[l].append(cid)

    def undo(mark):
        while len(trail) > mark:
            u = trail.pop()
            val[u if u > 0 else -u] = 0

    def assign(lit):
        v = lit if lit > 0 else -lit
        s = 1 if lit > 0 else -1
        cur = val[v]
        if cur == -s:
            return False
        if cur == 0:
            val[v] = s
            trail.append(lit)
        return True

    def propagate(q_idx):
        while q_idx < len(trail):
            lit = trail[q_idx]
            q_idx += 1
            fl = -lit
            wlist = watches[fl]
            i = 0
            while i < len(wlist):
                cid = wlist[i]
                c = clean[cid]
                if c[0] == fl:
                    c[0], c[1] = c[1], c[0]
                l0 = c[0]
                v0 = val[l0] if l0 > 0 else -val[-l0]
                if v0 == 1:
                    i += 1
                    continue
                found = False
                for j in range(2, len(c)):
                    lj = c[j]
                    vj = val[lj] if lj > 0 else -val[-lj]
                    if vj != -1:
                        c[1], c[j] = lj, fl
                        watches[lj].append(cid)
                        wlist[i] = wlist[-1]
                        wlist.pop()
                        found = True
                        break
                if found:
                    continue
                if v0 == -1:
                    return False
                val[l0 if l0 > 0 else -l0] = 1 if l0 > 0 else -1
                trail.append(l0)
                i += 1
        return True

    for u in init_units:
        if not assign(u):
            return ("unsat", None)
    if not propagate(0):
        return ("unsat", None)

    var_deg = [len(occ[v]) + len(occ[-v]) for v in range(nvars + 1)]
    nodes = [0]

    def probe_score(lit):
        pm = len(trail)
        assign(lit)
        if not propagate(pm):
            undo(pm)
            return None, None
        imp = trail[pm:]
        sc = float(len(imp))
        # Count newly created binary clauses for lookahead sharpness
        lim = min(len(imp), 6)
        for k in range(lim):
            u = imp[k]
            for cid in occ[-u]:
                c = clean[cid]
                unass = 0
                sat = False
                for l in c:
                    lv = val[l] if l > 0 else -val[-l]
                    if lv == 1:
                        sat = True
                        break
                    elif lv == 0:
                        unass += 1
                if not sat and unass == 2:
                    sc += 0.5
        imp_set = set(imp)
        undo(pm)
        return sc, imp_set

    def search():
        nodes[0] += 1
        if (nodes[0] & 15) == 0 and time.perf_counter() > deadline:
            raise _Timeout()
        node_mark = len(trail)
        while True:
            unass = [v for v in range(1, nvars + 1) if val[v] == 0]
            if not unass:
                return True
            if len(unass) > 36:
                unass.sort(key=lambda v: var_deg[v], reverse=True)
                cands = unass[:32]
            else:
                cands = unass

            forced_any = False
            best_v = cands[0]
            best_score = -1.0
            best_sign = 1

            for v in cands:
                if time.perf_counter() > deadline:
                    raise _Timeout()
                if val[v] != 0:
                    continue
                sp, imp_p = probe_score(v)
                if sp is None:
                    # v is a failed literal -> force -v
                    q = len(trail)
                    if not assign(-v) or not propagate(q):
                        undo(node_mark)
                        return False
                    forced_any = True
                    continue
                sn, imp_n = probe_score(-v)
                if sn is None:
                    # -v is a failed literal -> force v
                    q = len(trail)
                    if not assign(v) or not propagate(q):
                        undo(node_mark)
                        return False
                    forced_any = True
                    continue
                # Necessary assignments implied by both v and -v
                both = imp_p & imp_n
                if both:
                    q = len(trail)
                    for bl in both:
                        if not assign(bl):
                            undo(node_mark)
                            return False
                    if not propagate(q):
                        undo(node_mark)
                        return False
                    forced_any = True
                    continue
                sc = (sp + 1.0) * (sn + 1.0) + 0.1 * (sp + sn)
                if sc > best_score:
                    best_score = sc
                    best_v = v
                    best_sign = 1 if sp >= sn else -1

            if not forced_any:
                break

        if val[best_v] != 0:
            return search()

        b_mark = len(trail)
        assign(best_v if best_sign > 0 else -best_v)
        if propagate(b_mark) and search():
            return True
        undo(b_mark)

        assign(-best_v if best_sign > 0 else best_v)
        if propagate(b_mark) and search():
            return True
        undo(node_mark)
        return False

    try:
        sat = search()
    except _Timeout:
        return ("unknown", None)

    if not sat:
        return ("unsat", None)

    model = [v if val[v] >= 0 else -v for v in range(1, nvars + 1)]
    mset = set(model)
    for c in orig_clauses:
        if not any(l in mset for l in c):
            return ("unknown", None)
    return ("sat", model)
