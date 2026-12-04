"""Unified non-resolution solver: GF(2) RREF + F_3 ternary nullspace RREF + AM1/AM2 capacitated Hall + JW-DPLL."""
import time
from collections import defaultdict, deque

NAME = "a08_unified_lin_cp"


def _verify_model(orig_clauses, model, nvars):
    if model is None or len(model) != nvars:
        return False
    true_lits = set(model)
    for cl in orig_clauses:
        if not any(l in true_lits for l in cl):
            return False
    return True


def _bcp(clauses, assign):
    """Iterative unit propagation. Returns (new_clauses, assign) or (None, None) on conflict."""
    cur = []
    units = deque()
    for cl in clauses:
        sat = False
        rem = []
        for l in cl:
            v = abs(l)
            if v in assign:
                if (l > 0) == assign[v]:
                    sat = True
                    break
            else:
                rem.append(l)
        if sat:
            continue
        if not rem:
            return None, None
        if len(rem) == 1:
            units.append(rem[0])
        else:
            cur.append(rem)

    while units:
        lit = units.popleft()
        v = abs(lit)
        val = lit > 0
        if v in assign:
            if assign[v] != val:
                return None, None
            continue
        assign[v] = val
        nxt = []
        for cl in cur:
            sat = False
            rem = []
            for l in cl:
                if l == lit:
                    sat = True
                    break
                if l == -lit:
                    continue
                rem.append(l)
            if sat:
                continue
            if not rem:
                return None, None
            if len(rem) == 1:
                units.append(rem[0])
            else:
                nxt.append(rem)
        cur = nxt
    return cur, assign


def _gf2_rref(clauses, assign, orig_clauses, nvars, deadline):
    """Extract exact GF(2) parity blocks (len 1..4), run RREF, return (status, units_or_model)."""
    groups = defaultdict(set)
    for cl in clauses:
        k = len(cl)
        if 1 <= k <= 4:
            vs = tuple(sorted(abs(l) for l in cl))
            if len(vs) == k:
                neg_mask = 0
                neg_cnt = 0
                for l in cl:
                    if l < 0:
                        neg_cnt += 1
                        neg_mask |= 1 << vs.index(abs(l))
                groups[(vs, neg_cnt & 1)].add(neg_mask)

    eqs = []
    for (vs, par), masks in groups.items():
        if len(masks) == (1 << (len(vs) - 1)):
            m = 0
            for v in vs:
                m |= 1 << v
            eqs.append((m, 1 ^ par))

    if not eqs:
        return "none", []

    basis = {}
    for m, rhs in eqs:
        if time.perf_counter() > deadline:
            return "timeout", []
        while m:
            piv = m.bit_length() - 1
            if piv in basis:
                bm, br = basis[piv]
                m ^= bm
                rhs ^= br
            else:
                # Back-eliminate existing basis rows
                for p in list(basis.keys()):
                    bm, br = basis[p]
                    if (bm >> piv) & 1:
                        basis[p] = (bm ^ m, br ^ rhs)
                basis[piv] = (m, rhs)
                break
        else:
            if rhs:
                return "unsat", []

    units = []
    for piv, (m, rhs) in basis.items():
        if m == (1 << piv):
            units.append(piv if rhs else -piv)

    # Quick SAT check from RREF if many variables are covered
    if len(basis) >= 2:
        cand = dict(assign)
        for piv in sorted(basis.keys()):
            m, rhs = basis[piv]
            other = m ^ (1 << piv)
            val = rhs
            while other:
                b = other & -other
                v = b.bit_length() - 1
                other ^= b
                if cand.get(v, False):
                    val ^= 1
            cand[piv] = bool(val)
        model = [v if cand.get(v, False) else -v for v in range(1, nvars + 1)]
        if _verify_model(orig_clauses, model, nvars):
            return "sat", model

    return "ok", units


def _f3_nullspace(allowed, d):
    """Return list of (coeffs, rhs) over F_3 satisfied by all tuples in allowed."""
    p0 = allowed[0]
    rows = []
    for p in allowed[1:]:
        row = [(p[i] - p0[i]) % 3 for i in range(d)]
        if any(row):
            rows.append(row)

    pivots = []
    r = 0
    nrows = len(rows)
    for c in range(d):
        piv_row = -1
        for i in range(r, nrows):
            if rows[i][c] != 0:
                piv_row = i
                break
        if piv_row == -1:
            continue
        if piv_row != r:
            rows[r], rows[piv_row] = rows[piv_row], rows[r]
        if rows[r][c] == 2:
            rows[r] = [(x * 2) % 3 for x in rows[r]]
        for i in range(nrows):
            if i != r and rows[i][c] != 0:
                f = rows[i][c]
                rows[i] = [(rows[i][k] - f * rows[r][k]) % 3 for k in range(d)]
        pivots.append((r, c))
        r += 1
        if r == nrows:
            break

    if len(pivots) == d:
        return []
    piv_cols = {c for _, c in pivots}
    free_cols = [c for c in range(d) if c not in piv_cols]
    eqs = []
    for fc in free_cols:
        vec = [0] * d
        vec[fc] = 1
        for row_idx, pcol in pivots:
            vec[pcol] = (-rows[row_idx][fc]) % 3
        rhs = 0
        for i in range(d):
            rhs = (rhs + vec[i] * p0[i]) % 3
        eqs.append((vec, rhs))
    return eqs


def _f3_rref(clauses, assign, orig_clauses, nvars, deadline):
    """Extract 1-hot and isolated 2-bit ternary domains, infer F_3 linear eqs via nullspace, run RREF."""
    bin_set = set()
    bin_deg = defaultdict(int)
    bin_clauses = []
    tri_clauses = []
    for cl in clauses:
        k = len(cl)
        if k == 2:
            a, b = cl[0], cl[1]
            pair = (a, b) if a < b else (b, a)
            if pair not in bin_set:
                bin_set.add(pair)
                bin_clauses.append(pair)
                bin_deg[abs(a)] += 1
                bin_deg[abs(b)] += 1
        elif k == 3:
            tri_clauses.append(cl)

    var_to_t = {}
    # t_defs[t] = dict {var: (bool_at_0, bool_at_1, bool_at_2)}
    t_defs = []
    dom_clauses = set()

    # 1. Detect 1-hot ternary domains: ALO (l0, l1, l2) + all 3 AMO (-li, -lj)
    for cl in tri_clauses:
        l0, l1, l2 = cl[0], cl[1], cl[2]
        v0, v1, v2 = abs(l0), abs(l1), abs(l2)
        if v0 in var_to_t or v1 in var_to_t or v2 in var_to_t:
            continue
        p01 = (-l0, -l1) if -l0 < -l1 else (-l1, -l0)
        p02 = (-l0, -l2) if -l0 < -l2 else (-l2, -l0)
        p12 = (-l1, -l2) if -l1 < -l2 else (-l2, -l1)
        if p01 in bin_set and p02 in bin_set and p12 in bin_set:
            t = len(t_defs)
            var_to_t[v0] = t
            var_to_t[v1] = t
            var_to_t[v2] = t
            t_defs.append({
                v0: (l0 > 0, l0 < 0, l0 < 0),
                v1: (l1 < 0, l1 > 0, l1 < 0),
                v2: (l2 < 0, l2 < 0, l2 > 0),
            })
            dom_clauses.add(tuple(sorted(cl)))
            dom_clauses.add(p01)
            dom_clauses.add(p02)
            dom_clauses.add(p12)

    # 2. Detect isolated 2-bit ternary domains: (a, b) where both vars have bin_deg == 1
    for a, b in bin_clauses:
        va, vb = abs(a), abs(b)
        if va in var_to_t or vb in var_to_t:
            continue
        if bin_deg[va] == 1 and bin_deg[vb] == 1:
            t = len(t_defs)
            var_to_t[va] = t
            var_to_t[vb] = t
            # Forbids (a=False, b=False); states: 0=(T,T), 1=(T,F), 2=(F,T)
            t_defs.append({
                va: (a > 0, a > 0, a < 0),
                vb: (b > 0, b < 0, b > 0),
            })
            dom_clauses.add((a, b))

    if not t_defs:
        return "none", []

    # Group remaining clauses by touched ternary variables
    groups = defaultdict(list)
    for cl in clauses:
        if len(cl) <= 3 and tuple(sorted(cl)) in dom_clauses:
            continue
        ts = set()
        ok = True
        for l in cl:
            v = abs(l)
            if v not in var_to_t:
                ok = False
                break
            ts.add(var_to_t[v])
        if ok and 1 <= len(ts) <= 5:
            groups[tuple(sorted(ts))].append(cl)

    if not groups:
        return "none", []

    # Extract implied F_3 linear equations per group
    f3_eqs = []
    for key, gclauses in groups.items():
        if time.perf_counter() > deadline:
            return "timeout", []
        d = len(key)
        if d >= 2 and len(gclauses) < 2:
            continue
        # Precompile clauses as list of (pos_in_key, var, is_pos)
        pos_map = {t: i for i, t in enumerate(key)}
        comp = []
        for cl in gclauses:
            comp.append([(pos_map[var_to_t[abs(l)]], abs(l), l > 0) for l in cl])

        # Enumerate 3^d assignments
        allowed = []
        total = 3 ** d
        for idx in range(total):
            vals = [0] * d
            x = idx
            for i in range(d - 1, -1, -1):
                vals[i] = x % 3
                x //= 3
            sat_all = True
            for c_lits in comp:
                c_sat = False
                for pos, v, is_pos in c_lits:
                    b = t_defs[key[pos]][v][vals[pos]]
                    if b == is_pos:
                        c_sat = True
                        break
                if not c_sat:
                    sat_all = False
                    break
            if sat_all:
                allowed.append(tuple(vals))

        if not allowed:
            return "unsat", []
        if len(allowed) == total:
            continue
        for vec, rhs in _f3_nullspace(allowed, d):
            row = {key[i]: vec[i] for i in range(d) if vec[i] != 0}
            if row:
                f3_eqs.append((row, rhs))

    if not f3_eqs:
        return "none", []

    # Global sparse F_3 Gaussian elimination
    basis = {}  # piv_t -> (dict {t: coeff}, rhs)
    for row, rhs in f3_eqs:
        if time.perf_counter() > deadline:
            return "timeout", []
        row = dict(row)
        while row:
            piv = min(row.keys())
            c = row[piv]
            if c == 2:
                for k in row:
                    row[k] = (row[k] * 2) % 3
                rhs = (rhs * 2) % 3
            if piv in basis:
                brow, brhs = basis[piv]
                for k, bc in brow.items():
                    nv = (row.get(k, 0) - bc) % 3
                    if nv:
                        row[k] = nv
                    elif k in row:
                        del row[k]
                rhs = (rhs - brhs) % 3
            else:
                # Back-eliminate existing basis rows
                for p in list(basis.keys()):
                    brow, brhs = basis[p]
                    if piv in brow:
                        f = brow[piv]
                        nbrow = dict(brow)
                        for k, rc in row.items():
                            nv = (nbrow.get(k, 0) - f * rc) % 3
                            if nv:
                                nbrow[k] = nv
                            elif k in nbrow:
                                del nbrow[k]
                        basis[p] = (nbrow, (brhs - f * rhs) % 3)
                basis[piv] = (row, rhs)
                break
        else:
            if rhs != 0:
                return "unsat", []

    # Extract forced boolean units
    units = []
    for piv, (row, rhs) in basis.items():
        if len(row) == 1:
            for v, bvals in t_defs[piv].items():
                units.append(v if bvals[rhs] else -v)

    # Try constructing a SAT model directly from F_3 RREF
    for default_free in (0, 1, 2):
        t_val = {}
        for t in range(len(t_defs)):
            if t not in basis:
                t_val[t] = default_free
        for piv in sorted(basis.keys(), reverse=True):
            row, rhs = basis[piv]
            s = rhs
            for k, c in row.items():
                if k != piv:
                    s = (s - c * t_val.get(k, default_free)) % 3
            t_val[piv] = s
        cand = dict(assign)
        for t, val in t_val.items():
            for v, bvals in t_defs[t].items():
                cand[v] = bvals[val]
        model = [v if cand.get(v, False) else -v for v in range(1, nvars + 1)]
        if _verify_model(orig_clauses, model, nvars):
            return "sat", model

    return "ok", units


def _edmonds_karp(n_nodes, adj, cap, s, t, deadline):
    flow = 0
    while True:
        if time.perf_counter() > deadline:
            return -1
        parent = [-1] * n_nodes
        parent[s] = s
        q = deque([s])
        while q and parent[t] == -1:
            u = q.popleft()
            for v in adj[u]:
                if parent[v] == -1 and cap[(u, v)] > 0:
                    parent[v] = u
                    if v == t:
                        break
                    q.append(v)
        if parent[t] == -1:
            break
        aug = 10**9
        cur = t
        while cur != s:
            p = parent[cur]
            c = cap[(p, cur)]
            if c < aug:
                aug = c
            cur = p
        cur = t
        while cur != s:
            p = parent[cur]
            cap[(p, cur)] -= aug
            cap[(cur, p)] += aug
            cur = p
        flow += aug
    return flow


def _card_hall_check(clauses, deadline):
    """Extract AM1 cliques and AM2 3-uniform hypercliques; run capacitated max-flow Hall UNSAT check."""
    # 1. AM1 graph from 2-clauses: (a, b) => (-a) + (-b) <= 1
    adj1 = defaultdict(set)
    # 2. AM2 hypergraph from 3-clauses: (a, b, c) => (-a) + (-b) + (-c) <= 2
    adj2 = defaultdict(set)
    for cl in clauses:
        k = len(cl)
        if k == 2:
            u, v = -cl[0], -cl[1]
            if u != v:
                adj1[u].add(v)
                adj1[v].add(u)
        elif k == 3:
            a, b, c = -cl[0], -cl[1], -cl[2]
            if a != b and b != c and a != c:
                u, v, w = sorted((a, b, c))
                adj2[(u, v)].add(w)
                adj2[(u, w)].add(v)
                adj2[(v, w)].add(u)

    caps = []  # list of (frozenset_of_lits, capacity_k)

    # Extract maximal AM1 cliques (size >= 2)
    if adj1:
        used_e1 = set()
        nodes1 = sorted(adj1.keys(), key=lambda x: len(adj1[x]), reverse=True)
        for u in nodes1:
            if time.perf_counter() > deadline:
                return "timeout"
            for v in adj1[u]:
                e = (u, v) if u < v else (v, u)
                if e in used_e1:
                    continue
                clique = [u, v]
                cand = adj1[u] & adj1[v]
                while cand:
                    w = max(cand, key=lambda x: len(adj1[x] & cand))
                    clique.append(w)
                    cand = cand & adj1[w]
                if len(clique) >= 2:
                    caps.append((frozenset(clique), 1))
                    for i in range(len(clique)):
                        a = clique[i]
                        for j in range(i + 1, len(clique)):
                            b = clique[j]
                            used_e1.add((a, b) if a < b else (b, a))

    # Extract maximal AM2 3-uniform hypercliques (size >= 4)
    if adj2:
        seed_pairs = [p for p, ws in adj2.items() if len(ws) >= 2]
        seed_pairs.sort(key=lambda p: len(adj2[p]), reverse=True)
        used_t = set()
        for u, v in seed_pairs:
            if time.perf_counter() > deadline:
                return "timeout"
            ws = adj2[(u, v)]
            has_new = False
            for w in ws:
                tri = tuple(sorted((u, v, w)))
                if tri not in used_t:
                    has_new = True
                    break
            if not has_new:
                continue
            clique = [u, v]
            cand = set(ws)
            while cand:
                if len(cand) <= 32:
                    w = max(cand, key=lambda x: len(adj2.get((u, x) if u < x else (x, u), ()) & cand))
                else:
                    w = next(iter(cand))
                new_cand = cand
                for x in clique:
                    pair = (x, w) if x < w else (w, x)
                    nbrs = adj2.get(pair)
                    if not nbrs:
                        new_cand = set()
                        break
                    new_cand = new_cand & nbrs
                clique.append(w)
                cand = new_cand
            if len(clique) >= 4:
                caps.append((frozenset(clique), 2))
                m = len(clique)
                if m <= 50:
                    for i in range(m):
                        a = clique[i]
                        for j in range(i + 1, m):
                            b = clique[j]
                            for r in range(j + 1, m):
                                c = clique[r]
                                used_t.add(tuple(sorted((a, b, c))))

    if not caps:
        return "ok"

    # Map each literal to its tightest capacity constraint (max |S_j| / k_j)
    lit_best = {}
    for idx, (S, k) in enumerate(caps):
        score = len(S) / k
        for l in S:
            prev = lit_best.get(l)
            if prev is None or score > prev[0]:
                lit_best[l] = (score, idx)

    # Collect covered ALO clauses
    covered = []
    for cl in clauses:
        if len(cl) < 2:
            continue
        n_set = set()
        ok = True
        for l in cl:
            info = lit_best.get(l)
            if info is None:
                ok = False
                break
            n_set.add(info[1])
        if ok:
            covered.append((cl, n_set))

    if len(covered) < 2:
        return "ok"

    # Greedily select pairwise-disjoint covered ALO clauses
    covered.sort(key=lambda item: (len(item[1]), len(item[0])))
    chosen = []
    used_lits = set()
    for cl, n_set in covered:
        if any(l in used_lits for l in cl):
            continue
        chosen.append((cl, n_set))
        used_lits.update(cl)

    if len(chosen) < 2:
        return "ok"

    # Build capacitated bipartite flow network
    used_caps = sorted({j for _, ns in chosen for j in ns})
    cap_remap = {j: idx for idx, j in enumerate(used_caps)}
    n_left = len(chosen)
    n_right = len(used_caps)
    s = 0
    t = 1 + n_left + n_right
    n_nodes = t + 1
    adj = [[] for _ in range(n_nodes)]
    cap = defaultdict(int)
    INF = n_left + 1

    for i, (_, ns) in enumerate(chosen):
        u = 1 + i
        adj[s].append(u)
        adj[u].append(s)
        cap[(s, u)] = 1
        for j in ns:
            v = 1 + n_left + cap_remap[j]
            adj[u].append(v)
            adj[v].append(u)
            cap[(u, v)] = INF

    for j, orig_j in enumerate(used_caps):
        v = 1 + n_left + j
        adj[v].append(t)
        adj[t].append(v)
        cap[(v, t)] = caps[orig_j][1]

    flow = _edmonds_karp(n_nodes, adj, cap, s, t, deadline)
    if flow == -1:
        return "timeout"
    if flow < n_left:
        return "unsat"
    return "ok"


def _jw_dpll(clauses, assign, nvars, deadline):
    if time.perf_counter() > deadline:
        return "unknown", None
    cur, assign = _bcp(clauses, dict(assign))
    if cur is None:
        return "unsat", None
    if not cur:
        return "sat", assign

    # Jeroslow-Wang literal selection
    scores = defaultdict(float)
    for cl in cur:
        w = 2.0 ** (-len(cl))
        for l in cl:
            scores[l] += w
    best_lit = max(scores.items(), key=lambda kv: kv[1])[0]

    for branch in (best_lit, -best_lit):
        na = dict(assign)
        na[abs(branch)] = branch > 0
        st, res = _jw_dpll(cur, na, nvars, deadline)
        if st == "sat":
            return "sat", res
        if st == "unknown":
            return "unknown", None
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    orig_clauses = [list(cl) for cl in clauses]

    # Clean tautologies & duplicates
    clean = []
    for cl in orig_clauses:
        s = set(cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return "unsat", None
        clean.append(list(s))

    if not clean:
        return "sat", list(range(1, nvars + 1))

    assign = {}
    cur, assign = _bcp(clean, assign)
    if cur is None:
        return "unsat", None
    if not cur:
        model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
        if _verify_model(orig_clauses, model, nvars):
            return "sat", model
        return "unknown", None

    # Iterative algebraic + cutting-planes preprocessing
    for _ in range(4):
        if time.perf_counter() > deadline:
            return "unknown", None
        progressed = False

        # 1. GF(2) RREF
        st, res = _gf2_rref(cur, assign, orig_clauses, nvars, deadline)
        if st == "unsat":
            return "unsat", None
        if st == "sat":
            return "sat", res
        if st == "timeout":
            return "unknown", None
        if res:
            cur = cur + [[u] for u in res]
            cur, assign = _bcp(cur, assign)
            if cur is None:
                return "unsat", None
            if not cur:
                model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
                if _verify_model(orig_clauses, model, nvars):
                    return "sat", model
                return "unknown", None
            progressed = True

        # 2. F_3 ternary domain + nullspace RREF
        st, res = _f3_rref(cur, assign, orig_clauses, nvars, deadline)
        if st == "unsat":
            return "unsat", None
        if st == "sat":
            return "sat", res
        if st == "timeout":
            return "unknown", None
        if res:
            cur = cur + [[u] for u in res]
            cur, assign = _bcp(cur, assign)
            if cur is None:
                return "unsat", None
            if not cur:
                model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
                if _verify_model(orig_clauses, model, nvars):
                    return "sat", model
                return "unknown", None
            progressed = True

        # 3. AM1 / AM2 capacitated max-flow Hall check
        st = _card_hall_check(cur, deadline)
        if st == "unsat":
            return "unsat", None
        if st == "timeout":
            return "unknown", None

        if not progressed:
            break

    # Fallback to JW-DPLL
    st, res = _jw_dpll(cur, assign, nvars, deadline)
    if st == "sat":
        model = [v if res.get(v, True) else -v for v in range(1, nvars + 1)]
        if _verify_model(orig_clauses, model, nvars):
            return "sat", model
        return "unknown", None
    if st == "unsat":
        return "unsat", None
    return "unknown", None
