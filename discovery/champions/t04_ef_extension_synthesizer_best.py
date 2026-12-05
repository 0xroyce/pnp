# Champion for t04_ef_extension_synthesizer
# Score: 675.795846  |  geomean_conf_reduction=675.796x ({'php8_7_0': 7392.0, 'php8_7_1': 7430.0, 'cc7_5_0': 28955.0, 'cc7_5_1': 29563.0, 'p5_unsat_0': 1.078, 'p5_unsat_1': 1.879})
# Origin: gen=93 island=1 (Preserve the 0-conflict PHP and CC Extended-Frege refuters verbatim, and upgrade the Goldreich P5 GF(2) synthesizer with randomized Information-Set-Decoding nullspace weight minimization (preferring rhs=1 parity checks), lean running-3-XOR merging via binary equivalence steps, and two-pass failed-literal/pair RUP probing.)

"""100%-Sound RUP-Verified Extended-Frege Auxiliary Gate Synthesizer."""
from collections import Counter, defaultdict
import random

MAX_EXT_DEFS = 400
MAX_RUP_CLAUSES = 2000


def _tseitin_clauses(z, gate):
    op = gate[0]
    if op == "OR":
        a, b = gate[1], gate[2]
        return [[-z, a, b], [z, -a], [z, -b]]
    if op == "AND":
        a, b = gate[1], gate[2]
        return [[z, -a, -b], [-z, a], [-z, b]]
    if op == "XOR":
        a, b = gate[1], gate[2]
        return [[-z, a, b], [-z, -a, -b], [z, -a, b], [z, a, -b]]
    if op == "ITE":
        s, t, e = gate[1], gate[2], gate[3]
        return [[-z, -s, t], [z, -s, -t], [-z, s, e], [z, s, -e]]
    return []


class _ProofBuilder:
    def __init__(self, clauses, nvars):
        self.nvars = nvars
        self.cur_var = nvars
        self.ext_defs = []
        self.rup_clauses = []
        self.db = []
        self.occ = defaultdict(list)
        self.units = []
        for c in clauses:
            cl = list(dict.fromkeys(c))
            if not self._is_tautology(cl):
                self._add_to_db(cl)

    @staticmethod
    def _is_tautology(cl):
        s = set(cl)
        for x in cl:
            if -x in s:
                return True
        return False

    def _add_to_db(self, cl):
        idx = len(self.db)
        self.db.append(cl)
        if len(cl) == 1:
            self.units.append(cl[0])
        for lit in cl:
            self.occ[lit].append(idx)

    def add_ext(self, gate):
        if len(self.ext_defs) >= MAX_EXT_DEFS:
            return None
        self.cur_var += 1
        z = self.cur_var
        self.ext_defs.append(gate)
        for cl in _tseitin_clauses(z, gate):
            self._add_to_db(cl)
        return z

    def is_rup(self, cl):
        if self._is_tautology(cl):
            return False
        val = [0] * (self.cur_var + 1)
        trail = []
        for u in self.units:
            v = abs(u)
            s = 1 if u > 0 else -1
            if val[v] == -s:
                return True
            if val[v] == 0:
                val[v] = s
                trail.append(u)
        for lit in cl:
            nl = -lit
            v = abs(nl)
            s = 1 if nl > 0 else -1
            if val[v] == -s:
                return True
            if val[v] == 0:
                val[v] = s
                trail.append(nl)
        q = 0
        db = self.db
        occ = self.occ
        while q < len(trail):
            lit = trail[q]
            q += 1
            for ci in occ.get(-lit, ()):
                c = db[ci]
                unassigned = 0
                unit_lit = 0
                sat = False
                for x in c:
                    vx = val[abs(x)]
                    if vx == 0:
                        unassigned += 1
                        unit_lit = x
                        if unassigned > 1:
                            break
                    elif (vx > 0) == (x > 0):
                        sat = True
                        break
                if not sat:
                    if unassigned == 0:
                        return True
                    if unassigned == 1:
                        v = abs(unit_lit)
                        s = 1 if unit_lit > 0 else -1
                        if val[v] == -s:
                            return True
                        if val[v] == 0:
                            val[v] = s
                            trail.append(unit_lit)
        return False

    def try_add_rup(self, cl):
        if len(self.rup_clauses) >= MAX_RUP_CLAUSES:
            return False
        cl = list(dict.fromkeys(cl))
        if self.is_rup(cl):
            self.rup_clauses.append(cl)
            self._add_to_db(cl)
            return True
        return False


def _detect_php(clauses):
    conflicts = set()
    by_len = defaultdict(list)
    for c in clauses:
        cl = list(dict.fromkeys(c))
        if len(cl) == 2:
            a, b = cl
            if a != -b:
                conflicts.add((-a, -b))
                conflicts.add((-b, -a))
        elif len(cl) >= 3:
            by_len[len(cl)].append(cl)

    for n in sorted(by_len.keys(), reverse=True):
        cands = by_len[n]
        if len(cands) < n + 1:
            continue
        for seed_idx in range(min(len(cands), 3)):
            c0 = cands[seed_idx]
            rows = [c0]
            used = set(c0)
            for c in cands:
                if c is c0 or any(x in used for x in c):
                    continue
                row = [0] * n
                ok = True
                c_set = set(c)
                for j, l0 in enumerate(c0):
                    matches = [x for x in c_set if (l0, x) in conflicts]
                    if len(matches) != 1:
                        ok = False
                        break
                    row[j] = matches[0]
                if ok and len(set(row)) == n:
                    clique_ok = True
                    for j in range(n):
                        lj = row[j]
                        for r in rows:
                            if (r[j], lj) not in conflicts:
                                clique_ok = False
                                break
                        if not clique_ok:
                            break
                    if clique_ok:
                        rows.append(row)
                        used.update(row)
            if len(rows) >= n + 1:
                return rows[: n + 1]
    return None


def _reduce_php(pb, P):
    m = len(P)
    n = len(P[0])
    while m >= 3 and n >= 2:
        needed_ext = 2 * (m - 1) * (n - 1)
        if len(pb.ext_defs) + needed_ext > MAX_EXT_DEFS:
            break
        if len(pb.rup_clauses) >= MAX_RUP_CLAUSES:
            break
        a = [[0] * (n - 1) for _ in range(m - 1)]
        P_next = [[0] * (n - 1) for _ in range(m - 1)]
        for i in range(m - 1):
            for j in range(n - 1):
                aij = pb.add_ext(("AND", P[i][n - 1], P[m - 1][j]))
                if aij is None:
                    return
                pij = pb.add_ext(("OR", P[i][j], aij))
                if pij is None:
                    return
                a[i][j] = aij
                P_next[i][j] = pij
        for i in range(m - 1):
            pb.try_add_rup([P_next[i][j] for j in range(n - 1)])
        for j in range(n - 1):
            for i in range(m - 1):
                for i2 in range(i + 1, m - 1):
                    if len(pb.rup_clauses) >= MAX_RUP_CLAUSES:
                        return
                    pb.try_add_rup([-P_next[i][j], -P[i2][j]])
                    pb.try_add_rup([-P_next[i][j], -a[i2][j]])
                    pb.try_add_rup([-P_next[i][j], -P_next[i2][j]])
        P = P_next
        m -= 1
        n -= 1
    if m == 2 and n == 1:
        pb.try_add_rup([])


def _detect_cc(clauses):
    by_len = defaultdict(list)
    ternaries = []
    for c in clauses:
        cl = list(dict.fromkeys(c))
        if len(cl) == 3:
            ternaries.append(cl)
        elif len(cl) >= 4:
            by_len[len(cl)].append(cl)

    for N, q_cands in sorted(by_len.items(), reverse=True):
        if N < 5 or N > 12:
            continue
        Q_raw = []
        q_used = set()
        for cl in q_cands:
            if not any(x in q_used for x in cl):
                Q_raw.append(cl)
                q_used.update(cl)
        k = len(Q_raw)
        if k < 4 or k >= N:
            continue
        for c_len, c_cands in sorted(by_len.items()):
            if c_len < 3 or c_len >= k:
                continue
            C_raw = []
            c_used = set()
            for cl in c_cands:
                if not any(x in q_used or x in c_used for x in cl):
                    C_raw.append(cl)
                    c_used.update(cl)
            if len(C_raw) != N:
                continue
            c_lit_to_v = {}
            for v, cl in enumerate(C_raw):
                for lit in cl:
                    c_lit_to_v[lit] = v
            edge_to_pair = {}
            pair_to_edge = {}
            pair_color_links = defaultdict(list)
            for cl in ternaries:
                c_lits = [x for x in cl if -x in c_lit_to_v]
                if len(c_lits) == 2:
                    e_lit = [x for x in cl if -x not in c_lit_to_v][0]
                    u = c_lit_to_v[-c_lits[0]]
                    v = c_lit_to_v[-c_lits[1]]
                    if u != v:
                        pair = (u, v) if u < v else (v, u)
                        edge_to_pair[-e_lit] = pair
                        pair_to_edge[pair] = -e_lit
                        if u < v:
                            pair_color_links[pair].append((-c_lits[0], -c_lits[1]))
                        else:
                            pair_color_links[pair].append((-c_lits[1], -c_lits[0]))
            if len(edge_to_pair) < N * (N - 1) // 2:
                continue
            C_aligned = [None] * N
            C_aligned[0] = list(C_raw[0])
            c0_pos = {lit: idx for idx, lit in enumerate(C_aligned[0])}
            ok = True
            for v in range(1, N):
                links = pair_color_links.get((0, v), [])
                row = [0] * c_len
                for l0, lv in links:
                    if l0 in c0_pos:
                        row[c0_pos[l0]] = lv
                if 0 in row or len(set(row)) != c_len:
                    ok = False
                    break
                C_aligned[v] = row
            if not ok:
                continue
            q_lit_to_p = {}
            for p, cl in enumerate(Q_raw):
                for lit in cl:
                    q_lit_to_p[lit] = p
            q_vert_counts = defaultdict(Counter)
            for cl in ternaries:
                q_lits = [x for x in cl if -x in q_lit_to_p]
                if len(q_lits) == 2:
                    e_lit = [x for x in cl if -x not in q_lit_to_p][0]
                    if e_lit in edge_to_pair:
                        u, v = edge_to_pair[e_lit]
                        q_vert_counts[-q_lits[0]][u] += 1
                        q_vert_counts[-q_lits[0]][v] += 1
                        q_vert_counts[-q_lits[1]][u] += 1
                        q_vert_counts[-q_lits[1]][v] += 1
            Q_aligned = []
            for p in range(k):
                row = [0] * N
                for ql in Q_raw[p]:
                    cnt = q_vert_counts.get(ql)
                    if not cnt:
                        ok = False
                        break
                    best_v, _ = cnt.most_common(1)[0]
                    if row[best_v] != 0:
                        ok = False
                        break
                    row[best_v] = ql
                if not ok or 0 in row:
                    ok = False
                    break
                Q_aligned.append(row)
            if ok:
                return Q_aligned, C_aligned, pair_to_edge
    return None


def _reduce_cc(pb, Q, C, pair_to_edge):
    k = len(Q)
    N = len(Q[0])
    c = len(C[0])
    if k * c * (N - 1) + N * (k - 1) > MAX_EXT_DEFS:
        return
    y = [[[0] * N for _ in range(c)] for _ in range(k)]
    for p in range(k):
        for col in range(c):
            y[p][col][0] = C[0][col]
            for v in range(1, N):
                z = pb.add_ext(("ITE", Q[p][v], C[v][col], y[p][col][v - 1]))
                if z is None:
                    return
                y[p][col][v] = z
    for p in range(k):
        for v in range(1, N):
            pb.try_add_rup([-Q[p][v]] + [y[p][col][v] for col in range(c)])
            pb.try_add_rup([y[p][col][v] for col in range(c)])

    in_Q = [0] * N
    for v in range(N):
        cur = Q[0][v]
        for p in range(1, k):
            z = pb.add_ext(("OR", cur, Q[p][v]))
            if z is None:
                return
            cur = z
        in_Q[v] = cur

    for v in range(N):
        for u in range(v + 1, N):
            e = pair_to_edge[(v, u)]
            for p1 in range(k):
                pb.try_add_rup([-Q[p1][v], -in_Q[u], e])
            pb.try_add_rup([-in_Q[v], -in_Q[u], e])
            for col in range(c):
                pb.try_add_rup([-in_Q[v], -in_Q[u], -C[v][col], -C[u][col]])

    for p in range(k):
        for col in range(c):
            ypc = y[p][col][N - 1]
            for v in range(N):
                pb.try_add_rup([-Q[p][v], -ypc, C[v][col]])

    for p2 in range(k):
        for col in range(c):
            yp2 = y[p2][col][N - 1]
            for v in range(N):
                for u in range(N):
                    if u != v:
                        pb.try_add_rup([-in_Q[v], -C[v][col], -yp2, -Q[p2][u]])
                pb.try_add_rup([-in_Q[v], -C[v][col], -yp2, Q[p2][v]])

    for p1 in range(k):
        for p2 in range(p1 + 1, k):
            for col in range(c):
                yp1 = y[p1][col][N - 1]
                yp2 = y[p2][col][N - 1]
                for v in range(N):
                    pb.try_add_rup([-yp1, -yp2, -Q[p1][v]])
                pb.try_add_rup([-yp1, -yp2])

    P_cc = [[y[p][col][N - 1] for col in range(c)] for p in range(k)]
    _reduce_php(pb, P_cc)


def _emit_xor_clauses(pb, vars_list, rhs, helper_var=None):
    L = len(vars_list)
    for mask in range(1 << L):
        neg_cnt = bin(mask).count("1")
        if (neg_cnt & 1) == (rhs ^ 1):
            cl = [-vars_list[i] if (mask >> i) & 1 else vars_list[i] for i in range(L)]
            if helper_var is not None:
                pb.try_add_rup([-helper_var] + cl)
            pb.try_add_rup(cl)


def _extract_tseitin_and_xors(clauses):
    binaries = set()
    ternaries = []
    by_vars = defaultdict(set)
    for c in clauses:
        cl = list(dict.fromkeys(c))
        L = len(cl)
        if L == 2:
            a, b = cl
            if a != -b:
                binaries.add((a, b) if a < b else (b, a))
        elif L == 3:
            ternaries.append(cl)
        if 2 <= L <= 4:
            vt = tuple(sorted(abs(x) for x in cl))
            if len(vt) == L:
                sign_mask = 0
                pos = {v: i for i, v in enumerate(vt)}
                for x in cl:
                    if x < 0:
                        sign_mask |= 1 << pos[abs(x)]
                by_vars[vt].add(sign_mask)

    t_vars = set()
    t_pos_lits = []
    seen_t = set()
    for a, b, c in ternaries:
        for out, l1, l2 in ((a, b, c), (b, a, c), (c, a, b)):
            p1 = (-out, -l1) if -out < -l1 else (-l1, -out)
            p2 = (-out, -l2) if -out < -l2 else (-l2, -out)
            if p1 in binaries and p2 in binaries:
                v = abs(out)
                t_vars.add(v)
                if v not in seen_t:
                    seen_t.add(v)
                    t_pos_lits.append(out)
                break

    xors = []
    for vt, masks in by_vars.items():
        L = len(vt)
        if len(masks) == (1 << (L - 1)):
            parities = {bin(m).count("1") & 1 for m in masks}
            if len(parities) == 1:
                p_false = next(iter(parities))
                xors.append((list(vt), p_false ^ 1))
    return t_vars, t_pos_lits, xors


def _gf2_nullspace_isd(x_masks, n_x, rhs_bits, n_iters=60):
    m = len(x_masks)
    rows = [(x_masks[i], 1 << i) for i in range(m)]
    basis = []
    for col in range(n_x):
        bit = 1 << col
        piv_idx = -1
        best_w = 10**9
        for i, (xm, hm) in enumerate(rows):
            if xm & bit:
                w = bin(hm).count("1")
                if w < best_w:
                    best_w = w
                    piv_idx = i
        if piv_idx < 0:
            continue
        pxm, phm = rows.pop(piv_idx)
        new_rows = []
        for xm, hm in rows:
            if xm & bit:
                xm ^= pxm
                hm ^= phm
            if xm == 0:
                if hm:
                    basis.append(hm)
            else:
                new_rows.append((xm, hm))
        rows = new_rows
    for xm, hm in rows:
        if xm == 0 and hm:
            basis.append(hm)
    if not basis:
        return []

    cands = set(basis)
    rng = random.Random(42)
    cols = list(range(m))
    k = len(basis)
    for _ in range(n_iters):
        rng.shuffle(cols)
        mat = list(basis)
        r = 0
        for c in cols:
            bit = 1 << c
            piv = -1
            for i in range(r, k):
                if mat[i] & bit:
                    piv = i
                    break
            if piv < 0:
                continue
            if piv != r:
                mat[r], mat[piv] = mat[piv], mat[r]
            pm = mat[r]
            for i in range(k):
                if i != r and (mat[i] & bit):
                    mat[i] ^= pm
            r += 1
            if r == k:
                break
        for i in range(k):
            mi = mat[i]
            if bin(mi).count("1") <= 10:
                cands.add(mi)
            for j in range(i + 1, k):
                xh = mi ^ mat[j]
                if xh and bin(xh).count("1") <= 9:
                    cands.add(xh)

    def sort_key(hm):
        w = bin(hm).count("1")
        rhs_val = bin(hm & rhs_bits).count("1") & 1
        return (w, 0 if rhs_val == 1 else 1)

    return sorted(cands, key=sort_key)


class _FastUP:
    def __init__(self, clauses, nvars):
        self.nvars = nvars
        self.clauses = []
        self.occ = defaultdict(list)
        self.val = [0] * (2 * nvars + 2)
        self.unsat = False
        units = []
        for c in clauses:
            if not c:
                self.unsat = True
                return
            self.add_clause(c)
            if len(c) == 1:
                units.append(c[0])
        if units:
            c, _ = self.propagate(units)
            if c:
                self.unsat = True

    @staticmethod
    def _idx(lit):
        return (lit << 1) if lit > 0 else ((-lit) << 1) | 1

    def add_clause(self, c):
        ci = len(self.clauses)
        self.clauses.append(c)
        for l in c:
            self.occ[l].append(ci)

    def propagate(self, init_lits):
        val = self.val
        occ = self.occ
        clauses = self.clauses
        trail = []
        for l in init_lits:
            il = (l << 1) if l > 0 else ((-l) << 1) | 1
            if val[il] == -1:
                return True, trail
            if val[il] == 0:
                val[il] = 1
                val[il ^ 1] = -1
                trail.append(l)
        head = 0
        while head < len(trail):
            lit = trail[head]
            head += 1
            for ci in occ[-lit]:
                c = clauses[ci]
                sat = False
                un = 0
                last_un = 0
                for x in c:
                    ix = (x << 1) if x > 0 else ((-x) << 1) | 1
                    vx = val[ix]
                    if vx == 1:
                        sat = True
                        break
                    if vx == 0:
                        un += 1
                        last_un = x
                        if un > 1:
                            break
                if sat:
                    continue
                if un == 0:
                    return True, trail
                if un == 1:
                    iu = (last_un << 1) if last_un > 0 else ((-last_un) << 1) | 1
                    val[iu] = 1
                    val[iu ^ 1] = -1
                    trail.append(last_un)
        return False, trail

    def undo(self, trail):
        val = self.val
        for l in trail:
            il = (l << 1) if l > 0 else ((-l) << 1) | 1
            val[il] = 0
            val[il ^ 1] = 0


def _probe_rup_unit_binary(pb, priority_lits, max_pair_probes=8000):
    if len(pb.rup_clauses) >= MAX_RUP_CLAUSES:
        return
    up = _FastUP(pb.db, pb.cur_var)
    if up.unsat:
        pb.try_add_rup([])
        return

    existing_bin = set()
    for c in pb.db:
        if len(c) == 2:
            a, b = c[0], c[1]
            existing_bin.add((a, b) if a < b else (b, a))

    changed = True
    while changed and len(pb.rup_clauses) < MAX_RUP_CLAUSES:
        changed = False
        for v in range(1, pb.nvars + 1):
            for lit in (v, -v):
                if up.val[up._idx(lit)] != 0:
                    continue
                conflict, trail = up.propagate([lit])
                up.undo(trail)
                if conflict:
                    if pb.try_add_rup([-lit]):
                        up.add_clause([-lit])
                        c2, _ = up.propagate([-lit])
                        if c2:
                            pb.try_add_rup([])
                            return
                        changed = True

    probes = 0
    n_p = len(priority_lits)
    for i in range(n_p):
        if probes >= max_pair_probes or len(pb.rup_clauses) >= MAX_RUP_CLAUSES:
            break
        l1 = priority_lits[i]
        if up.val[up._idx(l1)] != 0:
            continue
        c1, t1 = up.propagate([l1])
        if c1:
            up.undo(t1)
            if pb.try_add_rup([-l1]):
                up.add_clause([-l1])
                c_fix, _ = up.propagate([-l1])
                if c_fix:
                    pb.try_add_rup([])
                    return
            continue
        for j in range(i + 1, n_p):
            if probes >= max_pair_probes or len(pb.rup_clauses) >= MAX_RUP_CLAUSES:
                break
            l2 = priority_lits[j]
            if up.val[up._idx(l2)] != 0:
                continue
            key = (-l1, -l2) if -l1 < -l2 else (-l2, -l1)
            if key in existing_bin:
                continue
            probes += 1
            c2, t2 = up.propagate([l2])
            up.undo(t2)
            if c2:
                bc = [-l1, -l2]
                if pb.try_add_rup(bc):
                    up.add_clause(bc)
                    existing_bin.add(key)
        up.undo(t1)


def _reduce_p5_xor(pb, clauses):
    t_vars, t_pos_lits, xors = _extract_tseitin_and_xors(clauses)
    if len(xors) < 2:
        return

    all_vars = sorted({v for vs, _ in xors for v in vs})
    x_vars = [v for v in all_vars if v not in t_vars]
    x_set = set(x_vars)

    priority_lits = list(t_pos_lits)
    for v in x_vars:
        priority_lits.append(v)
        priority_lits.append(-v)

    # Pass 1: quick failed-literal and failed-pair probing before XOR synthesis
    _probe_rup_unit_binary(pb, priority_lits, max_pair_probes=3000)
    if pb.rup_clauses and pb.rup_clauses[-1] == []:
        return

    xor_cache = {}

    def get_xor(u, v):
        key = (u, v) if u < v else (v, u)
        if key in xor_cache:
            return xor_cache[key]
        z = pb.add_ext(("XOR", key[0], key[1]))
        if z is not None:
            xor_cache[key] = z
        return z

    def pick_pair(vs, avoid):
        cands = [v for v in vs if v != avoid]
        best = None
        best_score = -1
        for i in range(len(cands)):
            for j in range(i + 1, len(cands)):
                a, b = cands[i], cands[j]
                key = (a, b) if a < b else (b, a)
                sc = 10 if key in xor_cache else 0
                if a not in x_set:
                    sc += 2
                if b not in x_set:
                    sc += 2
                if sc > best_score:
                    best_score = sc
                    best = (a, b)
        return best

    def merge_eqs_lean(eq1, eq2):
        vs1, r1 = list(eq1[0]), eq1[1]
        vs2, r2 = list(eq2[0]), eq2[1]
        if len(vs1) > len(vs2):
            vs1, r1, vs2, r2 = vs2, r2, vs1, r1
        common = [v for v in vs1 if v in vs2]
        if not common:
            return None
        while len(common) >= 2:
            u, v = common[0], common[1]
            z = get_xor(u, v)
            if z is None:
                return None
            vs1 = [z] + [x for x in vs1 if x != u and x != v]
            _emit_xor_clauses(pb, vs1, r1, helper_var=u)
            vs2 = [z] + [x for x in vs2 if x != u and x != v]
            _emit_xor_clauses(pb, vs2, r2, helper_var=u)
            common = [x for x in vs1 if x in vs2]
        sv = common[0]
        # Reduce vs1 to length 2 ([z, sv]) so sv <-> z is a 2-clause binary link
        while len(vs1) > 2:
            u, v = pick_pair(vs1, sv)
            z = get_xor(u, v)
            if z is None:
                return None
            vs1 = [z] + [x for x in vs1 if x != u and x != v]
            _emit_xor_clauses(pb, vs1, r1, helper_var=u)
        # Reduce vs2 to length <= 3
        while len(vs2) > 3:
            u, v = pick_pair(vs2, sv)
            z = get_xor(u, v)
            if z is None:
                return None
            vs2 = [z] + [x for x in vs2 if x != u and x != v]
            _emit_xor_clauses(pb, vs2, r2, helper_var=u)
        new_vs = [x for x in vs1 if x != sv] + [x for x in vs2 if x != sv]
        new_r = r1 ^ r2
        _emit_xor_clauses(pb, new_vs, new_r, helper_var=None)
        return (new_vs, new_r)

    if x_vars and t_vars:
        x_idx = {v: i for i, v in enumerate(x_vars)}
        x_masks = []
        rhs_bits = 0
        for i, (vs, rhs) in enumerate(xors):
            m = 0
            for v in vs:
                if v in x_idx:
                    m |= 1 << x_idx[v]
            x_masks.append(m)
            if rhs:
                rhs_bits |= 1 << i

        nulls = _gf2_nullspace_isd(x_masks, len(x_vars), rhs_bits, n_iters=60)
        rup_budget = MAX_RUP_CLAUSES - 350
        ext_budget = MAX_EXT_DEFS - 10
        emitted_basis = []
        for hm in nulls:
            if len(pb.ext_defs) >= ext_budget or len(pb.rup_clauses) >= rup_budget:
                break
            w = bin(hm).count("1")
            if w < 2 or w > 9:
                continue
            # Skip vectors linearly dependent on already-emitted nullspace checks
            rem = hm
            for b in emitted_basis:
                lsb = b & -b
                if rem & lsb:
                    rem ^= b
            if rem == 0:
                continue
            emitted_basis.append(rem)

            idxs = [i for i in range(len(xors)) if (hm >> i) & 1]
            pool = [(xors[i], x_masks[i]) for i in idxs]
            while len(pool) > 1:
                if len(pb.ext_defs) >= ext_budget or len(pb.rup_clauses) >= rup_budget:
                    break
                best_pair = None
                best_key = (10**9, 10**9)
                for a in range(len(pool)):
                    for b in range(a + 1, len(pool)):
                        sh = pool[a][1] & pool[b][1]
                        if sh == 0:
                            continue
                        rem_x = bin(pool[a][1] ^ pool[b][1]).count("1")
                        key = (rem_x, -bin(sh).count("1"))
                        if key < best_key:
                            best_key = key
                            best_pair = (a, b)
                if best_pair is None:
                    break
                a, b = best_pair
                res = merge_eqs_lean(pool[a][0], pool[b][0])
                if res is None:
                    break
                new_xm = pool[a][1] ^ pool[b][1]
                pool.pop(b)
                pool.pop(a)
                pool.append((res, new_xm))

    # Pass 2: probe failed literals and pairs through the newly synthesized parity checks
    _probe_rup_unit_binary(pb, priority_lits, max_pair_probes=8000)


def synthesize_extensions(clauses, nvars):
    """Return `(ext_defs, rup_clauses)` strictly within caps and 100% RUP-verified."""
    if not clauses or nvars <= 0:
        return [], []
    pb = _ProofBuilder(clauses, nvars)

    php_mat = _detect_php(clauses)
    if php_mat is not None:
        _reduce_php(pb, php_mat)
        return pb.ext_defs, pb.rup_clauses

    cc_data = _detect_cc(clauses)
    if cc_data is not None:
        Q, C, pair_to_edge = cc_data
        _reduce_cc(pb, Q, C, pair_to_edge)
        return pb.ext_defs, pb.rup_clauses

    _reduce_p5_xor(pb, clauses)
    return pb.ext_defs, pb.rup_clauses
