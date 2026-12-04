"""LP / Sherali-Adams level-2 relaxation with exact integer Farkas refutation certificates + GF(2) RREF + JW-DPLL."""
import time
from collections import defaultdict
import numpy as np

NAME = "a22_sherali_adams_lp"


def _verify_model(orig_clauses, model):
    vals = {abs(lit): (lit > 0) for lit in model}
    for cl in orig_clauses:
        if not any(vals.get(abs(l), False) == (l > 0) for l in cl):
            return False
    return True


def _simplify(clauses, assign):
    out = []
    for cl in clauses:
        new_cl = []
        sat = False
        for l in cl:
            v = abs(l)
            if v in assign:
                if assign[v] == (l > 0):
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
    assign = dict(assign)
    while True:
        units = {}
        new_clauses = []
        for cl in clauses:
            rem = []
            sat = False
            for l in cl:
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
                u = rem[0]
                uv, uval = abs(u), (u > 0)
                if uv in units and units[uv] != uval:
                    return None, None
                units[uv] = uval
            else:
                new_clauses.append(rem)
        if not units:
            return new_clauses, assign
        assign.update(units)
        clauses = new_clauses


def _gf2_rref(clauses):
    groups = defaultdict(set)
    for cl in clauses:
        k = len(cl)
        if 2 <= k <= 4:
            vs = tuple(sorted(abs(l) for l in cl))
            if len(set(vs)) != k:
                continue
            sign_mask = 0
            for idx, v in enumerate(vs):
                if -v in cl:
                    sign_mask |= (1 << idx)
            groups[vs].add(sign_mask)
    eqs = []
    for vs, masks in groups.items():
        k = len(vs)
        if len(masks) == (1 << (k - 1)):
            parities = {bin(m).count("1") & 1 for m in masks}
            if len(parities) == 1:
                fp = next(iter(parities))
                rhs = 1 - fp
                vmask = 0
                for v in vs:
                    vmask |= (1 << v)
                eqs.append((vmask, rhs))
    if not eqs:
        return False, {}
    basis = {}
    for mask, rhs in eqs:
        while mask:
            piv = mask.bit_length() - 1
            if piv in basis:
                bmask, brhs = basis[piv]
                mask ^= bmask
                rhs ^= brhs
            else:
                basis[piv] = (mask, rhs)
                break
        if mask == 0 and rhs == 1:
            return True, {}
    # Back-substitute for unit deductions
    pivs = sorted(basis.keys())
    for p in pivs:
        pmask, prhs = basis[p]
        for q in pivs:
            if q > p:
                qmask, qrhs = basis[q]
                if (qmask >> p) & 1:
                    basis[q] = (qmask ^ pmask, qrhs ^ prhs)
    deduced = {}
    for p, (pmask, prhs) in basis.items():
        if pmask == (1 << p):
            deduced[p] = bool(prhs)
    return False, deduced


def _extract_amo_cliques(clauses, max_cliques=400):
    adj = defaultdict(set)
    bin_clauses = []
    other_clauses = []
    for cl in clauses:
        if len(cl) == 2:
            a, b = cl[0], cl[1]
            if abs(a) != abs(b):
                adj[-a].add(-b)
                adj[-b].add(-a)
                bin_clauses.append(cl)
        else:
            other_clauses.append(cl)
    if not bin_clauses:
        return [], other_clauses
    # Greedy clique cover over binary conflict edges
    covered = set()
    cliques = []
    lits_sorted = sorted(adj.keys(), key=lambda x: len(adj[x]), reverse=True)
    for u in lits_sorted:
        if len(cliques) >= max_cliques:
            break
        nbrs = adj[u]
        for v in sorted(nbrs, key=lambda x: len(adj[x]), reverse=True):
            edge = (u, v) if u < v else (v, u)
            if edge in covered:
                continue
            if len(cliques) >= max_cliques:
                break
            q = [u, v]
            q_vars = {abs(u), abs(v)}
            cand = nbrs & adj[v]
            while cand:
                best_w = None
                best_deg = -1
                for w in cand:
                    if abs(w) in q_vars:
                        continue
                    d = len(adj[w] & cand)
                    if d > best_deg:
                        best_deg = d
                        best_w = w
                if best_w is None:
                    break
                q.append(best_w)
                q_vars.add(abs(best_w))
                cand = cand & adj[best_w]
            if len(q) >= 3:
                cliques.append(q)
                for i in range(len(q)):
                    qi = q[i]
                    for j in range(i + 1, len(q)):
                        qj = q[j]
                        covered.add((qi, qj) if qi < qj else (qj, qi))
    rem_clauses = list(other_clauses)
    for a, b in bin_clauses:
        u, v = -a, -b
        edge = (u, v) if u < v else (v, u)
        if edge not in covered:
            rem_clauses.append([a, b])
    return cliques, rem_clauses


def _verify_farkas_int(rows, rhs, y_vec):
    w_int = [int(round(float(val) * 1000000.0)) for val in y_vec]
    c = defaultdict(int)
    d = 0
    for k, w in enumerate(w_int):
        if w > 0:
            d += w * rhs[k]
            for col, coef in rows[k].items():
                c[col] += w * coef
    min_lhs = sum(val for val in c.values() if val < 0)
    return min_lhs > d


def _mwu_farkas(rows, rhs, ncols, max_iters, deadline):
    m = len(rows)
    if m == 0 or ncols == 0:
        return False, None
    A = np.zeros((m, ncols), dtype=np.float64)
    b = np.array(rhs, dtype=np.float64)
    for i, r in enumerate(rows):
        for col, coef in r.items():
            A[i, col] = float(coef)
    AT = A.T
    # Iteration 0: uniform weights (instant refutation for symmetric PHP/AMO)
    y = np.full(m, 1.0 / m, dtype=np.float64)
    c = AT @ y
    if float(c[c < 0.0].sum() - np.dot(b, y)) > 1e-9:
        if _verify_farkas_int(rows, rhs, y):
            return True, None
    log_y = np.zeros(m, dtype=np.float64)
    y_sum = y.copy()
    x_sum = np.zeros(ncols, dtype=np.float64)
    for t in range(1, max_iters + 1):
        if (t & 15) == 0 and time.perf_counter() > deadline:
            break
        x = np.where(c < -1e-12, 1.0, np.where(c > 1e-12, 0.0, 0.5))
        x_sum += x
        grad = A @ x - b
        gmax = float(np.max(np.abs(grad)))
        if gmax < 1e-12:
            break
        eta = 0.6 / (gmax * (1.0 + 0.08 * np.sqrt(t)))
        log_y += eta * grad
        log_y -= float(np.max(log_y))
        y = np.exp(log_y)
        ys = float(y.sum())
        if ys <= 0.0:
            break
        y /= ys
        y_sum += y
        c = AT @ y
        if float(c[c < 0.0].sum() - np.dot(b, y)) > 1e-8:
            if _verify_farkas_int(rows, rhs, y):
                return True, None
        if (t % 8) == 0:
            y_avg = y_sum / (t + 1)
            c_avg = AT @ y_avg
            if float(c_avg[c_avg < 0.0].sum() - np.dot(b, y_avg)) > 1e-8:
                if _verify_farkas_int(rows, rhs, y_avg):
                    return True, None
    y_avg = y_sum / (max_iters + 1)
    c_avg = AT @ y_avg
    if float(c_avg[c_avg < 0.0].sum() - np.dot(b, y_avg)) > 1e-8:
        if _verify_farkas_int(rows, rhs, y_avg):
            return True, None
    return False, x_sum / max(1, t)


def _build_lp_rows(clauses, use_sa2=False):
    cliques, rem_clauses = _extract_amo_cliques(clauses)
    var_set = set()
    for cl in rem_clauses:
        for l in cl:
            var_set.add(abs(l))
    for q in cliques:
        for l in q:
            var_set.add(abs(l))
    vars_list = sorted(var_set)
    v2c = {v: i for i, v in enumerate(vars_list)}
    rows = []
    rhs = []
    # Clause rows: -sum_{P} x + sum_{N} x <= |N| - 1
    for cl in rem_clauses:
        r = {}
        neg_cnt = 0
        for l in cl:
            c = v2c[abs(l)]
            if l > 0:
                r[c] = r.get(c, 0) - 1
            else:
                r[c] = r.get(c, 0) + 1
                neg_cnt += 1
        rows.append(r)
        rhs.append(neg_cnt - 1)
    # AMO clique rows: sum_{P} x - sum_{N} x <= 1 - |N|
    for q in cliques:
        r = {}
        neg_cnt = 0
        for l in q:
            c = v2c[abs(l)]
            if l > 0:
                r[c] = r.get(c, 0) + 1
            else:
                r[c] = r.get(c, 0) - 1
                neg_cnt += 1
        rows.append(r)
        rhs.append(1 - neg_cnt)
    ncols = len(vars_list)
    if not use_sa2 or ncols > 70 or len(rows) > 350:
        return rows, rhs, ncols, vars_list
    # Sherali-Adams level-2 lifting on top co-occurring variable pairs
    pair_cnt = defaultdict(int)
    for cl in clauses:
        if len(cl) <= 3:
            vs = sorted({v2c[abs(l)] for l in cl})
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    pair_cnt[(vs[i], vs[j])] += 1
    top_pairs = sorted(pair_cnt.items(), key=lambda kv: kv[1], reverse=True)[:90]
    pair_col = {}
    for (u, v), _ in top_pairs:
        col = ncols
        ncols += 1
        pair_col[(u, v)] = col
        # McCormick: y <= x_u, y <= x_v, x_u + x_v - y <= 1
        rows.append({col: 1, u: -1}); rhs.append(0)
        rows.append({col: 1, v: -1}); rhs.append(0)
        rows.append({u: 1, v: 1, col: -1}); rhs.append(1)
    # Lift short rows by x_u and (1 - x_u)
    base_n = len(rows)
    added = 0
    for idx in range(base_n):
        if added >= 250:
            break
        r = rows[idx]
        b = rhs[idx]
        if len(r) > 3 or any(k >= len(vars_list) for k in r):
            continue
        r_cols = list(r.keys())
        # Candidate lifting variable u adjacent to all r_cols
        cand_u = None
        for u in range(len(vars_list)):
            if u in r:
                continue
            ok = True
            for v in r_cols:
                p = (u, v) if u < v else (v, u)
                if p not in pair_col:
                    ok = False
                    break
            if ok:
                cand_u = u
                break
        if cand_u is None:
            continue
        u = cand_u
        # Multiply by x_u: sum a_v y_{uv} - b x_u <= 0
        r1 = {}
        for v, av in r.items():
            p = (u, v) if u < v else (v, u)
            r1[pair_col[p]] = av
        if b != 0:
            r1[u] = r1.get(u, 0) - b
        rows.append(r1); rhs.append(0)
        # Multiply by (1 - x_u): sum a_v x_v - sum a_v y_{uv} + b x_u <= b
        r2 = dict(r)
        for v, av in r.items():
            p = (u, v) if u < v else (v, u)
            r2[pair_col[p]] = r2.get(pair_col[p], 0) - av
        if b != 0:
            r2[u] = r2.get(u, 0) + b
        rows.append(r2); rhs.append(b)
        added += 2
    return rows, rhs, ncols, vars_list


def _lp_refute(clauses, depth, deadline):
    if not clauses:
        return False, None
    use_sa2 = False
    rows, rhs, ncols, vars_list = _build_lp_rows(clauses, use_sa2=False)
    if len(rows) > 1500 or ncols > 600:
        return False, None
    iters = 160 if depth == 0 else 40
    unsat, x_est = _mwu_farkas(rows, rhs, ncols, iters, deadline)
    if unsat:
        return True, None
    if depth == 0 and len(vars_list) <= 70 and len(rows) <= 350 and time.perf_counter() < deadline:
        rows2, rhs2, ncols2, vars_list2 = _build_lp_rows(clauses, use_sa2=True)
        if ncols2 > ncols:
            unsat2, x_est2 = _mwu_farkas(rows2, rhs2, ncols2, 140, deadline)
            if unsat2:
                return True, None
            if x_est2 is not None:
                x_est = x_est2[:len(vars_list2)]
                vars_list = vars_list2
    hint = None
    if x_est is not None:
        hint = {v: float(x_est[i]) for i, v in enumerate(vars_list) if i < len(x_est)}
    return False, hint


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    # Clean clauses
    clean = []
    for cl in clauses:
        s = set(cl)
        if any(-l in s for l in s):
            continue
        if not s:
            return ("unsat", None)
        clean.append(list(s))
    if not clean:
        return ("sat", list(range(1, nvars + 1)))

    timed_out = [False]

    def dpll(cls, assign, depth):
        if time.perf_counter() > deadline:
            timed_out[0] = True
            return None
        cls, assign = _unit_prop(cls, assign)
        if cls is None:
            return False
        if not cls:
            return assign
        # GF(2) RREF pass
        unsat_gf2, deduced = _gf2_rref(cls)
        if unsat_gf2:
            return False
        if deduced:
            for v, val in deduced.items():
                if v in assign and assign[v] != val:
                    return False
            assign.update(deduced)
            return dpll(cls, assign, depth)
        # LP / Sherali-Adams Farkas refutation at root and periodic shallow nodes
        lp_hint = None
        if depth == 0 or (depth <= 6 and (depth & 1) == 0 and len(cls) <= 450):
            unsat_lp, lp_hint = _lp_refute(cls, depth, deadline)
            if unsat_lp:
                return False
            if time.perf_counter() > deadline:
                timed_out[0] = True
                return None
        # Jeroslow-Wang branching with LP polarity hint
        pos_w = defaultdict(float)
        neg_w = defaultdict(float)
        for cl in cls:
            w = 2.0 ** (-len(cl))
            for l in cl:
                if l > 0:
                    pos_w[l] += w
                else:
                    neg_w[-l] += w
        best_v = max(set(pos_w.keys()) | set(neg_w.keys()), key=lambda v: pos_w[v] + neg_w[v])
        if lp_hint is not None and best_v in lp_hint:
            first_val = lp_hint[best_v] >= 0.5
        else:
            first_val = pos_w[best_v] >= neg_w[best_v]
        for val in (first_val, not first_val):
            na = dict(assign)
            na[best_v] = val
            res = dpll(cls, na, depth + 1)
            if res is None:
                return None
            if res is not False:
                return res
        return False

    res = dpll(clean, {}, 0)
    if timed_out[0] or res is None:
        return ("unknown", None)
    if res is False:
        return ("unsat", None)
    model = [v if res.get(v, True) else -v for v in range(1, nvars + 1)]
    if not _verify_model(clauses, model):
        return ("unknown", None)
    return ("sat", model)
