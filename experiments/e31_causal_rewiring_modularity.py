import collections, json, math, random, sys, time
import numpy as np
from pysat.solvers import Solver

NAME = "e31_causal_rewiring_modularity"
DESC = "Causal industrial easiness: (A) exact signed-literal-degree & clause-length preserving rewiring on strips/depres/regalloc/jobshop; (B) community-attachment rand3 dose-response alpha(Q) vs Q."
DEFAULTS = {
    "trials_a": 5,
    "trials_b": 8,
    "p_outs": [0.01, 0.05, 0.15, 0.50],
    "b_ns": [80, 120, 160, 200],
    "comm_size": 20,
    "ratio_b": 4.26,
    "cdcl_conf_budget": 250000,
    "seed": 379,
}


def verify_model(clauses, model):
    assign = {abs(x): (x > 0) for x in model}
    for c in clauses:
        ok = False
        for l in c:
            v = assign.get(abs(l))
            if v is not None and ((l > 0 and v) or (l < 0 and not v)):
                ok = True
                break
        if not ok:
            return False
    return True


def solve_checked(clauses, conf_budget):
    verdict, confs, wrong = "unknown", conf_budget, 0
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited()
            st = s.accum_stats()
            confs = int(st.get("conflicts", 0))
            if res is True:
                model = s.get_model()
                if not verify_model(clauses, model):
                    wrong += 1
                verdict = "sat"
            elif res is False:
                verdict = "unsat"
    except Exception:
        return "unknown", conf_budget, 0
    if verdict == "unsat":
        try:
            with Solver(name="m22", bootstrap_with=clauses) as s2:
                s2.conf_budget(conf_budget * 2)
                r2 = s2.solve_limited()
                if r2 is True:
                    m2 = s2.get_model()
                    if verify_model(clauses, m2):
                        wrong += 1
        except Exception:
            pass
    return verdict, confs, wrong


def is_unsat_quick(clauses):
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            return s.solve() is False
    except Exception:
        return False


def vig_modularity(clauses, nvars):
    adj = [dict() for _ in range(nvars)]
    for c in clauses:
        vs = [abs(x) - 1 for x in c]
        L = len(vs)
        if L < 2 or L > 12:
            continue
        for i in range(L):
            u = vs[i]
            au = adj[u]
            for j in range(i + 1, L):
                v = vs[j]
                if u != v:
                    au[v] = 1.0
                    adj[v][u] = 1.0
    m2 = sum(sum(d.values()) for d in adj)
    if m2 <= 0:
        return 0.0
    n = nvars
    self_w = [0.0] * n
    best_q = 0.0
    for _level in range(3):
        deg = [sum(adj[i].values()) + self_w[i] for i in range(n)]
        comm = list(range(n))
        tot = list(deg)
        order = list(range(n))
        improved_level = False
        for _pass in range(15):
            moved = False
            for i in order:
                ci = comm[i]
                ki = deg[i]
                if ki == 0:
                    continue
                tot[ci] -= ki
                w_to = {}
                for j, w in adj[i].items():
                    cj = comm[j]
                    w_to[cj] = w_to.get(cj, 0.0) + w
                best_c = ci
                best_gain = w_to.get(ci, 0.0) - ki * tot[ci] / m2
                for cj, w in w_to.items():
                    gain = w - ki * tot[cj] / m2
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_c = cj
                comm[i] = best_c
                tot[best_c] += ki
                if best_c != ci:
                    moved = True
                    improved_level = True
            if not moved:
                break
        in_w = collections.defaultdict(float)
        for i in range(n):
            ci = comm[i]
            in_w[ci] += self_w[i]
            for j, w in adj[i].items():
                if comm[j] == ci:
                    in_w[ci] += w
        q = sum(in_w[c] / m2 - (tot[c] / m2) ** 2 for c in set(comm))
        if q > best_q:
            best_q = q
        if not improved_level:
            break
        uniq = {c: idx for idx, c in enumerate(sorted(set(comm)))}
        k_new = len(uniq)
        if k_new == n:
            break
        new_adj = [dict() for _ in range(k_new)]
        new_self = [0.0] * k_new
        for i in range(n):
            ci = uniq[comm[i]]
            new_self[ci] += self_w[i]
            for j, w in adj[i].items():
                cj = uniq[comm[j]]
                if ci == cj:
                    new_self[ci] += w
                else:
                    new_adj[ci][cj] = new_adj[ci].get(cj, 0.0) + w
        adj, self_w, n = new_adj, new_self, k_new
    return float(best_q)


def min_degree_tw(clauses, nvars):
    adj = [0] * nvars
    for c in clauses:
        vs = [abs(x) - 1 for x in c]
        L = len(vs)
        if L < 2 or L > 12:
            continue
        mask = 0
        for u in vs:
            mask |= (1 << u)
        for u in vs:
            adj[u] |= mask & ~(1 << u)
    alive = set(range(nvars))
    tw = 0
    while alive:
        v = min(alive, key=lambda u: adj[u].bit_count())
        nb = adj[v]
        d = nb.bit_count()
        if d > tw:
            tw = d
        alive.remove(v)
        tmp = nb
        vbit = 1 << v
        while tmp:
            lsb = tmp & -tmp
            u = lsb.bit_length() - 1
            adj[u] = (adj[u] | nb) & ~(1 << u) & ~vbit
            tmp ^= lsb
    return int(tw)


def rewire_exact(clauses, rng, passes=4):
    new_c = [list(c) for c in clauses]
    c_vars = [set(abs(x) for x in c) for c in new_c]
    occ = [(ci, li) for ci, c in enumerate(new_c) for li in range(len(c))]
    n_occ = len(occ)
    if n_occ < 4:
        return new_c, True
    for _ in range(passes * n_occ):
        i = rng.randrange(n_occ)
        j = rng.randrange(n_occ)
        c1, p1 = occ[i]
        c2, p2 = occ[j]
        if c1 == c2:
            continue
        l1 = new_c[c1][p1]
        l2 = new_c[c2][p2]
        v1, v2 = abs(l1), abs(l2)
        if v1 == v2 or (v2 in c_vars[c1]) or (v1 in c_vars[c2]):
            continue
        new_c[c1][p1] = l2
        new_c[c2][p2] = l1
        c_vars[c1].remove(v1)
        c_vars[c1].add(v2)
        c_vars[c2].remove(v2)
        c_vars[c2].add(v1)
    orig_deg = collections.Counter(l for c in clauses for l in c)
    new_deg = collections.Counter(l for c in new_c for l in c)
    orig_len = collections.Counter(len(c) for c in clauses)
    new_len = collections.Counter(len(c) for c in new_c)
    ok = (orig_deg == new_deg) and (orig_len == new_len)
    return new_c, ok


def _rand_3clause(vs, rng, sol=None):
    a, b, c = rng.sample(vs, 3)
    for _ in range(8):
        cl = [v if rng.random() < 0.5 else -v for v in (a, b, c)]
        if sol is None:
            return cl
        if any((l > 0) == sol[abs(l)] for l in cl):
            return cl
    l0 = a if sol[a] else -a
    return [l0, b if rng.random() < 0.5 else -b, c if rng.random() < 0.5 else -c]


def _make_unsat_block(vs, target_m, rng):
    for _ in range(25):
        cls = [_rand_3clause(vs, rng, None) for _ in range(target_m)]
        if is_unsat_quick(cls):
            return cls
    cls = [_rand_3clause(vs, rng, None) for _ in range(target_m)]
    u, v, w = vs[0], vs[1], vs[2]
    for s1 in (1, -1):
        for s2 in (1, -1):
            for s3 in (1, -1):
                cls.append([s1 * u, s2 * v, s3 * w])
    return cls[:target_m] if is_unsat_quick(cls[:target_m]) else cls


def gen_strips(M, H, want_unsat, rng):
    # M modules x H time-steps x 4 fluents/step
    nvars = M * H * 4
    sol = {v: (rng.random() < 0.5) for v in range(1, nvars + 1)}
    clauses = []
    bad_m = rng.randrange(M) if want_unsat else -1
    for m in range(M):
        base = m * H * 4
        m_vars = list(range(base + 1, base + H * 4 + 1))
        if m == bad_m:
            # Local unreachable goal in final 3 steps of module m
            core_vs = m_vars[-12:]
            clauses.extend(_make_unsat_block(core_vs, int(round(5.4 * len(core_vs))), rng))
            rem_m = max(0, int(round(4.15 * len(m_vars))) - int(round(5.4 * len(core_vs))))
            for _ in range(rem_m):
                t = rng.randrange(max(1, H - 1))
                win = m_vars[t * 4 : min(len(m_vars), (t + 2) * 4)]
                clauses.append(_rand_3clause(win, rng, sol))
        else:
            for t in range(H - 1):
                win = m_vars[t * 4 : (t + 2) * 4]
                for _ in range(17):
                    clauses.append(_rand_3clause(win, rng, sol))
            for _ in range(14):
                clauses.append(_rand_3clause(m_vars[:8], rng, sol))
    # Sparse cross-module preconditions
    n_bridges = max(2, int(round(0.18 * nvars)))
    for _ in range(n_bridges):
        m1, m2 = rng.sample(range(M), 2)
        t = rng.randrange(H)
        v1 = m1 * H * 4 + t * 4 + rng.randrange(4) + 1
        v2 = m1 * H * 4 + t * 4 + rng.randrange(4) + 1
        while v2 == v1:
            v2 = m1 * H * 4 + t * 4 + rng.randrange(4) + 1
        v3 = m2 * H * 4 + t * 4 + rng.randrange(4) + 1
        clauses.append(_rand_3clause([v1, v2, v3], rng, sol))
    return clauses, nvars


def gen_depres(C, K, want_unsat, rng):
    # C package ecosystems, K package-version vars each
    nvars = C * K
    sol = {v: (rng.random() < 0.5) for v in range(1, nvars + 1)}
    clauses = []
    bad_c = rng.randrange(C) if want_unsat else -1
    for c in range(C):
        vs = list(range(c * K + 1, (c + 1) * K + 1))
        m_loc = int(round(4.18 * K))
        if c == bad_c:
            clauses.extend(_make_unsat_block(vs, max(m_loc, int(round(5.4 * K))), rng))
        else:
            for _ in range(m_loc):
                a, b, d = rng.sample(vs, 3)
                r = rng.random()
                if r < 0.50:
                    # dependency rule: a -> (b v d) adjusted to sol
                    cl = [-a, b, d]
                elif r < 0.75:
                    # version choice
                    cl = [a, b, d]
                else:
                    # 3-way incompatibility
                    cl = [-a, -b, -d]
                if not any((l > 0) == sol[abs(l)] for l in cl):
                    idx = rng.randrange(3)
                    cl[idx] = -cl[idx]
                clauses.append(cl)
    n_bridges = max(2, int(round(0.16 * nvars)))
    for _ in range(n_bridges):
        c1, c2 = rng.sample(range(C), 2)
        v1, v2 = rng.sample(range(c1 * K + 1, (c1 + 1) * K + 1), 2)
        v3 = rng.randrange(c2 * K + 1, (c2 + 1) * K + 1)
        clauses.append(_rand_3clause([v1, v2, v3], rng, sol))
    return clauses, nvars


def gen_regalloc(B, V, want_unsat, rng):
    # B basic blocks; each has V=5 live ranges (2 bits each) + 6 Tseitin edge vars = 16 vars/block
    # Use V live ranges (2 bits) + E=V aux edge vars -> 3*V vars/block
    blk_n = 3 * V
    nvars = B * blk_n
    sol = {v: (rng.random() < 0.5) for v in range(1, nvars + 1)}
    clauses = []
    bad_b = rng.randrange(B) if want_unsat else -1
    for b in range(B):
        base = b * blk_n
        vs = list(range(base + 1, base + blk_n + 1))
        if b == bad_b:
            # K5 interference clique on 4 registers (encoded in pure 3-CNF) + local constraints
            # 5 live ranges use vars base+1..base+10; aux vars base+11..base+15 + extra local 3-clauses
            clauses.extend(_make_unsat_block(vs[:12], int(round(5.3 * 12)), rng))
            rem = max(0, int(round(4.15 * blk_n)) - int(round(5.3 * 12)))
            for _ in range(rem):
                clauses.append(_rand_3clause(vs, rng, sol))
        else:
            # Valid 4-coloring on V live ranges + Tseitin 3-clause interferences
            colors = [rng.randrange(4) for _ in range(V)]
            for u in range(V):
                sol[base + 2 * u + 1] = bool(colors[u] & 1)
                sol[base + 2 * u + 2] = bool((colors[u] >> 1) & 1)
            edges = [(u, v) for u in range(V) for v in range(u + 1, V) if colors[u] != colors[v]]
            rng.shuffle(edges)
            edges = edges[:V]
            for ei, (u, v) in enumerate(edges):
                evar = base + 2 * V + ei + 1
                u0, u1 = base + 2 * u + 1, base + 2 * u + 2
                v0, v1 = base + 2 * v + 1, base + 2 * v + 2
                eq0 = (sol[u0] == sol[v0])
                sol[evar] = eq0
                clauses.append([-u0, -v0, evar])
                clauses.append([u0, v0, evar])
                clauses.append([-evar, -u1, -v1])
                clauses.append([-evar, u1, v1])
            rem = max(0, int(round(4.18 * blk_n)) - 4 * len(edges))
            for _ in range(rem):
                clauses.append(_rand_3clause(vs, rng, sol))
    n_bridges = max(2, int(round(0.16 * nvars)))
    for _ in range(n_bridges):
        b1, b2 = rng.sample(range(B), 2)
        v1, v2 = rng.sample(range(b1 * blk_n + 1, (b1 + 1) * blk_n + 1), 2)
        v3 = rng.randrange(b2 * blk_n + 1, (b2 + 1) * blk_n + 1)
        clauses.append(_rand_3clause([v1, v2, v3], rng, sol))
    return clauses, nvars


def gen_jobshop(J, K, want_unsat, rng):
    # J job-groups, K scheduling order/window vars each
    nvars = J * K
    sol = {v: (rng.random() < 0.5) for v in range(1, nvars + 1)}
    clauses = []
    bad_j = rng.randrange(J) if want_unsat else -1
    for j in range(J):
        vs = list(range(j * K + 1, (j + 1) * K + 1))
        m_loc = int(round(4.18 * K))
        if j == bad_j:
            clauses.extend(_make_unsat_block(vs, max(m_loc, int(round(5.4 * K))), rng))
        else:
            for _ in range(m_loc):
                a, b, c = rng.sample(vs, 3)
                # Transitivity / disjunctive 3-clause aligned with sol
                cl = [-a, -b, c]
                if not any((l > 0) == sol[abs(l)] for l in cl):
                    idx = rng.randrange(3)
                    cl[idx] = -cl[idx]
                clauses.append(cl)
    n_bridges = max(2, int(round(0.16 * nvars)))
    for _ in range(n_bridges):
        j1, j2 = rng.sample(range(J), 2)
        v1, v2 = rng.sample(range(j1 * K + 1, (j1 + 1) * K + 1), 2)
        v3 = rng.randrange(j2 * K + 1, (j2 + 1) * K + 1)
        clauses.append(_rand_3clause([v1, v2, v3], rng, sol))
    return clauses, nvars


def gen_comm_rand3(n, c_size, ratio, p_out, rng):
    K = n // c_size
    m = int(round(ratio * n))
    clauses = []
    for _ in range(m):
        if rng.random() < p_out and K >= 3:
            gs = rng.sample(range(K), 3)
            vs = [g * c_size + rng.randrange(c_size) + 1 for g in gs]
        else:
            g = rng.randrange(K)
            vs = rng.sample(range(g * c_size + 1, (g + 1) * c_size + 1), 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])
    return clauses, n


def fit_exp_alpha(xs, ys):
    if len(xs) < 2:
        return None, None
    x = np.array(xs, dtype=float)
    y = np.log(np.array(ys, dtype=float) + 1.0)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(slope), float(r2)


def main():
    t0 = time.time()
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    budget = int(cfg["cdcl_conf_budget"])
    total_wrong = 0
    deg_len_violations = 0

    fam_specs = {
        "strips": [("strips", (3, 4)), ("strips", (4, 5)), ("strips", (5, 6)), ("strips", (6, 6))],
        "depres": [("depres", (5, 12)), ("depres", (8, 12)), ("depres", (11, 12)), ("depres", (14, 12))],
        "regalloc": [("regalloc", (4, 5)), ("regalloc", (6, 5)), ("regalloc", (8, 5)), ("regalloc", (10, 5))],
        "jobshop": [("jobshop", (4, 15)), ("jobshop", (6, 15)), ("jobshop", (8, 15)), ("jobshop", (10, 15))],
    }
    trials_a = int(cfg["trials_a"])
    part_a = {}

    for fam, sizes in fam_specs.items():
        rows = []
        for _fn, sz in sizes:
            q_o, q_r, tw_o, tw_r = [], [], [], []
            c_o, c_r, u2u_o, u2u_r = [], [], [], []
            n_u2u = n_s2u = n_s2s = n_u2s = 0
            cov_o = cov_r = 0
            n_cur = 0
            for ti in range(trials_a):
                want_unsat = (ti < max(3, trials_a - 1))
                if fam == "strips":
                    cls, nvars = gen_strips(sz[0], sz[1], want_unsat, rng)
                elif fam == "depres":
                    cls, nvars = gen_depres(sz[0], sz[1], want_unsat, rng)
                elif fam == "regalloc":
                    cls, nvars = gen_regalloc(sz[0], sz[1], want_unsat, rng)
                else:
                    cls, nvars = gen_jobshop(sz[0], sz[1], want_unsat, rng)
                n_cur = nvars
                rew, ok = rewire_exact(cls, rng, passes=4)
                if not ok:
                    deg_len_violations += 1
                q_o.append(vig_modularity(cls, nvars))
                q_r.append(vig_modularity(rew, nvars))
                tw_o.append(min_degree_tw(cls, nvars) / nvars)
                tw_r.append(min_degree_tw(rew, nvars) / nvars)
                vo, co, wo = solve_checked(cls, budget)
                vr, cr, wr = solve_checked(rew, budget)
                total_wrong += wo + wr
                if vo != "unknown":
                    cov_o += 1
                if vr != "unknown":
                    cov_r += 1
                c_o.append(co)
                c_r.append(cr)
                if vo == "unsat" and vr == "unsat":
                    n_u2u += 1
                    u2u_o.append(co)
                    u2u_r.append(cr)
                elif vo == "sat" and vr == "unsat":
                    n_s2u += 1
                elif vo == "sat" and vr == "sat":
                    n_s2s += 1
                elif vo == "unsat" and vr == "sat":
                    n_u2s += 1
            rows.append({
                "n": n_cur,
                "q_orig": round(float(np.median(q_o)), 4),
                "q_rew": round(float(np.median(q_r)), 4),
                "dq": round(float(np.median(q_o) - np.median(q_r)), 4),
                "tw_orig": round(float(np.median(tw_o)), 4),
                "tw_rew": round(float(np.median(tw_r)), 4),
                "dtw": round(float(np.median(tw_r) - np.median(tw_o)), 4),
                "conf_orig": round(float(np.median(c_o)), 1),
                "conf_rew": round(float(np.median(c_r)), 1),
                "u2u_conf_orig": round(float(np.median(u2u_o)), 1) if u2u_o else None,
                "u2u_conf_rew": round(float(np.median(u2u_r)), 1) if u2u_r else None,
                "n_u2u": n_u2u, "n_s2u": n_s2u, "n_s2s": n_s2s, "n_u2s": n_u2s,
                "cov_orig": round(cov_o / trials_a, 3),
                "cov_rew": round(cov_r / trials_a, 3),
            })
        ns = [r["n"] for r in rows]
        ao, r2o = fit_exp_alpha(ns, [r["conf_orig"] for r in rows])
        ar, r2r = fit_exp_alpha(ns, [r["conf_rew"] for r in rows])
        u_rows = [r for r in rows if r["u2u_conf_orig"] is not None]
        uao, _ = fit_exp_alpha([r["n"] for r in u_rows], [r["u2u_conf_orig"] for r in u_rows])
        uar, ur2r = fit_exp_alpha([r["n"] for r in u_rows], [r["u2u_conf_rew"] for r in u_rows])
        top_u2u_ratio = None
        if u_rows:
            tr = u_rows[-1]
            top_u2u_ratio = round((tr["u2u_conf_rew"] + 1.0) / (tr["u2u_conf_orig"] + 1.0), 2)
        part_a[fam] = {
            "rows": rows,
            "mean_dq": round(float(np.mean([r["dq"] for r in rows])), 4),
            "mean_dtw": round(float(np.mean([r["dtw"] for r in rows])), 4),
            "alpha_orig": round(ao, 5) if ao is not None else None,
            "alpha_rew": round(ar, 5) if ar is not None else None,
            "alpha_ratio": round(ar / max(ao, 1e-4), 2) if (ao is not None and ar is not None) else None,
            "u2u_alpha_orig": round(uao, 5) if uao is not None else None,
            "u2u_alpha_rew": round(uar, 5) if uar is not None else None,
            "u2u_rew_r2": round(ur2r, 4) if ur2r is not None else None,
            "u2u_alpha_ratio": round(uar / max(uao, 1e-4), 2) if (uao is not None and uar is not None) else None,
            "top_u2u_conf_ratio": top_u2u_ratio,
        }

    part_b = {}
    trials_b = int(cfg["trials_b"])
    c_size = int(cfg["comm_size"])
    ratio_b = float(cfg["ratio_b"])
    b_summary = []
    for p_out in cfg["p_outs"]:
        rows = []
        for n in cfg["b_ns"]:
            qs, tws, confs = [], [], []
            sats = covs = 0
            for _ in range(trials_b):
                cls, nvars = gen_comm_rand3(n, c_size, ratio_b, p_out, rng)
                qs.append(vig_modularity(cls, nvars))
                tws.append(min_degree_tw(cls, nvars) / nvars)
                v, cf, w = solve_checked(cls, budget)
                total_wrong += w
                if v != "unknown":
                    covs += 1
                if v == "sat":
                    sats += 1
                confs.append(cf)
            rows.append({
                "n": n,
                "q_med": round(float(np.median(qs)), 4),
                "tw_frac": round(float(np.median(tws)), 4),
                "conf_med": round(float(np.median(confs)), 1),
                "p_sat": round(sats / trials_b, 3),
                "cov": round(covs / trials_b, 3),
            })
        alpha, r2 = fit_exp_alpha([r["n"] for r in rows], [r["conf_med"] for r in rows])
        mean_q = round(float(np.mean([r["q_med"] for r in rows])), 4)
        part_b[str(p_out)] = {
            "rows": rows,
            "mean_q": mean_q,
            "alpha": round(alpha, 5) if alpha is not None else None,
            "r2": round(r2, 4) if r2 is not None else None,
        }
        b_summary.append((p_out, mean_q, alpha))

    alphas_b = [x[2] for x in b_summary]
    qs_b = [x[1] for x in b_summary]
    monotone_q = all(qs_b[i] > qs_b[i + 1] for i in range(len(qs_b) - 1))
    monotone_alpha = all(alphas_b[i] < alphas_b[i + 1] for i in range(len(alphas_b) - 1))

    out = {
        "name": NAME,
        "total_wrong": total_wrong,
        "deg_len_violations": deg_len_violations,
        "part_a": part_a,
        "part_b": part_b,
        "dose_response_monotone_q": monotone_q,
        "dose_response_monotone_alpha": monotone_alpha,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
