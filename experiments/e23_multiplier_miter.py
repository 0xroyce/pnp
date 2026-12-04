import json, math, os, random, sys, time
import numpy as np
from pysat.solvers import Solver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algorithms import a08_unified_lin_cp, a11_flp_lookahead

NAME = "e23_multiplier_miter"
DESC = "100% UNSAT industrial circuit equivalence miters: Array vs Wallace multiplier vs RCA vs Kogge-Stone adder, with SAT controls and treewidth."
DEFAULTS = {
    "ks": [4, 5, 6, 7, 8, 9],
    "trials": 3,
    "flp_budget_s": 0.4,
    "lin_cp_budget_s": 0.4,
    "cdcl_conf_budget": 400000,
    "seed": 229,
}


class CNFBuilder:
    def __init__(self):
        self.nvars = 0
        self.clauses = []

    def new_var(self):
        self.nvars += 1
        return self.nvars

    def const(self, val):
        v = self.new_var()
        self.clauses.append([v if val else -v])
        return v

    def and_gate(self, a, b):
        c = self.new_var()
        self.clauses.extend([[-c, a], [-c, b], [c, -a, -b]])
        return c

    def or_gate(self, a, b):
        c = self.new_var()
        self.clauses.extend([[c, -a], [c, -b], [-c, a, b]])
        return c

    def xor2_gate(self, a, b):
        c = self.new_var()
        self.clauses.extend([[-a, -b, -c], [a, b, -c], [a, -b, c], [-a, b, c]])
        return c

    def half_adder(self, a, b):
        return self.xor2_gate(a, b), self.and_gate(a, b)

    def full_adder(self, a, b, cin):
        t = self.xor2_gate(a, b)
        s = self.xor2_gate(t, cin)
        c1 = self.and_gate(a, b)
        c2 = self.and_gate(t, cin)
        cout = self.or_gate(c1, c2)
        return s, cout


def build_rca(b, A, B):
    k = len(A)
    s0, c = b.half_adder(A[0], B[0])
    S = [s0]
    for i in range(1, k):
        si, c = b.full_adder(A[i], B[i], c)
        S.append(si)
    S.append(c)
    return S


def build_ks_adder(b, A, B):
    k = len(A)
    g = [b.and_gate(A[i], B[i]) for i in range(k)]
    p = [b.xor2_gate(A[i], B[i]) for i in range(k)]
    G = list(g)
    P = list(p)
    step = 1
    while step < k:
        nG = list(G)
        nP = list(P)
        for i in range(step, k):
            t = b.and_gate(P[i], G[i - step])
            nG[i] = b.or_gate(G[i], t)
            nP[i] = b.and_gate(P[i], P[i - step])
        G, P = nG, nP
        step *= 2
    S = [p[0]]
    for i in range(1, k):
        S.append(b.xor2_gate(p[i], G[i - 1]))
    S.append(G[k - 1])
    return S


def build_array_mult(b, A, B):
    k = len(A)
    cur = [b.and_gate(A[j], B[0]) for j in range(k)]
    out = [cur[0]]
    cur = cur[1:]
    for i in range(1, k):
        row = [b.and_gate(A[j], B[i]) for j in range(k)]
        s0, c = b.half_adder(cur[0], row[0])
        nxt = [s0]
        if len(cur) == k - 1:
            for j in range(1, k - 1):
                sj, c = b.full_adder(cur[j], row[j], c)
                nxt.append(sj)
            sk, c = b.half_adder(row[k - 1], c)
            nxt.append(sk)
        else:
            for j in range(1, k):
                sj, c = b.full_adder(cur[j], row[j], c)
                nxt.append(sj)
        nxt.append(c)
        out.append(nxt[0])
        cur = nxt[1:]
    out.extend(cur)
    return out


def build_wallace_mult(b, A, B):
    k = len(A)
    cols = [[] for _ in range(2 * k)]
    for i in range(k):
        for j in range(k):
            cols[i + j].append(b.and_gate(A[i], B[j]))
    while any(len(c) > 2 for c in cols):
        nxt = [[] for _ in range(2 * k)]
        for w in range(2 * k):
            col = cols[w]
            idx = 0
            while idx + 3 <= len(col):
                s, co = b.full_adder(col[idx], col[idx + 1], col[idx + 2])
                nxt[w].append(s)
                if w + 1 < 2 * k:
                    nxt[w + 1].append(co)
                idx += 3
            rem = len(col) - idx
            if rem == 2:
                s, co = b.half_adder(col[idx], col[idx + 1])
                nxt[w].append(s)
                if w + 1 < 2 * k:
                    nxt[w + 1].append(co)
            elif rem == 1:
                nxt[w].append(col[idx])
        cols = nxt
    out = []
    carry = None
    for w in range(2 * k):
        bits = list(cols[w])
        if carry is not None:
            bits.append(carry)
        if len(bits) == 0:
            out.append(b.const(False))
            carry = None
        elif len(bits) == 1:
            out.append(bits[0])
            carry = None
        elif len(bits) == 2:
            s, carry = b.half_adder(bits[0], bits[1])
            out.append(s)
        else:
            s, carry = b.full_adder(bits[0], bits[1], bits[2])
            out.append(s)
    return out


def build_miter(kind, k, buggy=False, rng=None):
    b = CNFBuilder()
    A = [b.new_var() for _ in range(k)]
    B = [b.new_var() for _ in range(k)]
    if kind == "adder_miter":
        O1 = build_rca(b, A, B)
        O2 = build_ks_adder(b, A, B)
    else:
        O1 = build_array_mult(b, A, B)
        O2 = build_wallace_mult(b, A, B)
    if buggy:
        idx = len(O2) // 2
        O2[idx] = -O2[idx]
    diffs = [b.xor2_gate(O1[i], O2[i]) for i in range(len(O1))]
    b.clauses.append(diffs)
    clauses = b.clauses
    nvars = b.nvars
    if rng is not None:
        perm = list(range(1, nvars + 1))
        rng.shuffle(perm)
        signs = [1 if rng.random() < 0.5 else -1 for _ in range(nvars + 1)]
        clauses = [
            [signs[abs(l)] * (perm[abs(l) - 1] if l > 0 else -perm[abs(l) - 1]) for l in c]
            for c in clauses
        ]
        rng.shuffle(clauses)
    return clauses, nvars


def min_degree_tw(clauses, nvars):
    adj = [set() for _ in range(nvars + 1)]
    for c in clauses:
        vs = [abs(l) for l in c]
        if len(vs) > 20:
            continue
        for i in range(len(vs)):
            u = vs[i]
            for j in range(i + 1, len(vs)):
                v = vs[j]
                if u != v:
                    adj[u].add(v)
                    adj[v].add(u)
    alive = set(v for v in range(1, nvars + 1) if adj[v])
    tw = 0
    while alive:
        u = min(alive, key=lambda x: len(adj[x]))
        nbrs = list(adj[u])
        if len(nbrs) > tw:
            tw = len(nbrs)
        alive.remove(u)
        for v in nbrs:
            adj[v].discard(u)
        if len(nbrs) <= 80:
            for i in range(len(nbrs)):
                a = nbrs[i]
                for j in range(i + 1, len(nbrs)):
                    b = nbrs[j]
                    adj[a].add(b)
                    adj[b].add(a)
        adj[u].clear()
    return tw


def verify_model(clauses, model):
    if not model:
        return False
    val = {abs(l): (l > 0) for l in model}
    for c in clauses:
        if not any((val.get(abs(l), False) if l > 0 else not val.get(abs(l), True)) for l in c):
            return False
    return True


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited(expect_interrupt=True)
            dt = (time.perf_counter() - t0) * 1000.0
            stats = s.accum_stats()
            confs = int(stats.get("conflicts", 0))
            if res is True:
                return "sat", s.get_model(), confs, dt
            elif res is False:
                return "unsat", None, confs, dt
            return "unknown", None, confs, dt
    except Exception:
        return "unknown", None, 0, (time.perf_counter() - t0) * 1000.0


def run_algo(mod, clauses, nvars, budget_s):
    t0 = time.perf_counter()
    try:
        st, model = mod.solve(clauses, nvars, timeout_s=budget_s)
    except Exception:
        st, model = "unknown", None
    dt = (time.perf_counter() - t0) * 1000.0
    return st, model, dt


def fit_exp(xs, ys):
    pts = [(x, math.log(max(y, 1.0))) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 3:
        return None
    X = np.array([p[0] for p in pts], dtype=float)
    Y = np.array([p[1] for p in pts], dtype=float)
    a, b = np.polyfit(X, Y, 1)
    pred = a * X + b
    ss_res = float(np.sum((Y - pred) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"alpha": round(float(a), 4), "r2": round(float(r2), 4), "n_pts": len(pts)}


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    out = {"name": NAME, "params": cfg, "families": {}, "wrong": 0, "sat_controls": {}}

    for kind in ["adder_miter", "mult_miter"]:
        rows = []
        sat_ok = 0
        sat_tot = 0
        for k in cfg["ks"]:
            # SAT bug-injected soundness control
            sc, sn = build_miter(kind, k, buggy=True, rng=rng)
            sat_tot += 1
            cst, cmod, _, _ = run_cdcl(sc, cfg["cdcl_conf_budget"])
            if cst == "sat" and verify_model(sc, cmod):
                sat_ok += 1
            elif cst != "unknown":
                out["wrong"] += 1
            for mod, bud in [(a11_flp_lookahead, cfg["flp_budget_s"]), (a08_unified_lin_cp, cfg["lin_cp_budget_s"])]:
                ast, amod, _ = run_algo(mod, sc, sn, bud)
                if ast == "unsat" or (ast == "sat" and not verify_model(sc, amod)):
                    out["wrong"] += 1

            # UNSAT equivalence miter trials
            tws, cdcl_confs, cdcl_ms, flp_ms, lin_ms = [], [], [], [], []
            cdcl_cov = flp_cov = lin_cov = 0
            nvars_rep = nclauses_rep = 0
            for _ in range(cfg["trials"]):
                clauses, nvars = build_miter(kind, k, buggy=False, rng=rng)
                nvars_rep, nclauses_rep = nvars, len(clauses)
                tws.append(min_degree_tw(clauses, nvars))

                cst, cmod, confs, dt = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                if cst == "unsat":
                    cdcl_cov += 1
                    cdcl_confs.append(confs)
                    cdcl_ms.append(dt)
                elif cst == "sat":
                    out["wrong"] += 1

                fst, fmod, fdt = run_algo(a11_flp_lookahead, clauses, nvars, cfg["flp_budget_s"])
                if fst == "unsat":
                    flp_cov += 1
                    flp_ms.append(fdt)
                elif fst == "sat":
                    out["wrong"] += 1

                lst, lmod, ldt = run_algo(a08_unified_lin_cp, clauses, nvars, cfg["lin_cp_budget_s"])
                if lst == "unsat":
                    lin_cov += 1
                    lin_ms.append(ldt)
                elif lst == "sat":
                    out["wrong"] += 1

            nt = cfg["trials"]
            rows.append({
                "k": k,
                "nvars": nvars_rep,
                "nclauses": nclauses_rep,
                "tw_med": int(np.median(tws)),
                "cdcl_cov": round(cdcl_cov / nt, 3),
                "cdcl_confs_med": round(float(np.median(cdcl_confs)), 1) if cdcl_confs else None,
                "cdcl_ms_med": round(float(np.median(cdcl_ms)), 2) if cdcl_ms else None,
                "flp_cov": round(flp_cov / nt, 3),
                "flp_ms_med": round(float(np.median(flp_ms)), 2) if flp_ms else None,
                "lin_cp_cov": round(lin_cov / nt, 3),
                "lin_cp_ms_med": round(float(np.median(lin_ms)), 2) if lin_ms else None,
            })
        fit_xs = [r["k"] for r in rows if r["cdcl_cov"] >= 0.5 and r["cdcl_confs_med"] is not None]
        fit_ys = [r["cdcl_confs_med"] for r in rows if r["cdcl_cov"] >= 0.5 and r["cdcl_confs_med"] is not None]
        out["families"][kind] = {"rows": rows, "cdcl_exp_fit": fit_exp(fit_xs, fit_ys)}
        out["sat_controls"][kind] = f"{sat_ok}/{sat_tot}"

    print(json.dumps(out))


if __name__ == "__main__":
    main()
