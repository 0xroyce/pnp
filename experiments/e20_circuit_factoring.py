import importlib
import json
import math
import os
import random
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pysat.solvers import Solver

NAME = "e20_circuit_factoring"
DESC = "Benchmark CDCL, a11_flp_lookahead, and ProbSAT on planted semiprime multiplier factoring (A*B=C) vs bounded-treewidth adder control (A+B=C) with min-degree treewidth measurements."
DEFAULTS = {
    "ks": [6, 8, 10, 12, 14],
    "trials": 5,
    "flp_budget_s": 0.6,
    "probsat_budget_s": 0.1,
    "cdcl_conf_budget": 500000,
    "seed": 181,
}


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def kbit_primes(k):
    lo = (1 << (k - 1)) | 1
    hi = (1 << k) - 1
    return [x for x in range(lo, hi + 1, 2) if is_prime(x)]


class CircuitCNF:
    def __init__(self):
        self.nvars = 0
        self.clauses = []

    def new_var(self):
        self.nvars += 1
        return self.nvars

    def add_and(self, x, y):
        z = self.new_var()
        self.clauses.append([-z, x])
        self.clauses.append([-z, y])
        self.clauses.append([z, -x, -y])
        return z

    def add_xor2(self, x, y):
        z = self.new_var()
        self.clauses.append([-z, x, y])
        self.clauses.append([-z, -x, -y])
        self.clauses.append([z, -x, y])
        self.clauses.append([z, x, -y])
        return z

    def add_xor3(self, x, y, w):
        z = self.new_var()
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1):
                    lx = -x if a else x
                    ly = -y if b else y
                    lw = -w if c else w
                    lz = z if (a ^ b ^ c) else -z
                    self.clauses.append([lz, lx, ly, lw])
        return z

    def add_maj3(self, x, y, w):
        z = self.new_var()
        self.clauses.append([-z, x, y])
        self.clauses.append([-z, x, w])
        self.clauses.append([-z, y, w])
        self.clauses.append([z, -x, -y])
        self.clauses.append([z, -x, -w])
        self.clauses.append([z, -y, -w])
        return z

    def half_adder(self, x, y):
        return self.add_xor2(x, y), self.add_and(x, y)

    def full_adder(self, x, y, c):
        return self.add_xor3(x, y, c), self.add_maj3(x, y, c)


def build_adder_cnf(k, target_c):
    cb = CircuitCNF()
    a_vars = [cb.new_var() for _ in range(k)]
    b_vars = [cb.new_var() for _ in range(k)]
    # Fix MSBs to 1 to match multiplier domain
    cb.clauses.append([a_vars[k - 1]])
    cb.clauses.append([b_vars[k - 1]])
    out_vars = []
    carry = None
    for j in range(k):
        if carry is None:
            s, carry = cb.half_adder(a_vars[j], b_vars[j])
        else:
            s, carry = cb.full_adder(a_vars[j], b_vars[j], carry)
        out_vars.append(s)
    out_vars.append(carry)
    for bit_idx, v in enumerate(out_vars):
        bit = (target_c >> bit_idx) & 1
        cb.clauses.append([v if bit else -v])
    return cb.clauses, cb.nvars, a_vars, b_vars


def build_multiplier_cnf(k, target_c):
    cb = CircuitCNF()
    a_vars = [cb.new_var() for _ in range(k)]
    b_vars = [cb.new_var() for _ in range(k)]
    # Fix MSBs to 1 so factors are genuine k-bit numbers (>= 2^(k-1))
    cb.clauses.append([a_vars[k - 1]])
    cb.clauses.append([b_vars[k - 1]])
    # Partial products p[i][j] = a[i] & b[j]
    p = [[cb.add_and(a_vars[i], b_vars[j]) for j in range(k)] for i in range(k)]
    out_vars = [p[0][0]]
    prev_row = [p[0][j] for j in range(1, k)]  # length k-1
    for i in range(1, k):
        new_row = []
        carry = None
        for j in range(k):
            x = prev_row[j] if j < len(prev_row) else None
            y = p[i][j]
            if x is None and carry is None:
                s, carry = y, None
            elif x is None:
                s, carry = cb.half_adder(y, carry)
            elif carry is None:
                s, carry = cb.half_adder(x, y)
            else:
                s, carry = cb.full_adder(x, y, carry)
            new_row.append(s)
        if carry is not None:
            new_row.append(carry)
        out_vars.append(new_row[0])
        prev_row = new_row[1:]
    out_vars.extend(prev_row)
    for bit_idx, v in enumerate(out_vars):
        bit = (target_c >> bit_idx) & 1
        cb.clauses.append([v if bit else -v])
    return cb.clauses, cb.nvars, a_vars, b_vars


def check_model(clauses, model, a_vars, b_vars, target_c, mode):
    if model is None:
        return False
    val = {}
    for lit in model:
        val[abs(lit)] = lit > 0
    for cl in clauses:
        if not any(val.get(abs(l), False) == (l > 0) for l in cl):
            return False
    a = sum((1 << i) for i, v in enumerate(a_vars) if val.get(v, False))
    b = sum((1 << i) for i, v in enumerate(b_vars) if val.get(v, False))
    k = len(a_vars)
    if a < (1 << (k - 1)) or b < (1 << (k - 1)):
        return False
    if mode == "multiplier":
        return a * b == target_c
    return a + b == target_c


def min_degree_tw(clauses, nvars):
    adj = [set() for _ in range(nvars + 1)]
    for cl in clauses:
        if len(cl) <= 1:
            continue
        vs = [abs(l) for l in cl]
        for i in range(len(vs)):
            u = vs[i]
            for j in range(i + 1, len(vs)):
                w = vs[j]
                if u != w:
                    adj[u].add(w)
                    adj[w].add(u)
    active = {v for v in range(1, nvars + 1) if adj[v]}
    tw = 0
    while active:
        u = min(active, key=lambda v: len(adj[v]))
        nbrs = list(adj[u])
        deg = len(nbrs)
        if deg > tw:
            tw = deg
        active.remove(u)
        for w in nbrs:
            adj[w].discard(u)
        for i in range(deg):
            wi = nbrs[i]
            ai = adj[wi]
            for j in range(i + 1, deg):
                wj = nbrs[j]
                ai.add(wj)
                adj[wj].add(wi)
        adj[u].clear()
    return tw


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name="g3", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited(expect_interrupt=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            stats = s.accum_stats()
            confs = int(stats.get("conflicts", 0))
            if res is True:
                return "sat", s.get_model(), dt_ms, confs
            if res is False:
                return "unsat", None, dt_ms, confs
            return "unknown", None, dt_ms, confs
    except Exception:
        return "unknown", None, (time.perf_counter() - t0) * 1000.0, 0


def run_probsat(clauses, nvars, timeout_s, rng):
    t0 = time.perf_counter()
    deadline = t0 + timeout_s
    assign = [False] + [bool(rng.getrandbits(1)) for _ in range(nvars)]
    pos_occ = [[] for _ in range(nvars + 1)]
    neg_occ = [[] for _ in range(nvars + 1)]
    for ci, cl in enumerate(clauses):
        for lit in cl:
            if lit > 0:
                pos_occ[lit].append(ci)
            else:
                neg_occ[-lit].append(ci)
    sat_cnt = [0] * len(clauses)
    unsat = []
    unsat_pos = [-1] * len(clauses)
    for ci, cl in enumerate(clauses):
        cnt = 0
        for lit in cl:
            if (lit > 0 and assign[lit]) or (lit < 0 and not assign[-lit]):
                cnt += 1
        sat_cnt[ci] = cnt
        if cnt == 0:
            unsat_pos[ci] = len(unsat)
            unsat.append(ci)
    cb = 2.3
    eps = 1.0
    steps = 0
    while unsat:
        if (steps & 255) == 0 and time.perf_counter() >= deadline:
            return "unknown", None, (time.perf_counter() - t0) * 1000.0
        steps += 1
        ci = unsat[rng.randrange(len(unsat))]
        cl = clauses[ci]
        best_v = abs(cl[0])
        weights = []
        tot = 0.0
        for lit in cl:
            v = abs(lit)
            brk = 0
            occ = pos_occ[v] if assign[v] else neg_occ[v]
            for cj in occ:
                if sat_cnt[cj] == 1:
                    brk += 1
            w = (eps + brk) ** (-cb)
            weights.append((v, w))
            tot += w
        r = rng.random() * tot
        acc = 0.0
        for v, w in weights:
            acc += w
            if acc >= r:
                best_v = v
                break
        old_val = assign[best_v]
        assign[best_v] = not old_val
        dec_list = pos_occ[best_v] if old_val else neg_occ[best_v]
        inc_list = neg_occ[best_v] if old_val else pos_occ[best_v]
        for cj in dec_list:
            sat_cnt[cj] -= 1
            if sat_cnt[cj] == 0:
                unsat_pos[cj] = len(unsat)
                unsat.append(cj)
        for cj in inc_list:
            if sat_cnt[cj] == 0:
                pos = unsat_pos[cj]
                last = unsat.pop()
                if pos < len(unsat):
                    unsat[pos] = last
                    unsat_pos[last] = pos
                unsat_pos[cj] = -1
            sat_cnt[cj] += 1
    model = [v if assign[v] else -v for v in range(1, nvars + 1)]
    return "sat", model, (time.perf_counter() - t0) * 1000.0


def fit_exp(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 2:
        return {"alpha": None, "r2": None}
    x = np.array([p[0] for p in pts], dtype=float)
    ly = np.array([math.log(p[1]) for p in pts], dtype=float)
    slope, intercept = np.polyfit(x, ly, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return {"alpha": round(float(slope), 4), "r2": round(float(r2), 4)}


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    flp_mod = None
    try:
        flp_mod = importlib.import_module("algorithms.a11_flp_lookahead")
    except Exception:
        flp_mod = None

    out = {"name": NAME, "params": cfg, "families": {}}
    for mode in ("adder", "multiplier"):
        rows = []
        for k in cfg["ks"]:
            primes = kbit_primes(k)
            tws = []
            nvars_list = []
            nclauses_list = []
            cdcl_confs, cdcl_ms, cdcl_ok, cdcl_wrong = [], [], 0, 0
            flp_ms, flp_ok, flp_wrong = [], 0, 0
            ps_ms, ps_ok, ps_wrong = [], 0, 0
            for _ in range(cfg["trials"]):
                p = rng.choice(primes)
                q = rng.choice(primes)
                if mode == "multiplier":
                    target_c = p * q
                    clauses, nvars, a_vars, b_vars = build_multiplier_cnf(k, target_c)
                else:
                    target_c = p + q
                    clauses, nvars, a_vars, b_vars = build_adder_cnf(k, target_c)
                nvars_list.append(nvars)
                nclauses_list.append(len(clauses))
                tws.append(min_degree_tw(clauses, nvars))

                st, mod, ms, confs = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                if st == "sat":
                    if check_model(clauses, mod, a_vars, b_vars, target_c, mode):
                        cdcl_ok += 1
                        cdcl_confs.append(confs)
                        cdcl_ms.append(ms)
                    else:
                        cdcl_wrong += 1
                elif st == "unsat":
                    cdcl_wrong += 1

                if flp_mod is not None:
                    t0 = time.perf_counter()
                    try:
                        st_f, mod_f = flp_mod.solve(clauses, nvars, timeout_s=cfg["flp_budget_s"])
                    except Exception:
                        st_f, mod_f = "unknown", None
                    ms_f = (time.perf_counter() - t0) * 1000.0
                    if st_f == "sat":
                        if check_model(clauses, mod_f, a_vars, b_vars, target_c, mode):
                            flp_ok += 1
                            flp_ms.append(ms_f)
                        else:
                            flp_wrong += 1
                    elif st_f == "unsat":
                        flp_wrong += 1

                st_p, mod_p, ms_p = run_probsat(clauses, nvars, cfg["probsat_budget_s"], rng)
                if st_p == "sat":
                    if check_model(clauses, mod_p, a_vars, b_vars, target_c, mode):
                        ps_ok += 1
                        ps_ms.append(ms_p)
                    else:
                        ps_wrong += 1
                elif st_p == "unsat":
                    ps_wrong += 1

            tr = cfg["trials"]
            rows.append({
                "k": k,
                "n_in": 2 * k,
                "nvars": int(np.median(nvars_list)),
                "nclauses": int(np.median(nclauses_list)),
                "tw_med": round(float(np.median(tws)), 2),
                "cdcl": {
                    "cov": round(cdcl_ok / tr, 3),
                    "med_confs": round(float(np.median(cdcl_confs)), 1) if cdcl_confs else None,
                    "med_ms": round(float(np.median(cdcl_ms)), 3) if cdcl_ms else None,
                    "wrong": cdcl_wrong,
                },
                "flp": {
                    "cov": round(flp_ok / tr, 3),
                    "med_ms": round(float(np.median(flp_ms)), 3) if flp_ms else None,
                    "wrong": flp_wrong,
                },
                "probsat": {
                    "cov": round(ps_ok / tr, 3),
                    "med_ms": round(float(np.median(ps_ms)), 3) if ps_ms else None,
                    "wrong": ps_wrong,
                },
            })
        ks_fit = [r["k"] for r in rows]
        confs_fit = [r["cdcl"]["med_confs"] for r in rows]
        ms_fit = [r["cdcl"]["med_ms"] for r in rows]
        out["families"][mode] = {
            "rows": rows,
            "cdcl_confs_exp_k": fit_exp(ks_fit, confs_fit),
            "cdcl_ms_exp_k": fit_exp(ks_fit, ms_fit),
            "total_wrong": sum(r["cdcl"]["wrong"] + r["flp"]["wrong"] + r["probsat"]["wrong"] for r in rows),
        }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
