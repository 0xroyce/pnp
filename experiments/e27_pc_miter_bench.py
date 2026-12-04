import importlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from pysat.solvers import Solver

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NAME = "e27_pc_miter_bench"
DESC = (
    "Benchmark Polynomial Calculus over Z (a15_poly_calc_miter) vs CDCL on permuted "
    "Array-vs-Wallace multiplier miters (UNSAT + bug-injected SAT) up to k=14 and "
    "planted multiplier factoring (SAT)."
)
DEFAULTS = {
    "algo": "a15_poly_calc_miter",
    "miter_ks": [4, 5, 6, 7, 8, 9, 10, 12, 14],
    "fact_ks": [6, 8, 10, 12],
    "trials": 2,
    "sat_trials": 1,
    "fact_trials": 2,
    "pc_budget_s": 2.0,
    "fact_budget_s": 1.0,
    "cdcl_conf_budget": 150000,
    "permute": True,
    "seed": 263,
}


class CNFBuilder:
    def __init__(self, n_init=0):
        self.nvars = n_init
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

    def add_or(self, x, y):
        z = self.new_var()
        self.clauses.append([z, -x])
        self.clauses.append([z, -y])
        self.clauses.append([-z, x, y])
        return z

    def add_xor(self, x, y):
        z = self.new_var()
        self.clauses.append([-z, -x, -y])
        self.clauses.append([-z, x, y])
        self.clauses.append([z, -x, y])
        self.clauses.append([z, x, -y])
        return z

    def add_ha(self, x, y):
        return self.add_xor(x, y), self.add_and(x, y)

    def add_fa(self, x, y, cin):
        t = self.add_xor(x, y)
        s = self.add_xor(t, cin)
        c1 = self.add_and(x, y)
        c2 = self.add_and(t, cin)
        c = self.add_or(c1, c2)
        return s, c


def build_array_mult(cb, a, b):
    k = len(a)
    pp = [[cb.add_and(a[i], b[j]) for j in range(k)] for i in range(k)]
    res = [pp[0][0]]
    sums = [pp[0][j] for j in range(1, k)]
    for i in range(1, k):
        carry = None
        next_sums = []
        for j in range(k - 1):
            if carry is None:
                s, carry = cb.add_ha(sums[j], pp[i][j])
            else:
                s, carry = cb.add_fa(sums[j], pp[i][j], carry)
            if j == 0:
                res.append(s)
            else:
                next_sums.append(s)
        # Last column of row i
        if i == 1:
            s, carry = cb.add_ha(pp[i][k - 1], carry)
        else:
            s, carry = cb.add_fa(sums[k - 1], pp[i][k - 1], carry)
        next_sums.append(s)
        next_sums.append(carry)
        sums = next_sums
    res.extend(sums)
    return res[: 2 * k]


def build_wallace_mult(cb, a, b, bug=False):
    k = len(a)
    cols = [[] for _ in range(2 * k)]
    for i in range(k):
        for j in range(k):
            if bug and i == k // 2 and j == k // 2:
                # Realistic bug: omit this partial product (replace with AND of a[i] and -a[i] -> False, or flip)
                # Flip by using OR instead of AND
                cols[i + j].append(cb.add_or(a[i], b[j]))
            else:
                cols[i + j].append(cb.add_and(a[i], b[j]))
    while any(len(c) > 2 for c in cols):
        new_cols = [[] for _ in range(2 * k)]
        for idx in range(2 * k):
            c = cols[idx]
            pos = 0
            while pos + 3 <= len(c):
                s, cry = cb.add_fa(c[pos], c[pos + 1], c[pos + 2])
                new_cols[idx].append(s)
                if idx + 1 < 2 * k:
                    new_cols[idx + 1].append(cry)
                pos += 3
            if pos + 2 == len(c) and len(c) > 2:
                s, cry = cb.add_ha(c[pos], c[pos + 1])
                new_cols[idx].append(s)
                if idx + 1 < 2 * k:
                    new_cols[idx + 1].append(cry)
                pos += 2
            while pos < len(c):
                new_cols[idx].append(c[pos])
                pos += 1
        cols = new_cols
    out = []
    carry = None
    for idx in range(2 * k):
        c = cols[idx]
        if carry is None:
            if len(c) == 1:
                out.append(c[0])
            elif len(c) == 2:
                s, carry = cb.add_ha(c[0], c[1])
                out.append(s)
            else:
                out.append(c[0])
        else:
            if len(c) == 0:
                out.append(carry)
                carry = None
            elif len(c) == 1:
                s, carry = cb.add_ha(c[0], carry)
                out.append(s)
            else:
                s, carry = cb.add_fa(c[0], c[1], carry)
                out.append(s)
    return out[: 2 * k]


def permute_cnf(clauses, nvars, rng):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    out = []
    for cl in clauses:
        c2 = [perm[abs(l) - 1] if l > 0 else -perm[abs(l) - 1] for l in cl]
        rng.shuffle(c2)
        out.append(c2)
    rng.shuffle(out)
    return out


def gen_miter(k, bug, permute, rng):
    cb = CNFBuilder(2 * k)
    a = list(range(1, k + 1))
    b = list(range(k + 1, 2 * k + 1))
    out_a = build_array_mult(cb, a, b)
    out_b = build_wallace_mult(cb, a, b, bug=bug)
    diffs = [cb.add_xor(out_a[j], out_b[j]) for j in range(2 * k)]
    cb.clauses.append(diffs)
    clauses = permute_cnf(cb.clauses, cb.nvars, rng) if permute else cb.clauses
    return clauses, cb.nvars


def gen_factoring(k, permute, rng):
    a_val = rng.randrange(1 << (k - 1), 1 << k) | 1
    b_val = rng.randrange(1 << (k - 1), 1 << k) | 1
    c_val = a_val * b_val
    cb = CNFBuilder(2 * k)
    a = list(range(1, k + 1))
    b = list(range(k + 1, 2 * k + 1))
    out = build_array_mult(cb, a, b)
    for j in range(2 * k):
        bit = (c_val >> j) & 1
        cb.clauses.append([out[j] if bit else -out[j]])
    clauses = permute_cnf(cb.clauses, cb.nvars, rng) if permute else cb.clauses
    return clauses, cb.nvars


def verify_model(clauses, model):
    if not isinstance(model, (list, tuple)):
        return False
    val = {}
    for lit in model:
        v = abs(lit)
        val[v] = lit > 0
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            if v in val and (val[v] if lit > 0 else not val[v]):
                ok = True
                break
        if not ok:
            return False
    return True


def run_cdcl(clauses, conf_budget):
    for name in ("cadical153", "g4", "m22"):
        try:
            s = Solver(name=name, bootstrap_with=clauses)
            break
        except Exception:
            s = None
    if s is None:
        return "unknown", None, 0.0, 0
    t0 = time.perf_counter()
    try:
        s.conf_budget(conf_budget)
        res = s.solve_limited(expect_interrupt=True)
        dt = (time.perf_counter() - t0) * 1000.0
        stats = s.accum_stats()
        confs = int(stats.get("conflicts", 0))
        if res is True:
            model = s.get_model()
            s.delete()
            return "sat", model, dt, confs
        elif res is False:
            s.delete()
            return "unsat", None, dt, confs
        else:
            s.delete()
            return "unknown", None, dt, confs
    except Exception:
        try:
            s.delete()
        except Exception:
            pass
        return "unknown", None, (time.perf_counter() - t0) * 1000.0, 0


def fit_scaling(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 3:
        return {"n_pts": len(pts), "exp_alpha": None, "exp_r2": None, "poly_slope": None, "poly_r2": None}
    x = np.array([p[0] for p in pts])
    ly = np.log(np.array([p[1] for p in pts]))
    lx = np.log(x)
    # Exponential fit: log(y) = alpha * x + c
    a_e, b_e = np.polyfit(x, ly, 1)
    pred_e = a_e * x + b_e
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2_e = 1.0 - float(np.sum((ly - pred_e) ** 2)) / ss_tot if ss_tot > 0 else 1.0
    # Polynomial fit: log(y) = p * log(x) + c
    a_p, b_p = np.polyfit(lx, ly, 1)
    pred_p = a_p * lx + b_p
    r2_p = 1.0 - float(np.sum((ly - pred_p) ** 2)) / ss_tot if ss_tot > 0 else 1.0
    return {
        "n_pts": len(pts),
        "exp_alpha": round(float(a_e), 4),
        "exp_r2": round(float(r2_e), 4),
        "poly_slope": round(float(a_p), 4),
        "poly_r2": round(float(r2_p), 4),
    }


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    mod = importlib.import_module(f"algorithms.{cfg['algo']}")
    solve_pc = mod.solve

    total_wrong = 0
    pc_wrong = 0
    cdcl_wrong = 0

    def eval_family(family_name, ks, n_trials, expected_status, budget_s, gen_fn):
        nonlocal total_wrong, pc_wrong, cdcl_wrong
        if n_trials <= 0 or not ks:
            return {"family": family_name, "rows": [], "pc_time_fit": {"n_pts": 0}, "cdcl_conf_fit": {"n_pts": 0}}
        rows = []
        for k in ks:
            pc_times, pc_ok = [], 0
            cdcl_times, cdcl_confs, cdcl_ok = [], [], 0
            nv_last, nc_last = 0, 0
            for _ in range(n_trials):
                clauses, nvars = gen_fn(k)
                nv_last, nc_last = nvars, len(clauses)
                t0 = time.perf_counter()
                try:
                    st, model = solve_pc(clauses, nvars, timeout_s=budget_s)
                except Exception:
                    st, model = "unknown", None
                dt = (time.perf_counter() - t0) * 1000.0
                if st == "sat":
                    if expected_status == "unsat" or not verify_model(clauses, model):
                        pc_wrong += 1
                        total_wrong += 1
                    else:
                        pc_ok += 1
                        pc_times.append(dt)
                elif st == "unsat":
                    if expected_status == "sat":
                        pc_wrong += 1
                        total_wrong += 1
                    else:
                        pc_ok += 1
                        pc_times.append(dt)

                cst, cmodel, cdt, cconf = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                if cst == "sat":
                    if expected_status == "unsat" or not verify_model(clauses, cmodel):
                        cdcl_wrong += 1
                        total_wrong += 1
                    else:
                        cdcl_ok += 1
                        cdcl_times.append(cdt)
                        cdcl_confs.append(cconf)
                elif cst == "unsat":
                    if expected_status == "sat":
                        cdcl_wrong += 1
                        total_wrong += 1
                    else:
                        cdcl_ok += 1
                        cdcl_times.append(cdt)
                        cdcl_confs.append(cconf)
            rows.append({
                "k": k,
                "nvars": nv_last,
                "nclauses": nc_last,
                "pc_cov": round(pc_ok / n_trials, 3),
                "pc_med_ms": round(float(np.median(pc_times)), 3) if pc_times else None,
                "cdcl_cov": round(cdcl_ok / n_trials, 3),
                "cdcl_med_ms": round(float(np.median(cdcl_times)), 3) if cdcl_times else None,
                "cdcl_med_confs": round(float(np.median(cdcl_confs)), 1) if cdcl_confs else None,
            })
        pc_fit = fit_scaling(
            [r["k"] for r in rows if r["pc_cov"] >= 0.5],
            [r["pc_med_ms"] for r in rows if r["pc_cov"] >= 0.5],
        )
        cdcl_fit = fit_scaling(
            [r["k"] for r in rows if r["cdcl_cov"] >= 0.5],
            [r["cdcl_med_confs"] for r in rows if r["cdcl_cov"] >= 0.5],
        )
        return {"family": family_name, "rows": rows, "pc_time_fit": pc_fit, "cdcl_conf_fit": cdcl_fit}

    res_unsat = eval_family(
        "mult_miter_unsat",
        cfg["miter_ks"],
        cfg["trials"],
        "unsat",
        cfg["pc_budget_s"],
        lambda k: gen_miter(k, False, cfg["permute"], rng),
    )
    res_sat = eval_family(
        "mult_miter_sat",
        cfg["miter_ks"],
        cfg["sat_trials"],
        "sat",
        cfg["pc_budget_s"],
        lambda k: gen_miter(k, True, cfg["permute"], rng),
    )
    res_fact = eval_family(
        "mult_factoring",
        cfg["fact_ks"],
        cfg["fact_trials"],
        "sat",
        cfg["fact_budget_s"],
        lambda k: gen_factoring(k, cfg["permute"], rng),
    )

    out = {
        "experiment": NAME,
        "algo": cfg["algo"],
        "total_wrong": total_wrong,
        "pc_wrong": pc_wrong,
        "cdcl_wrong": cdcl_wrong,
        "mult_miter_unsat": res_unsat,
        "mult_miter_sat": res_sat,
        "mult_factoring": res_fact,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
