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

from pysat.solvers import Glucose4

NAME = "e26_poly_calc_miter"
DESC = "Test Polynomial Calculus over Z (a14_poly_calc_z) vs CDCL and a11_flp_lookahead on Array-vs-Wallace multiplier miters (UNSAT + bug-injected SAT) and planted multiplier factoring (SAT)."
DEFAULTS = {
    "miter_ks": [4, 5, 6, 7, 8, 9, 10, 12],
    "fact_ks": [6, 8, 10, 12, 14],
    "trials": 2,
    "sat_trials": 1,
    "fact_trials": 3,
    "pc_budget_s": 1.5,
    "flp_budget_s": 0.3,
    "cdcl_conf_budget": 150000,
    "permute": True,
    "seed": 251,
}


class CNFBuilder:
    def __init__(self):
        self.nvars = 0
        self.clauses = []

    def var(self):
        self.nvars += 1
        return self.nvars

    def add_and(self, a, b):
        z = self.var()
        self.clauses.extend([[-a, -b, z], [a, -z], [b, -z]])
        return z

    def add_or(self, a, b):
        z = self.var()
        self.clauses.extend([[a, b, -z], [-a, z], [-b, z]])
        return z

    def add_xor(self, a, b):
        z = self.var()
        self.clauses.extend([[-a, -b, -z], [a, b, -z], [-a, b, z], [a, -b, z]])
        return z

    def add_ha(self, a, b):
        s = self.add_xor(a, b)
        c = self.add_and(a, b)
        return s, c

    def add_fa(self, a, b, cin):
        s1, c1 = self.add_ha(a, b)
        s, c2 = self.add_ha(s1, cin)
        cout = self.add_or(c1, c2)
        return s, cout


def build_array_mult(b, a_bits, b_bits):
    k = len(a_bits)
    pp = [[b.add_and(a_bits[i], b_bits[j]) for i in range(k)] for j in range(k)]
    acc = list(pp[0])
    out = [acc[0]]
    prev = acc[1:]
    for j in range(1, k):
        row = pp[j]
        nxt = []
        carry = None
        for i in range(k):
            x = row[i]
            y = prev[i] if i < len(prev) else None
            if y is None and carry is None:
                s, c = x, None
            elif y is None:
                s, c = b.add_ha(x, carry)
            elif carry is None:
                s, c = b.add_ha(x, y)
            else:
                s, c = b.add_fa(x, y, carry)
            nxt.append(s)
            carry = c
        if carry is not None:
            nxt.append(carry)
        out.append(nxt[0])
        prev = nxt[1:]
    out.extend(prev)
    return out[: 2 * k]


def build_wallace_mult(b, a_bits, b_bits):
    k = len(a_bits)
    cols = [[] for _ in range(2 * k)]
    for i in range(k):
        for j in range(k):
            cols[i + j].append(b.add_and(a_bits[i], b_bits[j]))
    while any(len(c) > 2 for c in cols):
        nxt = [[] for _ in range(2 * k)]
        for idx in range(2 * k):
            col = cols[idx]
            p = 0
            while p + 2 < len(col):
                s, c = b.add_fa(col[p], col[p + 1], col[p + 2])
                nxt[idx].append(s)
                if idx + 1 < 2 * k:
                    nxt[idx + 1].append(c)
                p += 3
            if p + 1 < len(col):
                s, c = b.add_ha(col[p], col[p + 1])
                nxt[idx].append(s)
                if idx + 1 < 2 * k:
                    nxt[idx + 1].append(c)
                p += 2
            while p < len(col):
                nxt[idx].append(col[p])
                p += 1
        cols = nxt
    out = []
    carry = None
    for idx in range(2 * k):
        col = cols[idx]
        if len(col) == 0:
            if carry is not None:
                out.append(carry)
                carry = None
        elif len(col) == 1:
            if carry is None:
                out.append(col[0])
            else:
                s, carry = b.add_ha(col[0], carry)
                out.append(s)
        else:
            if carry is None:
                s, carry = b.add_ha(col[0], col[1])
            else:
                s, carry = b.add_fa(col[0], col[1], carry)
            out.append(s)
    return out[: 2 * k]


def permute_cnf(clauses, nvars, rng):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    out = []
    for cl in clauses:
        out.append([perm[lit - 1] if lit > 0 else -perm[-lit - 1] for lit in cl])
    rng.shuffle(out)
    return out


def make_mult_miter(k, bug, permute, rng):
    b = CNFBuilder()
    a_bits = [b.var() for _ in range(k)]
    b_bits = [b.var() for _ in range(k)]
    p = build_array_mult(b, a_bits, b_bits)
    q = build_wallace_mult(b, a_bits, b_bits)
    if bug:
        idx = rng.randrange(len(q))
        q[idx] = -q[idx]
    diffs = [b.add_xor(p[i], q[i]) for i in range(2 * k)]
    b.clauses.append(diffs)
    clauses = permute_cnf(b.clauses, b.nvars, rng) if permute else b.clauses
    return clauses, b.nvars


def make_factoring(k, permute, rng):
    b = CNFBuilder()
    a_bits = [b.var() for _ in range(k)]
    b_bits = [b.var() for _ in range(k)]
    p = build_array_mult(b, a_bits, b_bits)
    # Plant odd k-bit factors with MSB=1, LSB=1
    a_val = (1 << (k - 1)) | (rng.randrange(1 << (k - 2)) << 1) | 1
    b_val = (1 << (k - 1)) | (rng.randrange(1 << (k - 2)) << 1) | 1
    prod = a_val * b_val
    b.clauses.append([a_bits[0]])
    b.clauses.append([a_bits[k - 1]])
    b.clauses.append([b_bits[0]])
    b.clauses.append([b_bits[k - 1]])
    for i in range(2 * k):
        bit = (prod >> i) & 1
        b.clauses.append([p[i]] if bit else [-p[i]])
    clauses = permute_cnf(b.clauses, b.nvars, rng) if permute else b.clauses
    return clauses, b.nvars


def check_model(clauses, model):
    if not isinstance(model, list):
        return False
    val = {}
    for lit in model:
        v = abs(lit)
        val[v] = lit > 0
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            if v in val and (val[v] == (lit > 0)):
                ok = True
                break
        if not ok:
            return False
    return True


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Glucose4(bootstrap_with=clauses) as s:
            s.conf_budget(int(conf_budget))
            res = s.solve_limited(expect_interrupt=True)
            confs = int(s.accum_stats().get("conflicts", 0))
            model = s.get_model() if res is True else None
        ms = (time.perf_counter() - t0) * 1000.0
        if res is True:
            return "sat", model, ms, confs
        if res is False:
            return "unsat", None, ms, confs
        return "unknown", None, ms, confs
    except Exception:
        return "unknown", None, (time.perf_counter() - t0) * 1000.0, 0


def run_algo(mod, clauses, nvars, budget_s):
    t0 = time.perf_counter()
    try:
        verdict, model = mod.solve(clauses, nvars, timeout_s=float(budget_s))
        ms = (time.perf_counter() - t0) * 1000.0
        return verdict, model, ms
    except Exception:
        return "unknown", None, (time.perf_counter() - t0) * 1000.0


def fit_scaling(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 3:
        return None
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    ly = np.log(y)
    lx = np.log(x)
    # Exponential fit: log(y) = a + alpha * x
    alpha, a = np.polyfit(x, ly, 1)
    pred_e = a + alpha * x
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2_exp = 1.0 - float(np.sum((ly - pred_e) ** 2)) / ss_tot if ss_tot > 0 else 0.0
    # Polynomial fit: log(y) = b + p * log(x)
    p_exp, b = np.polyfit(lx, ly, 1)
    pred_p = b + p_exp * lx
    r2_poly = 1.0 - float(np.sum((ly - pred_p) ** 2)) / ss_tot if ss_tot > 0 else 0.0
    return {
        "n_pts": len(pts),
        "exp_alpha": round(float(alpha), 4),
        "exp_r2": round(float(r2_exp), 4),
        "poly_exp": round(float(p_exp), 4),
        "poly_r2": round(float(r2_poly), 4),
    }


def eval_family(instances, expected, algos, cfg):
    n = len(instances)
    stats = {name: {"solved": 0, "wrong": 0, "ms": [], "confs": []} for name in ["cdcl"] + list(algos.keys())}
    for clauses, nvars in instances:
        # CDCL
        v, m, ms, confs = run_cdcl(clauses, cfg["cdcl_conf_budget"])
        st = stats["cdcl"]
        if v in ("sat", "unsat"):
            st["solved"] += 1
            st["ms"].append(ms)
            st["confs"].append(confs)
            if v != expected or (v == "sat" and not check_model(clauses, m)):
                st["wrong"] += 1
        # Python algorithms
        for name, (mod, budget) in algos.items():
            v, m, ms = run_algo(mod, clauses, nvars, budget)
            st = stats[name]
            if v in ("sat", "unsat"):
                st["solved"] += 1
                st["ms"].append(ms)
                if v != expected or (v == "sat" and not check_model(clauses, m)):
                    st["wrong"] += 1
    out = {}
    for name, st in stats.items():
        entry = {
            "cov": round(st["solved"] / n, 3) if n else 0.0,
            "wrong": st["wrong"],
            "med_ms": round(float(np.median(st["ms"])), 3) if st["ms"] else None,
        }
        if name == "cdcl":
            entry["med_confs"] = round(float(np.median(st["confs"])), 1) if st["confs"] else None
        out[name] = entry
    return out


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])

    algos = {}
    for name, bkey in [("a14_poly_calc_z", "pc_budget_s"), ("a11_flp_lookahead", "flp_budget_s")]:
        try:
            mod = importlib.import_module(f"algorithms.{name}")
            algos[name] = (mod, cfg[bkey])
        except Exception as e:
            algos[name] = (None, cfg[bkey])
    algos = {k: v for k, v in algos.items() if v[0] is not None}

    results = {"mult_miter_unsat": [], "mult_miter_sat": [], "mult_factoring": []}
    total_wrong = 0

    for k in cfg["miter_ks"]:
        unsat_insts = [make_mult_miter(k, False, cfg["permute"], rng) for _ in range(cfg["trials"])]
        sat_insts = [make_mult_miter(k, True, cfg["permute"], rng) for _ in range(cfg["sat_trials"])]
        u_res = eval_family(unsat_insts, "unsat", algos, cfg)
        s_res = eval_family(sat_insts, "sat", algos, cfg)
        total_wrong += sum(d["wrong"] for d in u_res.values()) + sum(d["wrong"] for d in s_res.values())
        results["mult_miter_unsat"].append({
            "k": k, "nvars": unsat_insts[0][1], "nclauses": len(unsat_insts[0][0]), **u_res
        })
        results["mult_miter_sat"].append({
            "k": k, "nvars": sat_insts[0][1], "nclauses": len(sat_insts[0][0]), **s_res
        })

    for k in cfg["fact_ks"]:
        f_insts = [make_factoring(k, cfg["permute"], rng) for _ in range(cfg["fact_trials"])]
        f_res = eval_family(f_insts, "sat", algos, cfg)
        total_wrong += sum(d["wrong"] for d in f_res.values())
        results["mult_factoring"].append({
            "k": k, "nvars": f_insts[0][1], "nclauses": len(f_insts[0][0]), **f_res
        })

    fits = {
        "miter_unsat_cdcl_confs": fit_scaling(
            [r["k"] for r in results["mult_miter_unsat"]],
            [r["cdcl"]["med_confs"] if r["cdcl"]["cov"] >= 0.5 else None for r in results["mult_miter_unsat"]],
        ),
        "miter_unsat_a14_ms": fit_scaling(
            [r["k"] for r in results["mult_miter_unsat"]],
            [r["a14_poly_calc_z"]["med_ms"] if "a14_poly_calc_z" in r and r["a14_poly_calc_z"]["cov"] >= 0.5 else None for r in results["mult_miter_unsat"]],
        ),
        "factoring_cdcl_confs": fit_scaling(
            [r["k"] for r in results["mult_factoring"]],
            [r["cdcl"]["med_confs"] if r["cdcl"]["cov"] >= 0.5 else None for r in results["mult_factoring"]],
        ),
        "factoring_a14_ms": fit_scaling(
            [r["k"] for r in results["mult_factoring"]],
            [r["a14_poly_calc_z"]["med_ms"] if "a14_poly_calc_z" in r and r["a14_poly_calc_z"]["cov"] >= 0.5 else None for r in results["mult_factoring"]],
        ),
    }

    print(json.dumps({
        "experiment": NAME,
        "params": cfg,
        "total_wrong": total_wrong,
        "fits": fits,
        "results": results,
    }))


if __name__ == "__main__":
    main()
