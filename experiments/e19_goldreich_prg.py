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

NAME = "e19_goldreich_prg"
DESC = "Benchmark CDCL, a11_flp_lookahead (GF(2)+Hall+FLP), and ProbSAT on 100% SAT planted Goldreich P5 PRG inversion vs pure 3-XOR (p_nonlin in {0.0, 0.5, 1.0})."
DEFAULTS = {
    "sizes": [20, 28, 36, 44, 52, 60],
    "p_list": [0.0, 0.5, 1.0],
    "ratio": 1.5,
    "trials": 6,
    "flp_budget_s": 0.5,
    "probsat_budget_s": 0.25,
    "cdcl_conf_budget": 300000,
    "seed": 167,
}


def emit_xor3(a, b, c, rhs):
    if rhs == 0:
        return [[-a, b, c], [a, -b, c], [a, b, -c], [-a, -b, -c]]
    return [[a, b, c], [-a, -b, c], [-a, b, -c], [a, -b, -c]]


def gen_goldreich_p5(n, ratio, p_nonlin, rng):
    x_true = [rng.randint(0, 1) for _ in range(n)]
    vals = [0] + list(x_true)
    m = max(1, int(round(ratio * n)))
    clauses = []
    nvars = n
    vars_pool = list(range(1, n + 1))
    for _ in range(m):
        if rng.random() < p_nonlin:
            i1, i2, i3, i4, i5 = rng.sample(vars_pool, 5)
            nvars += 1
            z = nvars
            z_val = vals[i4] & vals[i5]
            vals.append(z_val)
            clauses.extend([[-z, i4], [-z, i5], [z, -i4, -i5]])
            nvars += 1
            u = nvars
            u_val = vals[i1] ^ vals[i2]
            vals.append(u_val)
            clauses.extend(emit_xor3(i1, i2, u, 0))
            y = u_val ^ vals[i3] ^ z_val
            clauses.extend(emit_xor3(u, i3, z, y))
        else:
            i1, i2, i3 = rng.sample(vars_pool, 3)
            y = vals[i1] ^ vals[i2] ^ vals[i3]
            clauses.extend(emit_xor3(i1, i2, i3, y))
    for cl in clauses:
        if not any((vals[lit] == 1 if lit > 0 else vals[-lit] == 0) for lit in cl):
            raise RuntimeError("Planted assignment failed clause check")
    return clauses, nvars


def verify_model(clauses, model):
    if not isinstance(model, list):
        return False
    assign = {}
    for lit in model:
        v = abs(lit)
        assign[v] = lit > 0
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            if v in assign and assign[v] == (lit > 0):
                ok = True
                break
        if not ok:
            return False
    return True


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name="g3", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited(expect_interrupt=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            st = s.accum_stats()
            conf = int(st.get("conflicts", 0))
            if res is True:
                return "sat", s.get_model(), dt_ms, conf
            if res is False:
                return "unsat", None, dt_ms, conf
            return "unknown", None, dt_ms, conf
    except Exception:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return "unknown", None, dt_ms, 0


def run_probsat(clauses, nvars, timeout_s, seed):
    t0 = time.perf_counter()
    rng = random.Random(seed)
    val = [0] + [rng.randint(0, 1) for _ in range(nvars)]
    pos_occ = [[] for _ in range(nvars + 1)]
    neg_occ = [[] for _ in range(nvars + 1)]
    sat_cnt = [0] * len(clauses)
    unsat = []
    unsat_pos = [-1] * len(clauses)
    for ci, cl in enumerate(clauses):
        cnt = 0
        for lit in cl:
            v = abs(lit)
            if lit > 0:
                pos_occ[v].append(ci)
                if val[v] == 1:
                    cnt += 1
            else:
                neg_occ[v].append(ci)
                if val[v] == 0:
                    cnt += 1
        sat_cnt[ci] = cnt
        if cnt == 0:
            unsat_pos[ci] = len(unsat)
            unsat.append(ci)
    cb = 2.3
    weights_table = [((b + 1.0) ** (-cb)) for b in range(64)]
    steps = 0
    while unsat:
        if (steps & 255) == 0 and (time.perf_counter() - t0) >= timeout_s:
            return "unknown", None, (time.perf_counter() - t0) * 1000.0
        steps += 1
        ci = unsat[rng.randrange(len(unsat))]
        cl = clauses[ci]
        best_w = []
        tot_w = 0.0
        for lit in cl:
            v = abs(lit)
            cur_true_occ = pos_occ[v] if val[v] == 1 else neg_occ[v]
            brk = 0
            for c2 in cur_true_occ:
                if sat_cnt[c2] == 1:
                    brk += 1
            w = weights_table[brk] if brk < 64 else ((brk + 1.0) ** (-cb))
            best_w.append((v, w))
            tot_w += w
        r = rng.random() * tot_w
        acc = 0.0
        flip_v = best_w[-1][0]
        for v, w in best_w:
            acc += w
            if acc >= r:
                flip_v = v
                break
        old = val[flip_v]
        val[flip_v] = 1 - old
        dec_occ = pos_occ[flip_v] if old == 1 else neg_occ[flip_v]
        inc_occ = neg_occ[flip_v] if old == 1 else pos_occ[flip_v]
        for c2 in dec_occ:
            sat_cnt[c2] -= 1
            if sat_cnt[c2] == 0:
                unsat_pos[c2] = len(unsat)
                unsat.append(c2)
        for c2 in inc_occ:
            if sat_cnt[c2] == 0:
                pos = unsat_pos[c2]
                last = unsat.pop()
                if pos < len(unsat):
                    unsat[pos] = last
                    unsat_pos[last] = pos
                unsat_pos[c2] = -1
            sat_cnt[c2] += 1
    model = [v if val[v] == 1 else -v for v in range(1, nvars + 1)]
    return "sat", model, (time.perf_counter() - t0) * 1000.0


def fit_curves(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 3:
        return {"exp_alpha": None, "exp_r2": None, "pow_beta": None, "pow_r2": None}
    x = np.array([p[0] for p in pts], dtype=float)
    ly = np.log(np.array([p[1] for p in pts], dtype=float))
    lx = np.log(x)
    def lin_r2(u, v):
        slope, intercept = np.polyfit(u, v, 1)
        pred = slope * u + intercept
        ss_res = float(np.sum((v - pred) ** 2))
        ss_tot = float(np.sum((v - np.mean(v)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        return round(float(slope), 4), round(float(r2), 4)
    alpha, r2_e = lin_r2(x, ly)
    beta, r2_p = lin_r2(lx, ly)
    return {"exp_alpha": alpha, "exp_r2": r2_e, "pow_beta": beta, "pow_r2": r2_p}


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))
    flp_mod = importlib.import_module("algorithms.a11_flp_lookahead")
    rng = random.Random(cfg["seed"])
    out = {"experiment": NAME, "params": cfg, "regimes": {}}

    for p_nonlin in cfg["p_list"]:
        key = f"p_{p_nonlin:.1f}"
        solvers = {
            "cdcl": {"wrong": 0, "by_n": {}},
            "a11_flp": {"wrong": 0, "by_n": {}},
            "probsat": {"wrong": 0, "by_n": {}},
        }
        for n in cfg["sizes"]:
            cdcl_ms, cdcl_conf, cdcl_ok = [], [], 0
            flp_ms, flp_ok = [], 0
            ps_ms, ps_ok = [], 0
            for t in range(cfg["trials"]):
                clauses, nvars = gen_goldreich_p5(n, cfg["ratio"], p_nonlin, rng)
                # CDCL
                st, mod, ms, conf = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                if st == "sat":
                    if verify_model(clauses, mod):
                        cdcl_ok += 1
                        cdcl_ms.append(ms)
                        cdcl_conf.append(conf)
                    else:
                        solvers["cdcl"]["wrong"] += 1
                elif st == "unsat":
                    solvers["cdcl"]["wrong"] += 1
                # a11_flp_lookahead
                t0 = time.perf_counter()
                try:
                    st2, mod2 = flp_mod.solve(clauses, nvars, timeout_s=cfg["flp_budget_s"])
                except Exception:
                    st2, mod2 = "unknown", None
                ms2 = (time.perf_counter() - t0) * 1000.0
                if st2 == "sat":
                    if verify_model(clauses, mod2):
                        flp_ok += 1
                        flp_ms.append(ms2)
                    else:
                        solvers["a11_flp"]["wrong"] += 1
                elif st2 == "unsat":
                    solvers["a11_flp"]["wrong"] += 1
                # ProbSAT
                st3, mod3, ms3 = run_probsat(clauses, nvars, cfg["probsat_budget_s"], cfg["seed"] * 1000 + n * 17 + t)
                if st3 == "sat":
                    if verify_model(clauses, mod3):
                        ps_ok += 1
                        ps_ms.append(ms3)
                    else:
                        solvers["probsat"]["wrong"] += 1
                elif st3 == "unsat":
                    solvers["probsat"]["wrong"] += 1

            tr = float(cfg["trials"])
            solvers["cdcl"]["by_n"][str(n)] = {
                "cov": round(cdcl_ok / tr, 3),
                "med_ms": round(float(np.median(cdcl_ms)), 3) if cdcl_ms else None,
                "med_conf": round(float(np.median(cdcl_conf)), 1) if cdcl_conf else None,
            }
            solvers["a11_flp"]["by_n"][str(n)] = {
                "cov": round(flp_ok / tr, 3),
                "med_ms": round(float(np.median(flp_ms)), 3) if flp_ms else None,
            }
            solvers["probsat"]["by_n"][str(n)] = {
                "cov": round(ps_ok / tr, 3),
                "med_ms": round(float(np.median(ps_ms)), 3) if ps_ms else None,
            }

        for sname, sdata in solvers.items():
            ns_ok = [n for n in cfg["sizes"] if sdata["by_n"][str(n)]["cov"] >= 0.5]
            ys_ok = [sdata["by_n"][str(n)]["med_ms"] for n in ns_ok]
            sdata["fit_ms"] = fit_curves(ns_ok, ys_ok)
        out["regimes"][key] = solvers

    print(json.dumps(out))


if __name__ == "__main__":
    main()
