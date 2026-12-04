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
from algorithms import a25_bva_dynxor_cdcl as algo_a25
from algorithms import a20_quad_gf2_dpll as algo_a20

NAME = "e32_hard_unsat_barrier_bench"
DESC = "Compare a25_bva_dynxor_cdcl, a20_quad_gf2_dpll, and CDCL (g4) on permuted UNSAT Goldreich P5 (m=2n, 3n) and UNSAT random 3-SAT (r=4.6) with planted SAT controls."
DEFAULTS = {
    "p5_ns": [20, 28, 36, 44, 52, 60, 68],
    "p5_stretches": [2.0, 3.0],
    "rand3_ns": [60, 80, 100, 120, 140],
    "rand3_ratio": 4.6,
    "trials": 5,
    "sat_trials": 2,
    "budget_s": 2.5,
    "sat_budget_s": 0.6,
    "cdcl_conf_budget": 250000,
    "max_wall_s": 190.0,
    "seed": 383,
}


def verify_model(clauses, model):
    if not isinstance(model, (list, tuple)):
        return False
    vals = {}
    for lit in model:
        v = abs(int(lit))
        if v == 0:
            continue
        val = lit > 0
        if v in vals and vals[v] != val:
            return False
        vals[v] = val
    for c in clauses:
        if not any(vals.get(abs(l), False) == (l > 0) for l in c):
            return False
    return True


def permute_cnf(clauses, nvars, rng):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    out = []
    for c in clauses:
        nc = [perm[abs(l) - 1] * (1 if l > 0 else -1) for l in c]
        rng.shuffle(nc)
        out.append(nc)
    rng.shuffle(out)
    return out


def encode_p5_constraint(vs, y):
    v1, v2, v3, v4, v5 = vs
    clauses = []
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                l1 = -v1 if b1 else v1
                l2 = -v2 if b2 else v2
                l3 = -v3 if b3 else v3
                if (b1 ^ b2 ^ b3) != y:
                    clauses.append([l1, l2, l3, v4])
                    clauses.append([l1, l2, l3, v5])
                else:
                    clauses.append([l1, l2, l3, -v4, -v5])
    return clauses


def gen_p5_instance(n, stretch, planted, rng):
    m = int(round(stretch * n))
    secret = [rng.randint(0, 1) for _ in range(n + 1)] if planted else None
    clauses = []
    vars_pool = list(range(1, n + 1))
    for _ in range(m):
        vs = rng.sample(vars_pool, 5)
        if planted:
            y = secret[vs[0]] ^ secret[vs[1]] ^ secret[vs[2]] ^ (secret[vs[3]] & secret[vs[4]])
        else:
            y = rng.randint(0, 1)
        clauses.extend(encode_p5_constraint(vs, y))
    return permute_cnf(clauses, n, rng)


def gen_rand3_instance(n, ratio, planted, rng):
    m = int(round(ratio * n))
    secret = [rng.randint(0, 1) for _ in range(n + 1)] if planted else None
    clauses = []
    vars_pool = list(range(1, n + 1))
    for _ in range(m):
        vs = rng.sample(vars_pool, 3)
        c = [v if rng.randint(0, 1) else -v for v in vs]
        if planted:
            if not any((secret[abs(l)] == 1) == (l > 0) for l in c):
                idx = rng.randrange(3)
                c[idx] = -c[idx]
        clauses.append(c)
    return permute_cnf(clauses, n, rng)


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            s.conf_budget(int(conf_budget))
            res = s.solve_limited(expect_interrupt=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            confs = int(s.accum_stats().get("conflicts", 0))
            if res is True:
                return "sat", s.get_model(), dt_ms, confs
            elif res is False:
                return "unsat", None, dt_ms, confs
            else:
                return "unknown", None, dt_ms, confs
    except Exception:
        return "unknown", None, (time.perf_counter() - t0) * 1000.0, 0


def run_algo(mod, clauses, nvars, budget_s):
    t0 = time.perf_counter()
    try:
        verdict, model = mod.solve([list(c) for c in clauses], nvars, timeout_s=budget_s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return verdict, model, dt_ms
    except Exception:
        return "unknown", None, (time.perf_counter() - t0) * 1000.0


def fit_curves(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if x > 0 and y is not None and y > 0]
    if len(pts) < 2:
        return {"n_pts": len(pts), "exp_alpha": None, "exp_r2": None, "poly_slope": None, "poly_r2": None}
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    ly = np.log(y)
    lx = np.log(x)

    def lin_fit(u, v):
        slope, intercept = np.polyfit(u, v, 1)
        pred = slope * u + intercept
        ss_res = float(np.sum((v - pred) ** 2))
        ss_tot = float(np.sum((v - np.mean(v)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
        return round(float(slope), 5), round(float(r2), 5)

    exp_alpha, exp_r2 = lin_fit(x, ly)
    poly_slope, poly_r2 = lin_fit(lx, ly)
    return {
        "n_pts": len(pts),
        "exp_alpha": exp_alpha,
        "exp_r2": exp_r2,
        "poly_slope": poly_slope,
        "poly_r2": poly_r2,
    }


def run_family(fam_name, ns, gen_fn, cfg, rng, t_start):
    rows = []
    wrong = {"a25": 0, "a20": 0, "cdcl": 0}
    sat_ctrl_total = 0
    sat_ctrl_solved = {"a25": 0, "a20": 0, "cdcl": 0}
    prev_zero = {"a25": False, "a20": False}
    wall_stopped = False

    for n in ns:
        if time.perf_counter() - t_start > cfg["max_wall_s"]:
            wall_stopped = True
            break

        unsat_insts = []
        for _ in range(cfg["trials"]):
            for _attempt in range(15):
                cl = gen_fn(n, False, rng)
                v_chk, _, _, _ = run_cdcl(cl, 20000)
                if v_chk != "sat":
                    unsat_insts.append(cl)
                    break
            else:
                unsat_insts.append(gen_fn(n, False, rng))

        sat_insts = [gen_fn(n, True, rng) for _ in range(cfg["sat_trials"])]

        res_cdcl = []
        res_a25 = []
        res_a20 = []

        for cl in unsat_insts:
            vc, mc, dtc, confc = run_cdcl(cl, cfg["cdcl_conf_budget"])
            if vc == "sat" and not verify_model(cl, mc):
                wrong["cdcl"] += 1
            res_cdcl.append((vc, dtc, confc))

        for name, mod, out_list in (("a25", algo_a25, res_a25), ("a20", algo_a20, res_a20)):
            if prev_zero[name]:
                cl0 = unsat_insts[0]
                v0, m0, dt0 = run_algo(mod, cl0, n, cfg["budget_s"])
                if v0 == "sat":
                    if not verify_model(cl0, m0) or res_cdcl[0][0] == "unsat":
                        wrong[name] += 1
                out_list.append((v0, dt0))
                if v0 == "unknown":
                    for _ in unsat_insts[1:]:
                        out_list.append(("unknown", cfg["budget_s"] * 1000.0))
                else:
                    for idx, cl in enumerate(unsat_insts[1:], start=1):
                        if time.perf_counter() - t_start > cfg["max_wall_s"]:
                            wall_stopped = True
                            out_list.append(("unknown", 0.0))
                            continue
                        v, m, dt = run_algo(mod, cl, n, cfg["budget_s"])
                        if v == "sat":
                            if not verify_model(cl, m) or res_cdcl[idx][0] == "unsat":
                                wrong[name] += 1
                        out_list.append((v, dt))
            else:
                for idx, cl in enumerate(unsat_insts):
                    if time.perf_counter() - t_start > cfg["max_wall_s"]:
                        wall_stopped = True
                        out_list.append(("unknown", 0.0))
                        continue
                    v, m, dt = run_algo(mod, cl, n, cfg["budget_s"])
                    if v == "sat":
                        if not verify_model(cl, m) or res_cdcl[idx][0] == "unsat":
                            wrong[name] += 1
                    out_list.append((v, dt))

        # Cross-check SAT controls (must never return unsat)
        for cl in sat_insts:
            if time.perf_counter() - t_start > cfg["max_wall_s"]:
                wall_stopped = True
                break
            sat_ctrl_total += 1
            vc, mc, _, _ = run_cdcl(cl, cfg["cdcl_conf_budget"])
            if vc == "unsat" or (vc == "sat" and not verify_model(cl, mc)):
                wrong["cdcl"] += 1
            elif vc == "sat":
                sat_ctrl_solved["cdcl"] += 1

            for name, mod in (("a25", algo_a25), ("a20", algo_a20)):
                v, m, _ = run_algo(mod, cl, n, cfg["sat_budget_s"])
                if v == "unsat" or (v == "sat" and not verify_model(cl, m)):
                    wrong[name] += 1
                elif v == "sat":
                    sat_ctrl_solved[name] += 1

        def summarize(res_list, has_conf=False):
            solved = [r for r in res_list if r[0] == "unsat"]
            cov = len(solved) / len(res_list) if res_list else 0.0
            med_ms = round(float(np.median([r[1] for r in solved])), 3) if solved else None
            out = {"cov": round(cov, 3), "med_ms": med_ms}
            if has_conf:
                out["med_conf"] = round(float(np.median([r[2] for r in solved])), 1) if solved else None
            return out

        s_cdcl = summarize(res_cdcl, has_conf=True)
        s_a25 = summarize(res_a25)
        s_a20 = summarize(res_a20)
        prev_zero["a25"] = (s_a25["cov"] == 0.0)
        prev_zero["a20"] = (s_a20["cov"] == 0.0)

        rows.append({
            "n": n,
            "cdcl": s_cdcl,
            "a25": s_a25,
            "a20": s_a20,
        })

    def build_fit(key, field="med_ms"):
        unc_x = [r["n"] for r in rows if r[key]["cov"] == 1.0 and r[key][field] is not None]
        unc_y = [r[key][field] for r in rows if r[key]["cov"] == 1.0 and r[key][field] is not None]
        if len(unc_x) >= 2:
            f = fit_curves(unc_x, unc_y)
            f["uncensored_only"] = True
            return f
        par_x = [r["n"] for r in rows if r[key]["cov"] >= 0.6 and r[key][field] is not None]
        par_y = [r[key][field] for r in rows if r[key]["cov"] >= 0.6 and r[key][field] is not None]
        f = fit_curves(par_x, par_y)
        f["uncensored_only"] = False
        return f

    mean_cov = {
        k: round(float(np.mean([r[k]["cov"] for r in rows])), 3) if rows else 0.0
        for k in ("cdcl", "a25", "a20")
    }
    return {
        "family": fam_name,
        "wall_stopped": wall_stopped,
        "rows": rows,
        "mean_cov": mean_cov,
        "fits_ms": {
            "cdcl": build_fit("cdcl", "med_ms"),
            "a25": build_fit("a25", "med_ms"),
            "a20": build_fit("a20", "med_ms"),
        },
        "fit_cdcl_conf": build_fit("cdcl", "med_conf"),
        "sat_controls": {"total": sat_ctrl_total, "solved": sat_ctrl_solved},
        "wrong": wrong,
    }


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    t0 = time.perf_counter()

    families = {}
    for st in cfg["p5_stretches"]:
        fname = f"p5_m{int(st)}n"
        families[fname] = run_family(
            fname,
            cfg["p5_ns"],
            lambda n, planted, r, s=st: gen_p5_instance(n, s, planted, r),
            cfg,
            rng,
            t0,
        )

    families["rand3_r46"] = run_family(
        "rand3_r46",
        cfg["rand3_ns"],
        lambda n, planted, r: gen_rand3_instance(n, cfg["rand3_ratio"], planted, r),
        cfg,
        rng,
        t0,
    )

    total_wrong = sum(sum(f["wrong"].values()) for f in families.values())
    out = {
        "name": NAME,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_wrong": total_wrong,
        "families": families,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
