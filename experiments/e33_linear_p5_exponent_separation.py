import json
import math
import os
import random
import sys
import time
import numpy as np
from pysat.solvers import Solver

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algorithms import a26_cascading_gauss_cdcl as a26

NAME = "e33_linear_p5_exponent_separation"
DESC = "Conflict-level exponent separation and causal ablation (full vs nobva vs nogauss vs PySAT g4) on permuted unplanted UNSAT Goldreich P5 at m=2n and m=3n across n=28..88."
DEFAULTS = {
    "ns": [28, 38, 48, 58, 68, 78, 88],
    "stretches": [2.0, 3.0],
    "trials": 5,
    "sat_trials": 2,
    "cdcl_conf_budget": 500000,
    "a26_budget_s": 3.5,
    "nogauss_budget_s": 1.2,
    "nogauss_max_n": 68,
    "sat_budget_s": 0.8,
    "max_wall_s": 215.0,
    "seed": 401,
}


def verify_model(clauses, model):
    if not model:
        return False
    val = {}
    for lit in model:
        v = abs(lit)
        val[v] = (lit > 0)
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            b = val.get(v, False)
            if (lit > 0 and b) or (lit < 0 and not b):
                ok = True
                break
        if not ok:
            return False
    return True


def encode_xor4(lits, rhs):
    # lits are positive var ids [a, b, c, d]; encode a^b^c^d = rhs
    clauses = []
    for mask in range(16):
        # assignment where bit i=1 means lits[i]=True
        parity = bin(mask).count("1") & 1
        if parity != rhs:
            # forbid this assignment
            cl = []
            for i in range(4):
                if (mask >> i) & 1:
                    cl.append(-lits[i])
                else:
                    cl.append(lits[i])
            clauses.append(cl)
    return clauses


def gen_goldreich_p5(n, stretch, rng, planted=False):
    m = int(round(stretch * n))
    secret = [rng.randint(0, 1) for _ in range(n + 1)] if planted else None
    clauses = []
    nvars = n + m
    for j in range(m):
        vs = rng.sample(range(1, n + 1), 5)
        a, b, c, d, e = vs
        z = n + 1 + j
        # z <-> (d AND e)
        clauses.append([-z, d])
        clauses.append([-z, e])
        clauses.append([z, -d, -e])
        if planted:
            rhs = secret[a] ^ secret[b] ^ secret[c] ^ (secret[d] & secret[e])
        else:
            rhs = rng.randint(0, 1)
        clauses.extend(encode_xor4([a, b, c, z], rhs))
    # Permute variable IDs and shuffle clauses & literals
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    vmap = {i + 1: perm[i] for i in range(nvars)}
    pclauses = []
    for cl in clauses:
        pcl = [vmap[abs(l)] if l > 0 else -vmap[abs(l)] for l in cl]
        rng.shuffle(pcl)
        pclauses.append(pcl)
    rng.shuffle(pclauses)
    return pclauses, nvars


def run_g4(clauses, conf_budget):
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            t0 = time.perf_counter()
            res = s.solve_limited(expect_interrupt=True)
            ms = (time.perf_counter() - t0) * 1000.0
            st = s.accum_stats()
            confs = int(st.get("conflicts", 0))
            decs = int(st.get("decisions", 0))
            if res is True:
                return "sat", s.get_model(), ms, confs, decs
            if res is False:
                return "unsat", None, ms, confs, decs
            return "unknown", None, ms, confs, decs
    except Exception:
        return "unknown", None, 0.0, 0, 0


def run_a26(clauses, nvars, budget_s, enable_bva, enable_gauss):
    t0 = time.perf_counter()
    try:
        try:
            v, m, st = a26.solve_with_stats(
                clauses, nvars, budget_s=budget_s, enable_bva=enable_bva, enable_gauss=enable_gauss
            )
        except TypeError:
            v, m, st = a26.solve_with_stats(
                clauses, nvars, timeout_s=budget_s, enable_bva=enable_bva, enable_gauss=enable_gauss
            )
        tot_ms = (time.perf_counter() - t0) * 1000.0
        prep_ms = float(st.get("prep_ms", 0.0))
        search_ms = float(st.get("search_ms", max(0.0, tot_ms - prep_ms)))
        confs = int(st.get("conflicts", 0))
        decs = int(st.get("decisions", 0))
        glearnts = int(st.get("gauss_learnts", 0))
        return v, m, tot_ms, prep_ms, search_ms, confs, decs, glearnts
    except Exception:
        tot_ms = (time.perf_counter() - t0) * 1000.0
        return "unknown", None, tot_ms, 0.0, tot_ms, 0, 0, 0


def ols_fit(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 2:
        return None, None, None
    slope, intercept = np.polyfit(xs, ys, 1)
    pred = slope * xs + intercept
    ss_res = float(np.sum((ys - pred) ** 2))
    ss_tot = float(np.sum((ys - np.mean(ys)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return float(slope), float(intercept), float(r2)


def fit_scaling(rows, key_y, min_n=38, add_one=False):
    pts = [r for r in rows if r["n"] >= min_n and r["cov"] == 1.0 and r[key_y] is not None]
    if len(pts) < 3:
        return {
            "n_pts": len(pts),
            "exp_alpha": None,
            "exp_r2": None,
            "poly_slope": None,
            "poly_r2": None,
        }
    ns = np.array([p["n"] for p in pts], dtype=float)
    vals = np.array([p[key_y] for p in pts], dtype=float)
    ys = np.log(vals + 1.0) if add_one else np.log(np.maximum(vals, 1e-4))
    ea, _, er2 = ols_fit(ns, ys)
    ps, _, pr2 = ols_fit(np.log(ns), ys)
    return {
        "n_pts": len(pts),
        "exp_alpha": round(ea, 5),
        "exp_r2": round(er2, 5),
        "poly_slope": round(ps, 5),
        "poly_r2": round(pr2, 5),
    }


def oos_eval(rows, key_y="med_conflicts", train_max_n=68, test_ns=(78, 88)):
    train = [r for r in rows if r["n"] <= train_max_n and r["cov"] == 1.0 and r[key_y] is not None]
    test = [r for r in rows if r["n"] in test_ns and r["cov"] == 1.0 and r[key_y] is not None]
    if len(train) < 3 or len(test) == 0:
        return {"n_train": len(train), "n_test": len(test), "exp_rmse": None, "poly_rmse": None, "preds": []}
    tr_n = np.array([r["n"] for r in train], dtype=float)
    tr_y = np.log(np.array([r[key_y] for r in train], dtype=float) + 1.0)
    ea, eb, _ = ols_fit(tr_n, tr_y)
    pa, pb, _ = ols_fit(np.log(tr_n), tr_y)
    exp_errs = []
    poly_errs = []
    preds = []
    for r in test:
        n = float(r["n"])
        y_true = math.log(float(r[key_y]) + 1.0)
        y_exp = ea * n + eb
        y_poly = pa * math.log(n) + pb
        exp_errs.append((y_true - y_exp) ** 2)
        poly_errs.append((y_true - y_poly) ** 2)
        preds.append({
            "n": r["n"],
            "actual_log_conf1": round(y_true, 4),
            "pred_exp": round(y_exp, 4),
            "pred_poly": round(y_poly, 4),
        })
    return {
        "n_train": len(train),
        "n_test": len(test),
        "exp_rmse": round(math.sqrt(sum(exp_errs) / len(exp_errs)), 5),
        "poly_rmse": round(math.sqrt(sum(poly_errs) / len(poly_errs)), 5),
        "preds": preds,
    }


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))

    rng = random.Random(cfg["seed"])
    t_start = time.perf_counter()
    wall_stopped = False
    total_wrong = 0

    configs = ["cdcl", "a26_full", "a26_nobva", "a26_nogauss"]
    results = {}
    sat_controls = {c: {"total": 0, "solved": 0, "wrong": 0} for c in configs}

    for stretch in cfg["stretches"]:
        s_key = f"m={int(round(stretch))}n"
        per_cfg_rows = {c: [] for c in configs}

        for n in cfg["ns"]:
            if time.perf_counter() - t_start > cfg["max_wall_s"]:
                wall_stopped = True
                break

            # Generate UNSAT instances verified by g4
            unsat_insts = []
            for _ in range(cfg["trials"]):
                for _try in range(25):
                    cl, nv = gen_goldreich_p5(n, stretch, rng, planted=False)
                    v_g4, m_g4, ms_g4, cf_g4, dc_g4 = run_g4(cl, cfg["cdcl_conf_budget"])
                    if v_g4 == "unsat":
                        unsat_insts.append((cl, nv, v_g4, ms_g4, cf_g4, dc_g4))
                        break
                    elif v_g4 == "unknown":
                        # Keep even if g4 censored at huge n
                        unsat_insts.append((cl, nv, v_g4, ms_g4, cf_g4, dc_g4))
                        break

            # Collect stats for each config on UNSAT trials
            acc = {
                c: {"solved": 0, "wrong": 0, "ms": [], "prep_ms": [], "search_ms": [], "confs": [], "decs": [], "glearnts": []}
                for c in configs
            }
            for cl, nv, v_g4, ms_g4, cf_g4, dc_g4 in unsat_insts:
                if v_g4 == "unsat":
                    acc["cdcl"]["solved"] += 1
                    acc["cdcl"]["ms"].append(ms_g4)
                    acc["cdcl"]["search_ms"].append(ms_g4)
                    acc["cdcl"]["confs"].append(cf_g4)
                    acc["cdcl"]["decs"].append(dc_g4)

                for cname, ebva, egauss, b_s in [
                    ("a26_full", True, True, cfg["a26_budget_s"]),
                    ("a26_nobva", False, True, cfg["a26_budget_s"]),
                    ("a26_nogauss", True, False, cfg["nogauss_budget_s"]),
                ]:
                    if cname == "a26_nogauss" and n > cfg["nogauss_max_n"]:
                        continue
                    if time.perf_counter() - t_start > cfg["max_wall_s"]:
                        wall_stopped = True
                        break
                    v, m, tot_ms, prep_ms, search_ms, confs, decs, gl = run_a26(cl, nv, b_s, ebva, egauss)
                    if v == "sat":
                        if (v_g4 == "unsat") or (not verify_model(cl, m)):
                            acc[cname]["wrong"] += 1
                            total_wrong += 1
                    elif v == "unsat":
                        if v_g4 == "sat":
                            acc[cname]["wrong"] += 1
                            total_wrong += 1
                        else:
                            acc[cname]["solved"] += 1
                            acc[cname]["ms"].append(tot_ms)
                            acc[cname]["prep_ms"].append(prep_ms)
                            acc[cname]["search_ms"].append(search_ms)
                            acc[cname]["confs"].append(confs)
                            acc[cname]["decs"].append(decs)
                            acc[cname]["glearnts"].append(gl)
                if wall_stopped:
                    break

            nt = len(unsat_insts)
            for cname in configs:
                if cname == "a26_nogauss" and n > cfg["nogauss_max_n"]:
                    continue
                a = acc[cname]
                cov = round(a["solved"] / nt, 4) if nt > 0 else 0.0
                row = {
                    "n": n,
                    "trials": nt,
                    "cov": cov,
                    "wrong": a["wrong"],
                    "med_ms": round(float(np.median(a["ms"])), 3) if a["ms"] else None,
                    "med_prep_ms": round(float(np.median(a["prep_ms"])), 3) if a["prep_ms"] else 0.0,
                    "med_search_ms": round(float(np.median(a["search_ms"])), 3) if a["search_ms"] else None,
                    "med_conflicts": round(float(np.median(a["confs"])), 2) if a["confs"] else None,
                    "med_decisions": round(float(np.median(a["decs"])), 2) if a["decs"] else None,
                    "med_gauss_learnts": round(float(np.median(a["glearnts"])), 2) if a["glearnts"] else 0.0,
                }
                per_cfg_rows[cname].append(row)

            # Planted SAT controls
            for _ in range(cfg["sat_trials"]):
                if time.perf_counter() - t_start > cfg["max_wall_s"]:
                    wall_stopped = True
                    break
                cl, nv = gen_goldreich_p5(n, stretch, rng, planted=True)
                v_g4, m_g4, _, _, _ = run_g4(cl, cfg["cdcl_conf_budget"])
                sat_controls["cdcl"]["total"] += 1
                if v_g4 == "sat" and verify_model(cl, m_g4):
                    sat_controls["cdcl"]["solved"] += 1
                elif v_g4 != "unknown":
                    sat_controls["cdcl"]["wrong"] += 1
                    total_wrong += 1
                for cname, ebva, egauss in [
                    ("a26_full", True, True),
                    ("a26_nobva", False, True),
                    ("a26_nogauss", True, False),
                ]:
                    if cname == "a26_nogauss" and n > cfg["nogauss_max_n"]:
                        continue
                    sat_controls[cname]["total"] += 1
                    v, m, _, _, _, _, _, _ = run_a26(cl, nv, cfg["sat_budget_s"], ebva, egauss)
                    if v == "sat":
                        if verify_model(cl, m):
                            sat_controls[cname]["solved"] += 1
                        else:
                            sat_controls[cname]["wrong"] += 1
                            total_wrong += 1
                    elif v == "unsat":
                        sat_controls[cname]["wrong"] += 1
                        total_wrong += 1

        fits = {}
        oos = {}
        for cname in configs:
            rows = per_cfg_rows[cname]
            fits[cname] = {
                "conflicts": fit_scaling(rows, "med_conflicts", min_n=38, add_one=True),
                "search_ms": fit_scaling(rows, "med_search_ms", min_n=38, add_one=False),
            }
            if cname in ("cdcl", "a26_full", "a26_nobva"):
                oos[cname] = oos_eval(rows, key_y="med_conflicts", train_max_n=68, test_ns=(78, 88))

        results[s_key] = {
            "rows": per_cfg_rows,
            "fits": fits,
            "oos_conflicts": oos,
        }

    out = {
        "name": NAME,
        "total_wrong": total_wrong,
        "wall_stopped": wall_stopped,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "sat_controls": sat_controls,
        "results": results,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
