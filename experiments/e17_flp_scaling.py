import importlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from pysat.solvers import Solver as PySatSolver
except Exception:
    PySatSolver = None

NAME = "e17_flp_scaling"
DESC = "Threshold rand3 scaling of a11_flp_lookahead (FLP+GF(2)+Hall) vs CDCL at n=110..210 with soundness gate, censoring, and log-log vs log-linear slope diagnostics."
DEFAULTS = {
    "algo": "a11_flp_lookahead",
    "sizes": [110, 130, 150, 170, 190, 210],
    "ratio": 4.26,
    "trials": 12,
    "budget_s": 3.0,
    "seed": 149,
}


def gen_rand3(n, ratio, rng):
    m = int(round(ratio * n))
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        clauses.append([v if rng.getrandbits(1) else -v for v in vs])
    return clauses


def check_model(clauses, model):
    if not isinstance(model, (list, tuple)):
        return False
    assign = {}
    for lit in model:
        if not isinstance(lit, int) or lit == 0:
            return False
        v = abs(lit)
        val = lit > 0
        if v in assign and assign[v] != val:
            return False
        assign[v] = val
    for c in clauses:
        if not any(assign.get(abs(l), False) == (l > 0) for l in c):
            return False
    return True


def run_cdcl(clauses):
    if PySatSolver is None:
        return "unknown", 0, 0.0
    t0 = time.perf_counter()
    try:
        with PySatSolver(name="g3", bootstrap_with=clauses) as s:
            sat = s.solve()
            stats = s.accum_stats() or {}
            confs = int(stats.get("conflicts", 0))
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return ("sat" if sat else "unsat"), confs, dt_ms
    except Exception:
        return "unknown", 0, (time.perf_counter() - t0) * 1000.0


def r2_fit(xs, ys):
    if len(xs) < 2:
        return None, None
    x = np.asarray(xs, dtype=float)
    y = np.asarray(ys, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return round(float(slope), 4), round(float(r2), 4)


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))

    mod = importlib.import_module(f"algorithms.{cfg['algo']}")
    rng = random.Random(int(cfg["seed"]))
    budget_s = float(cfg["budget_s"])
    budget_ms = budget_s * 1000.0
    ratio = float(cfg["ratio"])
    trials = int(cfg["trials"])

    per_n = []
    total_wrong = 0
    total_runs = 0

    for n in cfg["sizes"]:
        n = int(n)
        all_ms = []
        solved_ms = []
        cdcl_confs = []
        cdcl_ms_list = []
        solved = 0
        sat_gt = 0
        wrong = 0
        for _ in range(trials):
            clauses = gen_rand3(n, ratio, rng)
            gt, confs, c_ms = run_cdcl(clauses)
            if gt == "sat":
                sat_gt += 1
            cdcl_confs.append(confs)
            cdcl_ms_list.append(c_ms)

            t0 = time.perf_counter()
            try:
                status, model = mod.solve(clauses, n, timeout_s=budget_s)
            except Exception:
                status, model = "unknown", None
            dt_ms = (time.perf_counter() - t0) * 1000.0
            total_runs += 1

            if status in ("sat", "unsat"):
                solved += 1
                solved_ms.append(dt_ms)
                all_ms.append(dt_ms)
                if status == "sat":
                    if not check_model(clauses, model) or gt == "unsat":
                        wrong += 1
                elif status == "unsat" and gt == "sat":
                    wrong += 1
            else:
                all_ms.append(budget_ms)

        total_wrong += wrong
        cov = solved / trials
        p50_all = float(np.median(all_ms))
        p25_all = float(np.percentile(all_ms, 25))
        p75_all = float(np.percentile(all_ms, 75))
        per_n.append({
            "n": n,
            "cov": round(cov, 3),
            "solved": solved,
            "trials": trials,
            "sat_frac": round(sat_gt / trials, 3),
            "wrong": wrong,
            "p25_ms": round(p25_all, 2),
            "p50_ms": round(p50_all, 2),
            "p75_ms": round(p75_all, 2),
            "p50_solved_ms": round(float(np.median(solved_ms)), 2) if solved_ms else None,
            "cdcl_p50_confs": round(float(np.median(cdcl_confs)), 1),
            "cdcl_p50_ms": round(float(np.median(cdcl_ms_list)), 2),
        })

    valid = [r for r in per_n if r["cov"] > 0.5 and r["p50_ms"] > 0]
    local_loglog = []
    local_loglin = []
    for a, b in zip(valid, valid[1:]):
        dl = math.log(b["p50_ms"] / a["p50_ms"])
        local_loglog.append({
            "pair": f"{a['n']}->{b['n']}",
            "slope": round(dl / math.log(b["n"] / a["n"]), 3),
        })
        local_loglin.append({
            "pair": f"{a['n']}->{b['n']}",
            "alpha": round(dl / (b["n"] - a["n"]), 4),
        })

    ns_v = [r["n"] for r in valid]
    log_t = [math.log(r["p50_ms"]) for r in valid]
    log_n = [math.log(r["n"]) for r in valid]
    exp_alpha, exp_r2 = r2_fit(ns_v, log_t)
    poly_k, poly_r2 = r2_fit(log_n, log_t)
    cdcl_alpha, cdcl_r2 = r2_fit(
        [r["n"] for r in per_n if r["cdcl_p50_confs"] > 0],
        [math.log(r["cdcl_p50_confs"]) for r in per_n if r["cdcl_p50_confs"] > 0],
    )

    out = {
        "experiment": NAME,
        "algo": cfg["algo"],
        "ratio": ratio,
        "budget_s": budget_s,
        "total_runs": total_runs,
        "total_wrong": total_wrong,
        "per_n": per_n,
        "local_loglog_slopes": local_loglog,
        "local_loglin_alphas": local_loglin,
        "fit_exp": {"alpha": exp_alpha, "r2": exp_r2},
        "fit_poly": {"k": poly_k, "r2": poly_r2},
        "cdcl_fit_exp": {"alpha": cdcl_alpha, "r2": cdcl_r2},
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
