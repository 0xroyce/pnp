import json
import math
import random
import sys
import time
import numpy as np
from pysat.solvers import Solver

NAME = "e25_goldreich_scaling_model"
DESC = "Out-of-sample exponential vs stretched-exponential vs polynomial model selection for CDCL on planted Goldreich P5 PRG (ratio 1.5 and 2.0, 15 trials/size, bootstrap CI on beta)."
DEFAULTS = {
    "sizes": [48, 72, 96, 120, 144, 168, 192],
    "ratios": [2.0, 1.5],
    "trials": 15,
    "train_max_n": 144,
    "conf_budget": 600000,
    "boot": 300,
    "max_wall_s": 180.0,
    "seed": 241,
}


def add_xor4_clauses(clauses, lits, rhs):
    # Encode lits[0] ^ lits[1] ^ lits[2] ^ lits[3] == rhs (0 or 1)
    # Forbid assignments whose parity != rhs
    for mask in range(16):
        bits = [(mask >> i) & 1 for i in range(4)]
        if (bits[0] ^ bits[1] ^ bits[2] ^ bits[3]) != rhs:
            # Clause falsified iff var_i == bits[i]
            clauses.append([-lits[i] if bits[i] else lits[i] for i in range(4)])


def gen_goldreich_p5(n, ratio, rng):
    m = int(round(n * ratio))
    x = [rng.randint(0, 1) for _ in range(n)]
    clauses = []
    next_var = n + 1
    for _ in range(m):
        idx = rng.sample(range(n), 5)
        a, b, c, d, e = idx
        and_val = x[d] & x[e]
        y = x[a] ^ x[b] ^ x[c] ^ and_val
        t = next_var
        next_var += 1
        va, vb, vc, vd, ve = a + 1, b + 1, c + 1, d + 1, e + 1
        # t <=> (vd & ve)
        clauses.append([-t, vd])
        clauses.append([-t, ve])
        clauses.append([t, -vd, -ve])
        add_xor4_clauses(clauses, [va, vb, vc, t], y)
    return clauses, next_var - 1


def verify_model(clauses, model):
    if model is None:
        return False
    val = {}
    for lit in model:
        val[abs(lit)] = lit > 0
    for cl in clauses:
        ok = False
        for lit in cl:
            v = val.get(abs(lit))
            if v is not None and ((lit > 0 and v) or (lit < 0 and not v)):
                ok = True
                break
        if not ok:
            return False
    return True


def solve_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited()
            stats = s.accum_stats()
            confs = int(stats.get("conflicts", 0))
            model = s.get_model() if res is True else None
    except Exception as ex:
        return "error", 0, (time.perf_counter() - t0) * 1000.0, None, str(ex)
    ms = (time.perf_counter() - t0) * 1000.0
    if res is True:
        return "sat", confs, ms, model, None
    if res is False:
        return "unsat", confs, ms, None, None
    return "unknown", confs, ms, None, None


def ols_1d(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    xm = x.mean()
    ym = y.mean()
    dx = x - xm
    dy = y - ym
    denom = float(np.dot(dx, dx))
    if denom <= 1e-12:
        slope = 0.0
        intercept = float(ym)
    else:
        slope = float(np.dot(dx, dy) / denom)
        intercept = float(ym - slope * xm)
    pred = intercept + slope * x
    rss = float(np.sum((y - pred) ** 2))
    tss = float(np.sum(dy ** 2))
    r2 = 1.0 - rss / tss if tss > 1e-12 else 0.0
    return intercept, slope, rss, r2


def fit_subexp(ns, ys):
    ns = np.asarray(ns, dtype=float)
    ys = np.asarray(ys, dtype=float)
    best = None
    for beta in np.linspace(0.10, 1.50, 71):
        a, c, rss, r2 = ols_1d(ns ** beta, ys)
        if best is None or rss < best[3]:
            best = (float(beta), a, c, rss, r2)
    b0 = best[0]
    lo = max(0.05, b0 - 0.04)
    hi = min(1.60, b0 + 0.04)
    for beta in np.linspace(lo, hi, 41):
        a, c, rss, r2 = ols_1d(ns ** beta, ys)
        if rss < best[3]:
            best = (float(beta), a, c, rss, r2)
    return best  # (beta, a, c, rss, r2)


def aic_bic(rss, n_obs, k_params):
    if n_obs <= k_params or rss <= 0.0:
        return None, None
    ll_term = n_obs * math.log(rss / n_obs)
    return round(ll_term + 2.0 * k_params, 3), round(ll_term + k_params * math.log(n_obs), 3)


def analyze_ratio(rows, per_n_logs, train_max_n, boot, rng_np):
    valid = [r for r in rows if r["p50_conf"] is not None]
    ns = np.array([r["n"] for r in valid], dtype=float)
    ys = np.array([math.log(max(r["p50_conf"], 1.0)) for r in valid], dtype=float)
    if len(valid) < 4:
        return {"error": "insufficient_points"}

    # Local exponential slopes
    local_alpha = []
    for i in range(len(valid) - 1):
        dn = ns[i + 1] - ns[i]
        local_alpha.append({
            "pair": [int(ns[i]), int(ns[i + 1])],
            "alpha": round(float((ys[i + 1] - ys[i]) / dn), 5),
        })

    # Full-range median fits
    pa, pd, prss, pr2 = ols_1d(np.log(ns), ys)
    ea, eal, erss, er2 = ols_1d(ns, ys)
    sb, sa, sc, srss, sr2 = fit_subexp(ns, ys)

    # Out-of-sample median fits (train <= train_max_n, test > train_max_n)
    tr_mask = ns <= train_max_n
    te_mask = ns > train_max_n
    oos = {}
    if int(np.sum(tr_mask)) >= 3 and int(np.sum(te_mask)) >= 1:
        ntr, ytr = ns[tr_mask], ys[tr_mask]
        nte, yte = ns[te_mask], ys[te_mask]
        t_pa, t_pd, _, _ = ols_1d(np.log(ntr), ytr)
        t_ea, t_eal, _, _ = ols_1d(ntr, ytr)
        t_sb, t_sa, t_sc, _, _ = fit_subexp(ntr, ytr)
        p_pred = t_pa + t_pd * np.log(nte)
        e_pred = t_ea + t_eal * nte
        s_pred = t_sa + t_sc * (nte ** t_sb)
        oos = {
            "train_ns": [int(v) for v in ntr],
            "test_ns": [int(v) for v in nte],
            "train_poly_d": round(t_pd, 4),
            "train_exp_alpha": round(t_eal, 5),
            "train_subexp_beta": round(t_sb, 4),
            "poly_rmse": round(float(np.sqrt(np.mean((yte - p_pred) ** 2))), 4),
            "exp_rmse": round(float(np.sqrt(np.mean((yte - e_pred) ** 2))), 4),
            "subexp_rmse": round(float(np.sqrt(np.mean((yte - s_pred) ** 2))), 4),
            "test_true_log_p50": [round(float(v), 4) for v in yte],
            "test_poly_pred": [round(float(v), 4) for v in p_pred],
            "test_exp_pred": [round(float(v), 4) for v in e_pred],
            "test_subexp_pred": [round(float(v), 4) for v in s_pred],
        }

    # Pooled fits over all uncensored trials + stratified bootstrap CI on beta
    p_ns = []
    p_ys = []
    keys = sorted(per_n_logs.keys())
    for k in keys:
        arr = per_n_logs[k]
        for v in arr:
            p_ns.append(float(k))
            p_ys.append(float(v))
    p_ns = np.array(p_ns, dtype=float)
    p_ys = np.array(p_ys, dtype=float)
    n_obs = len(p_ys)
    _, pd_p, prss_p, pr2_p = ols_1d(np.log(p_ns), p_ys)
    _, eal_p, erss_p, er2_p = ols_1d(p_ns, p_ys)
    sb_p, _, sc_p, srss_p, sr2_p = fit_subexp(p_ns, p_ys)
    p_aic, p_bic = aic_bic(prss_p, n_obs, 2)
    e_aic, e_bic = aic_bic(erss_p, n_obs, 2)
    s_aic, s_bic = aic_bic(srss_p, n_obs, 3)

    boot_betas = []
    for _ in range(boot):
        b_ns = []
        b_ys = []
        for k in keys:
            arr = per_n_logs[k]
            if len(arr) == 0:
                continue
            idx = rng_np.integers(0, len(arr), size=len(arr))
            for j in idx:
                b_ns.append(float(k))
                b_ys.append(float(arr[j]))
        if len(b_ys) >= 6:
            bb, _, _, _, _ = fit_subexp(b_ns, b_ys)
            boot_betas.append(bb)
    ci95 = None
    if boot_betas:
        ci95 = [
            round(float(np.percentile(boot_betas, 2.5)), 4),
            round(float(np.percentile(boot_betas, 97.5)), 4),
        ]

    return {
        "local_alpha": local_alpha,
        "median_full": {
            "poly": {"d": round(pd, 4), "r2": round(pr2, 4)},
            "exp": {"alpha": round(eal, 5), "r2": round(er2, 4)},
            "subexp": {"beta": round(sb, 4), "c": round(sc, 5), "r2": round(sr2, 4)},
        },
        "oos_median": oos,
        "pooled": {
            "n_obs": n_obs,
            "poly": {"d": round(pd_p, 4), "r2": round(pr2_p, 4), "aic": p_aic, "bic": p_bic},
            "exp": {"alpha": round(eal_p, 5), "r2": round(er2_p, 4), "aic": e_aic, "bic": e_bic},
            "subexp": {
                "beta": round(sb_p, 4),
                "beta_ci95": ci95,
                "c": round(sc_p, 5),
                "r2": round(sr2_p, 4),
                "aic": s_aic,
                "bic": s_bic,
            },
        },
    }


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))
    t_start = time.perf_counter()
    rng = random.Random(cfg["seed"])
    rng_np = np.random.default_rng(cfg["seed"])
    total_wrong = 0
    wall_stopped = False
    by_ratio = {}

    for ratio in cfg["ratios"]:
        r_key = f"{ratio:.2f}"
        rows = []
        per_n_logs = {}
        for n in cfg["sizes"]:
            confs_all = []
            confs_sat = []
            ms_sat = []
            censored = 0
            errors = 0
            wrong = 0
            completed = 0
            for _ in range(cfg["trials"]):
                if time.perf_counter() - t_start > cfg["max_wall_s"]:
                    wall_stopped = True
                    break
                clauses, _ = gen_goldreich_p5(n, ratio, rng)
                status, confs, ms, model, _ = solve_cdcl(clauses, cfg["conf_budget"])
                completed += 1
                if status == "sat":
                    if not verify_model(clauses, model):
                        wrong += 1
                    confs_sat.append(confs)
                    confs_all.append(confs)
                    ms_sat.append(ms)
                elif status == "unsat":
                    wrong += 1
                elif status == "unknown":
                    censored += 1
                    confs_all.append(cfg["conf_budget"])
                else:
                    errors += 1
            total_wrong += wrong
            cov = len(confs_sat) / completed if completed > 0 else 0.0
            # Unbiased median if strictly >50% solved
            p50 = float(np.median(confs_all)) if (completed > 0 and censored * 2 < completed) else None
            p25 = float(np.percentile(confs_all, 25)) if completed > 0 else None
            p75 = float(np.percentile(confs_all, 75)) if (completed > 0 and censored * 4 < completed) else None
            per_n_logs[n] = [math.log(max(c, 1)) for c in confs_sat]
            rows.append({
                "n": n,
                "completed": completed,
                "cov": round(cov, 4),
                "censored": censored,
                "errors": errors,
                "wrong": wrong,
                "p25_conf": round(p25, 1) if p25 is not None else None,
                "p50_conf": round(p50, 1) if p50 is not None else None,
                "p75_conf": round(p75, 1) if p75 is not None else None,
                "med_ms": round(float(np.median(ms_sat)), 2) if ms_sat else None,
            })
            if wall_stopped:
                break
        analysis = analyze_ratio(rows, per_n_logs, cfg["train_max_n"], cfg["boot"], rng_np)
        by_ratio[r_key] = {"rows": rows, "analysis": analysis}
        if wall_stopped:
            break

    out = {
        "name": NAME,
        "params": cfg,
        "total_wrong": total_wrong,
        "wall_stopped": wall_stopped,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "by_ratio": by_ratio,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
