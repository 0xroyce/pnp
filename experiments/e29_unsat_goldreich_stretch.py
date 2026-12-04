import json
import math
import random
import sys
import time
import numpy as np

try:
    from pysat.solvers import Solver
except Exception:
    Solver = None

NAME = "e29_unsat_goldreich_stretch"
DESC = (
    "Unplanted random-RHS UNSAT Goldreich P5 refutation across stretch transition "
    "(m=2n vs m=1.25*n^1.5), comparing CDCL runtime/conflict fits against exact "
    "GF(2) quadratic-collision linearization."
)
DEFAULTS = {
    "cdcl_ns": [16, 20, 24, 28, 32, 36, 40],
    "lin_ns": [40, 60, 80, 100, 120],
    "stretch_c": 1.25,
    "trials": 5,
    "sat_trials": 2,
    "lin_trials": 8,
    "cdcl_conf_budget": 600000,
    "max_wall_s": 160.0,
    "seed": 359,
}


def gen_p5_instance(n, m, rng, planted=False):
    """Generate Goldreich P5 equations: x0 ^ x1 ^ x2 ^ (x3 & x4) = y.
    Returns (eqs, clauses, nvars, planted_assign_or_None).
    Each eq is (i0, i1, i2, i3, i4, y) with 0-based indices and i3 < i4.
    """
    assign = [rng.randint(0, 1) for _ in range(n)] if planted else None
    eqs = []
    clauses = []
    next_var = n + 1
    for _ in range(m):
        vs = rng.sample(range(n), 5)
        i0, i1, i2, i3, i4 = vs[0], vs[1], vs[2], vs[3], vs[4]
        if i3 > i4:
            i3, i4 = i4, i3
        if planted:
            y = assign[i0] ^ assign[i1] ^ assign[i2] ^ (assign[i3] & assign[i4])
        else:
            y = rng.randint(0, 1)
        eqs.append((i0, i1, i2, i3, i4, y))

        # Tseitin variable t <-> (x_{i3} & x_{i4})
        t = next_var
        next_var += 1
        v0, v1, v2, v3, v4 = i0 + 1, i1 + 1, i2 + 1, i3 + 1, i4 + 1
        clauses.append([-t, v3])
        clauses.append([-t, v4])
        clauses.append([t, -v3, -v4])
        # 4-XOR: v0 ^ v1 ^ v2 ^ t = y  (8 clauses)
        lits = (v0, v1, v2, t)
        for bits in range(16):
            b0 = (bits >> 0) & 1
            b1 = (bits >> 1) & 1
            b2 = (bits >> 2) & 1
            b3 = (bits >> 3) & 1
            if (b0 ^ b1 ^ b2 ^ b3) != y:
                # Forbid this assignment
                cl = [
                    -lits[0] if b0 else lits[0],
                    -lits[1] if b1 else lits[1],
                    -lits[2] if b2 else lits[2],
                    -lits[3] if b3 else lits[3],
                ]
                clauses.append(cl)
    return eqs, clauses, next_var - 1, assign


def verify_model(clauses, model):
    vals = {}
    for lit in model:
        vals[abs(lit)] = lit > 0
    for cl in clauses:
        ok = False
        for lit in cl:
            v = vals.get(abs(lit), False)
            if (lit > 0 and v) or (lit < 0 and not v):
                ok = True
                break
        if not ok:
            return False
    return True


def gf2_collision_refute(eqs):
    """Exact sound GF(2) refuter via quadratic-term collision cancellation.
    When two P5 equations share the exact same nonlinear pair (i3, i4),
    XORing them cancels x_i3 & x_i4 and yields a pure linear equation over GF(2).
    If Gaussian elimination derives 0 = 1, returns ('unsat', n_collisions, ms).
    Otherwise returns ('unknown', n_collisions, ms).
    """
    t0 = time.perf_counter()
    groups = {}
    for i0, i1, i2, i3, i4, y in eqs:
        key = (i3, i4)
        mask = (1 << i0) ^ (1 << i1) ^ (1 << i2)
        if key not in groups:
            groups[key] = (mask, y)
        else:
            bmask, by = groups[key]
            groups.setdefault((key, "coll"), []).append((mask ^ bmask, y ^ by))

    basis = {}
    n_coll = 0
    for k, v in groups.items():
        if isinstance(k, tuple) and len(k) == 2 and k[1] == "coll":
            for mask, rhs in v:
                n_coll += 1
                while mask:
                    msb = mask.bit_length() - 1
                    if msb in basis:
                        pm, pr = basis[msb]
                        mask ^= pm
                        rhs ^= pr
                    else:
                        basis[msb] = (mask, rhs)
                        break
                else:
                    if rhs == 1:
                        return "unsat", n_coll, (time.perf_counter() - t0) * 1000.0
    return "unknown", n_coll, (time.perf_counter() - t0) * 1000.0


def solve_cdcl(clauses, conf_budget):
    if Solver is None:
        return "unknown", None, 0, 0.0
    t0 = time.perf_counter()
    for sname in ("g4", "m22"):
        try:
            with Solver(name=sname, bootstrap_with=clauses) as s:
                if conf_budget is not None and conf_budget > 0:
                    s.conf_budget(int(conf_budget))
                    res = s.solve_limited()
                else:
                    res = s.solve()
                stats = s.accum_stats()
                confs = int(stats.get("conflicts", 0))
                dt = (time.perf_counter() - t0) * 1000.0
                if res is True:
                    return "sat", s.get_model(), confs, dt
                elif res is False:
                    return "unsat", None, confs, dt
                else:
                    return "unknown", None, confs, dt
        except Exception:
            continue
    return "unknown", None, 0, (time.perf_counter() - t0) * 1000.0


def fit_models(xs, ys):
    pts = [(float(x), float(y)) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 3:
        return {"n_pts": len(pts)}
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    ly = np.log(y)
    lx = np.log(x)

    def r2_linear(u, v):
        slope, intercept = np.polyfit(u, v, 1)
        pred = slope * u + intercept
        ss_res = float(np.sum((v - pred) ** 2))
        ss_tot = float(np.sum((v - np.mean(v)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        return float(slope), float(r2)

    exp_alpha, exp_r2 = r2_linear(x, ly)
    poly_slope, poly_r2 = r2_linear(lx, ly)
    return {
        "n_pts": len(pts),
        "exp_alpha": round(exp_alpha, 5),
        "exp_r2": round(exp_r2, 5),
        "poly_slope": round(poly_slope, 5),
        "poly_r2": round(poly_r2, 5),
    }


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))

    rng = random.Random(int(cfg["seed"]))
    t_start = time.perf_counter()
    max_wall = float(cfg["max_wall_s"])
    stretch_c = float(cfg["stretch_c"])
    conf_budget = int(cfg["cdcl_conf_budget"])

    total_wrong = 0
    sat_controls_checked = 0
    wall_stopped = False

    modes = {
        "linear_2n": lambda n: int(2 * n),
        "stretch_n15": lambda n: int(math.ceil(stretch_c * (n ** 1.5))),
    }

    cdcl_results = {mname: [] for mname in modes}
    for mname, mfn in modes.items():
        for n in cfg["cdcl_ns"]:
            if time.perf_counter() - t_start > max_wall:
                wall_stopped = True
                break
            m = mfn(n)
            cdcl_times = []
            cdcl_confs = []
            cdcl_solved = 0
            cdcl_unsat = 0
            lin_times = []
            lin_unsat = 0
            lin_colls = []

            for _ in range(int(cfg["trials"])):
                if time.perf_counter() - t_start > max_wall:
                    wall_stopped = True
                    break
                eqs, clauses, nvars, _ = gen_p5_instance(n, m, rng, planted=False)
                l_st, n_coll, l_ms = gf2_collision_refute(eqs)
                lin_colls.append(n_coll)
                if l_st == "unsat":
                    lin_unsat += 1
                    lin_times.append(l_ms)

                c_st, c_mod, c_conf, c_ms = solve_cdcl(clauses, conf_budget)
                if c_st == "sat":
                    cdcl_solved += 1
                    cdcl_times.append(c_ms)
                    cdcl_confs.append(c_conf)
                    if not verify_model(clauses, c_mod) or l_st == "unsat":
                        total_wrong += 1
                elif c_st == "unsat":
                    cdcl_solved += 1
                    cdcl_unsat += 1
                    cdcl_times.append(c_ms)
                    cdcl_confs.append(c_conf)

            # Planted SAT soundness controls
            for _ in range(int(cfg["sat_trials"])):
                eqs, clauses, nvars, _ = gen_p5_instance(n, m, rng, planted=True)
                sat_controls_checked += 1
                l_st, _, _ = gf2_collision_refute(eqs)
                if l_st == "unsat":
                    total_wrong += 1
                c_st, c_mod, _, _ = solve_cdcl(clauses, min(conf_budget, 200000))
                if c_st == "unsat":
                    total_wrong += 1
                elif c_st == "sat" and not verify_model(clauses, c_mod):
                    total_wrong += 1

            n_run = max(1, len(lin_colls))
            cdcl_results[mname].append({
                "n": n,
                "m": m,
                "trials_done": len(lin_colls),
                "cdcl_cov": round(cdcl_solved / n_run, 4),
                "cdcl_unsat_frac": round(cdcl_unsat / n_run, 4),
                "cdcl_med_ms": round(float(np.median(cdcl_times)), 3) if cdcl_times else None,
                "cdcl_med_conf": round(float(np.median(cdcl_confs)), 1) if cdcl_confs else None,
                "lin_cov": round(lin_unsat / n_run, 4),
                "lin_med_ms": round(float(np.median(lin_times)), 3) if lin_times else None,
                "lin_med_colls": round(float(np.median(lin_colls)), 1) if lin_colls else None,
            })

    # Scale GF(2) collision linearization at stretch_n15 to larger n
    lin_scale = []
    for n in cfg["lin_ns"]:
        m = int(math.ceil(stretch_c * (n ** 1.5)))
        l_times = []
        l_unsat = 0
        l_colls = []
        for _ in range(int(cfg["lin_trials"])):
            eqs, _, _, _ = gen_p5_instance(n, m, rng, planted=False)
            l_st, n_coll, l_ms = gf2_collision_refute(eqs)
            l_colls.append(n_coll)
            if l_st == "unsat":
                l_unsat += 1
                l_times.append(l_ms)
        # 1 planted SAT control
        eqs_s, _, _, _ = gen_p5_instance(n, m, rng, planted=True)
        sat_controls_checked += 1
        if gf2_collision_refute(eqs_s)[0] == "unsat":
            total_wrong += 1
        lin_scale.append({
            "n": n,
            "m": m,
            "lin_cov": round(l_unsat / int(cfg["lin_trials"]), 4),
            "lin_med_ms": round(float(np.median(l_times)), 3) if l_times else None,
            "lin_med_colls": round(float(np.median(l_colls)), 1),
        })

    fits = {}
    for mname, rows in cdcl_results.items():
        full_rows = [r for r in rows if r["cdcl_cov"] >= 0.8]
        fits[mname + "_cdcl_ms"] = fit_models(
            [r["n"] for r in full_rows], [r["cdcl_med_ms"] for r in full_rows]
        )
        fits[mname + "_cdcl_conf"] = fit_models(
            [r["n"] for r in full_rows], [r["cdcl_med_conf"] for r in full_rows]
        )
    fits["stretch_n15_lin_ms"] = fit_models(
        [r["n"] for r in lin_scale if r["lin_cov"] >= 0.8],
        [r["lin_med_ms"] for r in lin_scale if r["lin_cov"] >= 0.8],
    )

    out = {
        "name": NAME,
        "total_wrong": total_wrong,
        "sat_controls_checked": sat_controls_checked,
        "wall_stopped": wall_stopped,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "cdcl_results": cdcl_results,
        "lin_scale": lin_scale,
        "fits": fits,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
