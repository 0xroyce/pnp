import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

try:
    from pysat.solvers import Solver as PySatSolver
except Exception:
    PySatSolver = None

NAME = "e13_coupled_xor_php"
DESC = "Benchmark all algorithms and CDCL on coupled XOR+PHP families (forced 3-XOR-masked PHP and unforced XOR-lifted 4-clause PHP) with SAT controls."
DEFAULTS = {"m_list": [3, 4, 5, 6, 7], "trials": 3, "sat_trials": 2, "budget_s": 0.35, "cdcl_conf_budget": 100000, "seed": 43}


def xor3_clauses(v1, v2, v3, rhs):
    out = []
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                if (b1 ^ b2 ^ b3) != rhs:
                    out.append([-v1 if b1 else v1, -v2 if b2 else v2, -v3 if b3 else v3])
    return out


def permute_cnf(clauses, nvars, rng):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    out = [[perm[abs(l) - 1] if l > 0 else -perm[abs(l) - 1] for l in c] for c in clauses]
    rng.shuffle(out)
    return out


def full_rank_w3_rows(n, rng):
    pivots = {}
    rows = []
    while len(pivots) < n:
        a, b, c = rng.sample(range(n), 3)
        m = (1 << a) | (1 << b) | (1 << c)
        while m:
            lsb = (m & -m).bit_length() - 1
            if lsb in pivots:
                m ^= pivots[lsb]
            else:
                pivots[lsb] = m
                rows.append((a, b, c))
                break
    return rows


def gen_forced_xor_php(P, H, rng):
    N = P * H
    nvars = 3 * N
    k_star = [rng.randint(0, 1) for _ in range(N)]
    clauses = []
    for i in range(P):
        clauses.append([i * H + j + 1 for j in range(H)])
    for j in range(H):
        for i1 in range(P):
            for i2 in range(i1 + 1, P):
                clauses.append([-(N + i1 * H + j + 1), -(N + i2 * H + j + 1)])
    for t in range(N):
        clauses.extend(xor3_clauses(t + 1, N + t + 1, 2 * N + t + 1, k_star[t]))
    for a, b, c in full_rank_w3_rows(N, rng):
        rhs = k_star[a] ^ k_star[b] ^ k_star[c]
        clauses.extend(xor3_clauses(2 * N + a + 1, 2 * N + b + 1, 2 * N + c + 1, rhs))
    return permute_cnf(clauses, nvars, rng), nvars


def gen_unforced_xor_php(P, H, rng):
    N = P * H
    nvars = 3 * N
    clauses = []
    for i in range(P):
        clauses.append([i * H + j + 1 for j in range(H)])
    for t in range(N):
        clauses.extend(xor3_clauses(t + 1, N + t + 1, 2 * N + t + 1, 0))
    for j in range(H):
        for i1 in range(P):
            t1 = i1 * H + j
            a1, b1 = N + t1 + 1, 2 * N + t1 + 1
            for i2 in range(i1 + 1, P):
                t2 = i2 * H + j
                a2, b2 = N + t2 + 1, 2 * N + t2 + 1
                clauses.append([-a1, b1, -a2, b2])
                clauses.append([-a1, b1, a2, -b2])
                clauses.append([a1, -b1, -a2, b2])
                clauses.append([a1, -b1, a2, -b2])
    return permute_cnf(clauses, nvars, rng), nvars


def verify_model(clauses, model):
    if model is None:
        return False
    assign = {}
    if isinstance(model, dict):
        for k, v in model.items():
            assign[int(k)] = bool(v)
    else:
        for lit in model:
            assign[abs(int(lit))] = int(lit) > 0
    for c in clauses:
        if not any((assign.get(abs(l), False) if l > 0 else (not assign.get(abs(l), False))) for l in c):
            return False
    return True


def load_algorithms():
    here = Path(__file__).resolve().parent
    cands = [here.parent / "algorithms", Path.cwd() / "algorithms"]
    alg_dir = next((p for p in cands if p.is_dir()), None)
    algos = []
    if alg_dir is None:
        return algos
    for p in (str(alg_dir), str(alg_dir.parent)):
        if p not in sys.path:
            sys.path.insert(0, p)
    for p in sorted(alg_dir.glob("*.py")):
        if p.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"alg_{p.stem}", str(p))
        if spec is None or spec.loader is None:
            continue
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception:
            continue
        if hasattr(mod, "solve"):
            algos.append((getattr(mod, "NAME", p.stem), mod.solve))
    return algos


def run_cdcl(clauses, conf_budget):
    if PySatSolver is None:
        return "unknown", None, 0
    s = None
    for sname in ("g4", "cadical153", "m22"):
        try:
            s = PySatSolver(name=sname, bootstrap_with=clauses)
            break
        except Exception:
            s = None
    if s is None:
        return "unknown", None, 0
    try:
        s.conf_budget(int(conf_budget))
        res = s.solve_limited(expect_interrupt=True)
        stats = s.accum_stats() or {}
        confs = int(stats.get("conflicts", 0))
        if res is True:
            return "sat", s.get_model(), confs
        if res is False:
            return "unsat", None, confs
        return "unknown", None, confs
    finally:
        s.delete()


def run(params=None):
    cfg = dict(DEFAULTS)
    if params:
        cfg.update(params)
    m_list = [int(x) for x in cfg["m_list"]]
    trials = int(cfg["trials"])
    sat_trials = int(cfg["sat_trials"])
    budget_s = float(cfg["budget_s"])
    cdcl_budget = int(cfg["cdcl_conf_budget"])
    rng = random.Random(int(cfg["seed"]))
    algos = load_algorithms()
    solvers = [name for name, _ in algos] + ["cdcl"]
    gens = {"forced_xor_php": gen_forced_xor_php, "unforced_xor_php": gen_unforced_xor_php}
    results = {}
    for fname, gfn in gens.items():
        fam_out = {s: {"wrong": 0, "sat_wrong": 0, "sat_solved": 0, "sat_total": 0, "by_m": {}, "local_slopes": []} for s in solvers}
        for m in m_list:
            unsat_insts = [gfn(m + 1, m, rng) for _ in range(trials)]
            sat_insts = [gfn(m, m, rng) for _ in range(sat_trials)]
            nvars_u = unsat_insts[0][1]
            for sname in solvers:
                times_ms = []
                confs = []
                solved = 0
                for clauses, nvars in unsat_insts:
                    t0 = time.perf_counter()
                    if sname == "cdcl":
                        st, mdl, cf = run_cdcl(clauses, cdcl_budget)
                        confs.append(cf)
                    else:
                        fn = dict(algos)[sname]
                        try:
                            st, mdl = fn(clauses, nvars, timeout_s=budget_s)
                        except Exception:
                            st, mdl = "unknown", None
                    dt = (time.perf_counter() - t0) * 1000.0
                    if st == "unsat":
                        solved += 1
                        times_ms.append(dt)
                    elif st == "sat":
                        fam_out[sname]["wrong"] += 1
                for clauses, nvars in sat_insts:
                    fam_out[sname]["sat_total"] += 1
                    if sname == "cdcl":
                        st, mdl, _ = run_cdcl(clauses, cdcl_budget)
                    else:
                        fn = dict(algos)[sname]
                        try:
                            st, mdl = fn(clauses, nvars, timeout_s=budget_s)
                        except Exception:
                            st, mdl = "unknown", None
                    if st == "sat":
                        if verify_model(clauses, mdl):
                            fam_out[sname]["sat_solved"] += 1
                        else:
                            fam_out[sname]["sat_wrong"] += 1
                    elif st == "unsat":
                        fam_out[sname]["sat_wrong"] += 1
                entry = {"nvars": nvars_u, "cov": round(solved / max(1, trials), 3), "med_ms": round(float(np.median(times_ms)), 3) if times_ms else None}
                if sname == "cdcl":
                    entry["med_confs"] = round(float(np.median(confs)), 1) if confs else None
                fam_out[sname]["by_m"][str(m)] = entry
        for sname in solvers:
            pts = [(fam_out[sname]["by_m"][str(m)]["nvars"], fam_out[sname]["by_m"][str(m)]["med_ms"]) for m in m_list if fam_out[sname]["by_m"][str(m)]["cov"] >= 0.5 and fam_out[sname]["by_m"][str(m)]["med_ms"] is not None and fam_out[sname]["by_m"][str(m)]["med_ms"] > 0]
            slopes = []
            for (n1, t1), (n2, t2) in zip(pts, pts[1:]):
                slopes.append(round(math.log(t2 / t1) / math.log(n2 / n1), 3))
            fam_out[sname]["local_slopes"] = slopes
            covs = [fam_out[sname]["by_m"][str(m)]["cov"] for m in m_list]
            fam_out[sname]["overall_cov"] = round(float(np.mean(covs)), 3)
        results[fname] = fam_out
    return {"name": NAME, "params": cfg, "results": results}


def parse_cli_params():
    params = dict(DEFAULTS)
    args = sys.argv[1:]
    if len(args) == 2 and args[0] in ("--params", "-p"):
        params.update(json.loads(args[1]))
    elif len(args) == 1 and args[0].startswith("{"):
        params.update(json.loads(args[0]))
    elif len(args) == 1 and args[0].startswith("--params="):
        params.update(json.loads(args[0].split("=", 1)[1]))
    return params


if __name__ == "__main__":
    print(json.dumps(run(parse_cli_params())))
