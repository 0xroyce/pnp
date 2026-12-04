import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

try:
    from pysat.solvers import Solver as PySATSolver
except Exception:
    PySATSolver = None

NAME = "e12_coupled_cp_xor"
DESC = "Benchmark algorithms and CDCL on coupled XOR+PHP families (forced 3-XOR coupling and unforced XOR-lifted 4-clause PHP)."
DEFAULTS = {"m_list": [3, 4, 5, 6, 7, 8], "trials": 3, "budget_s": 0.35, "cdcl_conf_budget": 80000, "seed": 41}


def encode_xor3(v1, v2, v3, rhs):
    out = []
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                if (b1 ^ b2 ^ b3) != rhs:
                    out.append([-v1 if b1 else v1, -v2 if b2 else v2, -v3 if b3 else v3])
    return out


def scramble(clauses, nvars, rng):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    flips = [rng.choice((-1, 1)) for _ in range(nvars)]
    out = []
    for cl in clauses:
        c = []
        for lit in cl:
            v = abs(lit) - 1
            nv = perm[v]
            sgn = (1 if lit > 0 else -1) * flips[v]
            c.append(nv if sgn > 0 else -nv)
        rng.shuffle(c)
        out.append(c)
    rng.shuffle(out)
    return out


def make_coupled_forced(m, rng, sat_control=False):
    P = m if sat_control else m + 1
    K = max(8, 3 * m)
    nvars = 2 * P * m + K
    p = lambda i, j: 1 + i * m + j
    h = lambda i, j: 1 + P * m + i * m + j
    z = lambda k: 1 + 2 * P * m + k
    z_star = [rng.randint(0, 1) for _ in range(K)]
    basis, rows = {}, []
    while len(rows) < K:
        a, b, c = rng.sample(range(K), 3)
        v = (1 << a) | (1 << b) | (1 << c)
        while v:
            piv = v.bit_length() - 1
            if piv in basis:
                v ^= basis[piv]
            else:
                basis[piv] = v
                rows.append((a, b, c))
                break
    clauses = []
    for a, b, c in rows:
        clauses.extend(encode_xor3(z(a), z(b), z(c), z_star[a] ^ z_star[b] ^ z_star[c]))
    for i in range(P):
        clauses.append([p(i, j) for j in range(m)])
        for j in range(m):
            k = rng.randrange(K)
            clauses.extend(encode_xor3(p(i, j), h(i, j), z(k), z_star[k]))
    for j in range(m):
        for i1 in range(P):
            for i2 in range(i1 + 1, P):
                clauses.append([-h(i1, j), -h(i2, j)])
    return scramble(clauses, nvars, rng), nvars


def make_xor_lifted_php(m, rng, sat_control=False):
    P = m if sat_control else m + 1
    nvars = 3 * P * m
    a = lambda i, j: 1 + i * m + j
    b = lambda i, j: 1 + P * m + i * m + j
    t = lambda i, j: 1 + 2 * P * m + i * m + j
    clauses = []
    for i in range(P):
        clauses.append([t(i, j) for j in range(m)])
        for j in range(m):
            clauses.extend(encode_xor3(a(i, j), b(i, j), t(i, j), 0))
    for j in range(m):
        for i1 in range(P):
            for i2 in range(i1 + 1, P):
                a1, b1, a2, b2 = a(i1, j), b(i1, j), a(i2, j), b(i2, j)
                for ba1, bb1 in ((1, 0), (0, 1)):
                    for ba2, bb2 in ((1, 0), (0, 1)):
                        clauses.append([
                            -a1 if ba1 else a1,
                            -b1 if bb1 else b1,
                            -a2 if ba2 else a2,
                            -b2 if bb2 else b2,
                        ])
    return scramble(clauses, nvars, rng), nvars


def check_model(clauses, model):
    if model is None:
        return False
    if isinstance(model, dict):
        vals = {int(k): bool(v) for k, v in model.items()}
    else:
        vals = {}
        for lit in model:
            lit = int(lit)
            if lit != 0:
                vals[abs(lit)] = lit > 0
    for cl in clauses:
        if not any((vals.get(abs(l)) is True if l > 0 else vals.get(abs(l)) is False) for l in cl):
            return False
    return True


def load_algorithms():
    algo_dir = Path(__file__).resolve().parent.parent / "algorithms"
    solvers = []
    for path in sorted(algo_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        solvers.append((getattr(mod, "NAME", path.stem), mod.solve))
    return solvers


def solve_cdcl(clauses, nvars, conf_budget):
    if PySATSolver is None:
        return "unknown", None, 0
    for name in ("cadical153", "glucose4", "minisat22"):
        try:
            with PySATSolver(name=name, bootstrap_with=clauses) as s:
                s.conf_budget(int(conf_budget))
                res = s.solve_limited(expect_interrupt=True)
                confs = int(s.accum_stats().get("conflicts", 0))
                if res is True:
                    return "sat", s.get_model(), confs
                if res is False:
                    return "unsat", None, confs
                return "unknown", None, confs
        except Exception:
            continue
    return "unknown", None, 0


def local_slopes(points):
    out = []
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        if x1 > 0 and x2 > x1 and y1 > 0 and y2 > 0:
            out.append(round(math.log(y2 / y1) / math.log(x2 / x1), 3))
        else:
            out.append(None)
    return out


def run(params=None):
    cfg = dict(DEFAULTS)
    if params:
        cfg.update(params)
    rng = random.Random(int(cfg["seed"]))
    m_list = [int(m) for m in cfg["m_list"]]
    trials = int(cfg["trials"])
    budget_s = float(cfg["budget_s"])
    conf_budget = int(cfg["cdcl_conf_budget"])
    fams = {"coupled_forced": make_coupled_forced, "xor_lifted_php": make_xor_lifted_php}
    algos = load_algorithms()
    results = {}
    for fname, maker in fams.items():
        instances = {m: [maker(m, rng, False) for _ in range(trials)] for m in m_list}
        sat_ms = [m_list[0], m_list[len(m_list) // 2], m_list[-1]]
        sat_ctrls = [(m, maker(m, rng, True)) for m in sorted(set(sat_ms))]
        fam_res = {}
        solver_list = [(name, fn, False) for name, fn in algos] + [("cdcl", None, True)]
        for sname, sfn, is_cdcl in solver_list:
            wrong = 0
            sat_solved = 0
            per_m = {}
            slope_pts = []
            for m, (cl, nv) in sat_ctrls:
                if is_cdcl:
                    v, mod, _ = solve_cdcl(cl, nv, conf_budget)
                else:
                    v, mod = sfn(cl, nv, timeout_s=budget_s)
                if v == "unsat" or (v == "sat" and not check_model(cl, mod)):
                    wrong += 1
                elif v == "sat":
                    sat_solved += 1
            for m in m_list:
                times, confs, solved = [], [], 0
                nvars_m = instances[m][0][1]
                ncl_m = len(instances[m][0][0])
                for cl, nv in instances[m]:
                    t0 = time.perf_counter()
                    if is_cdcl:
                        v, mod, cf = solve_cdcl(cl, nv, conf_budget)
                        confs.append(cf)
                    else:
                        v, mod = sfn(cl, nv, timeout_s=budget_s)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if v == "sat":
                        wrong += 1
                    elif v == "unsat":
                        solved += 1
                        times.append(dt_ms)
                cov = round(solved / trials, 3)
                med_ms = round(float(np.median(times)), 3) if times else None
                entry = {"nvars": nvars_m, "nclauses": ncl_m, "cov": cov, "med_ms": med_ms}
                if is_cdcl:
                    entry["med_confs"] = round(float(np.median(confs)), 1)
                per_m[str(m)] = entry
                if cov == 1.0 and med_ms is not None:
                    slope_pts.append((nvars_m, med_ms))
            fam_res[sname] = {
                "wrong": wrong,
                "sat_ctrl_cov": round(sat_solved / len(sat_ctrls), 3),
                "per_m": per_m,
                "slopes": local_slopes(slope_pts),
            }
        results[fname] = fam_res
    return {"name": NAME, "params": cfg, "results": results}


def main():
    params = {}
    if len(sys.argv) > 1:
        arg = sys.argv[1]
        if arg.startswith("{"):
            params = json.loads(arg)
        else:
            i = 1
            while i < len(sys.argv):
                k = sys.argv[i].lstrip("-")
                if i + 1 < len(sys.argv):
                    v = sys.argv[i + 1]
                    try:
                        params[k] = json.loads(v)
                    except Exception:
                        params[k] = v
                    i += 2
                else:
                    i += 1
    print(json.dumps(run(params)))


if __name__ == "__main__":
    main()
