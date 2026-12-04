import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

NAME = "e16_cp_barriers"
DESC = "Benchmark all algorithms and CDCL on Cutting-Planes/AM1 barriers: variable-permuted Clique-Coloring CC(n,k,k-1) and binary-encoded Bit-PHP(m+1,m) with SAT controls."
DEFAULTS = {
    "cc_pairs": [[4, 3], [5, 4], [6, 4], [7, 5], [8, 5]],
    "bit_ms": [4, 6, 8, 10, 12],
    "trials": 2,
    "sat_trials": 1,
    "budget_s": 0.25,
    "cdcl_conf_budget": 100000,
    "seed": 119,
}


def permute_cnf(clauses, nvars, rng):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    out = []
    for c in clauses:
        out.append([perm[lit - 1] if lit > 0 else -perm[-lit - 1] for lit in c])
    rng.shuffle(out)
    return out


def gen_clique_coloring(n, k, colors, rng):
    vid = 1
    edge = {}
    for u in range(n):
        for v in range(u + 1, n):
            edge[(u, v)] = vid
            vid += 1
    q = {}
    for i in range(k):
        for v in range(n):
            q[(i, v)] = vid
            vid += 1
    col = {}
    for v in range(n):
        for r in range(colors):
            col[(v, r)] = vid
            vid += 1
    nvars = vid - 1
    clauses = []
    for i in range(k):
        clauses.append([q[(i, v)] for v in range(n)])
        for u in range(n):
            for v in range(u + 1, n):
                clauses.append([-q[(i, u)], -q[(i, v)]])
    for i in range(k):
        for j in range(i + 1, k):
            for v in range(n):
                clauses.append([-q[(i, v)], -q[(j, v)]])
            for u in range(n):
                for v in range(n):
                    if u == v:
                        continue
                    a, b = (u, v) if u < v else (v, u)
                    clauses.append([-q[(i, u)], -q[(j, v)], edge[(a, b)]])
    for v in range(n):
        clauses.append([col[(v, r)] for r in range(colors)])
    for u in range(n):
        for v in range(u + 1, n):
            e = edge[(u, v)]
            for r in range(colors):
                clauses.append([-e, -col[(u, r)], -col[(v, r)]])
    return permute_cnf(clauses, nvars, rng), nvars


def gen_bit_php(pigeons, holes, rng):
    b = max(1, (holes - 1).bit_length())
    nvars = pigeons * b

    def var(p, j):
        return p * b + j + 1

    def forbid(p, val):
        return [-var(p, j) if ((val >> j) & 1) else var(p, j) for j in range(b)]

    clauses = []
    for p in range(pigeons):
        for h in range(holes, 1 << b):
            clauses.append(forbid(p, h))
    for p in range(pigeons):
        for q in range(p + 1, pigeons):
            for h in range(holes):
                clauses.append(forbid(p, h) + forbid(q, h))
    return permute_cnf(clauses, nvars, rng), nvars


def verify_model(clauses, model):
    if model is None:
        return False
    if isinstance(model, dict):
        assign = model
    else:
        assign = {}
        for lit in model:
            if isinstance(lit, int) and lit != 0:
                assign[abs(lit)] = lit > 0
    for c in clauses:
        sat = False
        for lit in c:
            v = abs(lit)
            val = assign.get(v, False)
            if (lit > 0 and val) or (lit < 0 and not val):
                sat = True
                break
        if not sat:
            return False
    return True


def load_algorithms():
    algo_dir = Path(__file__).resolve().parent.parent / "algorithms"
    algos = {}
    if not algo_dir.exists():
        return algos
    for p in sorted(algo_dir.glob("*.py")):
        if p.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(p.stem, str(p))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            name = getattr(mod, "NAME", p.stem)
            solve_fn = getattr(mod, "solve", None)
            if callable(solve_fn):
                algos[str(name)] = solve_fn
        except Exception:
            continue
    return algos


def run_cdcl(clauses, conf_budget):
    try:
        from pysat.solvers import Solver
    except Exception:
        return "unknown", None, 0.0, None
    t0 = time.perf_counter()
    try:
        with Solver(name="cadical153", bootstrap_with=clauses) as s:
            s.conf_budget(int(conf_budget))
            res = s.solve_limited()
            dt = (time.perf_counter() - t0) * 1000.0
            stats = s.accum_stats()
            confs = int(stats.get("conflicts", 0))
            if res is True:
                return "sat", s.get_model(), dt, confs
            elif res is False:
                return "unsat", None, dt, confs
            else:
                return "unknown", None, dt, confs
    except Exception:
        dt = (time.perf_counter() - t0) * 1000.0
        return "unknown", None, dt, None


def run_algo(solve_fn, clauses, nvars, budget_s):
    t0 = time.perf_counter()
    try:
        verdict, model = solve_fn(clauses, nvars, timeout_s=float(budget_s))
        dt = (time.perf_counter() - t0) * 1000.0
        if verdict not in ("sat", "unsat", "unknown"):
            return "unknown", None, dt
        return verdict, model, dt
    except Exception:
        dt = (time.perf_counter() - t0) * 1000.0
        return "unknown", None, dt


def eval_family(instances, sat_instances, algos, budget_s, cdcl_conf_budget):
    solver_names = sorted(algos.keys()) + ["cdcl"]
    out = {}
    for sname in solver_names:
        per_size = {}
        total_unsat = 0
        solved_unsat = 0
        wrong = 0
        sat_total = 0
        sat_solved = 0

        for label, nvars, inst_list in instances:
            times = []
            confs_list = []
            solved_here = 0
            for clauses in inst_list:
                total_unsat += 1
                if sname == "cdcl":
                    v, m, dt, confs = run_cdcl(clauses, cdcl_conf_budget)
                    if confs is not None:
                        confs_list.append(confs)
                else:
                    v, m, dt = run_algo(algos[sname], clauses, nvars, budget_s)
                if v == "unsat":
                    solved_unsat += 1
                    solved_here += 1
                    times.append(dt)
                elif v == "sat":
                    wrong += 1
            entry = {
                "nvars": int(nvars),
                "cov": round(float(solved_here) / max(1, len(inst_list)), 4),
                "med_ms": round(float(np.median(times)), 4) if times else None,
            }
            if sname == "cdcl" and confs_list:
                entry["med_confs"] = int(np.median(confs_list))
            per_size[label] = entry

        for label, nvars, inst_list in sat_instances:
            for clauses in inst_list:
                sat_total += 1
                if sname == "cdcl":
                    v, m, dt, _ = run_cdcl(clauses, cdcl_conf_budget)
                else:
                    v, m, dt = run_algo(algos[sname], clauses, nvars, budget_s)
                if v == "sat":
                    if verify_model(clauses, m):
                        sat_solved += 1
                    else:
                        wrong += 1
                elif v == "unsat":
                    wrong += 1

        out[sname] = {
            "wrong": int(wrong),
            "cov": round(float(solved_unsat) / max(1, total_unsat), 4),
            "sat_solved": int(sat_solved),
            "sat_total": int(sat_total),
            "by_size": per_size,
        }
    return out


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))

    rng = random.Random(int(cfg["seed"]))
    algos = load_algorithms()
    trials = int(cfg["trials"])
    sat_trials = int(cfg["sat_trials"])
    budget_s = float(cfg["budget_s"])
    cdcl_conf_budget = int(cfg["cdcl_conf_budget"])

    cc_unsat = []
    cc_sat = []
    for pair in cfg["cc_pairs"]:
        n, k = int(pair[0]), int(pair[1])
        lbl = f"n{n}_k{k}"
        u_list = []
        nvars_u = 0
        for _ in range(trials):
            c, nv = gen_clique_coloring(n, k, k - 1, rng)
            u_list.append(c)
            nvars_u = nv
        cc_unsat.append((lbl, nvars_u, u_list))
        s_list = []
        nvars_s = 0
        for _ in range(sat_trials):
            c, nv = gen_clique_coloring(n, k, k, rng)
            s_list.append(c)
            nvars_s = nv
        cc_sat.append((lbl, nvars_s, s_list))

    bit_unsat = []
    bit_sat = []
    for m in cfg["bit_ms"]:
        m = int(m)
        lbl = f"m{m}"
        u_list = []
        nvars_u = 0
        for _ in range(trials):
            c, nv = gen_bit_php(m + 1, m, rng)
            u_list.append(c)
            nvars_u = nv
        bit_unsat.append((lbl, nvars_u, u_list))
        s_list = []
        nvars_s = 0
        for _ in range(sat_trials):
            c, nv = gen_bit_php(m, m, rng)
            s_list.append(c)
            nvars_s = nv
        bit_sat.append((lbl, nvars_s, s_list))

    res_cc = eval_family(cc_unsat, cc_sat, algos, budget_s, cdcl_conf_budget)
    res_bit = eval_family(bit_unsat, bit_sat, algos, budget_s, cdcl_conf_budget)

    total_wrong = sum(v["wrong"] for v in res_cc.values()) + sum(v["wrong"] for v in res_bit.values())
    result = {
        "name": NAME,
        "params": cfg,
        "total_wrong": int(total_wrong),
        "cc_perm": res_cc,
        "bit_php": res_bit,
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
