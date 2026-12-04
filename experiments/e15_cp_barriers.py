import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from pysat.solvers import Solver

NAME = "e15_cp_barriers"
DESC = "Benchmark all algorithms and CDCL on Clique-Coloring CC(n,k,k-1) and binary-encoded Bit-PHP(m+1,m) with SAT controls."
DEFAULTS = {
    "cc_pairs": [[4, 3], [5, 4], [6, 4], [7, 5], [8, 5], [9, 6]],
    "bit_ms": [4, 6, 8, 10, 12],
    "trials": 3,
    "sat_trials": 1,
    "budget_s": 0.25,
    "cdcl_conf_budget": 100000,
    "seed": 109,
}


def scramble_cnf(clauses, nvars, rng, flip_signs=True):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    signs = [rng.choice([-1, 1]) if flip_signs else 1 for _ in range(nvars)]
    out = []
    for cl in clauses:
        new_cl = []
        for lit in cl:
            v = abs(lit) - 1
            s = 1 if lit > 0 else -1
            new_cl.append(s * signs[v] * perm[v])
        rng.shuffle(new_cl)
        out.append(new_cl)
    rng.shuffle(out)
    return out, nvars


def gen_clique_color(n, k, colors, rng):
    # Edge vars e(u,v) for 0 <= u < v < n
    edge_id = {}
    vid = 1
    for u in range(n):
        for v in range(u + 1, n):
            edge_id[(u, v)] = vid
            vid += 1
    # Clique vars q(a,u) for 0 <= a < k, 0 <= u < n
    q_id = {}
    for a in range(k):
        for u in range(n):
            q_id[(a, u)] = vid
            vid += 1
    # Color vars c(u,b) for 0 <= u < n, 0 <= b < colors
    c_id = {}
    for u in range(n):
        for b in range(colors):
            c_id[(u, b)] = vid
            vid += 1
    nvars = vid - 1
    clauses = []
    # 1. Each clique slot picks a vertex
    for a in range(k):
        clauses.append([q_id[(a, u)] for u in range(n)])
    # 2. Distinct clique slots pick distinct vertices
    for u in range(n):
        for a in range(k):
            for a2 in range(a + 1, k):
                clauses.append([-q_id[(a, u)], -q_id[(a2, u)]])
    # 3. Clique vertices must be adjacent
    for a in range(k):
        for a2 in range(a + 1, k):
            for u in range(n):
                for v in range(n):
                    if u == v:
                        continue
                    e = edge_id[(u, v)] if u < v else edge_id[(v, u)]
                    clauses.append([-q_id[(a, u)], -q_id[(a2, v)], e])
    # 4. Each vertex gets a color
    for u in range(n):
        clauses.append([c_id[(u, b)] for b in range(colors)])
    # 5. Adjacent vertices cannot share a color
    for u in range(n):
        for v in range(u + 1, n):
            e = edge_id[(u, v)]
            for b in range(colors):
                clauses.append([-e, -c_id[(u, b)], -c_id[(v, b)]])
    return scramble_cnf(clauses, nvars, rng, flip_signs=True)


def gen_bit_php(pigeons, holes, rng):
    d = max(1, (holes - 1).bit_length())
    nvars = pigeons * d

    def bvar(i, r):
        return i * d + r + 1

    clauses = []
    # 1. Forbid hole encodings >= holes
    for i in range(pigeons):
        for h in range(holes, 1 << d):
            clauses.append([(-bvar(i, r) if ((h >> r) & 1) else bvar(i, r)) for r in range(d)])
    # 2. Forbid two pigeons sharing any valid hole
    for i in range(pigeons):
        for j in range(i + 1, pigeons):
            for h in range(holes):
                cl = [(-bvar(i, r) if ((h >> r) & 1) else bvar(i, r)) for r in range(d)]
                cl.extend([(-bvar(j, r) if ((h >> r) & 1) else bvar(j, r)) for r in range(d)])
                clauses.append(cl)
    return scramble_cnf(clauses, nvars, rng, flip_signs=True)


def verify_model(clauses, model):
    if not model:
        return False
    assign = {}
    for lit in model:
        assign[abs(lit)] = lit > 0
    for cl in clauses:
        sat = False
        for lit in cl:
            val = assign.get(abs(lit), False)
            if (lit > 0 and val) or (lit < 0 and not val):
                sat = True
                break
        if not sat:
            return False
    return True


def load_algorithms():
    algo_dir = Path(__file__).resolve().parent.parent / "algorithms"
    algos = {}
    for path in sorted(algo_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "solve"):
            name = getattr(mod, "NAME", path.stem)
            algos[name] = mod.solve
    return algos


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    with Solver(name="m22", bootstrap_with=clauses) as s:
        s.conf_budget(conf_budget)
        res = s.solve_limited(expect_interrupt=True)
        dt = time.perf_counter() - t0
        stats = s.accum_stats()
        confs = stats.get("conflicts", 0)
        if res is True:
            return "sat", s.get_model(), dt, confs
        elif res is False:
            return "unsat", None, dt, confs
        return "unknown", None, dt, confs


def local_slopes(xs, ys):
    slopes = []
    for i in range(len(xs) - 1):
        if xs[i] > 0 and xs[i + 1] > xs[i] and ys[i] is not None and ys[i + 1] is not None and ys[i] > 0 and ys[i + 1] > 0:
            s = math.log(ys[i + 1] / ys[i]) / math.log(xs[i + 1] / xs[i])
            slopes.append(round(s, 3))
        else:
            slopes.append(None)
    return slopes


def run(params=None):
    cfg = dict(DEFAULTS)
    if params:
        cfg.update(params)
    rng = random.Random(cfg["seed"])
    algos = load_algorithms()
    solver_names = sorted(algos.keys()) + ["cdcl"]

    families = {
        "clique_color_perm": [],
        "bit_php_perm": [],
    }
    for n, k in cfg["cc_pairs"]:
        unsat_insts = [gen_clique_color(n, k, k - 1, rng) for _ in range(cfg["trials"])]
        sat_insts = [gen_clique_color(n, k, k, rng) for _ in range(cfg["sat_trials"])]
        families["clique_color_perm"].append({
            "label": f"n{n}_k{k}",
            "nvars": unsat_insts[0][1],
            "nclauses": len(unsat_insts[0][0]),
            "unsat": unsat_insts,
            "sat": sat_insts,
        })
    for m in cfg["bit_ms"]:
        unsat_insts = [gen_bit_php(m + 1, m, rng) for _ in range(cfg["trials"])]
        sat_insts = [gen_bit_php(m, m, rng) for _ in range(cfg["sat_trials"])]
        families["bit_php_perm"].append({
            "label": f"m{m}",
            "nvars": unsat_insts[0][1],
            "nclauses": len(unsat_insts[0][0]),
            "unsat": unsat_insts,
            "sat": sat_insts,
        })

    results = {}
    for sname in solver_names:
        s_res = {"wrong": 0, "sat_solved": 0, "sat_total": 0, "families": {}}
        for fname, groups in families.items():
            per_size = []
            total_unsat = 0
            solved_unsat = 0
            xs = []
            meds = []
            for g in groups:
                times = []
                confs_list = []
                solved_here = 0
                for clauses, nvars in g["unsat"]:
                    total_unsat += 1
                    if sname == "cdcl":
                        status, model, dt, confs = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                    else:
                        t0 = time.perf_counter()
                        try:
                            status, model = algos[sname]([list(c) for c in clauses], nvars, timeout_s=cfg["budget_s"])
                        except Exception:
                            status, model = "unknown", None
                        dt = time.perf_counter() - t0
                        confs = None
                    if status == "sat":
                        s_res["wrong"] += 1
                    elif status == "unsat":
                        solved_here += 1
                        solved_unsat += 1
                        times.append(dt * 1000.0)
                        if confs is not None:
                            confs_list.append(confs)
                for clauses, nvars in g["sat"]:
                    s_res["sat_total"] += 1
                    if sname == "cdcl":
                        status, model, dt, confs = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                    else:
                        t0 = time.perf_counter()
                        try:
                            status, model = algos[sname]([list(c) for c in clauses], nvars, timeout_s=cfg["budget_s"])
                        except Exception:
                            status, model = "unknown", None
                    if status == "unsat":
                        s_res["wrong"] += 1
                    elif status == "sat":
                        if verify_model(clauses, model):
                            s_res["sat_solved"] += 1
                        else:
                            s_res["wrong"] += 1
                cov_here = round(solved_here / len(g["unsat"]), 3)
                med_ms = round(float(np.median(times)), 3) if times else None
                entry = {
                    "label": g["label"],
                    "nvars": g["nvars"],
                    "nclauses": g["nclauses"],
                    "cov": cov_here,
                    "med_ms": med_ms,
                }
                if sname == "cdcl":
                    entry["med_confs"] = int(np.median(confs_list)) if confs_list else None
                per_size.append(entry)
                xs.append(g["nvars"])
                meds.append(med_ms if cov_here == 1.0 else None)
            s_res["families"][fname] = {
                "cov": round(solved_unsat / total_unsat, 3) if total_unsat else 0.0,
                "slopes": local_slopes(xs, meds),
                "per_size": per_size,
            }
        results[sname] = s_res

    return {
        "experiment": NAME,
        "params": cfg,
        "solvers": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--params", type=str, default=None)
    args, unknown = parser.parse_known_args()
    p = None
    if args.params:
        p = json.loads(args.params)
    elif unknown and unknown[0].startswith("{"):
        p = json.loads(unknown[0])
    out = run(p)
    print(json.dumps(out))
