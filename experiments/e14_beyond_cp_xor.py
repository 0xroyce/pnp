import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from pysat.solvers import Glucose3

NAME = "e14_beyond_cp_xor"
DESC = "Benchmark all algorithms and CDCL on 2-to-1 Pigeonhole (php2_perm) and F_3 Tseitin (tseitin_mod3) with SAT controls."
DEFAULTS = {
    "php2_ms": [2, 3, 4, 5, 6],
    "mod3_vs": [6, 8, 10, 12, 14],
    "trials": 3,
    "sat_trials": 1,
    "budget_s": 0.25,
    "cdcl_conf_budget": 100000,
    "seed": 97,
}


def _permute_cnf(clauses, nvars, rng):
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    out = []
    for cl in clauses:
        c = [perm[l - 1] if l > 0 else -perm[-l - 1] for l in cl]
        rng.shuffle(c)
        out.append(c)
    rng.shuffle(out)
    return out


def gen_php2_perm(m, rng, sat=False):
    p = 2 * m if sat else 2 * m + 1
    nvars = p * m

    def vid(i, j):
        return i * m + j + 1

    clauses = []
    for i in range(p):
        clauses.append([vid(i, j) for j in range(m)])
    for j in range(m):
        for i1 in range(p):
            for i2 in range(i1 + 1, p):
                for i3 in range(i2 + 1, p):
                    clauses.append([-vid(i1, j), -vid(i2, j), -vid(i3, j)])
    return _permute_cnf(clauses, nvars, rng), nvars


def _random_3reg_connected(v, rng):
    assert v >= 6 and v % 2 == 0
    cyc = set()
    edges = []
    for i in range(v):
        u, w = i, (i + 1) % v
        e = (min(u, w), max(u, w))
        cyc.add(e)
        edges.append(e)
    nodes = list(range(v))
    for _ in range(2000):
        rng.shuffle(nodes)
        ok = True
        match = []
        for i in range(0, v, 2):
            u, w = nodes[i], nodes[i + 1]
            e = (min(u, w), max(u, w))
            if e in cyc:
                ok = False
                break
            match.append(e)
        if ok:
            edges.extend(match)
            return edges
    raise RuntimeError(f"Failed to build 3-regular graph on v={v}")


def gen_tseitin_mod3(v, rng, sat=False):
    edges = _random_3reg_connected(v, rng)
    nedges = len(edges)
    nvars = 3 * nedges

    # Direct each edge u -> w: +1 at u, -1 (2 mod 3) at w
    inc = [[] for _ in range(v)]
    for idx, (u, w) in enumerate(edges):
        if rng.random() < 0.5:
            u, w = w, u
        inc[u].append((idx, 1))
        inc[w].append((idx, 2))

    if sat:
        x = [rng.randrange(3) for _ in range(nedges)]
        b = [sum(c * x[idx] for idx, c in inc[u]) % 3 for u in range(v)]
    else:
        b = [rng.randrange(3) for _ in range(v)]
        s = sum(b) % 3
        if s == 0:
            b[0] = (b[0] + 1) % 3

    def vid(e_idx, val):
        return 3 * e_idx + val + 1

    clauses = []
    for e_idx in range(nedges):
        v0, v1, v2 = vid(e_idx, 0), vid(e_idx, 1), vid(e_idx, 2)
        clauses.append([v0, v1, v2])
        clauses.append([-v0, -v1])
        clauses.append([-v0, -v2])
        clauses.append([-v1, -v2])

    for u in range(v):
        (e0, c0), (e1, c1), (e2, c2) = inc[u]
        target = b[u]
        for a0 in range(3):
            for a1 in range(3):
                for a2 in range(3):
                    if (c0 * a0 + c1 * a1 + c2 * a2) % 3 != target:
                        clauses.append([-vid(e0, a0), -vid(e1, a1), -vid(e2, a2)])

    return _permute_cnf(clauses, nvars, rng), nvars


def verify_model(clauses, model):
    if model is None:
        return False
    if isinstance(model, dict):
        pos = {int(k) for k, val in model.items() if val}
        for cl in clauses:
            if not any((l > 0 and l in pos) or (l < 0 and (-l) not in pos) for l in cl):
                return False
        return True
    lits = set(int(x) for x in model)
    for l in lits:
        if -l in lits:
            return False
    for cl in clauses:
        if not any(l in lits for l in cl):
            return False
    return True


def load_algorithms(root):
    algo_dir = root / "algorithms"
    solvers = []
    for path in sorted(algo_dir.glob("*.py")):
        if path.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(path.stem, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if hasattr(mod, "solve"):
            name = getattr(mod, "NAME", path.stem)
            solvers.append((name, mod.solve))
    return solvers


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    with Glucose3(bootstrap_with=clauses) as g:
        g.conf_budget(conf_budget)
        res = g.solve_limited()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        stats = g.accum_stats()
        confs = int(stats.get("conflicts", 0))
        if res is True:
            return "sat", g.get_model(), dt_ms, confs
        if res is False:
            return "unsat", None, dt_ms, confs
        return "unknown", None, dt_ms, confs


def local_slopes(points):
    pts = [(n, t) for n, t in points if t is not None and t > 0 and n > 0]
    slopes = []
    for (n1, t1), (n2, t2) in zip(pts, pts[1:]):
        if n2 > n1:
            slopes.append(round(math.log(t2 / t1) / math.log(n2 / n1), 3))
    return slopes


def run(params=None):
    cfg = dict(DEFAULTS)
    if params:
        cfg.update(params)
    rng = random.Random(cfg["seed"])
    root = Path(__file__).resolve().parent.parent
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    solvers = load_algorithms(root)

    families = {
        "php2_perm": [(m, gen_php2_perm) for m in cfg["php2_ms"]],
        "tseitin_mod3": [(v, gen_tseitin_mod3) for v in cfg["mod3_vs"]],
    }

    # Pre-generate instances so every solver sees identical instances
    dataset = {}
    for fname, specs in families.items():
        dataset[fname] = []
        for sz, gen_fn in specs:
            unsat_insts = [gen_fn(sz, rng, sat=False) for _ in range(cfg["trials"])]
            sat_insts = [gen_fn(sz, rng, sat=True) for _ in range(cfg["sat_trials"])]
            dataset[fname].append((sz, unsat_insts, sat_insts))

    results = {}
    all_names = [name for name, _ in solvers] + ["cdcl"]
    for name in all_names:
        results[name] = {"wrong": 0, "families": {}}

    for fname, size_groups in dataset.items():
        for name in all_names:
            results[name]["families"][fname] = {
                "cov": 0.0,
                "sat_solved": 0,
                "sat_total": 0,
                "by_size": [],
                "slopes": [],
            }

        for sz, unsat_insts, sat_insts in size_groups:
            nvars = unsat_insts[0][1]
            for name, fn in solvers:
                solved = 0
                times = []
                for clauses, nv in unsat_insts:
                    t0 = time.perf_counter()
                    status, model = fn(clauses, nv, timeout_s=cfg["budget_s"])
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if status == "unsat":
                        solved += 1
                        times.append(dt_ms)
                    elif status == "sat":
                        results[name]["wrong"] += 1
                sat_ok = 0
                for clauses, nv in sat_insts:
                    status, model = fn(clauses, nv, timeout_s=cfg["budget_s"])
                    if status == "sat":
                        if verify_model(clauses, model):
                            sat_ok += 1
                        else:
                            results[name]["wrong"] += 1
                    elif status == "unsat":
                        results[name]["wrong"] += 1
                cov = solved / len(unsat_insts)
                med_ms = round(float(np.median(times)), 3) if times else None
                entry = results[name]["families"][fname]
                entry["sat_solved"] += sat_ok
                entry["sat_total"] += len(sat_insts)
                entry["by_size"].append({
                    "size": sz,
                    "nvars": nvars,
                    "cov": round(cov, 3),
                    "med_ms": med_ms,
                })

            # CDCL
            solved = 0
            times = []
            confs_list = []
            for clauses, nv in unsat_insts:
                status, model, dt_ms, confs = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                if status == "unsat":
                    solved += 1
                    times.append(dt_ms)
                    confs_list.append(confs)
                elif status == "sat":
                    results["cdcl"]["wrong"] += 1
            sat_ok = 0
            for clauses, nv in sat_insts:
                status, model, dt_ms, confs = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                if status == "sat":
                    if verify_model(clauses, model):
                        sat_ok += 1
                    else:
                        results["cdcl"]["wrong"] += 1
                elif status == "unsat":
                    results["cdcl"]["wrong"] += 1
            cov = solved / len(unsat_insts)
            med_ms = round(float(np.median(times)), 3) if times else None
            med_conf = round(float(np.median(confs_list)), 1) if confs_list else None
            entry = results["cdcl"]["families"][fname]
            entry["sat_solved"] += sat_ok
            entry["sat_total"] += len(sat_insts)
            entry["by_size"].append({
                "size": sz,
                "nvars": nvars,
                "cov": round(cov, 3),
                "med_ms": med_ms,
                "med_conf": med_conf,
            })

        for name in all_names:
            entry = results[name]["families"][fname]
            bs = entry["by_size"]
            entry["cov"] = round(sum(x["cov"] for x in bs) / len(bs), 3)
            pts = [(x["nvars"], x["med_ms"]) for x in bs if x["cov"] >= 0.5]
            entry["slopes"] = local_slopes(pts)

    return {"experiment": NAME, "params": cfg, "results": results}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", type=str, default=None)
    args, unknown = ap.parse_known_args()
    p = None
    if args.params:
        p = json.loads(args.params)
    elif unknown and unknown[0].startswith("{"):
        p = json.loads(unknown[0])
    print(json.dumps(run(p)))
