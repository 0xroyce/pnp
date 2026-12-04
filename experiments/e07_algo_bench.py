#!/usr/bin/env python3
"""E07 — Benchmark algorithms, not just solvers.

Every module in `algorithms/` is loaded and run against a fixed three-family suite:
  1. `rand3`:    random 3-SAT at finite-size threshold r_c(n) (mixed SAT/UNSAT)
  2. `php_perm`: Pigeonhole PHP(m+1,m) with randomly permuted variables, literal
                 polarities, and clause order (defeats index/syntax pattern-matching;
                 exponential for resolution, polynomial for counting/Cutting-Planes)
  3. `xor3`:     random 3-XOR equations encoded in 3-CNF, permuted (mixed SAT/UNSAT;
                 hard for resolution & local search, polynomial for F_2 elimination)

Per-family metrics:
  - accuracy & sound: 1.0 accuracy (zero wrong verdicts) required for soundness
  - coverage: decided / total (a budget timeout returns "unknown", not wrong)
  - local_slope & slope_drift across uncensored sizes (where coverage >= 0.5)

To add a candidate: drop a file in algorithms/ exporting NAME and
solve(clauses, nvars, timeout_s) -> ("sat"|"unsat"|"unknown", model_or_None).

Usage: python e07_algo_bench.py '{"trials": 6, "budget_s": 1.5}'
"""
import importlib.util
import json
import pathlib
import random
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from core.sat import solve_clauses

NAME = "e07_algo_bench"
DESC = ("Benchmark every solver in algorithms/ on threshold rand3, variable-permuted PHP, "
        "and 3-XOR-CNF. Reports soundness, coverage, and local exponent drift.")
DEFAULTS = {
    "families": ["rand3", "php_perm", "xor3"],
    "sizes": [20, 28, 36, 44, 52],
    "php": [3, 4, 5, 6, 7],
    "xor_sizes": [20, 32, 44, 56, 68],
    "trials": 4,
    "budget_s": 0.5,
    "seed": 11,
}

ROOT = pathlib.Path(__file__).resolve().parent.parent
ALG_DIR = ROOT / "algorithms"


def load_algorithms(only=None):
    out = []
    for p in sorted(ALG_DIR.glob("*.py")):
        if p.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location("alg_" + p.stem, p)
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as exc:
            if not only or p.stem in only:
                out.append({"name": p.stem, "stem": p.stem, "solve": None, "error": str(exc)})
            continue
        if hasattr(mod, "solve"):
            name = getattr(mod, "NAME", p.stem)
            if only and name not in only and p.stem not in only:
                continue
            out.append({"name": name, "stem": p.stem, "solve": mod.solve})
    return out


def scramble_cnf(clauses, nvars, rng):
    """Randomly permute variable IDs, flip literal polarities, and shuffle clauses."""
    perm = list(range(1, nvars + 1))
    rng.shuffle(perm)
    signs = [1 if rng.random() < 0.5 else -1 for _ in range(nvars)]

    def map_lit(lit):
        v = abs(lit)
        nv = perm[v - 1]
        s = signs[v - 1] * (1 if lit > 0 else -1)
        return nv if s > 0 else -nv

    out = [[map_lit(l) for l in cl] for cl in clauses]
    for cl in out:
        rng.shuffle(cl)
    rng.shuffle(out)
    return out


def gen_rand3(n, rng):
    r = 4.267 + 2.0 * (n ** (-2 / 3))
    m = max(1, round(r * n))
    return [[int(v) if rng.random() < 0.5 else -int(v)
             for v in rng.sample(range(1, n + 1), 3)] for _ in range(m)]


def gen_php_perm(m, rng):
    nvars = (m + 1) * m

    def v(p, h):
        return p * m + h + 1

    cl = [[v(p, h) for h in range(m)] for p in range(m + 1)]
    for h in range(m):
        for p in range(m + 1):
            for q in range(p + 1, m + 1):
                cl.append([-v(p, h), -v(q, h)])
    return scramble_cnf(cl, nvars, rng)


def gen_xor3(n, rng):
    """n random 3-XOR equations on n variables, encoded as 4n 3-CNF clauses and scrambled."""
    cl = []
    for _ in range(n):
        a, b, c = rng.sample(range(1, n + 1), 3)
        rhs = rng.randrange(2)  # a ^ b ^ c = rhs
        # Forbidden assignments have parity != rhs: clause negates those literals
        for sa in (0, 1):
            for sb in (0, 1):
                for sc in (0, 1):
                    if (sa ^ sb ^ sc) != rhs:
                        cl.append([
                            -a if sa else a,
                            -b if sb else b,
                            -c if sc else c,
                        ])
    return scramble_cnf(cl, n, rng)


def verify_model(clauses, nvars, model):
    if not isinstance(model, (list, tuple)):
        return False
    val = {}
    for lit in model:
        if not isinstance(lit, int) or lit == 0:
            return False
        v = abs(lit)
        sign = lit > 0
        if v in val and val[v] != sign:
            return False
        val[v] = sign
    for cl in clauses:
        if not any(val.get(abs(l), False) == (l > 0) for l in cl):
            return False
    return True


def main(params):
    p = {**DEFAULTS, **params}
    rng = random.Random(p["seed"])
    fams = p.get("families") or DEFAULTS["families"]

    suite = []  # (family, size_key, nvars, clauses, sat)
    if "rand3" in fams:
        for n in p["sizes"]:
            for _ in range(p["trials"]):
                cl = gen_rand3(n, rng)
                sat, _ = solve_clauses(cl, nvars=n)
                suite.append(("rand3", n, n, cl, bool(sat)))
    if "php_perm" in fams or "php" in fams:
        fam_label = "php_perm" if "php_perm" in fams else "php"
        for m in p["php"]:
            nv = (m + 1) * m
            for _ in range(p["trials"]):
                cl = gen_php_perm(m, rng)
                suite.append((fam_label, nv, nv, cl, False))
    if "xor3" in fams:
        for n in p["xor_sizes"]:
            for _ in range(p["trials"]):
                cl = gen_xor3(n, rng)
                sat, _ = solve_clauses(cl, nvars=n)
                suite.append(("xor3", n, n, cl, bool(sat)))

    report = []
    for alg in load_algorithms(only=p.get("only")):
        if alg["solve"] is None:
            report.append({"algorithm": alg["name"], "stem": alg["stem"],
                           "sound": False, "error": alg.get("error")})
            continue
        fam_rows = {}
        for fam, nv_key, nv, cl, sat in suite:
            cl_copy = [list(c) for c in cl]
            t0 = time.perf_counter()
            try:
                status, model = alg["solve"](cl_copy, nv, timeout_s=p["budget_s"],
                                             seed=p["seed"])
            except Exception:
                status, model = "unknown", None
            ms = (time.perf_counter() - t0) * 1e3
            correct = None
            if status in ("sat", "unsat"):
                if status == "sat":
                    correct = bool(sat) and verify_model(cl, nv, model)
                else:
                    correct = (not sat)
            elif status != "unknown":
                # Invalid status string counts as wrong
                status = "invalid"
                correct = False
            fam_rows.setdefault(fam, []).append((nv_key, ms, status, correct))

        fam_report = {}
        total_wrong = 0
        for fam, rows in fam_rows.items():
            decided = [r for r in rows if r[2] != "unknown"]
            wrong = sum(1 for r in decided if not r[3])
            total_wrong += wrong
            acc = (sum(1 for r in decided if r[3]) / len(decided)) if decided else None
            pts = []
            for label in sorted({r[0] for r in rows}):
                at_sz = [r for r in rows if r[0] == label]
                dec_times = [r[1] for r in at_sz if r[2] != "unknown" and r[3]]
                # Only use sizes with >= 50% valid coverage so timeouts don't bias slopes
                if len(dec_times) >= max(1, len(at_sz) / 2):
                    pts.append((label, max(statistics.median(dec_times), 0.01)))
            slopes = [
                (pts[i][0], pts[i + 1][0],
                 round(float(np.log(pts[i + 1][1] / pts[i][1])
                             / np.log(pts[i + 1][0] / pts[i][0])), 2))
                for i in range(len(pts) - 1)
                if pts[i][0] != pts[i + 1][0]
            ]
            fam_report[fam] = {
                "coverage": round(len(decided) / len(rows), 3),
                "accuracy": None if acc is None else round(acc, 3),
                "wrong": wrong,
                "median_ms_by_nvars": {str(k): round(v, 2) for k, v in pts},
                "local_slope": [{"from": a, "to": b, "s": s} for a, b, s in slopes],
                "slope_drift": round(slopes[-1][2] - slopes[0][2], 2) if len(slopes) > 1 else None,
            }
        report.append({
            "algorithm": alg["name"],
            "stem": alg["stem"],
            "sound": total_wrong == 0,
            "total_wrong": total_wrong,
            "families": fam_report,
        })

    return {
        "params": p,
        "suite": {"instances": len(suite), "families": sorted({s[0] for s in suite})},
        "algorithms": report,
        "summary": {
            "read": ("sound == True is mandatory (zero wrong verdicts); "
                     "high coverage on php_perm or xor3 with flat local_slope beats resolution"),
        },
    }


if __name__ == "__main__":
    params = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    print(json.dumps(main(params)))
