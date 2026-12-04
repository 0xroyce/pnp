import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from pysat.solvers import Solver

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from algorithms import a11_flp_lookahead

NAME = "e18_sat_unsat_barrier"
DESC = "Separate SAT vs UNSAT scaling on threshold rand3 (CDCL, a11_flp_lookahead, ProbSAT) alongside structural obstructions (min-degree treewidth, 2-SAT/Horn backdoors)."
DEFAULTS = {
    "sizes": [80, 100, 120, 140, 160, 180],
    "ratio": 4.26,
    "trials": 16,
    "flp_budget_s": 1.5,
    "probsat_budget_s": 0.4,
    "seed": 157,
}


def gen_rand3(n, ratio, rng):
    m = int(round(n * ratio))
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])
    return clauses


def verify_model(clauses, model):
    if not model:
        return False
    val = {}
    for lit in model:
        v = abs(lit)
        if v in val:
            return False
        val[v] = lit > 0
    for c in clauses:
        if not any(val.get(abs(l), False) == (l > 0) for l in c):
            return False
    return True


def cdcl_solve(clauses):
    t0 = time.perf_counter()
    try:
        with Solver(name="glucose4", bootstrap_with=clauses) as s:
            sat = s.solve()
            stats = s.accum_stats()
            dt = (time.perf_counter() - t0) * 1000.0
            return ("sat" if sat else "unsat"), int(stats.get("conflicts", 0)), dt
    except Exception:
        return "unknown", -1, (time.perf_counter() - t0) * 1000.0


def probsat_solve(clauses, nvars, rng, budget_s=0.4, cb=2.3, eps=0.01):
    t0 = time.perf_counter()
    m = len(clauses)
    pos_occ = [[] for _ in range(nvars + 1)]
    neg_occ = [[] for _ in range(nvars + 1)]
    for ci, c in enumerate(clauses):
        for l in c:
            if l > 0:
                pos_occ[l].append(ci)
            else:
                neg_occ[-l].append(ci)
    assign = [False] + [rng.random() < 0.5 for _ in range(nvars)]
    sat_cnt = [0] * m
    unsat = []
    unsat_pos = [-1] * m
    for ci, c in enumerate(clauses):
        sc = 0
        for l in c:
            if (l > 0 and assign[l]) or (l < 0 and not assign[-l]):
                sc += 1
        sat_cnt[ci] = sc
        if sc == 0:
            unsat_pos[ci] = len(unsat)
            unsat.append(ci)

    flips = 0
    while unsat:
        if (flips & 1023) == 0 and (time.perf_counter() - t0) >= budget_s:
            return "unknown", flips, (time.perf_counter() - t0) * 1000.0
        ci = unsat[rng.randrange(len(unsat))]
        c = clauses[ci]
        best_free = 0
        ws = []
        vs = []
        wsum = 0.0
        for l in c:
            v = abs(l)
            occ = pos_occ[v] if assign[v] else neg_occ[v]
            brk = 0
            for oci in occ:
                if sat_cnt[oci] == 1:
                    brk += 1
            if brk == 0:
                best_free = v
                break
            w = (eps + brk) ** (-cb)
            vs.append(v)
            ws.append(w)
            wsum += w
        if best_free:
            v = best_free
        else:
            r = rng.random() * wsum
            acc = 0.0
            v = vs[-1]
            for vi, wi in zip(vs, ws):
                acc += wi
                if acc >= r:
                    v = vi
                    break
        old = assign[v]
        assign[v] = not old
        flips += 1
        dec_list = pos_occ[v] if old else neg_occ[v]
        inc_list = neg_occ[v] if old else pos_occ[v]
        for oci in dec_list:
            sc = sat_cnt[oci] - 1
            sat_cnt[oci] = sc
            if sc == 0:
                unsat_pos[oci] = len(unsat)
                unsat.append(oci)
        for oci in inc_list:
            sc = sat_cnt[oci] + 1
            sat_cnt[oci] = sc
            if sc == 1:
                idx = unsat_pos[oci]
                last = unsat.pop()
                if idx < len(unsat):
                    unsat[idx] = last
                    unsat_pos[last] = idx
                unsat_pos[oci] = -1
    model = [v if assign[v] else -v for v in range(1, nvars + 1)]
    dt = (time.perf_counter() - t0) * 1000.0
    if verify_model(clauses, model):
        return "sat", flips, dt
    return "wrong", flips, dt


def mindeg_treewidth(clauses, nvars):
    adj = [0] * nvars
    for c in clauses:
        vs = [abs(l) - 1 for l in c]
        for i in range(len(vs)):
            u = vs[i]
            for j in range(i + 1, len(vs)):
                w = vs[j]
                adj[u] |= 1 << w
                adj[w] |= 1 << u
    alive = [True] * nvars
    tw = 0
    for _ in range(nvars):
        best_v = -1
        best_d = nvars + 1
        for v in range(nvars):
            if alive[v]:
                d = adj[v].bit_count()
                if d < best_d:
                    best_d = d
                    best_v = v
        if best_d > tw:
            tw = best_d
        alive[best_v] = False
        nb = adj[best_v]
        adj[best_v] = 0
        mask_rm = ~(1 << best_v)
        x = nb
        while x:
            lsb = x & -x
            u = lsb.bit_length() - 1
            x ^= lsb
            adj[u] = (adj[u] | nb) & mask_rm & ~(1 << u)
    return tw


def greedy_backdoors(clauses, nvars):
    # 2-SAT strong backdoor: remove vars until every clause has len <= 2
    rem_len = [len(c) for c in clauses]
    var_cls = [[] for _ in range(nvars + 1)]
    for ci, c in enumerate(clauses):
        for l in c:
            var_cls[abs(l)].append(ci)
    used = [False] * (nvars + 1)
    b2 = 0
    while True:
        deg = [0] * (nvars + 1)
        best_v = 0
        best_d = 0
        for ci, rl in enumerate(rem_len):
            if rl >= 3:
                for l in clauses[ci]:
                    v = abs(l)
                    if not used[v]:
                        deg[v] += 1
                        if deg[v] > best_d:
                            best_d = deg[v]
                            best_v = v
        if best_d == 0:
            break
        used[best_v] = True
        b2 += 1
        for ci in var_cls[best_v]:
            rem_len[ci] -= 1

    # Horn strong backdoor: remove vars until every clause has <= 1 positive lit
    pos_cnt = [sum(1 for l in c if l > 0) for c in clauses]
    pos_cls = [[] for _ in range(nvars + 1)]
    for ci, c in enumerate(clauses):
        for l in c:
            if l > 0:
                pos_cls[l].append(ci)
    used_h = [False] * (nvars + 1)
    bh = 0
    while True:
        deg = [0] * (nvars + 1)
        best_v = 0
        best_d = 0
        for ci, pc in enumerate(pos_cnt):
            if pc >= 2:
                for l in clauses[ci]:
                    if l > 0 and not used_h[l]:
                        deg[l] += 1
                        if deg[l] > best_d:
                            best_d = deg[l]
                            best_v = l
        if best_d == 0:
            break
        used_h[best_v] = True
        bh += 1
        for ci in pos_cls[best_v]:
            pos_cnt[ci] -= 1
    return b2, bh


def exp_fit(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 2:
        return {"alpha": None, "r2": None}
    x = np.array([p[0] for p in pts], dtype=float)
    ly = np.log(np.array([p[1] for p in pts], dtype=float))
    slope, intercept = np.polyfit(x, ly, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {"alpha": round(float(slope), 5), "r2": round(float(r2), 4)}


def med(vals):
    return round(float(np.median(vals)), 3) if vals else None


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])

    rows = []
    wrong_flp = 0
    wrong_ps = 0
    for n in cfg["sizes"]:
        cdcl_sat_c, cdcl_unsat_c = [], []
        flp_sat_ms, flp_unsat_ms = [], []
        flp_sat_cov, flp_unsat_cov = [0, 0], [0, 0]
        ps_sat_ms, ps_sat_flips = [], []
        ps_sat_cov = [0, 0]
        tw_fracs, b2_fracs, bh_fracs = [], [], []

        for _ in range(cfg["trials"]):
            clauses = gen_rand3(n, cfg["ratio"], rng)
            tw = mindeg_treewidth(clauses, n)
            b2, bh = greedy_backdoors(clauses, n)
            tw_fracs.append(tw / n)
            b2_fracs.append(b2 / n)
            bh_fracs.append(bh / n)

            truth, confs, _ = cdcl_solve(clauses)
            if truth == "sat":
                cdcl_sat_c.append(confs)
                flp_sat_cov[1] += 1
                ps_sat_cov[1] += 1
            elif truth == "unsat":
                cdcl_unsat_c.append(confs)
                flp_unsat_cov[1] += 1

            t0 = time.perf_counter()
            try:
                ver, model = a11_flp_lookahead.solve(clauses, n, timeout_s=cfg["flp_budget_s"])
            except Exception:
                ver, model = "unknown", None
            dt = (time.perf_counter() - t0) * 1000.0
            if ver == "sat":
                if truth == "unsat" or not verify_model(clauses, model):
                    wrong_flp += 1
                else:
                    flp_sat_cov[0] += 1
                    flp_sat_ms.append(dt)
            elif ver == "unsat":
                if truth == "sat":
                    wrong_flp += 1
                else:
                    flp_unsat_cov[0] += 1
                    flp_unsat_ms.append(dt)

            if truth == "sat":
                pver, pflips, pdt = probsat_solve(clauses, n, rng, budget_s=cfg["probsat_budget_s"])
                if pver == "wrong":
                    wrong_ps += 1
                elif pver == "sat":
                    ps_sat_cov[0] += 1
                    ps_sat_ms.append(pdt)
                    ps_sat_flips.append(pflips)

        rows.append({
            "n": n,
            "n_sat": flp_sat_cov[1],
            "n_unsat": flp_unsat_cov[1],
            "cdcl_sat_p50_conf": med(cdcl_sat_c),
            "cdcl_unsat_p50_conf": med(cdcl_unsat_c),
            "flp_sat_cov": round(flp_sat_cov[0] / max(1, flp_sat_cov[1]), 3),
            "flp_sat_p50_ms": med(flp_sat_ms),
            "flp_unsat_cov": round(flp_unsat_cov[0] / max(1, flp_unsat_cov[1]), 3),
            "flp_unsat_p50_ms": med(flp_unsat_ms),
            "probsat_sat_cov": round(ps_sat_cov[0] / max(1, ps_sat_cov[1]), 3),
            "probsat_sat_p50_ms": med(ps_sat_ms),
            "probsat_sat_p50_flips": med(ps_sat_flips),
            "tw_frac_p50": med(tw_fracs),
            "b2sat_frac_p50": med(b2_fracs),
            "bhorn_frac_p50": med(bh_fracs),
        })

    ns = [r["n"] for r in rows]
    fits = {
        "cdcl_sat_conf": exp_fit(ns, [r["cdcl_sat_p50_conf"] for r in rows]),
        "cdcl_unsat_conf": exp_fit(ns, [r["cdcl_unsat_p50_conf"] for r in rows]),
        "flp_sat_ms": exp_fit(ns, [r["flp_sat_p50_ms"] for r in rows]),
        "flp_unsat_ms": exp_fit(ns, [r["flp_unsat_p50_ms"] for r in rows]),
        "probsat_sat_ms": exp_fit(ns, [r["probsat_sat_p50_ms"] for r in rows]),
        "probsat_sat_flips": exp_fit(ns, [r["probsat_sat_p50_flips"] for r in rows]),
    }
    out = {
        "experiment": NAME,
        "params": cfg,
        "wrong_flp": wrong_flp,
        "wrong_probsat": wrong_ps,
        "rows": rows,
        "exp_fits": fits,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
