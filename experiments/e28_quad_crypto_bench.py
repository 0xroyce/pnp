import importlib
import json
import math
import random
import sys
import time
from pathlib import Path
import numpy as np
from pysat.solvers import Solver

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NAME = "e28_quad_crypto_bench"
DESC = "Benchmark quadratic-guided GF(2) solver (algo) vs a13_anf_gf2 and CDCL on 100% SAT Goldreich P5 PRG (ratios 1.5, 2.0) and ANF-encoded PRESENT-r3 preimages."
DEFAULTS = {
    "algo": "a20_quad_gf2_dpll",
    "prg_ns": [36, 48, 60, 72, 84, 96],
    "prg_ratios": [1.5, 2.0],
    "spn_ks": [3, 4, 5, 6],
    "trials": 4,
    "algo_budget_s": 1.0,
    "a13_budget_s": 0.6,
    "cdcl_conf_budget": 250000,
    "seed": 313,
}

PRESENT_SBOX = [0xC, 5, 6, 0xB, 9, 0, 0xA, 0xD, 3, 0xE, 0xF, 8, 4, 7, 1, 2]


def verify_model(clauses, model):
    if not isinstance(model, (list, tuple)):
        return False
    mset = set()
    for lit in model:
        v = int(lit)
        if v == 0 or -v in mset:
            return False
        mset.add(v)
    for cl in clauses:
        if not any(l in mset for l in cl):
            return False
    return True


def add_and_gate(clauses, out_v, a, b):
    clauses.append([-out_v, a])
    clauses.append([-out_v, b])
    clauses.append([out_v, -a, -b])


def add_xor_chain(clauses, lits, rhs, next_var_ref):
    cur = list(lits)
    r = int(rhs) & 1
    while len(cur) > 4:
        t = next_var_ref[0]
        next_var_ref[0] += 1
        sub = cur[:3] + [t]
        for mask in range(16):
            if (bin(mask).count("1") & 1) != 0:
                clauses.append([(-sub[i] if (mask >> i) & 1 else sub[i]) for i in range(4)])
        cur = [t] + cur[3:]
    k = len(cur)
    if k == 0:
        if r == 1:
            clauses.append([])
        return
    for mask in range(1 << k):
        if (bin(mask).count("1") & 1) != r:
            clauses.append([(-cur[i] if (mask >> i) & 1 else cur[i]) for i in range(k)])


def build_goldreich_p5(n, ratio, rng):
    m = max(1, int(round(n * ratio)))
    x = [rng.randint(0, 1) for _ in range(n)]
    clauses = []
    nv = [n + 1]
    for _ in range(m):
        idx = rng.sample(range(n), 5)
        a, b, c, d, e = [i + 1 for i in idx]
        w_val = x[idx[3]] & x[idx[4]]
        y_val = x[idx[0]] ^ x[idx[1]] ^ x[idx[2]] ^ w_val
        w = nv[0]
        nv[0] += 1
        add_and_gate(clauses, w, d, e)
        add_xor_chain(clauses, [a, b, c, w], y_val, nv)
    return clauses, nv[0] - 1


def sbox_anf_masks():
    out_masks = []
    for bit in range(4):
        truth = [(PRESENT_SBOX[v] >> bit) & 1 for v in range(16)]
        anf = list(truth)
        for b in range(4):
            for mask in range(16):
                if mask & (1 << b):
                    anf[mask] ^= anf[mask ^ (1 << b)]
        out_masks.append([mask for mask in range(16) if anf[mask]])
    return out_masks


SBOX_ANF = sbox_anf_masks()


def eval_present_r3(key_bits, k, rconsts):
    nb = 4 * k
    state = [0] * nb
    for r in range(3):
        state = [state[i] ^ key_bits[i] ^ rconsts[r][i] for i in range(nb)]
        nxt = [0] * nb
        for nib in range(k):
            v = 0
            for b in range(4):
                v |= (state[4 * nib + b] << b)
            sv = PRESENT_SBOX[v]
            for b in range(4):
                nxt[4 * nib + b] = (sv >> b) & 1
        if r < 2:
            perm = [0] * nb
            for i in range(nb):
                pi = (i * k) % (nb - 1) if i < nb - 1 else nb - 1
                perm[pi] = nxt[i]
            state = perm
        else:
            state = nxt
    return state


def build_present_r3_anf(k, rng):
    nb = 4 * k
    key_bits = [rng.randint(0, 1) for _ in range(nb)]
    rconsts = [[rng.randint(0, 1) for _ in range(nb)] for _ in range(3)]
    target = eval_present_r3(key_bits, k, rconsts)
    clauses = []
    nv = [nb + 1]
    key_vars = list(range(1, nb + 1))
    state_vars = None
    for r in range(3):
        in_vars = []
        for i in range(nb):
            v = nv[0]
            nv[0] += 1
            if state_vars is None:
                add_xor_chain(clauses, [v, key_vars[i]], rconsts[r][i], nv)
            else:
                add_xor_chain(clauses, [v, state_vars[i], key_vars[i]], rconsts[r][i], nv)
            in_vars.append(v)
        out_vars = []
        for nib in range(k):
            xv = in_vars[4 * nib : 4 * nib + 4]
            mono = {}
            def get_mono(mask):
                if mask in mono:
                    return mono[mask]
                lsb = mask & -mask
                bit = lsb.bit_length() - 1
                rest = mask ^ lsb
                if rest == 0:
                    mono[mask] = xv[bit]
                    return xv[bit]
                other = get_mono(rest)
                mv = nv[0]
                nv[0] += 1
                add_and_gate(clauses, mv, xv[bit], other)
                mono[mask] = mv
                return mv
            for b in range(4):
                ov = nv[0]
                nv[0] += 1
                lits = [ov]
                rhs = 0
                for mask in SBOX_ANF[b]:
                    if mask == 0:
                        rhs ^= 1
                    else:
                        lits.append(get_mono(mask))
                add_xor_chain(clauses, lits, rhs, nv)
                out_vars.append(ov)
        if r < 2:
            perm = [0] * nb
            for i in range(nb):
                pi = (i * k) % (nb - 1) if i < nb - 1 else nb - 1
                perm[pi] = out_vars[i]
            state_vars = perm
        else:
            for i in range(nb):
                clauses.append([out_vars[i] if target[i] else -out_vars[i]])
    return clauses, nv[0] - 1


def run_algo(mod, clauses, nvars, budget_s):
    t0 = time.perf_counter()
    try:
        status, model = mod.solve(clauses, nvars, timeout_s=budget_s)
    except Exception:
        return "error", (time.perf_counter() - t0) * 1000.0, False
    dt = (time.perf_counter() - t0) * 1000.0
    if status == "sat":
        ok = verify_model(clauses, model)
        return "sat", dt, ok
    if status == "unsat":
        return "unsat", dt, False
    return "unknown", dt, True


def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            s.conf_budget(int(conf_budget))
            res = s.solve_limited(expect_interrupt=True)
            dt = (time.perf_counter() - t0) * 1000.0
            confs = s.accum_stats().get("conflicts", 0)
            if res is True:
                ok = verify_model(clauses, s.get_model())
                return "sat", dt, confs, ok
            if res is False:
                return "unsat", dt, confs, False
            return "unknown", dt, confs, True
    except Exception:
        return "error", (time.perf_counter() - t0) * 1000.0, 0, False


def fit_exp(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 3:
        return None
    ax = np.array([p[0] for p in pts], dtype=float)
    ly = np.log(np.array([p[1] for p in pts], dtype=float))
    slope, intercept = np.polyfit(ax, ly, 1)
    pred = slope * ax + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {"alpha": round(float(slope), 4), "r2": round(float(r2), 4), "n_pts": len(pts)}


def bench_family(instances_by_size, algo_mod, a13_mod, cfg):
    rows = []
    wrong = {"algo": 0, "a13": 0, "cdcl": 0}
    for sz, insts in instances_by_size:
        a_times, a13_times, c_times, c_confs = [], [], [], []
        a_cov = a13_cov = c_cov = 0
        for clauses, nvars in insts:
            st, dt, ok = run_algo(algo_mod, clauses, nvars, cfg["algo_budget_s"])
            if not ok:
                wrong["algo"] += 1
            if st == "sat" and ok:
                a_cov += 1
                a_times.append(dt)
            st2, dt2, ok2 = run_algo(a13_mod, clauses, nvars, cfg["a13_budget_s"])
            if not ok2:
                wrong["a13"] += 1
            if st2 == "sat" and ok2:
                a13_cov += 1
                a13_times.append(dt2)
            st3, dt3, cf3, ok3 = run_cdcl(clauses, cfg["cdcl_conf_budget"])
            if not ok3:
                wrong["cdcl"] += 1
            if st3 == "sat" and ok3:
                c_cov += 1
                c_times.append(dt3)
                c_confs.append(cf3)
        nt = len(insts)
        rows.append({
            "size": sz,
            "algo_cov": round(a_cov / nt, 3),
            "algo_med_ms": round(float(np.median(a_times)), 3) if a_times else None,
            "a13_cov": round(a13_cov / nt, 3),
            "a13_med_ms": round(float(np.median(a13_times)), 3) if a13_times else None,
            "cdcl_cov": round(c_cov / nt, 3),
            "cdcl_med_ms": round(float(np.median(c_times)), 3) if c_times else None,
            "cdcl_med_conf": round(float(np.median(c_confs)), 1) if c_confs else None,
        })
    xs = [r["size"] for r in rows]
    cdcl_fit = fit_exp(xs, [r["cdcl_med_conf"] if r["cdcl_cov"] >= 0.5 else None for r in rows])
    algo_fit = fit_exp(xs, [r["algo_med_ms"] if r["algo_cov"] >= 0.5 else None for r in rows])
    return {"rows": rows, "wrong": wrong, "cdcl_conf_exp": cdcl_fit, "algo_ms_exp": algo_fit}


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    algo_mod = importlib.import_module(f"algorithms.{cfg['algo']}")
    a13_mod = importlib.import_module("algorithms.a13_anf_gf2")

    results = {"name": NAME, "algo": cfg["algo"], "families": {}}
    total_wrong = 0

    for ratio in cfg["prg_ratios"]:
        key = f"goldreich_p5_r{str(ratio).replace('.', '')}"
        insts_by_sz = []
        for n in cfg["prg_ns"]:
            insts = [build_goldreich_p5(n, ratio, rng) for _ in range(cfg["trials"])]
            insts_by_sz.append((n, insts))
        res = bench_family(insts_by_sz, algo_mod, a13_mod, cfg)
        total_wrong += sum(res["wrong"].values())
        results["families"][key] = res

    spn_by_sz = []
    for k in cfg["spn_ks"]:
        insts = [build_present_r3_anf(k, rng) for _ in range(cfg["trials"])]
        spn_by_sz.append((4 * k, insts))
    res_spn = bench_family(spn_by_sz, algo_mod, a13_mod, cfg)
    total_wrong += sum(res_spn["wrong"].values())
    results["families"]["present_r3_anf"] = res_spn
    results["total_wrong"] = total_wrong
    print(json.dumps(results))


if __name__ == "__main__":
    main()
