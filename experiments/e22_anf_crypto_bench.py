import importlib
import json
import math
import os
import random
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

NAME = "e22_anf_crypto_bench"
DESC = "Benchmark a13_anf_gf2 vs a11_flp_lookahead and CDCL on 100% SAT Goldreich P5 PRG and ANF-encoded PRESENT-r3 preimages."
DEFAULTS = {
    "prg_ns": [48, 64, 80, 96, 112, 128],
    "prg_ratio": 1.5,
    "spn_ks": [3, 4, 5, 6, 7],
    "trials": 4,
    "anf_budget_s": 1.0,
    "flp_budget_s": 0.4,
    "cdcl_conf_budget": 400000,
    "seed": 223,
}

SBOX = [0xC, 5, 6, 0xB, 9, 0, 0xA, 0xD, 3, 0xE, 0xF, 8, 4, 7, 1, 2]


def add_and(clauses, out_v, a, b):
    clauses.append([-out_v, a])
    clauses.append([-out_v, b])
    clauses.append([out_v, -a, -b])


def add_xor2(clauses, out_v, a, b, rhs=0):
    if rhs == 0:
        clauses.append([-out_v, a, b])
        clauses.append([out_v, -a, b])
        clauses.append([out_v, a, -b])
        clauses.append([-out_v, -a, -b])
    else:
        clauses.append([out_v, a, b])
        clauses.append([-out_v, -a, b])
        clauses.append([-out_v, a, -b])
        clauses.append([out_v, -a, -b])


def add_xor_chain(clauses, vars_list, rhs, alloc):
    if not vars_list:
        if rhs == 1:
            clauses.append([])
        return
    if len(vars_list) == 1:
        v = vars_list[0]
        clauses.append([v if rhs == 1 else -v])
        return
    if len(vars_list) == 2:
        a, b = vars_list
        if rhs == 0:
            clauses.append([-a, b])
            clauses.append([a, -b])
        else:
            clauses.append([a, b])
            clauses.append([-a, -b])
        return
    cur = vars_list[0]
    for v in vars_list[1:-1]:
        nxt = alloc()
        add_xor2(clauses, nxt, cur, v, 0)
        cur = nxt
    add_xor2(clauses, vars_list[-1], cur, 0, rhs) if False else None
    # Final 2-var XOR: cur ^ last = rhs
    last = vars_list[-1]
    if rhs == 0:
        clauses.append([-cur, last])
        clauses.append([cur, -last])
    else:
        clauses.append([cur, last])
        clauses.append([-cur, -last])


def gen_goldreich_p5(n, ratio, rng):
    x = [rng.randint(0, 1) for _ in range(n)]
    m = int(round(ratio * n))
    clauses = []
    nv = n

    def alloc():
        nonlocal nv
        nv += 1
        return nv

    for _ in range(m):
        idx = rng.sample(range(n), 5)
        a, b, c, d, e = [i + 1 for i in idx]
        z = alloc()
        add_and(clauses, z, d, e)
        y = x[idx[0]] ^ x[idx[1]] ^ x[idx[2]] ^ (x[idx[3]] & x[idx[4]])
        add_xor_chain(clauses, [a, b, c, z], y, alloc)
    return clauses, nv


def compute_sbox_anf():
    # Returns list of 4 ANFs; each ANF is list of bitmasks m in 0..15 with coeff 1
    anfs = []
    for bit in range(4):
        vals = [(SBOX[x] >> bit) & 1 for x in range(16)]
        # Mobius transform over F_2^4
        c = vals[:]
        for i in range(4):
            for mask in range(16):
                if mask & (1 << i):
                    c[mask] ^= c[mask ^ (1 << i)]
        anfs.append([m for m in range(16) if c[m]])
    return anfs


SBOX_ANFS = compute_sbox_anf()


def add_sbox_anf(clauses, inp_vars, out_vars, alloc):
    # inp_vars: [x0, x1, x2, x3], out_vars: [y0, y1, y2, y3]
    mono_var = {}
    for i in range(4):
        mono_var[1 << i] = inp_vars[i]
    # Build needed quadratic and cubic monomials
    needed = set()
    for anf in SBOX_ANFS:
        for m in anf:
            if m > 0:
                needed.add(m)
    # Ensure sub-monomials for degree 3
    for m in list(needed):
        if bin(m).count("1") == 3:
            bits = [i for i in range(4) if m & (1 << i)]
            needed.add((1 << bits[0]) | (1 << bits[1]))
    for deg in (2, 3):
        for m in sorted(needed):
            if bin(m).count("1") == deg:
                bits = [i for i in range(4) if m & (1 << i)]
                if deg == 2:
                    v = alloc()
                    add_and(clauses, v, mono_var[1 << bits[0]], mono_var[1 << bits[1]])
                    mono_var[m] = v
                else:
                    v = alloc()
                    sub = (1 << bits[0]) | (1 << bits[1])
                    add_and(clauses, v, mono_var[sub], mono_var[1 << bits[2]])
                    mono_var[m] = v
    for bit in range(4):
        rhs = 0
        vs = [out_vars[bit]]
        for m in SBOX_ANFS[bit]:
            if m == 0:
                rhs ^= 1
            else:
                vs.append(mono_var[m])
        add_xor_chain(clauses, vs, rhs, alloc)


def present_perm(bits):
    n = len(bits)
    out = [0] * n
    for i in range(n):
        dst = (i // 4) + (i % 4) * (n // 4)
        out[dst] = bits[i]
    return out


def eval_present_r3(pt, key, rounds=3):
    n = len(pt)
    k = n // 4
    st = pt[:]
    for r in range(rounds):
        st = [st[i] ^ key[(i + 3 * r) % n] for i in range(n)]
        nxt = [0] * n
        for j in range(k):
            val = st[4*j] | (st[4*j+1] << 1) | (st[4*j+2] << 2) | (st[4*j+3] << 3)
            sv = SBOX[val]
            for b in range(4):
                nxt[4*j + b] = (sv >> b) & 1
        st = present_perm(nxt) if r < rounds - 1 else nxt
    st = [st[i] ^ key[(i + 3 * rounds) % n] for i in range(n)]
    return st


def gen_present_r3(k, rng, rounds=3):
    n = 4 * k
    pt = [rng.randint(0, 1) for _ in range(n)]
    key = [rng.randint(0, 1) for _ in range(n)]
    ct = eval_present_r3(pt, key, rounds=rounds)
    clauses = []
    nv = n

    def alloc():
        nonlocal nv
        nv += 1
        return nv

    key_vars = list(range(1, n + 1))
    # Round 0 state = pt ^ key
    st_vars = []
    for i in range(n):
        v = alloc()
        if pt[i] == 0:
            clauses.append([-v, key_vars[i]])
            clauses.append([v, -key_vars[i]])
        else:
            clauses.append([v, key_vars[i]])
            clauses.append([-v, -key_vars[i]])
        st_vars.append(v)
    for r in range(rounds):
        sbox_out = [alloc() for _ in range(n)]
        for j in range(k):
            add_sbox_anf(clauses, st_vars[4*j:4*j+4], sbox_out[4*j:4*j+4], alloc)
        if r < rounds - 1:
            perm_out = present_perm(sbox_out)
            nxt_st = []
            for i in range(n):
                v = alloc()
                add_xor2(clauses, v, perm_out[i], key_vars[(i + 3 * (r + 1)) % n], 0)
                nxt_st.append(v)
            st_vars = nxt_st
        else:
            for i in range(n):
                kv = key_vars[(i + 3 * rounds) % n]
                add_xor_chain(clauses, [sbox_out[i], kv], ct[i], alloc)
    return clauses, nv


def verify_model(clauses, model):
    if not model:
        return False
    vals = {}
    for lit in model:
        v = abs(lit)
        s = lit > 0
        if v in vals and vals[v] != s:
            return False
        vals[v] = s
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            if v in vals and vals[v] == (lit > 0):
                ok = True
                break
        if not ok:
            return False
    return True


def run_cdcl(clauses, conf_budget):
    try:
        from pysat.solvers import Solver
        t0 = time.perf_counter()
        with Solver(name="cadical153", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited()
            dt = (time.perf_counter() - t0) * 1000.0
            stats = s.accum_stats()
            confs = stats.get("conflicts", 0)
            if res is True:
                return "sat", s.get_model(), dt, confs
            if res is False:
                return "unsat", None, dt, confs
            return "unknown", None, dt, confs
    except Exception:
        return "unknown", None, 0.0, 0


def fit_exp(xs, ys):
    pts = [(x, math.log(max(y, 1.0))) for x, y in zip(xs, ys) if y is not None]
    if len(pts) < 3:
        return None, None
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return round(float(slope), 4), round(float(r2), 4)


def run_family(name, sizes, gen_fn, solvers, cfg, rng):
    rows = []
    wrong = {k: 0 for k in solvers}
    wrong["cdcl"] = 0
    cdcl_xs, cdcl_confs = [], []
    anf_xs, anf_ms = [], []
    for sz in sizes:
        rec = {"size": sz, "cdcl": {}, "a13_anf_gf2": {}, "a11_flp_lookahead": {}}
        cdcl_t, cdcl_c, cdcl_ok = [], [], 0
        s_t = {k: [] for k in solvers}
        s_ok = {k: 0 for k in solvers}
        for _ in range(cfg["trials"]):
            clauses, nv = gen_fn(sz, rng)
            st, mod, dt, confs = run_cdcl(clauses, cfg["cdcl_conf_budget"])
            if st == "sat":
                if not verify_model(clauses, mod):
                    wrong["cdcl"] += 1
                else:
                    cdcl_ok += 1
                    cdcl_t.append(dt)
                    cdcl_c.append(confs)
            elif st == "unsat":
                wrong["cdcl"] += 1
            for sname, (mod_obj, bud) in solvers.items():
                t0 = time.perf_counter()
                try:
                    st2, m2 = mod_obj.solve(clauses, nv, timeout_s=bud)
                except Exception:
                    st2, m2 = "unknown", None
                dt2 = (time.perf_counter() - t0) * 1000.0
                if st2 == "sat":
                    if not verify_model(clauses, m2):
                        wrong[sname] += 1
                    else:
                        s_ok[sname] += 1
                        s_t[sname].append(dt2)
                elif st2 == "unsat":
                    wrong[sname] += 1
        tr = cfg["trials"]
        c_med_c = float(np.median(cdcl_c)) if cdcl_c else None
        rec["cdcl"] = {
            "cov": round(cdcl_ok / tr, 3),
            "med_ms": round(float(np.median(cdcl_t)), 3) if cdcl_t else None,
            "med_conf": round(c_med_c, 1) if c_med_c is not None else None,
        }
        if cdcl_ok == tr and c_med_c is not None:
            cdcl_xs.append(sz)
            cdcl_confs.append(c_med_c)
        for sname in solvers:
            med_ms = float(np.median(s_t[sname])) if s_t[sname] else None
            rec[sname] = {
                "cov": round(s_ok[sname] / tr, 3),
                "med_ms": round(med_ms, 3) if med_ms is not None else None,
            }
            if sname == "a13_anf_gf2" and s_ok[sname] == tr and med_ms is not None:
                anf_xs.append(sz)
                anf_ms.append(med_ms)
        rows.append(rec)
    cdcl_alpha, cdcl_r2 = fit_exp(cdcl_xs, cdcl_confs)
    anf_alpha, anf_r2 = fit_exp(anf_xs, anf_ms)
    return {
        "family": name,
        "rows": rows,
        "wrong": wrong,
        "cdcl_conf_exp": {"alpha": cdcl_alpha, "r2": cdcl_r2},
        "anf_ms_exp": {"alpha": anf_alpha, "r2": anf_r2},
    }


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    anf_mod = importlib.import_module("algorithms.a13_anf_gf2")
    flp_mod = importlib.import_module("algorithms.a11_flp_lookahead")
    solvers = {
        "a13_anf_gf2": (anf_mod, cfg["anf_budget_s"]),
        "a11_flp_lookahead": (flp_mod, cfg["flp_budget_s"]),
    }
    prg = run_family(
        "goldreich_p5",
        cfg["prg_ns"],
        lambda n, r: gen_goldreich_p5(n, cfg["prg_ratio"], r),
        solvers,
        cfg,
        rng,
    )
    spn = run_family(
        "present_r3_anf",
        cfg["spn_ks"],
        lambda k, r: gen_present_r3(k, r, rounds=3),
        solvers,
        cfg,
        rng,
    )
    total_wrong = sum(prg["wrong"].values()) + sum(spn["wrong"].values())
    out = {
        "experiment": NAME,
        "params": cfg,
        "total_wrong": total_wrong,
        "goldreich_p5": prg,
        "present_r3_anf": spn,
    }
    print(json.dumps(out))


if __name__ == "__main__":
    main()
