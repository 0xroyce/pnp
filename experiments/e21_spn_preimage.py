import json, math, os, random, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from pysat.solvers import Solver
from algorithms import a11_flp_lookahead

NAME = "e21_spn_preimage"
DESC = "Benchmark CDCL, a11_flp_lookahead (GF(2)+Hall+FLP), and ProbSAT on 100% SAT reduced-round PRESENT-like SPN key recovery vs affine linear SPN control, with min-degree treewidth."
DEFAULTS = {
    "ks": [3, 4, 5, 6],
    "modes": ["linear_r3", "present_r2", "present_r3"],
    "trials": 5,
    "flp_budget_s": 0.5,
    "probsat_budget_s": 0.1,
    "cdcl_conf_budget": 500000,
    "seed": 197,
}

PRESENT_SBOX = [0xC, 0x5, 0x6, 0xB, 0x9, 0x0, 0xA, 0xD, 0x3, 0xE, 0xF, 0x8, 0x4, 0x7, 0x1, 0x2]

def lin_sbox_val(x):
    x0, x1, x2, x3 = x & 1, (x >> 1) & 1, (x >> 2) & 1, (x >> 3) & 1
    y0 = x0 ^ x1
    y1 = x1 ^ x2
    y2 = x2 ^ x3
    y3 = x0 ^ x2 ^ x3
    return y0 | (y1 << 1) | (y2 << 2) | (y3 << 3)

def add_xor2_eq(clauses, a, b, out):
    # out = a ^ b
    clauses.append([a, b, -out])
    clauses.append([a, -b, out])
    clauses.append([-a, b, out])
    clauses.append([-a, -b, -out])

def add_xor3_eq(clauses, a, b, c, out):
    # out = a ^ b ^ c
    for va in (0, 1):
        for vb in (0, 1):
            for vc in (0, 1):
                vo = va ^ vb ^ vc
                la = -a if va else a
                lb = -b if vb else b
                lc = -c if vc else c
                lo = out if vo else -out
                clauses.append([la, lb, lc, lo])

def add_sbox_present(clauses, u, v):
    for b in range(4):
        for x in range(16):
            val = (PRESENT_SBOX[x] >> b) & 1
            cl = [(-u[j] if ((x >> j) & 1) else u[j]) for j in range(4)]
            cl.append(v[b] if val else -v[b])
            clauses.append(cl)

def add_sbox_linear(clauses, u, v):
    add_xor2_eq(clauses, u[0], u[1], v[0])
    add_xor2_eq(clauses, u[1], u[2], v[1])
    add_xor2_eq(clauses, u[2], u[3], v[2])
    add_xor3_eq(clauses, u[0], u[2], u[3], v[3])

def perm_bits(bits, k):
    n = 4 * k
    out = [0] * n
    for i in range(n):
        dst = (i % 4) * k + (i // 4)
        out[dst] = bits[i]
    return out

def eval_spn(pt, key, k, rounds, nonlinear):
    n = 4 * k
    state = list(pt)
    for r in range(rounds):
        rk = [key[(i + 3 * r) % n] for i in range(n)]
        u = [state[i] ^ rk[i] for i in range(n)]
        v = [0] * n
        for j in range(k):
            nib = u[4*j] | (u[4*j+1] << 1) | (u[4*j+2] << 2) | (u[4*j+3] << 3)
            sv = PRESENT_SBOX[nib] if nonlinear else lin_sbox_val(nib)
            for b in range(4):
                v[4*j + b] = (sv >> b) & 1
        state = perm_bits(v, k)
    rk_f = [key[(i + 3 * rounds) % n] for i in range(n)]
    return [state[i] ^ rk_f[i] for i in range(n)]

def build_spn_cnf(k, rounds, nonlinear, rng):
    n = 4 * k
    pt = [rng.randint(0, 1) for _ in range(n)]
    key = [rng.randint(0, 1) for _ in range(n)]
    ct = eval_spn(pt, key, k, rounds, nonlinear)
    clauses = []
    nxt = n + 1
    kvars = list(range(1, n + 1))
    # Round 0 state is fixed plaintext pt
    state_vars = None
    for r in range(rounds):
        rk = [kvars[(i + 3 * r) % n] for i in range(n)]
        u_vars = list(range(nxt, nxt + n))
        nxt += n
        if r == 0:
            for i in range(n):
                # u = pt[i] ^ rk[i]
                if pt[i] == 0:
                    clauses.append([-u_vars[i], rk[i]])
                    clauses.append([u_vars[i], -rk[i]])
                else:
                    clauses.append([u_vars[i], rk[i]])
                    clauses.append([-u_vars[i], -rk[i]])
        else:
            for i in range(n):
                add_xor2_eq(clauses, state_vars[i], rk[i], u_vars[i])
        v_vars = list(range(nxt, nxt + n))
        nxt += n
        for j in range(k):
            uj = u_vars[4*j:4*j+4]
            vj = v_vars[4*j:4*j+4]
            if nonlinear:
                add_sbox_present(clauses, uj, vj)
            else:
                add_sbox_linear(clauses, uj, vj)
        state_vars = perm_bits(v_vars, k)
    # Final key whitening: state_vars[i] ^ rk_f[i] == ct[i]
    rk_f = [kvars[(i + 3 * rounds) % n] for i in range(n)]
    for i in range(n):
        a, b = state_vars[i], rk_f[i]
        if ct[i] == 0:
            clauses.append([-a, b])
            clauses.append([a, -b])
        else:
            clauses.append([a, b])
            clauses.append([-a, -b])
    return clauses, nxt - 1

def check_model(clauses, model):
    if not model:
        return False
    assign = {}
    for lit in model:
        assign[abs(lit)] = (lit > 0)
    for cl in clauses:
        ok = False
        for lit in cl:
            v = assign.get(abs(lit))
            if v is not None and ((lit > 0 and v) or (lit < 0 and not v)):
                ok = True
                break
        if not ok:
            return False
    return True

def min_degree_tw(clauses, nvars):
    adj = [set() for _ in range(nvars + 1)]
    for cl in clauses:
        vs = [abs(l) for l in cl]
        for i in range(len(vs)):
            vi = vs[i]
            for j in range(i + 1, len(vs)):
                vj = vs[j]
                if vi != vj:
                    adj[vi].add(vj)
                    adj[vj].add(vi)
    active = set(range(1, nvars + 1))
    tw = 0
    while active:
        u = min(active, key=lambda x: len(adj[x]))
        nbrs = list(adj[u])
        if len(nbrs) > tw:
            tw = len(nbrs)
        active.remove(u)
        for v in nbrs:
            adj[v].discard(u)
        for i in range(len(nbrs)):
            vi = nbrs[i]
            for j in range(i + 1, len(nbrs)):
                vj = nbrs[j]
                adj[vi].add(vj)
                adj[vj].add(vi)
        adj[u].clear()
    return tw

def run_probsat(clauses, nvars, timeout_s, seed):
    rng = random.Random(seed)
    t0 = time.perf_counter()
    pos_occ = [[] for _ in range(nvars + 1)]
    neg_occ = [[] for _ in range(nvars + 1)]
    for ci, cl in enumerate(clauses):
        for lit in cl:
            if lit > 0:
                pos_occ[lit].append(ci)
            else:
                neg_occ[-lit].append(ci)
    cb = 2.3
    weights = [pow(cb, -b) for b in range(64)]
    while time.perf_counter() - t0 < timeout_s:
        val = [False] + [bool(rng.getrandbits(1)) for _ in range(nvars)]
        sat_cnt = [0] * len(clauses)
        unsat = []
        unsat_pos = [-1] * len(clauses)
        for ci, cl in enumerate(clauses):
            c = 0
            for lit in cl:
                if (lit > 0 and val[lit]) or (lit < 0 and not val[-lit]):
                    c += 1
            sat_cnt[ci] = c
            if c == 0:
                unsat_pos[ci] = len(unsat)
                unsat.append(ci)
        for step in range(4000):
            if not unsat:
                return "sat", [v if val[v] else -v for v in range(1, nvars + 1)]
            if (step & 127) == 0 and (time.perf_counter() - t0) >= timeout_s:
                return "unknown", None
            ci = unsat[rng.randrange(len(unsat))]
            cl = clauses[ci]
            ws = []
            tot = 0.0
            for lit in cl:
                v = abs(lit)
                occ = pos_occ[v] if val[v] else neg_occ[v]
                brk = 0
                for oci in occ:
                    if sat_cnt[oci] == 1:
                        brk += 1
                w = weights[brk] if brk < 64 else pow(cb, -brk)
                ws.append(w)
                tot += w
            r = rng.random() * tot
            acc = 0.0
            chosen = abs(cl[-1])
            for lit, w in zip(cl, ws):
                acc += w
                if acc >= r:
                    chosen = abs(lit)
                    break
            old_v = val[chosen]
            val[chosen] = not old_v
            dec_occ = pos_occ[chosen] if old_v else neg_occ[chosen]
            inc_occ = neg_occ[chosen] if old_v else pos_occ[chosen]
            for oci in dec_occ:
                sat_cnt[oci] -= 1
                if sat_cnt[oci] == 0:
                    unsat_pos[oci] = len(unsat)
                    unsat.append(oci)
            for oci in inc_occ:
                if sat_cnt[oci] == 0:
                    idx = unsat_pos[oci]
                    last = unsat.pop()
                    if idx < len(unsat):
                        unsat[idx] = last
                        unsat_pos[last] = idx
                    unsat_pos[oci] = -1
                sat_cnt[oci] += 1
    return "unknown", None

def run_cdcl(clauses, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name="g4", bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited()
            dt = (time.perf_counter() - t0) * 1000.0
            confs = s.accum_stats().get("conflicts", 0)
            if res is True:
                return "sat", s.get_model(), dt, confs
            elif res is False:
                return "unsat", None, dt, confs
            else:
                return "unknown", None, dt, confs
    except Exception:
        return "unknown", None, (time.perf_counter() - t0) * 1000.0, 0

def exp_fit(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 3:
        return None
    x = np.array([p[0] for p in pts], dtype=float)
    ly = np.log(np.array([p[1] for p in pts], dtype=float))
    slope, intercept = np.polyfit(x, ly, 1)
    pred = slope * x + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return {"alpha": round(float(slope), 4), "r2": round(float(r2), 4)}

def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1 and sys.argv[1].strip():
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg["seed"])
    mode_spec = {
        "linear_r3": (3, False),
        "present_r2": (2, True),
        "present_r3": (3, True),
    }
    out = {"name": NAME, "params": cfg, "wrong": {"cdcl": 0, "flp": 0, "probsat": 0}, "modes": {}}
    for mode in cfg["modes"]:
        rounds, nonlinear = mode_spec[mode]
        rows = []
        ns_fit, confs_fit = [], []
        for k in cfg["ks"]:
            n = 4 * k
            cdcl_ms, cdcl_conf, cdcl_ok = [], [], 0
            flp_ms, flp_ok = [], 0
            ps_ms, ps_ok = [], 0
            tws, nvars_l, ncl_l = [], [], []
            for t in range(cfg["trials"]):
                clauses, nvars = build_spn_cnf(k, rounds, nonlinear, rng)
                nvars_l.append(nvars)
                ncl_l.append(len(clauses))
                tws.append(min_degree_tw(clauses, nvars))
                # CDCL
                st, mod, dt, cf = run_cdcl(clauses, cfg["cdcl_conf_budget"])
                if st == "sat":
                    if check_model(clauses, mod):
                        cdcl_ok += 1
                        cdcl_ms.append(dt)
                        cdcl_conf.append(cf)
                    else:
                        out["wrong"]["cdcl"] += 1
                elif st == "unsat":
                    out["wrong"]["cdcl"] += 1
                # FLP
                t0 = time.perf_counter()
                try:
                    st, mod = a11_flp_lookahead.solve(clauses, nvars, timeout_s=cfg["flp_budget_s"])
                except Exception:
                    st, mod = "unknown", None
                dt = (time.perf_counter() - t0) * 1000.0
                if st == "sat":
                    if check_model(clauses, mod):
                        flp_ok += 1
                        flp_ms.append(dt)
                    else:
                        out["wrong"]["flp"] += 1
                elif st == "unsat":
                    out["wrong"]["flp"] += 1
                # ProbSAT
                t0 = time.perf_counter()
                try:
                    st, mod = run_probsat(clauses, nvars, cfg["probsat_budget_s"], cfg["seed"] * 1000 + k * 100 + t)
                except Exception:
                    st, mod = "unknown", None
                dt = (time.perf_counter() - t0) * 1000.0
                if st == "sat":
                    if check_model(clauses, mod):
                        ps_ok += 1
                        ps_ms.append(dt)
                    else:
                        out["wrong"]["probsat"] += 1
                elif st == "unsat":
                    out["wrong"]["probsat"] += 1
            tr = cfg["trials"]
            med_cf = float(np.median(cdcl_conf)) if cdcl_ok == tr else None
            if med_cf is not None:
                ns_fit.append(n)
                confs_fit.append(med_cf)
            rows.append({
                "k": k, "n": n,
                "nvars": int(np.median(nvars_l)),
                "nclauses": int(np.median(ncl_l)),
                "tw_med": int(np.median(tws)),
                "cdcl_cov": round(cdcl_ok / tr, 3),
                "cdcl_ms_med": round(float(np.median(cdcl_ms)), 3) if cdcl_ms else None,
                "cdcl_conf_med": round(float(np.median(cdcl_conf)), 1) if cdcl_conf else None,
                "flp_cov": round(flp_ok / tr, 3),
                "flp_ms_med": round(float(np.median(flp_ms)), 3) if flp_ms else None,
                "probsat_cov": round(ps_ok / tr, 3),
                "probsat_ms_med": round(float(np.median(ps_ms)), 3) if ps_ms else None,
            })
        out["modes"][mode] = {
            "rows": rows,
            "cdcl_conf_exp_fit": exp_fit(ns_fit, confs_fit),
        }
    print(json.dumps(out))

if __name__ == "__main__":
    main()
