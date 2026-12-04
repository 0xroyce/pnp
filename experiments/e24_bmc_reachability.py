import json, math, os, random, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from algorithms import a11_flp_lookahead

NAME = 'e24_bmc_reachability'
DESC = '100% SAT Bounded Model Checking (CA reachability): Rule-90 linear vs narrow bounded-tw Rule-30 vs square growing-tw Rule-30.'
DEFAULTS = {
    'ks': [10, 12, 14, 16, 18, 20],
    'narrow_w': 6,
    'trials': 4,
    'flp_budget_s': 0.4,
    'probsat_budget_s': 0.1,
    'cdcl_conf_budget': 400000,
    'seed': 233,
}


def verify_model(clauses, model):
    if not model:
        return False
    assign = {}
    for lit in model:
        v = abs(lit)
        assign[v] = lit > 0
    for cl in clauses:
        ok = False
        for lit in cl:
            v = abs(lit)
            val = assign.get(v, False)
            if (lit > 0 and val) or (lit < 0 and not val):
                ok = True
                break
        if not ok:
            return False
    return True


def gen_ca_bmc(rule, w, T, rng):
    # Variables: state[t][i] = t*w + i + 1 for t=0..T, i=0..w-1
    nvars = (T + 1) * w
    s = [[rng.randint(0, 1) for _ in range(w)]]
    for t in range(T):
        prev = s[-1]
        nxt = []
        for i in range(w):
            a = prev[(i - 1) % w]
            b = prev[i]
            c = prev[(i + 1) % w]
            if rule == 90:
                nxt.append(a ^ c)
            else:
                nxt.append(a ^ (b | c))
        s.append(nxt)

    clauses = []
    for t in range(T):
        for i in range(w):
            a = t * w + ((i - 1) % w) + 1
            b = t * w + i + 1
            c = t * w + ((i + 1) % w) + 1
            y = (t + 1) * w + i + 1
            if rule == 90:
                clauses.append([-a, -c, -y])
                clauses.append([-a, c, y])
                clauses.append([a, -c, y])
                clauses.append([a, c, -y])
            else:
                clauses.append([a, b, c, -y])
                clauses.append([a, -b, y])
                clauses.append([a, -c, y])
                clauses.append([-a, b, c, y])
                clauses.append([-a, -b, -y])
                clauses.append([-a, -c, -y])
    # Fix target state at t = T
    for i in range(w):
        y = T * w + i + 1
        clauses.append([y] if s[T][i] == 1 else [-y])
    return clauses, nvars


def min_degree_tw(clauses, nvars):
    adj = [set() for _ in range(nvars + 1)]
    for cl in clauses:
        vs = [abs(l) for l in cl]
        m = len(vs)
        for i in range(m):
            u = vs[i]
            for j in range(i + 1, m):
                v = vs[j]
                if u != v:
                    adj[u].add(v)
                    adj[v].add(u)
    active = set(v for v in range(1, nvars + 1) if adj[v])
    tw = 0
    while active:
        u = min(active, key=lambda x: len(adj[x]))
        nbrs = list(adj[u])
        d = len(nbrs)
        if d > tw:
            tw = d
        active.remove(u)
        for v in nbrs:
            adj[v].discard(u)
        for i in range(d):
            vi = nbrs[i]
            for j in range(i + 1, d):
                vj = nbrs[j]
                adj[vi].add(vj)
                adj[vj].add(vi)
        adj[u].clear()
    return tw


def run_cdcl(clauses, conf_budget):
    try:
        from pysat.solvers import Solver
        t0 = time.perf_counter()
        with Solver(name='g4', bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited()
            dt = (time.perf_counter() - t0) * 1000.0
            stats = s.accum_stats()
            confs = int(stats.get('conflicts', 0))
            if res is True:
                return 'sat', s.get_model(), dt, confs
            elif res is False:
                return 'unsat', None, dt, confs
            else:
                return 'unknown', None, dt, confs
    except Exception:
        return 'unknown', None, 0.0, 0


def run_probsat(clauses, nvars, budget_s, rng):
    t0 = time.perf_counter()
    deadline = t0 + budget_s
    pos_occ = [[] for _ in range(nvars + 1)]
    neg_occ = [[] for _ in range(nvars + 1)]
    for ci, cl in enumerate(clauses):
        for lit in cl:
            if lit > 0:
                pos_occ[lit].append(ci)
            else:
                neg_occ[-lit].append(ci)
    cb = 2.3
    weights = [pow(b + 1.0, -cb) for b in range(64)]
    val = [rng.randint(0, 1) for _ in range(nvars + 1)]
    sat_cnt = [0] * len(clauses)
    unsat = []
    unsat_pos = [-1] * len(clauses)
    for ci, cl in enumerate(clauses):
        c = 0
        for lit in cl:
            v = abs(lit)
            if (lit > 0 and val[v] == 1) or (lit < 0 and val[v] == 0):
                c += 1
        sat_cnt[ci] = c
        if c == 0:
            unsat_pos[ci] = len(unsat)
            unsat.append(ci)
    steps = 0
    while unsat:
        if (steps & 255) == 0 and time.perf_counter() >= deadline:
            return 'unknown', None, (time.perf_counter() - t0) * 1000.0
        steps += 1
        ci = unsat[rng.randrange(len(unsat))]
        cl = clauses[ci]
        best_w = []
        tot = 0.0
        for lit in cl:
            v = abs(lit)
            occ = pos_occ[v] if val[v] == 1 else neg_occ[v]
            brk = 0
            for oci in occ:
                if sat_cnt[oci] == 1:
                    brk += 1
            w = weights[brk] if brk < 64 else pow(brk + 1.0, -cb)
            tot += w
            best_w.append((v, tot))
        r = rng.random() * tot
        pick = best_w[-1][0]
        for v, cum in best_w:
            if r <= cum:
                pick = v
                break
        old_v = val[pick]
        val[pick] = 1 - old_v
        dec_occ = pos_occ[pick] if old_v == 1 else neg_occ[pick]
        inc_occ = neg_occ[pick] if old_v == 1 else pos_occ[pick]
        for oci in dec_occ:
            sat_cnt[oci] -= 1
            if sat_cnt[oci] == 0:
                unsat_pos[oci] = len(unsat)
                unsat.append(oci)
        for oci in inc_occ:
            if sat_cnt[oci] == 0:
                pos = unsat_pos[oci]
                last = unsat.pop()
                if pos < len(unsat):
                    unsat[pos] = last
                    unsat_pos[last] = pos
                unsat_pos[oci] = -1
            sat_cnt[oci] += 1
    model = [v if val[v] == 1 else -v for v in range(1, nvars + 1)]
    return 'sat', model, (time.perf_counter() - t0) * 1000.0


def exp_fit(xs, ys):
    pts = [(x, math.log(max(y, 1.0))) for x, y in zip(xs, ys) if y is not None and y > 0]
    if len(pts) < 2:
        return None, None
    x = np.array([p[0] for p in pts], dtype=float)
    y = np.array([p[1] for p in pts], dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    yhat = slope * x + intercept
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    return round(float(slope), 4), round(float(r2), 4)


def main():
    params = dict(DEFAULTS)
    if len(sys.argv) > 1:
        params.update(json.loads(sys.argv[1]))
    rng = random.Random(params['seed'])
    ks = params['ks']
    narrow_w = int(params['narrow_w'])
    trials = int(params['trials'])
    flp_budget = float(params['flp_budget_s'])
    ps_budget = float(params['probsat_budget_s'])
    cdcl_budget = int(params['cdcl_conf_budget'])

    modes = ['rule90_square', 'rule30_narrow', 'rule30_square']
    results = {}
    wrong = {'cdcl': 0, 'flp': 0, 'probsat': 0}

    for mode in modes:
        rows = []
        for k in ks:
            if mode == 'rule90_square':
                rule, w, T = 90, k, k
            elif mode == 'rule30_narrow':
                rule, w, T = 30, narrow_w, max(narrow_w, int(round((k * k) / float(narrow_w))))
            else:
                rule, w, T = 30, k, k
            tws, cdcl_confs, cdcl_ms, flp_ms, ps_ms = [], [], [], [], []
            cdcl_ok = flp_ok = ps_ok = 0
            nvars = (T + 1) * w
            for _ in range(trials):
                clauses, nvars = gen_ca_bmc(rule, w, T, rng)
                tws.append(min_degree_tw(clauses, nvars))

                st, mod, dt, confs = run_cdcl(clauses, cdcl_budget)
                if st == 'sat':
                    if verify_model(clauses, mod):
                        cdcl_ok += 1
                        cdcl_confs.append(confs)
                        cdcl_ms.append(dt)
                    else:
                        wrong['cdcl'] += 1
                elif st == 'unsat':
                    wrong['cdcl'] += 1

                t0 = time.perf_counter()
                st, mod = a11_flp_lookahead.solve(clauses, nvars, timeout_s=flp_budget)
                dt = (time.perf_counter() - t0) * 1000.0
                if st == 'sat':
                    if verify_model(clauses, mod):
                        flp_ok += 1
                        flp_ms.append(dt)
                    else:
                        wrong['flp'] += 1
                elif st == 'unsat':
                    wrong['flp'] += 1

                st, mod, dt = run_probsat(clauses, nvars, ps_budget, rng)
                if st == 'sat':
                    if verify_model(clauses, mod):
                        ps_ok += 1
                        ps_ms.append(dt)
                    else:
                        wrong['probsat'] += 1
                elif st == 'unsat':
                    wrong['probsat'] += 1

            rows.append({
                'k': k, 'w': w, 'T': T, 'nvars': nvars,
                'tw_med': float(np.median(tws)),
                'cdcl_cov': round(cdcl_ok / trials, 3),
                'cdcl_conf_med': float(np.median(cdcl_confs)) if cdcl_confs else None,
                'cdcl_ms_med': round(float(np.median(cdcl_ms)), 3) if cdcl_ms else None,
                'flp_cov': round(flp_ok / trials, 3),
                'flp_ms_med': round(float(np.median(flp_ms)), 3) if flp_ms else None,
                'probsat_cov': round(ps_ok / trials, 3),
                'probsat_ms_med': round(float(np.median(ps_ms)), 3) if ps_ms else None,
            })
        alpha, r2 = exp_fit([r['k'] for r in rows], [r['cdcl_conf_med'] for r in rows])
        results[mode] = {'rows': rows, 'cdcl_exp_alpha': alpha, 'cdcl_exp_r2': r2}

    print(json.dumps({'name': NAME, 'params': params, 'wrong': wrong, 'results': results}))


if __name__ == '__main__':
    main()
