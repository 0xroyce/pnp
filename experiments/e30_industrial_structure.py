import json, math, random, sys, time
import numpy as np
from pysat.solvers import Solver

NAME = 'e30_industrial_structure'
DESC = 'Real industrial SAT structures (job-shop, STRIPS, dependency resolution, register allocation) vs threshold rand3: modularity Q, treewidth, 2-SAT backdoor, and CDCL scaling.'
DEFAULTS = {
    'jobshop_sizes': [[3, 4], [4, 4], [5, 4], [5, 5], [6, 5]],
    'strips_sizes': [[2, 4, 6], [3, 4, 8], [3, 5, 10], [4, 5, 12], [4, 6, 14]],
    'depres_sizes': [36, 60, 96, 144, 192],
    'regalloc_sizes': [6, 10, 14, 18, 24],
    'rand3_sizes': [80, 110, 140, 170, 200],
    'trials': 6,
    'cdcl_conf_budget': 300000,
    'seed': 367,
}


def verify_model(clauses, model):
    mset = set(model)
    for c in clauses:
        if not any(l in mset for l in c):
            return False
    return True


def run_cdcl(clauses, nvars, conf_budget):
    t0 = time.perf_counter()
    try:
        with Solver(name='g4', bootstrap_with=clauses) as s:
            s.conf_budget(conf_budget)
            res = s.solve_limited()
            dt = (time.perf_counter() - t0) * 1000.0
            stats = s.accum_stats()
            confs = int(stats.get('conflicts', 0))
            if res is True:
                model = s.get_model()
                ok = verify_model(clauses, model)
                return ('sat', dt, confs, ok)
            elif res is False:
                return ('unsat', dt, confs, True)
            return ('unknown', dt, confs, True)
    except Exception:
        return ('unknown', (time.perf_counter() - t0) * 1000.0, 0, True)


def vig_modularity(clauses, nvars, rng):
    adj = [dict() for _ in range(nvars + 1)]
    for c in clauses:
        vs = list({abs(l) for l in c})
        k = len(vs)
        if k < 2:
            continue
        if k <= 12:
            w = 2.0 / (k * (k - 1))
            for i in range(k):
                u = vs[i]
                au = adj[u]
                for j in range(i + 1, k):
                    v = vs[j]
                    au[v] = au.get(v, 0.0) + w
                    adj[v][u] = adj[v].get(u, 0.0) + w
        else:
            w = 1.0 / k
            for i in range(k):
                u, v = vs[i], vs[(i + 1) % k]
                adj[u][v] = adj[u].get(v, 0.0) + w
                adj[v][u] = adj[v].get(u, 0.0) + w
    nodes = [u for u in range(1, nvars + 1) if adj[u]]
    if not nodes:
        return 0.0
    deg = {u: sum(adj[u].values()) for u in nodes}
    two_m = sum(deg.values())
    if two_m <= 0.0:
        return 0.0

    def louvain_phase1(cur_nodes, cur_adj, cur_deg, cur_self):
        comm = {u: u for u in cur_nodes}
        tot = {u: cur_deg[u] for u in cur_nodes}
        order = list(cur_nodes)
        for _ in range(8):
            rng.shuffle(order)
            moved = False
            for u in order:
                c0 = comm[u]
                du = cur_deg[u]
                tot[c0] -= du
                k_in = {}
                for v, w in cur_adj[u].items():
                    cv = comm[v]
                    k_in[cv] = k_in.get(cv, 0.0) + w
                best_c = c0
                best_gain = k_in.get(c0, 0.0) - du * tot[c0] / two_m
                for c, w in k_in.items():
                    gain = w - du * tot[c] / two_m
                    if gain > best_gain + 1e-12:
                        best_gain = gain
                        best_c = c
                comm[u] = best_c
                tot[best_c] += du
                if best_c != c0:
                    moved = True
            if not moved:
                break
        in_w = {}
        for u in cur_nodes:
            cu = comm[u]
            in_w[cu] = in_w.get(cu, 0.0) + cur_self.get(u, 0.0)
            for v, w in cur_adj[u].items():
                if comm[v] == cu:
                    in_w[cu] += w
        q = sum((in_w.get(c, 0.0) / two_m) - (tot[c] / two_m) ** 2 for c in tot if tot[c] > 0)
        return comm, q

    cur_nodes = nodes
    cur_adj = {u: adj[u] for u in nodes}
    cur_deg = deg
    cur_self = {u: 0.0 for u in nodes}
    best_q = 0.0
    for _ in range(3):
        comm, q = louvain_phase1(cur_nodes, cur_adj, cur_deg, cur_self)
        if q > best_q:
            best_q = q
        comps = sorted(set(comm.values()))
        if len(comps) == len(cur_nodes) or len(comps) <= 1:
            break
        new_adj = {c: {} for c in comps}
        new_self = {c: 0.0 for c in comps}
        new_deg = {c: 0.0 for c in comps}
        for u in cur_nodes:
            cu = comm[u]
            new_self[cu] += cur_self.get(u, 0.0)
            new_deg[cu] += cur_deg[u]
            for v, w in cur_adj[u].items():
                cv = comm[v]
                if cu == cv:
                    new_self[cu] += w
                else:
                    new_adj[cu][cv] = new_adj[cu].get(cv, 0.0) + w
        cur_nodes, cur_adj, cur_deg, cur_self = comps, new_adj, new_deg, new_self
    return float(best_q)


def min_degree_tw(clauses, nvars):
    adj = [set() for _ in range(nvars + 1)]
    for c in clauses:
        vs = list({abs(l) for l in c})
        if 2 <= len(vs) <= 12:
            for i in range(len(vs)):
                u = vs[i]
                for j in range(i + 1, len(vs)):
                    v = vs[j]
                    adj[u].add(v)
                    adj[v].add(u)
    active = {u for u in range(1, nvars + 1) if adj[u]}
    tw = 0
    while active:
        u = min(active, key=lambda x: len(adj[x]))
        nb = adj[u]
        d = len(nb)
        if d > tw:
            tw = d
        active.remove(u)
        for v in nb:
            adj[v].discard(u)
        if d <= 120:
            for v in nb:
                adj[v].update(nb)
                adj[v].discard(v)
        adj[u].clear()
    return tw


def greedy_2sat_backdoor(clauses, nvars):
    rem = []
    occ = [[] for _ in range(nvars + 1)]
    for c in clauses:
        vs = list({abs(l) for l in c})
        if len(vs) >= 3:
            idx = len(rem)
            rem.append(len(vs))
            for v in vs:
                occ[v].append(idx)
    need = len(rem)
    if need == 0:
        return 0.0
    used = [False] * (nvars + 1)
    bd = 0
    while need > 0:
        best_v = 0
        best_cnt = 0
        for v in range(1, nvars + 1):
            if used[v] or not occ[v]:
                continue
            cnt = sum(1 for ci in occ[v] if rem[ci] >= 3)
            if cnt > best_cnt:
                best_cnt = cnt
                best_v = v
        if best_v == 0:
            break
        used[best_v] = True
        bd += 1
        for ci in occ[best_v]:
            if rem[ci] >= 3:
                rem[ci] -= 1
                if rem[ci] < 3:
                    need -= 1
    return bd / max(1, nvars)


def gen_jobshop(j, m, rng):
    orders = [list(range(m)) for _ in range(j)]
    for o in orders:
        rng.shuffle(o)
    dur = [[rng.randint(1, 3) for _ in range(m)] for _ in range(j)]
    job_sums = [sum(dur[a]) for a in range(j)]
    mach_sums = [0] * m
    for a in range(j):
        for s in range(m):
            mach_sums[orders[a][s]] += dur[a][s]
    lb = max(max(job_sums), max(mach_sums))
    H = lb + max(1, (j + m) // 4)
    vid = 0
    x = {}
    es_map, ls_map = {}, {}
    clauses = []
    for a in range(j):
        pref = 0
        rem = job_sums[a]
        for s in range(m):
            d = dur[a][s]
            es = pref
            ls = H - rem
            es_map[(a, s)] = es
            ls_map[(a, s)] = ls
            for t in range(es, ls):
                vid += 1
                x[(a, s, t)] = vid
            for t in range(es, ls - 1):
                clauses.append([-x[(a, s, t)], x[(a, s, t + 1)]])
            pref += d
            rem -= d

    def lit_le(op, t):
        if t < es_map[op]:
            return 'F'
        if t >= ls_map[op]:
            return 'T'
        return x[(op[0], op[1], t)]

    def add_prec(op1, d1, op2, guard=None):
        for t in range(es_map[op2] - 1, ls_map[op2] + 1):
            l2 = lit_le(op2, t)
            l1 = lit_le(op1, t - d1)
            if l2 == 'F' or l1 == 'T':
                continue
            cl = [] if guard is None else [guard]
            if l2 != 'T':
                cl.append(-l2)
            if l1 != 'F':
                cl.append(l1)
            clauses.append(cl)

    for a in range(j):
        for s in range(m - 1):
            add_prec((a, s), dur[a][s], (a, s + 1))
    by_mach = [[] for _ in range(m)]
    for a in range(j):
        for s in range(m):
            by_mach[orders[a][s]].append((a, s, dur[a][s]))
    for mc in range(m):
        ops = by_mach[mc]
        for i in range(len(ops)):
            a1, s1, d1 = ops[i]
            for k in range(i + 1, len(ops)):
                a2, s2, d2 = ops[k]
                vid += 1
                y = vid
                add_prec((a1, s1), d1, (a2, s2), guard=-y)
                add_prec((a2, s2), d2, (a1, s1), guard=y)
    return clauses, vid


def add_amo_seq(lits, vid, clauses):
    if len(lits) <= 1:
        return vid
    if len(lits) <= 4:
        for i in range(len(lits)):
            for j in range(i + 1, len(lits)):
                clauses.append([-lits[i], -lits[j]])
        return vid
    s = []
    for _ in range(len(lits) - 1):
        vid += 1
        s.append(vid)
    clauses.append([-lits[0], s[0]])
    for i in range(1, len(lits) - 1):
        clauses.append([-lits[i], s[i]])
        clauses.append([-s[i - 1], s[i]])
        clauses.append([-lits[i], -s[i - 1]])
    clauses.append([-lits[-1], -s[-1]])
    return vid


def gen_strips(n_pkg, n_loc, horizon, rng):
    edges = []
    for i in range(n_loc):
        edges.append((i, (i + 1) % n_loc))
        edges.append(((i + 1) % n_loc, i))
    for i in range(0, n_loc, 2):
        j = (i + 2) % n_loc
        if j != i:
            edges.append((i, j))
            edges.append((j, i))
    edges = sorted(set(edges))
    vid = 0
    at_tr = {}
    at_pk = {}
    in_tr = {}
    for t in range(horizon + 1):
        for l in range(n_loc):
            vid += 1
            at_tr[(t, l)] = vid
        for p in range(n_pkg):
            vid += 1
            in_tr[(t, p)] = vid
            for l in range(n_loc):
                vid += 1
                at_pk[(t, p, l)] = vid
    mv, ld, ul = {}, {}, {}
    for t in range(horizon):
        for e in edges:
            vid += 1
            mv[(t, e)] = vid
        for p in range(n_pkg):
            for l in range(n_loc):
                vid += 1
                ld[(t, p, l)] = vid
                vid += 1
                ul[(t, p, l)] = vid
    clauses = []
    tr0 = 0
    clauses.append([at_tr[(0, tr0)]])
    for l in range(n_loc):
        if l != tr0:
            clauses.append([-at_tr[(0, l)]])
    init_l = [rng.randrange(n_loc) for _ in range(n_pkg)]
    goal_l = [(init_l[p] + rng.randint(1, n_loc - 1)) % n_loc for p in range(n_pkg)]
    for p in range(n_pkg):
        clauses.append([-in_tr[(0, p)]])
        for l in range(n_loc):
            clauses.append([at_pk[(0, p, l)]] if l == init_l[p] else [-at_pk[(0, p, l)]])
        clauses.append([at_pk[(horizon, p, goal_l[p])]])
    for t in range(horizon):
        acts = [mv[(t, e)] for e in edges] + [ld[(t, p, l)] for p in range(n_pkg) for l in range(n_loc)] + [ul[(t, p, l)] for p in range(n_pkg) for l in range(n_loc)]
        vid = add_amo_seq(acts, vid, clauses)
        for (u, v) in edges:
            a = mv[(t, (u, v))]
            clauses.append([-a, at_tr[(t, u)]])
            clauses.append([-a, at_tr[(t + 1, v)]])
            clauses.append([-a, -at_tr[(t + 1, u)]])
        for p in range(n_pkg):
            for l in range(n_loc):
                a = ld[(t, p, l)]
                clauses.append([-a, at_tr[(t, l)]])
                clauses.append([-a, at_pk[(t, p, l)]])
                clauses.append([-a, in_tr[(t + 1, p)]])
                clauses.append([-a, -at_pk[(t + 1, p, l)]])
                b = ul[(t, p, l)]
                clauses.append([-b, at_tr[(t, l)]])
                clauses.append([-b, in_tr[(t, p)]])
                clauses.append([-b, at_pk[(t + 1, p, l)]])
                clauses.append([-b, -in_tr[(t + 1, p)]])
        for l in range(n_loc):
            in_e = [mv[(t, (u, v))] for (u, v) in edges if v == l]
            out_e = [mv[(t, (u, v))] for (u, v) in edges if u == l]
            clauses.append([-at_tr[(t + 1, l)], at_tr[(t, l)]] + in_e)
            clauses.append([-at_tr[(t, l)], at_tr[(t + 1, l)]] + out_e)
        for p in range(n_pkg):
            lds = [ld[(t, p, l)] for l in range(n_loc)]
            uls = [ul[(t, p, l)] for l in range(n_loc)]
            clauses.append([-in_tr[(t + 1, p)], in_tr[(t, p)]] + lds)
            clauses.append([-in_tr[(t, p)], in_tr[(t + 1, p)]] + uls)
            for l in range(n_loc):
                clauses.append([-at_pk[(t + 1, p, l)], at_pk[(t, p, l)], ul[(t, p, l)]])
                clauses.append([-at_pk[(t, p, l)], at_pk[(t + 1, p, l)], ld[(t, p, l)]])
    return clauses, vid


def gen_depres(n_pkg, rng):
    n_ver = 3
    n_mod = max(3, n_pkg // 12)
    mod_of = [i * n_mod // n_pkg for i in range(n_pkg)]
    v = lambda p, k: p * n_ver + k + 1
    clauses = []
    for p in range(n_pkg):
        for k1 in range(n_ver):
            for k2 in range(k1 + 1, n_ver):
                clauses.append([-v(p, k1), -v(p, k2)])
    for p in range(1, n_pkg):
        same = [q for q in range(p) if mod_of[q] == mod_of[p]]
        for k in range(n_ver):
            ndep = rng.randint(1, 2)
            for _ in range(ndep):
                if same and rng.random() < 0.85:
                    q = rng.choice(same)
                else:
                    q = rng.randrange(p)
                compat = rng.sample(range(n_ver), 2)
                clauses.append([-v(p, k), v(q, compat[0]), v(q, compat[1])])
    for p in range(n_pkg):
        if rng.random() < 0.20:
            same = [q for q in range(n_pkg) if q != p and abs(mod_of[q] - mod_of[p]) <= 1]
            if same:
                q = rng.choice(same)
                clauses.append([-v(p, rng.randrange(n_ver)), -v(q, rng.randrange(n_ver))])
    roots = rng.sample(range(n_pkg // 2, n_pkg), max(3, n_pkg // 12))
    for r in roots:
        clauses.append([v(r, k) for k in range(n_ver)])
    return clauses, n_pkg * n_ver


def gen_regalloc(n_blocks, rng):
    k_reg = 4
    vpb = 4
    n_glob = max(2, n_blocks // 2)
    n_nodes = n_blocks * vpb + n_glob
    edges = set()
    for b in range(n_blocks):
        base = b * vpb
        for i in range(vpb):
            for j in range(i + 1, vpb):
                if rng.random() < 0.75:
                    edges.add((base + i, base + j))
        if b + 1 < n_blocks:
            for _ in range(2):
                u = base + rng.randrange(vpb)
                v = (b + 1) * vpb + rng.randrange(vpb)
                edges.add((min(u, v), max(u, v)))
    for g in range(n_glob):
        gn = n_blocks * vpb + g
        b0 = rng.randrange(max(1, n_blocks - 2))
        for b in range(b0, min(n_blocks, b0 + 3)):
            for _ in range(2):
                u = b * vpb + rng.randrange(vpb)
                edges.add((min(u, gn), max(u, gn)))
    var = lambda u, r: u * k_reg + r + 1
    clauses = []
    for u in range(n_nodes):
        clauses.append([var(u, r) for r in range(k_reg)])
        for r1 in range(k_reg):
            for r2 in range(r1 + 1, k_reg):
                clauses.append([-var(u, r1), -var(u, r2)])
    for (u, v) in sorted(edges):
        for r in range(k_reg):
            clauses.append([-var(u, r), -var(v, r)])
    for b in range(0, n_blocks, 3):
        clauses.append([var(b * vpb, rng.randrange(k_reg))])
    return clauses, n_nodes * k_reg


def gen_rand3(n, rng):
    m = int(round(4.26 * n))
    clauses = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        clauses.append([v if rng.random() < 0.5 else -v for v in vs])
    return clauses, n


def fit_scaling(xs, ys):
    pts = [(x, y) for x, y in zip(xs, ys) if x > 0 and y > 0]
    if len(pts) < 3:
        return {}
    xa = np.array([p[0] for p in pts], dtype=float)
    ya = np.array([p[1] for p in pts], dtype=float)
    lx, ly = np.log(xa), np.log(ya)
    p_slope, p_int = np.polyfit(lx, ly, 1)
    p_pred = p_slope * lx + p_int
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2)) + 1e-12
    p_r2 = 1.0 - float(np.sum((ly - p_pred) ** 2)) / ss_tot
    e_alpha, e_int = np.polyfit(xa, ly, 1)
    e_pred = e_alpha * xa + e_int
    e_r2 = 1.0 - float(np.sum((ly - e_pred) ** 2)) / ss_tot
    return {
        'poly_slope': round(float(p_slope), 4),
        'poly_r2': round(float(p_r2), 4),
        'exp_alpha': round(float(e_alpha), 5),
        'exp_r2': round(float(e_r2), 4),
    }


def main():
    cfg = dict(DEFAULTS)
    if len(sys.argv) > 1:
        cfg.update(json.loads(sys.argv[1]))
    rng = random.Random(cfg['seed'])
    trials = int(cfg['trials'])
    budget = int(cfg['cdcl_conf_budget'])

    specs = [
        ('jobshop', cfg['jobshop_sizes'], lambda sz: gen_jobshop(sz[0], sz[1], rng)),
        ('strips', cfg['strips_sizes'], lambda sz: gen_strips(sz[0], sz[1], sz[2], rng)),
        ('depres', cfg['depres_sizes'], lambda sz: gen_depres(sz, rng)),
        ('regalloc', cfg['regalloc_sizes'], lambda sz: gen_regalloc(sz, rng)),
        ('rand3', cfg['rand3_sizes'], lambda sz: gen_rand3(sz, rng)),
    ]

    total_wrong = 0
    families_out = {}
    for fname, sizes, gen in specs:
        rows = []
        for sz in sizes:
            nvars_l, ncl_l, q_l, tw_frac_l, bd_l, ms_l, conf_l = [], [], [], [], [], [], []
            solved = sat_cnt = unsat_cnt = 0
            for _ in range(trials):
                clauses, nvars = gen(sz)
                q = vig_modularity(clauses, nvars, rng)
                tw = min_degree_tw(clauses, nvars)
                bd = greedy_2sat_backdoor(clauses, nvars)
                st, dt, confs, ok = run_cdcl(clauses, nvars, budget)
                if not ok:
                    total_wrong += 1
                if st in ('sat', 'unsat'):
                    solved += 1
                    if st == 'sat':
                        sat_cnt += 1
                    else:
                        unsat_cnt += 1
                nvars_l.append(nvars)
                ncl_l.append(len(clauses))
                q_l.append(q)
                tw_frac_l.append(tw / max(1, nvars))
                bd_l.append(bd)
                ms_l.append(dt)
                conf_l.append(confs)
            rows.append({
                'size': sz,
                'nvars_med': int(np.median(nvars_l)),
                'ncl_med': int(np.median(ncl_l)),
                'cov': round(solved / trials, 3),
                'sat': sat_cnt,
                'unsat': unsat_cnt,
                'q_med': round(float(np.median(q_l)), 4),
                'tw_frac_med': round(float(np.median(tw_frac_l)), 4),
                'bd2_med': round(float(np.median(bd_l)), 4),
                'ms_med': round(float(np.median(ms_l)), 3),
                'conf_med': round(float(np.median(conf_l)), 1),
            })
        xs = [r['nvars_med'] for r in rows]
        ms_fit = fit_scaling(xs, [r['ms_med'] for r in rows])
        cf_fit = fit_scaling(xs, [r['conf_med'] + 1.0 for r in rows])
        families_out[fname] = {
            'rows': rows,
            'q_overall_med': round(float(np.median([r['q_med'] for r in rows])), 4),
            'tw_frac_overall_med': round(float(np.median([r['tw_frac_med'] for r in rows])), 4),
            'bd2_overall_med': round(float(np.median([r['bd2_med'] for r in rows])), 4),
            'ms_fit': ms_fit,
            'conf_fit': cf_fit,
        }

    print(json.dumps({
        'experiment': NAME,
        'total_wrong': total_wrong,
        'families': families_out,
    }))


if __name__ == '__main__':
    main()
