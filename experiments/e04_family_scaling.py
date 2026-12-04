import json, sys, math, random
import numpy as np
from pysat.solvers import Solver

NAME = "e04_family_scaling"
DESC = ("Effective CDCL conflict-count exponent across four NP-complete families "
        "(rand3sat, php, 3coloring, exactcover) at matched sizes.")
DEFAULTS = {
    "sizes": {
        "rand3sat": [40, 60, 80, 100, 120],
        "php": [4, 5, 6, 7, 8],
        "3coloring": [20, 30, 40, 50, 60],
        "exactcover": [30, 45, 60, 75, 90],
    },
    "trials": 8,
    "conflict_budget": 200000,
    "seed": 41,
}


def rand3sat(n, ratio, rng):
    m = int(round(ratio * n))
    cls = []
    for _ in range(m):
        vs = rng.sample(range(1, n + 1), 3)
        cls.append([v if rng.random() < 0.5 else -v for v in vs])
    return n, cls


def php(m, rng):
    # m+1 pigeons, m holes
    n = (m + 1) * m
    def v(p, h):
        return p * m + h + 1
    cls = []
    for p in range(m + 1):
        cls.append([v(p, h) for h in range(m)])
    for h in range(m):
        for p1 in range(m + 1):
            for p2 in range(p1 + 1, m + 1):
                cls.append([-v(p1, h), -v(p2, h)])
    return n, cls


def coloring(n, k, deg, rng):
    # random graph with n nodes, k colors, edges ~ deg*n/2
    nv = n * k
    def v(i, c):
        return i * k + c + 1
    cls = []
    for i in range(n):
        cls.append([v(i, c) for c in range(k)])
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                cls.append([-v(i, c1), -v(i, c2)])
    m_edges = int(round(deg * n / 2.0))
    seen = set()
    while len(seen) < m_edges:
        a = rng.randrange(n)
        b = rng.randrange(n)
        if a == b:
            continue
        if a > b:
            a, b = b, a
        if (a, b) in seen:
            continue
        seen.add((a, b))
        for c in range(k):
            cls.append([-v(a, c), -v(b, c)])
    return nv, cls


def exactcover(n, rng):
    # random exact cover: n elements, subsets of size 3, each element in ~3 subsets
    nsub = n
    nv = nsub
    cls = []
    cover = [[] for _ in range(n)]
    for s in range(nsub):
        elems = rng.sample(range(n), 3)
        for e in elems:
            cover[e].append(s + 1)
    for e in range(n):
        if not cover[e]:
            s = rng.randrange(nsub)
            cover[e].append(s + 1)
        cls.append(list(cover[e]))
    for s1 in range(nsub):
        for s2 in range(s1 + 1, nsub):
            pass
    # pairwise at-most-one over subsets sharing an element
    for e in range(n):
        lst = cover[e]
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                cls.append([-lst[i], -lst[j]])
    return nv, cls


def run_one(nv, cls, budget):
    with Solver(name='g3', bootstrap_with=cls) as s:
        if budget and budget > 0:
            s.conf_budget(int(budget))
            sat = s.solve_limited(expect_interrupt=True)
        else:
            sat = s.solve()
        st = s.accum_stats()
        conf = int(st.get('conflicts', 0))
        return conf, (sat is None)


def fit_exponent(xs, ys):
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    ok = ys > 0
    if len(set(xs[ok])) < 2:
        return None
    a, b = np.polyfit(np.log(xs[ok]), np.log(ys[ok]), 1)
    return float(a)


def main():
    p = {**DEFAULTS, **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})}
    sizes = {**DEFAULTS['sizes'], **(p.get('sizes') or {})}
    fams = p.get('families') or ['rand3sat', 'php', '3coloring', 'exactcover']
    trials = int(p.get('trials', DEFAULTS['trials']))
    budget = int(p.get('conflict_budget', DEFAULTS['conflict_budget']))
    seed = int(p.get('seed', DEFAULTS['seed']))
    rng = random.Random(seed)
    out = {'params': {'families': fams, 'sizes': sizes, 'trials': trials, 'conflict_budget': budget, 'seed': seed}, 'series': []}
    for fam in fams:
        pts = []
        for n in sizes.get(fam, []):
            confs = []
            censored = 0
            nv = 0
            if fam == 'php':
                nv, cls = php(n, rng)
                c, cens = run_one(nv, cls, budget)
                confs = [c] * trials
                censored = trials if cens else 0
            else:
                for t in range(trials):
                    if fam == 'rand3sat':
                        nv, cls = rand3sat(n, 4.26, rng)
                    elif fam == '3coloring':
                        nv, cls = coloring(n, 3, 4.0, rng)
                    else:
                        nv, cls = exactcover(n, rng)
                    c, cens = run_one(nv, cls, budget)
                    confs.append(c)
                    if cens:
                        censored += 1
            confs = sorted(confs)
            med = confs[len(confs) // 2]
            pts.append({
                'n': n, 'n_vars': nv,
                'conflicts_p50': med, 'conflicts_max': confs[-1],
                'censored_frac': round(censored / max(trials, 1), 3),
                'zero_conflicts': sum(1 for c in confs if c == 0),
            })
        # Exclude budget-censored medians (censored_frac >= 0.5) and zero-conflict points
        valid = [q for q in pts if q['censored_frac'] < 0.5 and q['conflicts_p50'] > 0]
        vxs = [q['n_vars'] for q in valid]
        exp = fit_exponent(vxs, [q['conflicts_p50'] for q in valid])
        span = round(float(np.log10(max(vxs) / min(vxs))), 2) if len(set(vxs)) >= 2 else 0.0
        out['series'].append({
            'family': fam, 'points': pts,
            'exponent': exp, 'span_decades': span,
            'uncensored_points': len(valid),
        })
    print(json.dumps(out))


if __name__ == '__main__':
    main()
