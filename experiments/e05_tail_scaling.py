import json, sys, time
import numpy as np
from pysat.solvers import Glucose3

NAME = "e05_tail_scaling"
DESC = ("CDCL conflict-count tail scaling (p50/p90/p99/max) for random 3-SAT at the "
        "threshold, measuring whether hardness is bulk or tail-concentrated.")
DEFAULTS = {
    "ns": [40, 60, 80, 100, 120],
    "ratio": 4.26,
    "trials": 150,
    "conflict_budget": 300000,
    "seed": 61,
}

def gen_3sat(n, m, rng):
    clauses = []
    for _ in range(m):
        vs = rng.choice(n, size=3, replace=False) + 1
        signs = rng.integers(0, 2, size=3) * 2 - 1
        clauses.append([int(v * s) for v, s in zip(vs, signs)])
    return clauses

def run_one(n, m, rng, budget):
    clauses = gen_3sat(n, m, rng)
    s = Glucose3(bootstrap_with=clauses)
    t0 = time.perf_counter()
    try:
        if budget and budget > 0:
            s.conf_budget(int(budget))
        sat = s.solve_limited(expect_interrupt=True)
        conflicts = s.accum_stats().get('conflicts', 0)
    except Exception:
        sat = None
        conflicts = budget
    dt = (time.perf_counter() - t0) * 1000.0
    s.delete()
    return sat, conflicts, dt

def fit_slope(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    ok = ys > 0
    if len(set(xs[ok])) < 2:
        return None
    return float(np.polyfit(np.log(xs[ok]), np.log(ys[ok]), 1)[0])

def main():
    p = {**DEFAULTS, **(json.loads(sys.argv[1]) if len(sys.argv) > 1 else {})}
    ns = p.get('ns', DEFAULTS['ns'])
    ratio = p.get('ratio', DEFAULTS['ratio'])
    trials = p.get('trials', DEFAULTS['trials'])
    budget = p.get('conflict_budget', DEFAULTS['conflict_budget'])
    seed = p.get('seed', DEFAULTS['seed'])
    rng = np.random.default_rng(seed)
    series = []
    for n in ns:
        m = int(round(ratio * n))
        confs, times, sats, cens = [], [], [], []
        for _ in range(trials):
            sat, c, dt = run_one(n, m, rng, budget)
            confs.append(c)
            times.append(dt)
            cens.append(1 if sat is None else 0)
            if sat is not None:
                sats.append(1 if sat else 0)
        confs = np.asarray(confs, dtype=float)
        times = np.asarray(times, dtype=float)
        q = {k: float(np.percentile(confs, v)) for k, v in [('p50', 50), ('p90', 90), ('p99', 99)]}
        cens_frac = float(np.mean(cens))
        series.append({
            'n': n, 'm': m, 'trials': trials,
            'p_sat': float(np.mean(sats)) if sats else None,
            'conflicts_p50': q['p50'], 'conflicts_p90': q['p90'], 'conflicts_p99': q['p99'],
            'conflicts_max': float(confs.max()),
            'ms_p50': float(np.percentile(times, 50)),
            'frac_over_n2': float(np.mean(confs > n * n)),
            'frac_over_10n2': float(np.mean(confs > 10 * n * n)),
            'frac_budget_hit': cens_frac,
        })
    # Exclude sizes where the corresponding quantile hit the conflict budget (censored)
    p50_pts = [s for s in series if s['frac_budget_hit'] < 0.50]
    p90_pts = [s for s in series if s['frac_budget_hit'] < 0.10]
    p99_pts = [s for s in series if s['frac_budget_hit'] < 0.01]
    max_pts = [s for s in series if s['frac_budget_hit'] == 0.0]
    vxs = [s['n'] for s in p50_pts]
    span = round(float(np.log10(max(vxs) / min(vxs))), 2) if len(set(vxs)) >= 2 else 0.0
    out = {
        'params': {'ns': ns, 'ratio': ratio, 'trials': trials, 'conflict_budget': budget, 'seed': seed},
        'span_decades': span,
        'series': series,
        'exponents': {
            'p50': fit_slope([s['n'] for s in p50_pts], [s['conflicts_p50'] for s in p50_pts]),
            'p90': fit_slope([s['n'] for s in p90_pts], [s['conflicts_p90'] for s in p90_pts]),
            'p99': fit_slope([s['n'] for s in p99_pts], [s['conflicts_p99'] for s in p99_pts]),
            'max': fit_slope([s['n'] for s in max_pts], [s['conflicts_max'] for s in max_pts]),
        },
    }
    print(json.dumps(out))

if __name__ == '__main__':
    main()
