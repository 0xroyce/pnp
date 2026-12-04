"""Symbolic Bucket-Elimination ROBDD solver with sound JW-DPLL fallback."""
import sys
import time

NAME = "a23_robdd_symbolic"


class _BDDAbort(Exception):
    pass


class _BDDTimeout(Exception):
    pass


def _verify(clauses, nvars, model):
    if model is None or len(model) != nvars:
        return False
    val = [0] * (nvars + 1)
    for lit in model:
        v = abs(lit)
        if v < 1 or v > nvars or val[v] != 0:
            return False
        val[v] = 1 if lit > 0 else -1
    for c in clauses:
        ok = False
        for lit in c:
            if (lit > 0 and val[lit] == 1) or (lit < 0 and val[-lit] == -1):
                ok = True
                break
        if not ok:
            return False
    return True


def _clean_and_up(clauses, nvars):
    assign = {}
    simp = []
    for c in clauses:
        s = set(c)
        taut = False
        for lit in s:
            if -lit in s:
                taut = True
                break
        if taut:
            continue
        if not s:
            return None, None
        simp.append(list(s))

    while True:
        units = [c[0] for c in simp if len(c) == 1]
        if not units:
            break
        for lit in units:
            v = abs(lit)
            val = lit > 0
            if v in assign:
                if assign[v] != val:
                    return None, None
            else:
                assign[v] = val
        nxt = []
        for c in simp:
            nc = []
            sat = False
            for lit in c:
                v = abs(lit)
                if v in assign:
                    if (lit > 0) == assign[v]:
                        sat = True
                        break
                else:
                    nc.append(lit)
            if sat:
                continue
            if not nc:
                return None, None
            nxt.append(nc)
        simp = nxt
    return simp, assign


def _min_degree_order(clauses):
    adj = {}
    for c in clauses:
        vs = [abs(l) for l in c]
        for v in vs:
            if v not in adj:
                adj[v] = set()
        if len(vs) <= 24:
            for i in range(len(vs)):
                vi = vs[i]
                ai = adj[vi]
                for j in range(i + 1, len(vs)):
                    vj = vs[j]
                    ai.add(vj)
                    adj[vj].add(vi)
        else:
            for i in range(len(vs) - 1):
                adj[vs[i]].add(vs[i + 1])
                adj[vs[i + 1]].add(vs[i])

    order = []
    rem = set(adj.keys())
    while rem:
        u = min(rem, key=lambda x: (len(adj[x]), x))
        rem.remove(u)
        order.append(u)
        nbrs = list(adj[u])
        for w in nbrs:
            adj[w].discard(u)
        if len(nbrs) <= 32:
            for i in range(len(nbrs)):
                wi = nbrs[i]
                awi = adj[wi]
                for j in range(i + 1, len(nbrs)):
                    wj = nbrs[j]
                    awi.add(wj)
                    adj[wj].add(wi)
    return order


def _robdd_bucket_solve(clauses, nvars, base_assign, deadline, node_cap=45000):
    order = _min_degree_order(clauses)
    k = len(order)
    if k == 0:
        model = [v if base_assign.get(v, True) else -v for v in range(1, nvars + 1)]
        return "sat", model
    if sys.getrecursionlimit() < k + 500:
        sys.setrecursionlimit(min(10000, k + 1000))
    level = {v: i for i, v in enumerate(order)}

    v_arr = [-1, -1]
    lo_arr = [0, 1]
    hi_arr = [0, 1]
    unique = {}
    and_cache = {}
    or_cache = {}
    ops = [0]

    def mk(v, lo, hi):
        if lo == hi:
            return lo
        key = (v, lo, hi)
        nid = unique.get(key)
        if nid is not None:
            return nid
        if len(v_arr) >= node_cap:
            raise _BDDAbort()
        nid = len(v_arr)
        v_arr.append(v)
        lo_arr.append(lo)
        hi_arr.append(hi)
        unique[key] = nid
        return nid

    def apply_and(u, w):
        if u == 0 or w == 0:
            return 0
        if u == 1:
            return w
        if w == 1 or u == w:
            return u
        if u > w:
            u, w = w, u
        key = (u, w)
        res = and_cache.get(key)
        if res is not None:
            return res
        ops[0] += 1
        if (ops[0] & 1023) == 0 and time.perf_counter() > deadline:
            raise _BDDTimeout()
        vu, vw = v_arr[u], v_arr[w]
        if vu == vw:
            res = mk(vu, apply_and(lo_arr[u], lo_arr[w]), apply_and(hi_arr[u], hi_arr[w]))
        elif vu < vw:
            res = mk(vu, apply_and(lo_arr[u], w), apply_and(hi_arr[u], w))
        else:
            res = mk(vw, apply_and(u, lo_arr[w]), apply_and(u, hi_arr[w]))
        and_cache[key] = res
        return res

    def apply_or(u, w):
        if u == 1 or w == 1:
            return 1
        if u == 0:
            return w
        if w == 0 or u == w:
            return u
        if u > w:
            u, w = w, u
        key = (u, w)
        res = or_cache.get(key)
        if res is not None:
            return res
        ops[0] += 1
        if (ops[0] & 1023) == 0 and time.perf_counter() > deadline:
            raise _BDDTimeout()
        vu, vw = v_arr[u], v_arr[w]
        if vu == vw:
            res = mk(vu, apply_or(lo_arr[u], lo_arr[w]), apply_or(hi_arr[u], hi_arr[w]))
        elif vu < vw:
            res = mk(vu, apply_or(lo_arr[u], w), apply_or(hi_arr[u], w))
        else:
            res = mk(vw, apply_or(u, lo_arr[w]), apply_or(u, hi_arr[w]))
        or_cache[key] = res
        return res

    buckets = [[] for _ in range(k)]
    for c in clauses:
        lits = sorted(((level[abs(l)], l > 0) for l in c), reverse=True)
        u = 0
        for lvl, pos in lits:
            u = mk(lvl, u, 1) if pos else mk(lvl, 1, u)
        if u == 0:
            return "unsat", None
        if u != 1:
            buckets[v_arr[u]].append(u)

    saved = [1] * k
    for i in range(k):
        b = buckets[i]
        if not b:
            continue
        if time.perf_counter() > deadline:
            raise _BDDTimeout()
        b.sort()
        cur = 1
        for u in b:
            cur = apply_and(cur, u)
            if cur == 0:
                return "unsat", None
        saved[i] = cur
        if cur != 1:
            if v_arr[cur] == i:
                elim = apply_or(lo_arr[cur], hi_arr[cur])
            else:
                elim = cur
            if elim == 0:
                return "unsat", None
            if elim != 1:
                buckets[v_arr[elim]].append(elim)

    def eval_bdd(u, asgn):
        while u > 1:
            u = hi_arr[u] if asgn[v_arr[u]] else lo_arr[u]
        return u == 1

    asgn = [False] * k
    for i in range(k - 1, -1, -1):
        u = saved[i]
        if u > 1 and v_arr[u] == i:
            asgn[i] = eval_bdd(hi_arr[u], asgn)
        else:
            asgn[i] = False

    full = dict(base_assign)
    for i, v in enumerate(order):
        full[v] = asgn[i]
    model = [v if full.get(v, True) else -v for v in range(1, nvars + 1)]
    return "sat", model


def _dpll_fallback(clauses, nvars, base_assign, deadline):
    timed_out = [False]
    steps = [0]

    def propagate(cls, asgn):
        cls = [list(c) for c in cls]
        asgn = dict(asgn)
        while True:
            units = [c[0] for c in cls if len(c) == 1]
            if not units:
                return cls, asgn
            for lit in units:
                v = abs(lit)
                val = lit > 0
                if v in asgn:
                    if asgn[v] != val:
                        return None, None
                else:
                    asgn[v] = val
            nxt = []
            for c in cls:
                nc = []
                sat = False
                for lit in c:
                    v = abs(lit)
                    if v in asgn:
                        if (lit > 0) == asgn[v]:
                            sat = True
                            break
                    else:
                        nc.append(lit)
                if sat:
                    continue
                if not nc:
                    return None, None
                nxt.append(nc)
            cls = nxt

    def rec(cls, asgn):
        steps[0] += 1
        if (steps[0] & 255) == 0 and time.perf_counter() > deadline:
            timed_out[0] = True
            return None
        cls, asgn = propagate(cls, asgn)
        if cls is None:
            return None
        if not cls:
            return asgn
        scores = {}
        for c in cls:
            w = 2.0 ** (-len(c))
            for lit in c:
                scores[lit] = scores.get(lit, 0.0) + w
        best_lit = max(scores, key=scores.get)
        for lit in (best_lit, -best_lit):
            res = rec(cls + [[lit]], asgn)
            if res is not None:
                return res
            if timed_out[0]:
                return None
        return None

    res = rec(clauses, base_assign)
    if res is not None:
        model = [v if res.get(v, True) else -v for v in range(1, nvars + 1)]
        return "sat", model
    if timed_out[0]:
        return "unknown", None
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + float(timeout_s)
    node_cap = int(kw.get("node_cap", 45000))
    simp, assign = _clean_and_up(clauses, nvars)
    if simp is None:
        return "unsat", None
    if not simp:
        model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify(clauses, nvars, model) else ("unknown", None)

    bdd_deadline = min(deadline, time.perf_counter() + 0.65 * float(timeout_s))
    try:
        st, model = _robdd_bucket_solve(simp, nvars, assign, bdd_deadline, node_cap=node_cap)
        if st == "unsat":
            return "unsat", None
        if st == "sat" and _verify(clauses, nvars, model):
            return "sat", model
    except (_BDDAbort, _BDDTimeout, RecursionError):
        pass

    if time.perf_counter() >= deadline:
        return "unknown", None
    st, model = _dpll_fallback(simp, nvars, assign, deadline)
    if st == "sat":
        return ("sat", model) if _verify(clauses, nvars, model) else ("unknown", None)
    return st, None
