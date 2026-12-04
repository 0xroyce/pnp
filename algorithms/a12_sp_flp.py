"""Survey-Propagation decimation + ProbSAT primal phase with sound GF(2) RREF, AM1 Hall, and FLP lookahead DPLL."""
import math
import random
import time
from collections import defaultdict
import numpy as np

NAME = "a12_sp_flp"


def _verify(orig_clauses, model):
    if model is None:
        return False
    val = {}
    for l in model:
        v = abs(l)
        if v in val:
            return False
        val[v] = l > 0
    for c in orig_clauses:
        ok = False
        for l in c:
            v = abs(l)
            if v in val and (val[v] if l > 0 else not val[v]):
                ok = True
                break
        if not ok:
            return False
    return True


def _simplify(clauses, assign):
    out = []
    units = []
    for c in clauses:
        nc = []
        sat = False
        for l in c:
            v = abs(l)
            if v in assign:
                if assign[v] == (l > 0):
                    sat = True
                    break
            else:
                nc.append(l)
        if sat:
            continue
        if not nc:
            return None, None
        if len(nc) == 1:
            units.append(nc[0])
        else:
            out.append(nc)
    return out, units


def _up(clauses, assign):
    assign = dict(assign)
    cur = clauses
    while True:
        cur, units = _simplify(cur, assign)
        if cur is None:
            return None, None
        if not units:
            return cur, assign
        changed = False
        for u in units:
            v = abs(u)
            b = u > 0
            if v in assign:
                if assign[v] != b:
                    return None, None
            else:
                assign[v] = b
                changed = True
        if not changed:
            return cur, assign


def _gf2_check(clauses):
    groups = defaultdict(set)
    for c in clauses:
        k = len(c)
        if 2 <= k <= 6:
            vs = tuple(sorted({abs(l) for l in c}))
            if len(vs) != k:
                continue
            neg = 0
            sig = []
            for l in sorted(c, key=abs):
                if l < 0:
                    neg += 1
                    sig.append(1)
                else:
                    sig.append(0)
            groups[(vs, neg & 1)].add(tuple(sig))
    eqs = []
    for (vs, par), sigs in groups.items():
        if len(sigs) == (1 << (len(vs) - 1)):
            mask = 0
            for v in vs:
                mask |= 1 << (v - 1)
            eqs.append((mask, 1 - par))
    if not eqs:
        return "ok", []
    basis = {}
    for mask, rhs in eqs:
        while mask:
            piv = mask.bit_length() - 1
            if piv in basis:
                bm, br = basis[piv]
                mask ^= bm
                rhs ^= br
            else:
                basis[piv] = (mask, rhs)
                break
        if mask == 0 and rhs == 1:
            return "unsat", []
    # Back-substitute for unit derivations
    pivs = sorted(basis.keys())
    for p in pivs:
        m, r = basis[p]
        for q in pivs:
            if q > p:
                qm, qr = basis[q]
                if (qm >> p) & 1:
                    basis[q] = (qm ^ m, qr ^ r)
    units = []
    for p, (m, r) in basis.items():
        if m & (m - 1) == 0:
            v = p + 1
            units.append(v if r == 1 else -v)
    return "ok", units


def _hall_check(clauses):
    # Build conflict graph on literals from binary clauses
    adj = defaultdict(set)
    alos = []
    for c in clauses:
        if len(c) == 2:
            a, b = c
            adj[-a].add(-b)
            adj[-b].add(-a)
        elif len(c) >= 3:
            alos.append(c)
    if not adj or not alos:
        return False
    # Greedy clique cover of literals participating in conflicts
    lits = sorted(adj.keys(), key=lambda x: -len(adj[x]))
    cliques = []
    lit_to_cliques = defaultdict(list)
    covered = set()
    for l in lits:
        if l in covered:
            continue
        cliq = [l]
        cands = sorted(adj[l], key=lambda x: -len(adj[x]))
        for u in cands:
            if all(u in adj[w] for w in cliq):
                cliq.append(u)
        if len(cliq) >= 2:
            cid = len(cliques)
            cliques.append(cliq)
            for w in cliq:
                covered.add(w)
                lit_to_cliques[w].append(cid)
    if not cliques:
        return False
    # Select pairwise literal-disjoint ALO clauses whose every literal is in some AM1 clique
    sel_alos = []
    used_lits = set()
    for c in sorted(alos, key=len):
        if all(l in lit_to_cliques and l not in used_lits for l in c):
            sel_alos.append(c)
            used_lits.update(c)
    if len(sel_alos) <= 1:
        return False
    # Check bipartite matching from sel_alos to cliques
    radj = []
    for c in sel_alos:
        s = set()
        for l in c:
            s.update(lit_to_cliques[l])
        radj.append(list(s))
    match_r = {}
    def dfs(u, seen):
        for v in radj[u]:
            if v in seen:
                continue
            seen.add(v)
            if v not in match_r or dfs(match_r[v], seen):
                match_r[v] = u
                return True
        return False
    matched = 0
    for u in range(len(sel_alos)):
        if dfs(u, set()):
            matched += 1
        else:
            return True
    return matched < len(sel_alos)


def _probsat_polish(clauses, assign, nvars, deadline, rng):
    cur, assign = _up(clauses, assign)
    if cur is None:
        return None
    if not cur:
        return assign
    free = sorted({abs(l) for c in cur for l in c})
    val = dict(assign)
    for v in free:
        val[v] = rng.random() < 0.5
    pos_occ = defaultdict(list)
    neg_occ = defaultdict(list)
    sat_cnt = [0] * len(cur)
    unsat = []
    unsat_pos = [-1] * len(cur)
    for ci, c in enumerate(cur):
        sc = 0
        for l in c:
            v = abs(l)
            if l > 0:
                pos_occ[v].append(ci)
                if val[v]:
                    sc += 1
            else:
                neg_occ[v].append(ci)
                if not val[v]:
                    sc += 1
        sat_cnt[ci] = sc
        if sc == 0:
            unsat_pos[ci] = len(unsat)
            unsat.append(ci)
    cb = 2.3
    for step in range(4000):
        if not unsat:
            return val
        if (step & 127) == 0 and time.perf_counter() > deadline:
            return None
        ci = unsat[rng.randrange(len(unsat))]
        c = cur[ci]
        weights = []
        tot = 0.0
        for l in c:
            v = abs(l)
            brk = 0
            occ = pos_occ[v] if val[v] else neg_occ[v]
            for cj in occ:
                if sat_cnt[cj] == 1:
                    brk += 1
            w = (1.0 + brk) ** (-cb)
            weights.append((v, w))
            tot += w
        r = rng.random() * tot
        chosen = weights[-1][0]
        acc = 0.0
        for v, w in weights:
            acc += w
            if acc >= r:
                chosen = v
                break
        old_val = val[chosen]
        val[chosen] = not old_val
        dec_list = pos_occ[chosen] if old_val else neg_occ[chosen]
        inc_list = neg_occ[chosen] if old_val else pos_occ[chosen]
        for cj in dec_list:
            sat_cnt[cj] -= 1
            if sat_cnt[cj] == 0:
                unsat_pos[cj] = len(unsat)
                unsat.append(cj)
        for cj in inc_list:
            if sat_cnt[cj] == 0:
                pos = unsat_pos[cj]
                last = unsat.pop()
                if pos < len(unsat):
                    unsat[pos] = last
                    unsat_pos[last] = pos
                unsat_pos[cj] = -1
            sat_cnt[cj] += 1
    return val if not unsat else None


def _sp_decimate(clauses, assign, nvars, deadline, rng):
    cur = clauses
    ass = dict(assign)
    while cur and time.perf_counter() < deadline:
        vs = sorted({abs(l) for c in cur for l in c})
        nv = len(vs)
        if nv < 8:
            return _probsat_polish(cur, ass, nvars, deadline, rng)
        vmap = {v: i for i, v in enumerate(vs)}
        ec, ev, es = [], [], []
        for ci, c in enumerate(cur):
            for l in c:
                ec.append(ci)
                ev.append(vmap[abs(l)])
                es.append(0 if l > 0 else 1)
        ec = np.array(ec, dtype=np.int32)
        ev = np.array(ev, dtype=np.int32)
        es = np.array(es, dtype=np.int8)
        s0 = es == 0
        s1 = ~s0
        ev0, ev1 = ev[s0], ev[s1]
        nc = len(cur)
        eta = np.full(len(ec), 0.25, dtype=np.float64)
        conv = False
        for _ in range(35):
            log_om = np.log(np.clip(1.0 - eta, 1e-12, 1.0))
            log_P0 = np.zeros(nv, dtype=np.float64)
            log_P1 = np.zeros(nv, dtype=np.float64)
            np.add.at(log_P0, ev0, log_om[s0])
            np.add.at(log_P1, ev1, log_om[s1])
            log_Pu = np.where(s0, log_P0[ev], log_P1[ev]) - log_om
            log_Ps = np.where(s0, log_P1[ev], log_P0[ev])
            Pu = np.exp(log_Pu)
            Ps = np.exp(log_Ps)
            pi_u = (1.0 - Pu) * Ps
            pi_s = (1.0 - Ps) * Pu
            pi_0 = Pu * Ps
            q = np.clip(pi_s / (pi_u + pi_s + pi_0 + 1e-15), 1e-12, 1.0)
            log_q = np.log(q)
            log_Q = np.zeros(nc, dtype=np.float64)
            np.add.at(log_Q, ec, log_q)
            new_eta = np.exp(np.clip(log_Q[ec] - log_q, -30.0, 0.0))
            diff = float(np.max(np.abs(new_eta - eta)))
            eta = 0.5 * eta + 0.5 * new_eta
            if diff < 1e-3:
                conv = True
                break
        if not conv:
            return _probsat_polish(cur, ass, nvars, deadline, rng)
        log_om = np.log(np.clip(1.0 - eta, 1e-12, 1.0))
        log_P0 = np.zeros(nv, dtype=np.float64)
        log_P1 = np.zeros(nv, dtype=np.float64)
        np.add.at(log_P0, ev0, log_om[s0])
        np.add.at(log_P1, ev1, log_om[s1])
        P0 = np.exp(log_P0)
        P1 = np.exp(log_P1)
        Wp = (1.0 - P0) * P1
        Wn = (1.0 - P1) * P0
        W0 = P0 * P1
        bias = (Wp - Wn) / (Wp + Wn + W0 + 1e-15)
        abs_b = np.abs(bias)
        max_b = float(np.max(abs_b))
        if max_b < 0.02:
            return _probsat_polish(cur, ass, nvars, deadline, rng)
        idx = int(np.argmax(abs_b))
        ass[vs[idx]] = bool(bias[idx] > 0.0)
        cur, ass = _up(cur, ass)
        if cur is None:
            return None
    return ass if not cur else None


def _flp_dpll(clauses, assign, deadline, depth):
    if time.perf_counter() > deadline:
        return "unknown", None
    cur, ass = _up(clauses, assign)
    if cur is None:
        return "unsat", None
    if not cur:
        return "sat", ass
    if depth <= 3:
        st, units = _gf2_check(cur)
        if st == "unsat":
            return "unsat", None
        if units:
            for u in units:
                v = abs(u)
                b = u > 0
                if v in ass and ass[v] != b:
                    return "unsat", None
                ass[v] = b
            return _flp_dpll(cur, ass, deadline, depth)
        if _hall_check(cur):
            return "unsat", None
    # Score candidates by Jeroslow-Wang for lookahead / FLP
    pos_s = defaultdict(float)
    neg_s = defaultdict(float)
    for c in cur:
        w = 2.0 ** (-len(c))
        for l in c:
            if l > 0:
                pos_s[l] += w
            else:
                neg_s[-l] += w
    cands = sorted(set(pos_s.keys()) | set(neg_s.keys()),
                   key=lambda v: -(pos_s[v] + neg_s[v]))
    # Failed-literal probing + 2-sided lookahead on top candidates
    k_probe = min(len(cands), 10 if depth < 8 else 4)
    best_v = cands[0]
    best_score = -1.0
    best_first = pos_s[best_v] >= neg_s[best_v]
    base_n = len(ass)
    for v in cands[:k_probe]:
        if time.perf_counter() > deadline:
            return "unknown", None
        ass[v] = True
        c1, a1 = _up(cur, ass)
        del ass[v]
        if c1 is None:
            ass[v] = False
            return _flp_dpll(cur, ass, deadline, depth)
        if not c1:
            return "sat", a1
        ass[v] = False
        c0, a0 = _up(cur, ass)
        del ass[v]
        if c0 is None:
            ass[v] = True
            return _flp_dpll(cur, ass, deadline, depth)
        if not c0:
            return "sat", a0
        d1 = len(a1) - base_n
        d0 = len(a0) - base_n
        sc = (d1 + 1.0) * (d0 + 1.0) + 0.1 * (pos_s[v] + neg_s[v])
        if sc > best_score:
            best_score = sc
            best_v = v
            best_first = d1 >= d0
    for b in (best_first, not best_first):
        ass[best_v] = b
        st, res = _flp_dpll(cur, ass, deadline, depth + 1)
        del ass[best_v]
        if st == "sat":
            return "sat", res
        if st == "unknown":
            return "unknown", None
    return "unsat", None


def solve(clauses, nvars, timeout_s=1.0, **kw):
    t0 = time.perf_counter()
    deadline = t0 + max(0.005, float(timeout_s))
    orig = [list(c) for c in clauses]
    cleaned = []
    for c in orig:
        s = set(c)
        if any(-l in s for l in s):
            continue
        if not s:
            return "unsat", None
        cleaned.append(list(s))
    cur, ass = _up(cleaned, {})
    if cur is None:
        return "unsat", None
    if not cur:
        model = [v if ass.get(v, True) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify(orig, model) else ("unknown", None)
    st, units = _gf2_check(cur)
    if st == "unsat":
        return "unsat", None
    if units:
        for u in units:
            v = abs(u)
            b = u > 0
            if v in ass and ass[v] != b:
                return "unsat", None
            ass[v] = b
        cur, ass = _up(cur, ass)
        if cur is None:
            return "unsat", None
        if not cur:
            model = [v if ass.get(v, True) else -v for v in range(1, nvars + 1)]
            return ("sat", model) if _verify(orig, model) else ("unknown", None)
    if _hall_check(cur):
        return "unsat", None
    # Primal SP decimation + ProbSAT phase on non-trivial formulas
    if len(cur) >= 20 and timeout_s >= 0.05:
        sp_dead = t0 + min(0.25 * timeout_s, 0.30)
        rng = random.Random(17 + len(cur) * 31 + nvars)
        cand = _sp_decimate(cur, ass, nvars, sp_dead, rng)
        if cand is not None:
            model = [v if cand.get(v, True) else -v for v in range(1, nvars + 1)]
            if _verify(orig, model):
                return "sat", model
    st, res = _flp_dpll(cur, ass, deadline, 0)
    if st == "sat":
        model = [v if res.get(v, True) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify(orig, model) else ("unknown", None)
    return st, None
