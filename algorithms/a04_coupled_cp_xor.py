import time
from collections import defaultdict

NAME = "a04_coupled_cp_xor"


def _verify_model(clauses, model):
    val = {}
    for lit in model:
        val[abs(lit)] = lit > 0
    for c in clauses:
        if not any((l > 0) == val.get(abs(l), True) for l in c):
            return False
    return True


def _clean_clauses(clauses):
    out = []
    for c in clauses:
        s = set(c)
        taut = False
        for l in s:
            if -l in s:
                taut = True
                break
        if taut:
            continue
        if not s:
            return None
        out.append(list(s))
    return out


def _unit_prop(clauses, forced):
    changed = True
    cur = clauses
    while changed:
        changed = False
        nxt = []
        for c in cur:
            sat = False
            nc = []
            for l in c:
                v = abs(l)
                pos = l > 0
                if v in forced:
                    if forced[v] == pos:
                        sat = True
                        break
                else:
                    nc.append(l)
            if sat:
                continue
            if not nc:
                return None
            if len(nc) == 1:
                l = nc[0]
                v = abs(l)
                pos = l > 0
                if v in forced:
                    if forced[v] != pos:
                        return None
                else:
                    forced[v] = pos
                    changed = True
            else:
                nxt.append(nc)
        cur = nxt
    return cur


def _resolve_lit(lit, equiv):
    v = abs(lit)
    pos = lit > 0
    while v in equiv:
        rep = equiv[v]
        if rep < 0:
            pos = not pos
        v = abs(rep)
    return v if pos else -v


def _substitute(clauses, forced, equiv):
    out = []
    for c in clauses:
        sat = False
        s = set()
        taut = False
        for l in c:
            rl = _resolve_lit(l, equiv)
            v = abs(rl)
            pos = rl > 0
            if v in forced:
                if forced[v] == pos:
                    sat = True
                    break
                continue
            if -rl in s:
                taut = True
                break
            s.add(rl)
        if sat or taut:
            continue
        if not s:
            return None
        out.append(list(s))
    return out


def _extract_xors(clauses):
    buckets = defaultdict(list)
    for idx, c in enumerate(clauses):
        k = len(c)
        if 2 <= k <= 4:
            key = tuple(sorted(abs(l) for l in c))
            buckets[key].append((idx, c))
    eqs = []
    xor_clause_ids = set()
    for key, items in buckets.items():
        k = len(key)
        need = 1 << (k - 1)
        if len(items) < need:
            continue
        even_map = {}
        odd_map = {}
        for idx, c in items:
            neg = 0
            mask = 0
            pos_map = {v: i for i, v in enumerate(key)}
            for l in c:
                if l < 0:
                    neg += 1
                    mask |= 1 << pos_map[-l]
            if neg & 1:
                odd_map[mask] = idx
            else:
                even_map[mask] = idx
        vmask = 0
        for v in key:
            vmask |= 1 << v
        if len(even_map) == need:
            eqs.append((vmask, 1))
            xor_clause_ids.update(even_map.values())
        if len(odd_map) == need:
            eqs.append((vmask, 0))
            xor_clause_ids.update(odd_map.values())
    return eqs, xor_clause_ids


def _gf2_rref(eqs, pivots=None):
    if pivots is None:
        pivots = {}
    for mask, rhs in eqs:
        while mask:
            p = mask.bit_length() - 1
            if p in pivots:
                pm, pr = pivots[p]
                mask ^= pm
                rhs ^= pr
            else:
                for kp, (km, kr) in list(pivots.items()):
                    if (km >> p) & 1:
                        pivots[kp] = (km ^ mask, kr ^ rhs)
                pivots[p] = (mask, rhs)
                break
        if mask == 0 and rhs == 1:
            return None
    return pivots


def _extract_from_rref(pivots, forced, equiv, pair_to_lit):
    changed = False
    for p, (m, r) in pivots.items():
        m1 = m & (m - 1)
        if m1 == 0:
            val = bool(r)
            if p in forced:
                if forced[p] != val:
                    return False, False
            else:
                forced[p] = val
                changed = True
        else:
            m2 = m1 & (m1 - 1)
            if m2 == 0:
                q = (m ^ (1 << p)).bit_length() - 1
                rep = -q if r else q
                if p not in equiv:
                    equiv[p] = rep
                    changed = True
            else:
                m3 = m2 & (m2 - 1)
                if m3 == 0:
                    vs = []
                    tmp = m
                    while tmp:
                        lsb = tmp & -tmp
                        vs.append(lsb.bit_length() - 1)
                        tmp ^= lsb
                    a, b, c = vs[0], vs[1], vs[2]
                    if (a, b) not in pair_to_lit:
                        pair_to_lit[(a, b)] = -c if r else c
                    if (a, c) not in pair_to_lit:
                        pair_to_lit[(a, c)] = -b if r else b
                    if (b, c) not in pair_to_lit:
                        pair_to_lit[(b, c)] = -a if r else a
    return True, changed


def _gf2_sample(pivots, nvars):
    assign = {}
    for p in sorted(pivots.keys()):
        m, r = pivots[p]
        val = r
        rem = m ^ (1 << p)
        while rem:
            lsb = rem & -rem
            v = lsb.bit_length() - 1
            if assign.get(v, False):
                val ^= 1
            rem ^= lsb
        assign[p] = bool(val)
    return [v if assign.get(v, False) else -v for v in range(1, nvars + 1)]


def _contract_parity_pairs(clauses, orig_nvars, next_var, pair_to_lit, new_defs, deadline):
    cur = clauses
    for _ in range(16):
        if time.monotonic() >= deadline:
            break
        buckets = defaultdict(list)
        small = []
        for c in cur:
            if len(c) >= 3:
                key = tuple(sorted(abs(l) for l in c))
                buckets[key].append(c)
            else:
                small.append(c)
        any_contracted = False
        nxt = list(small)
        for key, clist in buckets.items():
            if len(clist) < 2 or time.monotonic() >= deadline:
                nxt.extend(clist)
                continue
            k = len(key)
            pos_map = {v: i for i, v in enumerate(key)}
            masks = set()
            for c in clist:
                m = 0
                for l in c:
                    if l < 0:
                        m |= 1 << pos_map[-l]
                masks.add(m)
            if len(masks) < 2:
                nxt.extend(clist)
                continue
            has_z = any(v > orig_nvars for v in key)
            best_pair = None
            best_count = 0
            # 1) Prefer already-known parity pairs
            for i in range(k):
                vi = key[i]
                for j in range(i + 1, k):
                    vj = key[j]
                    if (vi, vj) in pair_to_lit:
                        flip = (1 << i) | (1 << j)
                        cnt = 0
                        for m in masks:
                            if (m ^ flip) in masks:
                                cnt += 1
                        if cnt > best_count:
                            best_count = cnt
                            best_pair = (i, j)
            # 2) Otherwise discover Hamming-distance-2 pairs
            if best_pair is None and (len(masks) >= 4 or has_z):
                mlist = list(masks)
                probes = mlist[:min(4, len(mlist))]
                cand = set()
                for m0 in probes:
                    for m1 in mlist:
                        diff = m0 ^ m1
                        if diff:
                            d1 = diff & (diff - 1)
                            if d1 and (d1 & (d1 - 1)) == 0:
                                b0 = (diff & -diff).bit_length() - 1
                                b1 = d1.bit_length() - 1
                                cand.add((b0, b1))
                for i, j in cand:
                    flip = (1 << i) | (1 << j)
                    cnt = 0
                    for m in masks:
                        if (m ^ flip) in masks:
                            cnt += 1
                    pairs_formed = cnt >> 1
                    if (pairs_formed >= 2 or (has_z and pairs_formed >= 1)) and cnt > best_count:
                        best_count = cnt
                        best_pair = (i, j)
            if best_pair is None:
                nxt.extend(clist)
                continue
            i, j = best_pair
            u, v = key[i], key[j]
            z_lit = pair_to_lit.get((u, v))
            if z_lit is None:
                z_lit = next_var
                next_var += 1
                pair_to_lit[(u, v)] = z_lit
                new_defs.append((z_lit, u, v))
            flip = (1 << i) | (1 << j)
            used = set()
            any_contracted = True
            for m in masks:
                if m in used:
                    continue
                m2 = m ^ flip
                if m2 in masks and m2 not in used:
                    used.add(m)
                    used.add(m2)
                    bi = (m >> i) & 1
                    bj = (m >> j) & 1
                    lit_z = z_lit if bi == bj else -z_lit
                    nc = [lit_z]
                    for idx_p, var_p in enumerate(key):
                        if idx_p == i or idx_p == j:
                            continue
                        nc.append(-var_p if ((m >> idx_p) & 1) else var_p)
                    nxt.append(nc)
                else:
                    used.add(m)
                    nc = [-var_p if ((m >> idx_p) & 1) else var_p for idx_p, var_p in enumerate(key)]
                    nxt.append(nc)
        cur = nxt
        if not any_contracted:
            break
    return cur, next_var


def _check_amo_hall(clauses, deadline):
    adj = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = c[0], c[1]
            adj[-a].add(-b)
            adj[-b].add(-a)
    if not adj:
        return False
    cand = [c for c in clauses if len(c) >= 2 and any(l in adj for l in c)]
    if len(cand) < 2:
        return False

    def avg_deg(c):
        return sum(len(adj.get(l, ())) for l in c) / len(c)

    def min_deg(c):
        return min(len(adj.get(l, ())) for l in c)

    orderings = [
        sorted(cand, key=lambda c: (0 if len(c) >= 3 else 1, -avg_deg(c), len(c))),
        sorted(cand, key=lambda c: (-min_deg(c), -avg_deg(c), len(c))),
    ]
    for ordered in orderings:
        if time.monotonic() >= deadline:
            return False
        p_clauses = []
        used = set()
        for c in ordered:
            if any(l in used for l in c):
                continue
            p_clauses.append(c)
            used.update(c)
        if len(p_clauses) < 2:
            continue
        lits = sorted(used, key=lambda l: -len(adj.get(l, set()) & used))
        cliques = []
        lit_to_q = {}
        for l in lits:
            al = adj.get(l, set())
            placed = False
            for qi, q in enumerate(cliques):
                if all(member in al for member in q):
                    q.append(l)
                    lit_to_q[l] = qi
                    placed = True
                    break
            if not placed:
                lit_to_q[l] = len(cliques)
                cliques.append([l])
        n_p = len(p_clauses)
        n_q = len(cliques)
        if n_q < n_p:
            return True
        b_adj = [list({lit_to_q[l] for l in c}) for c in p_clauses]
        match_q = [-1] * n_q
        matched = 0
        for u in range(n_p):
            if time.monotonic() >= deadline:
                return False
            seen = [False] * n_q
            stack = [(u, 0)]
            path = []
            found = False
            # Iterative DFS augmenting path
            def dfs(x):
                for q in b_adj[x]:
                    if not seen[q]:
                        seen[q] = True
                        if match_q[q] == -1 or dfs(match_q[q]):
                            match_q[q] = x
                            return True
                return False
            if dfs(u):
                matched += 1
            else:
                return True
        if matched < n_p:
            return True
    return False


def _dpll(clauses, nvars, deadline):
    nodes = [0]

    def rec(cls, assign):
        nodes[0] += 1
        if (nodes[0] & 63) == 0 and time.monotonic() >= deadline:
            return "unknown", None
        # Unit propagation
        changed = True
        cur = cls
        while changed:
            changed = False
            nxt = []
            for c in cur:
                sat = False
                nc = []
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
                    return "unsat", None
                if len(nc) == 1:
                    l = nc[0]
                    v = abs(l)
                    pos = l > 0
                    if v in assign:
                        if assign[v] != pos:
                            return "unsat", None
                    else:
                        assign[v] = pos
                        changed = True
                else:
                    nxt.append(nc)
            cur = nxt
        if not cur:
            return "sat", assign
        # Jeroslow-Wang branching
        scores = defaultdict(float)
        for c in cur:
            w = 2.0 ** (-len(c))
            for l in c:
                scores[l] += w
        best_lit = max(scores, key=scores.get)
        bv = abs(best_lit)
        first = best_lit > 0
        a1 = dict(assign)
        a1[bv] = first
        st, res = rec(cur, a1)
        if st != "unsat":
            return st, res
        a2 = dict(assign)
        a2[bv] = not first
        return rec(cur, a2)

    return rec(clauses, {})


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.monotonic() + float(timeout_s)
    orig_clauses = clauses
    cur = _clean_clauses(clauses)
    if cur is None:
        return "unsat", None
    if not cur:
        return "sat", list(range(1, nvars + 1))

    forced = {}
    equiv = {}
    pair_to_lit = {}
    pivots = {}
    new_defs = []
    next_var = nvars + 1

    cur = _unit_prop(cur, forced)
    if cur is None:
        return "unsat", None
    if not cur:
        model = [v if forced.get(v, True) else -v for v in range(1, nvars + 1)]
        return ("sat", model) if _verify_model(orig_clauses, model) else ("unknown", None)

    # Pass 1: Extract pure XORs and run GF(2) RREF
    eqs, xor_ids = _extract_xors(cur)
    if eqs:
        pivots = _gf2_rref(eqs, pivots)
        if pivots is None:
            return "unsat", None
        if len(xor_ids) == len(cur):
            # Pure XOR instance: GF(2) RREF solved it completely
            for v, val in forced.items():
                pivots = _gf2_rref([(1 << v, 1 if val else 0)], pivots)
                if pivots is None:
                    return "unsat", None
            model = _gf2_sample(pivots, nvars)
            if _verify_model(orig_clauses, model):
                return "sat", model
        ok, ch = _extract_from_rref(pivots, forced, equiv, pair_to_lit)
        if not ok:
            return "unsat", None
        if ch:
            cur = _substitute(cur, forced, equiv)
            if cur is None:
                return "unsat", None
            cur = _unit_prop(cur, forced)
            if cur is None:
                return "unsat", None

    if time.monotonic() >= deadline:
        return "unknown", None

    # Pass 2: Iterative parity-pair XOR-lifting contraction + GF(2) coupling
    cur, next_var = _contract_parity_pairs(
        cur, nvars, next_var, pair_to_lit, new_defs, deadline
    )
    if new_defs:
        def_eqs = [((1 << z) | (1 << u) | (1 << v), 0) for (z, u, v) in new_defs]
        pivots = _gf2_rref(def_eqs, pivots)
        if pivots is None:
            return "unsat", None
        ok, ch = _extract_from_rref(pivots, forced, equiv, pair_to_lit)
        if not ok:
            return "unsat", None
        if ch:
            cur = _substitute(cur, forced, equiv)
            if cur is None:
                return "unsat", None
            cur = _unit_prop(cur, forced)
            if cur is None:
                return "unsat", None

    if not cur and not new_defs:
        # Rebuild model from forced + equiv
        assign = dict(forced)
        for v in range(1, nvars + 1):
            if v not in assign:
                rl = _resolve_lit(v, equiv)
                rv = abs(rl)
                val = assign.get(rv, True)
                assign[v] = val if rl > 0 else (not val)
        model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
        if _verify_model(orig_clauses, model):
            return "sat", model

    if time.monotonic() >= deadline:
        return "unknown", None

    # Pass 3: Cutting-Planes AMO clique cover + Hall matching bound
    if _check_amo_hall(cur, deadline):
        return "unsat", None

    if time.monotonic() >= deadline:
        return "unknown", None

    # Pass 4: Fallback JW-DPLL on exact equisatisfiable contracted formula
    full_clauses = list(cur)
    for v, val in forced.items():
        full_clauses.append([v if val else -v])
    for v, rep in equiv.items():
        full_clauses.append([-v, rep])
        full_clauses.append([v, -rep])
    for z, u, v in new_defs:
        full_clauses.append([-z, u, v])
        full_clauses.append([-z, -u, -v])
        full_clauses.append([z, u, -v])
        full_clauses.append([z, -u, v])

    st, assign = _dpll(full_clauses, next_var - 1, deadline)
    if st == "unsat":
        return "unsat", None
    if st == "sat":
        model = [v if assign.get(v, True) else -v for v in range(1, nvars + 1)]
        if _verify_model(orig_clauses, model):
            return "sat", model
        return "unknown", None
    return "unknown", None
