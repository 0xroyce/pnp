"""Coupled non-resolution solver: iterative GF(2) RREF + XOR-pair contraction + signed AMO/Hall + JW-DPLL."""
import time
from collections import defaultdict

NAME = "a05_pair_cp_xor"


def _norm_clause(c):
    seen = set()
    out = []
    for l in c:
        if -l in seen:
            return None
        if l not in seen:
            seen.add(l)
            out.append(l)
    out.sort(key=lambda x: (abs(x), x))
    return tuple(out)


def _verify_model(orig_clauses, val_map):
    for c in orig_clauses:
        ok = False
        for l in c:
            v = val_map.get(abs(l), False)
            if (l > 0 and v) or (l < 0 and not v):
                ok = True
                break
        if not ok:
            return False
    return True


def _unit_prop(clauses, assign):
    assign = dict(assign)
    cur = clauses
    while True:
        nxt = []
        new_units = False
        for c in cur:
            sat = False
            rem = []
            for l in c:
                v = abs(l)
                if v in assign:
                    if (l > 0) == assign[v]:
                        sat = True
                        break
                else:
                    rem.append(l)
            if sat:
                continue
            if not rem:
                return None, assign
            if len(rem) == 1:
                l = rem[0]
                v = abs(l)
                val = l > 0
                if v in assign:
                    if assign[v] != val:
                        return None, assign
                else:
                    assign[v] = val
                    new_units = True
            else:
                nxt.append(tuple(rem))
        cur = nxt
        if not new_units:
            break
    # Deduplicate
    cur = list(dict.fromkeys(cur))
    return cur, assign


def _apply_sub(clauses, assign, eq_map):
    out = []
    for c in clauses:
        sat = False
        seen = set()
        rem = []
        for l in c:
            sgn = 1 if l > 0 else -1
            v = abs(l)
            while v in eq_map:
                tv, ts = eq_map[v]
                v = tv
                sgn *= ts
            if v in assign:
                if (sgn > 0) == assign[v]:
                    sat = True
                    break
                continue
            nl = sgn * v
            if -nl in seen:
                sat = True
                break
            if nl not in seen:
                seen.add(nl)
                rem.append(nl)
        if sat:
            continue
        if not rem:
            return None
        rem.sort(key=lambda x: (abs(x), x))
        out.append(tuple(rem))
    return list(dict.fromkeys(out))


def _gf2_extract_and_rref(clauses):
    buckets = defaultdict(list)
    for c in clauses:
        k = len(c)
        if 1 <= k <= 4:
            key = tuple(abs(l) for l in c)
            buckets[key].append(c)

    eqs = []
    for vs, cs in buckets.items():
        k = len(vs)
        need = 1 << (k - 1)
        if len(cs) < need:
            continue
        even_set = set()
        odd_set = set()
        for c in cs:
            neg = 0
            for l in c:
                if l < 0:
                    neg += 1
            if neg & 1:
                odd_set.add(c)
            else:
                even_set.add(c)
        if len(even_set) == need:
            mask = 1  # rhs = 0 ^ 1 = 1
            for v in vs:
                mask |= 1 << v
            eqs.append(mask)
        if len(odd_set) == need:
            mask = 0  # rhs = 1 ^ 1 = 0
            for v in vs:
                mask |= 1 << v
            eqs.append(mask)

    if not eqs:
        return True, {}, {}

    pivots = {}
    for row in eqs:
        while row > 1:
            pv = (row >> 1).bit_length()
            if pv in pivots:
                row ^= pivots[pv]
            else:
                break
        if row == 1:
            return False, {}, {}
        if row == 0:
            continue
        pv = (row >> 1).bit_length()
        # Eliminate lower pivot bits in row
        lower = (row >> 1) ^ (1 << (pv - 1))
        while lower:
            b = lower.bit_length()
            if b in pivots:
                row ^= pivots[b]
            lower ^= 1 << (b - 1)
        # Eliminate pv from all existing pivots
        bit_pv = 1 << pv
        for k in list(pivots.keys()):
            if pivots[k] & bit_pv:
                pivots[k] ^= row
        pivots[pv] = row

    units = {}
    eq_map = {}
    for pv, row in pivots.items():
        vm = row >> 1
        rhs = row & 1
        cnt = vm.bit_count()
        if cnt == 1:
            units[pv] = bool(rhs)
        elif cnt == 2:
            ov = (vm ^ (1 << (pv - 1))).bit_length()
            eq_map[pv] = (ov, -1 if rhs else 1)
    return True, units, eq_map


def _contract_xor_pairs(clauses, pair_to_var, def_clauses, next_var, deadline):
    max_len = 8 if len(clauses) <= 6000 else 6
    buckets = defaultdict(list)
    for idx, c in enumerate(clauses):
        k = len(c)
        if k < 3 or k > max_len:
            continue
        if (idx & 255) == 0 and time.perf_counter() > deadline:
            return clauses, next_var, False
        for i in range(k):
            li = c[i]
            ui = abs(li)
            si = 1 if li > 0 else -1
            for j in range(i + 1, k):
                lj = c[j]
                uj = abs(lj)
                sj = 1 if lj > 0 else -1
                rest = c[:i] + c[i + 1:j] + c[j + 1:]
                buckets[(ui, uj, rest)].append((idx, si, sj))

    pair_matches = defaultdict(list)
    for (u, v, rest), items in buckets.items():
        if len(items) < 2:
            continue
        by_sign = {}
        for idx, si, sj in items:
            by_sign[(si, sj)] = idx
        if (1, 1) in by_sign and (-1, -1) in by_sign:
            pair_matches[(u, v)].append((by_sign[(1, 1)], by_sign[(-1, -1)], rest, 1))
        if (1, -1) in by_sign and (-1, 1) in by_sign:
            pair_matches[(u, v)].append((by_sign[(1, -1)], by_sign[(-1, 1)], rest, -1))

    cands = [
        (uv, ms)
        for uv, ms in pair_matches.items()
        if (uv in pair_to_var) or len(ms) >= 2
    ]
    if not cands:
        return clauses, next_var, False

    cands.sort(key=lambda x: (1 if x[0] in pair_to_var else 0, len(x[1])), reverse=True)
    consumed = set()
    new_clauses = []
    changed = False

    for (u, v), ms in cands:
        usable = [m for m in ms if m[0] not in consumed and m[1] not in consumed]
        if not usable:
            continue
        if (u, v) not in pair_to_var and len(usable) < 2:
            continue
        if (u, v) not in pair_to_var:
            y = next_var
            next_var += 1
            pair_to_var[(u, v)] = y
            def_clauses.append(_norm_clause((-y, u, v)))
            def_clauses.append(_norm_clause((-y, -u, -v)))
            def_clauses.append(_norm_clause((y, u, -v)))
            def_clauses.append(_norm_clause((y, -u, v)))
        else:
            y = pair_to_var[(u, v)]
        for i1, i2, rest, parity in usable:
            if i1 in consumed or i2 in consumed:
                continue
            consumed.add(i1)
            consumed.add(i2)
            nc = _norm_clause(rest + (parity * y,))
            if nc is not None:
                new_clauses.append(nc)
            changed = True

    if not changed:
        return clauses, next_var, False

    out = [c for idx, c in enumerate(clauses) if idx not in consumed]
    out.extend(new_clauses)
    return list(dict.fromkeys(out)), next_var, True


def _bve_for_unsat(clauses):
    # Safe single-polarity BVE on non-binary variables to reconstruct Tseitin-split clauses
    cur = list(clauses)
    for _ in range(4):
        bin_vars = set()
        pos = defaultdict(list)
        neg = defaultdict(list)
        for idx, c in enumerate(cur):
            if len(c) == 2:
                bin_vars.add(abs(c[0]))
                bin_vars.add(abs(c[1]))
            for l in c:
                if l > 0:
                    pos[l].append(idx)
                else:
                    neg[-l].append(idx)
        elim = []
        for v in set(pos.keys()) & set(neg.keys()):
            if v in bin_vars:
                continue
            if (len(pos[v]) == 1 and len(neg[v]) <= 2) or (len(neg[v]) == 1 and len(pos[v]) <= 2):
                elim.append(v)
        if not elim:
            break
        removed = set()
        added = []
        did = False
        for v in elim:
            ps = [i for i in pos[v] if i not in removed]
            ns = [i for i in neg[v] if i not in removed]
            if not ps or not ns:
                continue
            if not ((len(ps) == 1 and len(ns) <= 2) or (len(ns) == 1 and len(ps) <= 2)):
                continue
            for i in ps:
                removed.add(i)
            for j in ns:
                removed.add(j)
            for i in ps:
                ci = cur[i]
                for j in ns:
                    cj = cur[j]
                    comb = [l for l in ci if l != v] + [l for l in cj if l != -v]
                    nc = _norm_clause(comb)
                    if nc is not None:
                        if len(nc) == 0:
                            return [()]
                        added.append(nc)
            did = True
        if not did:
            break
        cur = [c for idx, c in enumerate(cur) if idx not in removed] + added
        cur = list(dict.fromkeys(cur))
    return cur


def _max_matching(adj_left, n_left):
    match_r = {}
    matched = 0
    for u in range(n_left):
        seen = set()

        def dfs(x):
            for y in adj_left[x]:
                if y in seen:
                    continue
                seen.add(y)
                if y not in match_r or dfs(match_r[y]):
                    match_r[y] = x
                    return True
            return False

        if dfs(u):
            matched += 1
    return matched


def _check_amo_hall(clauses):
    # Check for empty clause
    for c in clauses:
        if not c:
            return True

    adj = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = -c[0], -c[1]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)

    if not adj:
        return False

    # Greedy maximal clique extraction
    nodes = sorted(adj.keys(), key=lambda x: len(adj[x]), reverse=True)
    covered = set()
    cliques = []
    for u in nodes:
        if u in covered or len(adj[u]) < 1:
            continue
        clique = [u]
        cand = set(adj[u])
        while cand:
            best = max(cand, key=lambda x: len(adj[x] & cand))
            clique.append(best)
            cand &= adj[best]
        if len(clique) >= 2:
            cliques.append(set(clique))
            covered.update(clique)

    if not cliques:
        return False

    # Map each literal to its largest clique
    lit_clique = {}
    for cid, clq in enumerate(cliques):
        sz = len(clq)
        for l in clq:
            if l not in lit_clique or sz > len(cliques[lit_clique[l]]):
                lit_clique[l] = cid

    # Candidate ALO clauses fully covered by cliques
    cands = []
    by_cset = defaultdict(list)
    for c in clauses:
        if len(c) < 2:
            continue
        cset = set()
        ok = True
        for l in c:
            if l not in lit_clique:
                ok = False
                break
            cset.add(lit_clique[l])
        if ok:
            fc = frozenset(cset)
            cands.append((c, fc))
            by_cset[fc].append(c)

    if not cands:
        return False

    # Fast check: same clique-set groups
    for fc, group in by_cset.items():
        if len(group) <= len(fc):
            continue
        used_lits = set()
        disj = 0
        for c in group:
            if not any(l in used_lits for l in c):
                used_lits.update(c)
                disj += 1
                if disj > len(fc):
                    return True

    # General Hall check on pairwise literal-disjoint clauses
    cands.sort(key=lambda x: (len(x[1]), len(x[0])))  # smallest clique-sets first
    used_lits = set()
    sel_adj = []
    for c, fc in cands:
        if not any(l in used_lits for l in c):
            used_lits.update(c)
            sel_adj.append(list(fc))

    if len(sel_adj) > 1:
        if _max_matching(sel_adj, len(sel_adj)) < len(sel_adj):
            return True
    return False


def _dpll(clauses, assign, deadline):
    nodes = [0]

    def rec(cls, asgn):
        nodes[0] += 1
        if (nodes[0] & 127) == 0 and time.perf_counter() > deadline:
            return "unknown", None
        cls, asgn = _unit_prop(cls, asgn)
        if cls is None:
            return "unsat", None
        if not cls:
            return "sat", asgn
        # Jeroslow-Wang literal selection
        scores = defaultdict(float)
        for c in cls:
            w = 2.0 ** (-len(c))
            for l in c:
                scores[l] += w
        best_lit = max(scores.items(), key=lambda x: x[1])[0]
        v = abs(best_lit)
        first = best_lit > 0
        for val in (first, not first):
            na = dict(asgn)
            na[v] = val
            st, res = rec(cls, na)
            if st == "sat":
                return "sat", res
            if st == "unknown":
                return "unknown", None
        return "unsat", None

    return rec(clauses, assign)


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    orig_clauses = [tuple(c) for c in clauses]
    if not orig_clauses:
        return "sat", list(range(1, nvars + 1))

    cur = []
    for c in orig_clauses:
        if not c:
            return "unsat", None
        nc = _norm_clause(c)
        if nc is not None:
            cur.append(nc)
    if not cur:
        return "sat", list(range(1, nvars + 1))

    assign = {}
    eq_map = {}
    pair_to_var = {}
    def_clauses = []
    next_var = nvars + 1

    for _ in range(12):
        if time.perf_counter() > deadline:
            return "unknown", None
        cur, assign = _unit_prop(cur, assign)
        if cur is None:
            return "unsat", None
        if def_clauses:
            def_clauses = _apply_sub(def_clauses, assign, eq_map)
            if def_clauses is None:
                return "unsat", None
        if not cur and not def_clauses:
            break

        ok, units, new_eq = _gf2_extract_and_rref(cur)
        if not ok:
            return "unsat", None
        progressed = False
        for v, val in units.items():
            if v in assign:
                if assign[v] != val:
                    return "unsat", None
            else:
                assign[v] = val
                progressed = True
        for pv, (ov, sgn) in new_eq.items():
            if pv not in eq_map:
                eq_map[pv] = (ov, sgn)
                progressed = True
        if progressed:
            cur = _apply_sub(cur, assign, eq_map)
            if cur is None:
                return "unsat", None
            if def_clauses:
                def_clauses = _apply_sub(def_clauses, assign, eq_map)
                if def_clauses is None:
                    return "unsat", None
            continue

        # Check AMO/Hall before contracting (fast path for pure PHP)
        if _check_amo_hall(cur):
            return "unsat", None

        cur, next_var, contracted = _contract_xor_pairs(
            cur, pair_to_var, def_clauses, next_var, deadline
        )
        if contracted:
            continue
        break

    # Final AMO/Hall check (including safe BVE for Tseitin-split clauses)
    if cur:
        if _check_amo_hall(cur):
            return "unsat", None
        bve_cur = _bve_for_unsat(cur)
        if _check_amo_hall(bve_cur):
            return "unsat", None

    # Fallback to JW-DPLL on cur + def_clauses
    all_cls = list(dict.fromkeys(cur + def_clauses))
    st, res = _dpll(all_cls, assign, deadline)
    if st != "sat":
        return st, None

    # Reconstruct full assignment for 1..nvars
    val_map = dict(res)
    for v in range(1, next_var):
        if v not in val_map and v not in eq_map:
            val_map[v] = False
    # Resolve eq_map in increasing order of pv (since pv > ov always)
    for pv in sorted(eq_map.keys()):
        ov, sgn = eq_map[pv]
        ov_val = val_map.get(ov, False)
        val_map[pv] = ov_val if sgn > 0 else (not ov_val)

    if not _verify_model(orig_clauses, val_map):
        return "unknown", None
    model = [v if val_map.get(v, False) else -v for v in range(1, nvars + 1)]
    return "sat", model
