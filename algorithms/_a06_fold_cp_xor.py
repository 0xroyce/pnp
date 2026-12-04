"""Exact parity-pair folding + GF(2) RREF + signed AMO/Hall + JW-DPLL."""

from collections import defaultdict
import time

NAME = "a06_fold_cp_xor"


class _Timeout(Exception):
    pass


def _norm_clause(c):
    s = set()
    for l in c:
        if -l in s:
            return None
        s.add(l)
    return tuple(sorted(s, key=lambda x: (abs(x), x > 0)))


def _normalize(clauses):
    out = []
    seen = set()
    for c in clauses:
        if not c:
            return None
        t = _norm_clause(c)
        if t is None:
            continue
        if not t:
            return None
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _verify(orig_clauses, model):
    for c in orig_clauses:
        ok = False
        for l in c:
            v = model.get(abs(l), False)
            if (l > 0 and v) or (l < 0 and not v):
                ok = True
                break
        if not ok:
            return False
    return True


def _unit_prop(clauses, assign, deadline):
    clauses = list(clauses)
    while True:
        if time.perf_counter() > deadline:
            raise _Timeout()
        changed = False
        units = {}
        for c in clauses:
            if len(c) == 1:
                l = c[0]
                v, val = abs(l), (l > 0)
                if v in assign and assign[v] != val:
                    return None
                if v in units and units[v] != val:
                    return None
                units[v] = val
        if units:
            assign.update(units)
            changed = True
        if not changed:
            return clauses
        nxt = []
        seen = set()
        for c in clauses:
            sat = False
            nc = []
            for l in c:
                v = abs(l)
                if v in assign:
                    if (l > 0) == assign[v]:
                        sat = True
                        break
                else:
                    nc.append(l)
            if sat:
                continue
            if not nc:
                return None
            t = tuple(nc)
            if t not in seen:
                seen.add(t)
                nxt.append(t)
        clauses = nxt


def _apply_equivs(clauses, eqs, undo):
    parent = {}
    parity = {}

    def find(x):
        p = 0
        cur = x
        while cur in parent:
            p ^= parity[cur]
            cur = parent[cur]
        return cur, p

    applied = []
    for v_hi, v_lo, fl in eqs:
        r1, p1 = find(v_hi)
        r2, p2 = find(v_lo)
        if r1 == r2:
            if (p1 ^ p2) != fl:
                return None
            continue
        if r1 < r2:
            r1, r2 = r2, r1
        parent[r1] = r2
        parity[r1] = p1 ^ p2 ^ fl
        applied.append((r1, r2, p1 ^ p2 ^ fl))
    if not applied:
        return clauses
    for r1, r2, fl in applied:
        undo.append(("eq", r1, r2, fl))
    nxt = []
    seen = set()
    for c in clauses:
        nc = []
        for l in c:
            v = abs(l)
            r, p = find(v)
            sgn = (1 if l > 0 else -1) * (-1 if p else 1)
            nc.append(sgn * r)
        t = _norm_clause(nc)
        if t is None:
            continue
        if not t:
            return None
        if t not in seen:
            seen.add(t)
            nxt.append(t)
    return nxt


def _gf2_step(clauses, assign, undo, deadline):
    groups = defaultdict(list)
    for c in clauses:
        k = len(c)
        if 1 <= k <= 5:
            key = tuple(abs(l) for l in c)
            groups[key].append(c)
    rows = []
    for key, clist in groups.items():
        k = len(key)
        if len(clist) != (1 << (k - 1)):
            continue
        p0 = sum(1 for l in clist[0] if l < 0) & 1
        ok = True
        for c in clist[1:]:
            if (sum(1 for l in c if l < 0) & 1) != p0:
                ok = False
                break
        if ok:
            mask = 0
            for v in key:
                mask |= (1 << v)
            rows.append((mask, 1 - p0))
    if not rows:
        return clauses, False
    basis = {}
    for mask, rhs in rows:
        if time.perf_counter() > deadline:
            raise _Timeout()
        while mask:
            piv = mask.bit_length() - 1
            if piv in basis:
                bm, br = basis[piv]
                mask ^= bm
                rhs ^= br
            else:
                basis[piv] = (mask, rhs)
                for op in list(basis.keys()):
                    if op != piv and ((basis[op][0] >> piv) & 1):
                        om, orhs = basis[op]
                        basis[op] = (om ^ mask, orhs ^ rhs)
                break
        else:
            if rhs:
                return None, True
    units = {}
    eqs = []
    for bm, br in basis.values():
        if bm == 0:
            if br:
                return None, True
            continue
        if (bm & (bm - 1)) == 0:
            v = bm.bit_length() - 1
            val = bool(br)
            if v in assign and assign[v] != val:
                return None, True
            if v in units and units[v] != val:
                return None, True
            units[v] = val
        else:
            lo = bm & -bm
            rem = bm ^ lo
            if rem and (rem & (rem - 1)) == 0:
                v_lo = lo.bit_length() - 1
                v_hi = rem.bit_length() - 1
                eqs.append((v_hi, v_lo, br))
    changed = False
    if units:
        for v, val in units.items():
            assign[v] = val
            undo.append(("unit", v, val))
        clauses = _unit_prop(clauses, assign, deadline)
        if clauses is None:
            return None, True
        changed = True
    if eqs:
        nc = _apply_equivs(clauses, eqs, undo)
        if nc is None:
            return None, True
        if nc != clauses:
            clauses = nc
            changed = True
    return clauses, changed


def _fold_parity_pairs(clauses, next_var, undo, folded_seen, deadline):
    groups = defaultdict(list)
    for c in clauses:
        if 2 <= len(c) <= 16:
            key = tuple(abs(l) for l in c)
            groups[key].append(c)
    votes = defaultdict(int)
    for clist in groups.values():
        m = len(clist)
        if m < 2 or m > 64:
            continue
        if time.perf_counter() > deadline:
            raise _Timeout()
        for i in range(m):
            c1 = clist[i]
            for j in range(i + 1, m):
                c2 = clist[j]
                diff = []
                for a, b in zip(c1, c2):
                    if a != b:
                        diff.append(abs(a))
                        if len(diff) > 2:
                            break
                if len(diff) == 2:
                    u, v = diff[0], diff[1]
                    if u > v:
                        u, v = v, u
                    votes[(u, v)] += 1
    if not votes:
        return clauses, next_var, False
    active = {i: c for i, c in enumerate(clauses)}
    var_cids = defaultdict(set)
    for cid, c in active.items():
        for l in c:
            var_cids[abs(l)].add(cid)
    next_cid = len(clauses)
    changed = False
    cand_pairs = sorted(votes.keys(), key=lambda p: -votes[p])
    for u, v in cand_pairs:
        if time.perf_counter() > deadline:
            raise _Timeout()
        both = var_cids[u] & var_cids[v]
        if len(both) < 2:
            continue
        by_rest = defaultdict(dict)
        for cid in both:
            c = active[cid]
            su = sv = 0
            rest = []
            for l in c:
                av = abs(l)
                if av == u:
                    su = 1 if l > 0 else -1
                elif av == v:
                    sv = 1 if l > 0 else -1
                else:
                    rest.append(l)
            by_rest[tuple(rest)][(su, sv)] = cid
        used = set()
        new_specs = []
        for rest, smap in by_rest.items():
            if (1, 1) in smap and (-1, -1) in smap:
                used.add(smap[(1, 1)])
                used.add(smap[(-1, -1)])
                new_specs.append((rest, 1))
            if (1, -1) in smap and (-1, 1) in smap:
                used.add(smap[(1, -1)])
                used.add(smap[(-1, 1)])
                new_specs.append((rest, -1))
        if not used:
            continue
        u_rem = bool(var_cids[u] - used)
        v_rem = bool(var_cids[v] - used)
        need_tseitin = u_rem and v_rem
        if need_tseitin:
            if (u, v) in folded_seen or len(new_specs) < 4:
                continue
        z = next_var
        next_var += 1
        folded_seen.add((u, v))
        for cid in used:
            c = active.pop(cid)
            for l in c:
                var_cids[abs(l)].discard(cid)
        add_list = []
        for rest, sgn in new_specs:
            nc = _norm_clause(rest + (sgn * z,))
            if nc is not None:
                add_list.append(nc)
        if need_tseitin:
            add_list.extend([
                _norm_clause((z, u, -v)),
                _norm_clause((z, -u, v)),
                _norm_clause((-z, u, v)),
                _norm_clause((-z, -u, -v)),
            ])
        else:
            if not u_rem:
                undo.append(("xor", u, v, z))
            else:
                undo.append(("xor", v, u, z))
        for nc in add_list:
            if nc is None:
                continue
            active[next_cid] = nc
            for l in nc:
                var_cids[abs(l)].add(next_cid)
            next_cid += 1
        changed = True
    if not changed:
        return clauses, next_var, False
    out = _normalize(active.values())
    return out, next_var, True


def _hall_unsat(clauses, deadline):
    adj = defaultdict(set)
    for c in clauses:
        if len(c) == 2:
            a, b = -c[0], -c[1]
            if a != b:
                adj[a].add(b)
                adj[b].add(a)
    if not adj:
        return False
    order = sorted(adj.keys(), key=lambda x: -len(adj[x]))
    cliques = []
    lit_to_cliques = defaultdict(list)
    covered = set()
    for l in order:
        if time.perf_counter() > deadline:
            raise _Timeout()
        if l in covered:
            continue
        clique = [l]
        nbs = sorted(adj[l], key=lambda x: -len(adj[x]))
        for nb in nbs:
            if all(nb in adj[x] for x in clique):
                clique.append(nb)
        if len(clique) >= 2:
            cid = len(cliques)
            cliques.append(clique)
            for x in clique:
                covered.add(x)
                lit_to_cliques[x].append(cid)
    if not cliques:
        return False
    pigeons = []
    used_lits = set()
    for c in sorted(clauses, key=len):
        if len(c) < 2:
            continue
        if all(l in lit_to_cliques and l not in used_lits for l in c):
            pigeons.append(c)
            for l in c:
                used_lits.add(l)
    if len(pigeons) <= 1:
        return False
    b_adj = []
    for c in pigeons:
        cset = set()
        for l in c:
            for cid in lit_to_cliques[l]:
                cset.add(cid)
        b_adj.append(list(cset))
    match_c = {}

    def dfs(u, vis):
        for cid in b_adj[u]:
            if cid in vis:
                continue
            vis.add(cid)
            if cid not in match_c or dfs(match_c[cid], vis):
                match_c[cid] = u
                return True
        return False

    matched = 0
    for i in range(len(pigeons)):
        if time.perf_counter() > deadline:
            raise _Timeout()
        if dfs(i, set()):
            matched += 1
        else:
            return True
    return matched < len(pigeons)


def _dpll(clauses, assign, deadline):
    clauses = _unit_prop(clauses, assign, deadline)
    if clauses is None:
        return None
    if not clauses:
        return assign
    scores = defaultdict(float)
    for c in clauses:
        w = 2.0 ** (-len(c))
        for l in c:
            scores[l] += w
    best_lit = max(scores.keys(), key=lambda l: scores[l])
    for branch in (best_lit, -best_lit):
        a2 = dict(assign)
        a2[abs(branch)] = (branch > 0)
        res = _dpll(clauses + [(branch,)], a2, deadline)
        if res is not None:
            return res
    return None


def _reconstruct(assign, undo, nvars):
    val = dict(assign)
    for item in reversed(undo):
        kind = item[0]
        if kind == "unit":
            _, v, b = item
            val[v] = b
        elif kind == "eq":
            _, v_elim, v_keep, fl = item
            val[v_elim] = bool(val.get(v_keep, False)) ^ bool(fl)
        elif kind == "xor":
            _, v_elim, v_other, z_var = item
            val[v_elim] = bool(val.get(v_other, False)) ^ bool(val.get(z_var, False))
    return {v: bool(val.get(v, False)) for v in range(1, nvars + 1)}


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + float(timeout_s)
    orig = [tuple(c) for c in clauses]
    if not orig:
        return "sat", {v: False for v in range(1, nvars + 1)}
    cur = _normalize(orig)
    if cur is None:
        return "unsat", None
    assign = {}
    undo = []
    next_var = nvars + 1
    folded_seen = set()
    try:
        for _ in range(32):
            cur = _unit_prop(cur, assign, deadline)
            if cur is None:
                return "unsat", None
            if not cur:
                model = _reconstruct(assign, undo, nvars)
                if _verify(orig, model):
                    return "sat", model
                return "unknown", None
            cur, ch1 = _gf2_step(cur, assign, undo, deadline)
            if cur is None:
                return "unsat", None
            cur, next_var, ch2 = _fold_parity_pairs(cur, next_var, undo, folded_seen, deadline)
            if cur is None:
                return "unsat", None
            if not ch1 and not ch2:
                break
        cur = _unit_prop(cur, assign, deadline)
        if cur is None:
            return "unsat", None
        if not cur:
            model = _reconstruct(assign, undo, nvars)
            if _verify(orig, model):
                return "sat", model
            return "unknown", None
        if _hall_unsat(cur, deadline):
            return "unsat", None
        res = _dpll(cur, assign, deadline)
        if res is None:
            return "unsat", None
        model = _reconstruct(res, undo, nvars)
        if _verify(orig, model):
            return "sat", model
        return "unknown", None
    except _Timeout:
        return "unknown", None
