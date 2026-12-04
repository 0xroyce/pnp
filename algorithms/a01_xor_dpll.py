"""F_2 Gaussian elimination on extracted CNF parity blocks + Jeroslow-Wang DPLL.

Tests whether algebraic reasoning over GF(2) breaks the resolution barrier:
  - Scans CNF clause groups on k in {2, 3, 4} variables; whenever 2^(k-1) distinct
    clauses share the same forbidden-assignment parity p, extracts the exact linear
    equation x_1 ^ ... ^ x_k = 1 - p (mod 2).
  - Reduces the linear system to RREF over GF(2) using Python int bitsets:
      * 0 = 1 row => immediate, sound UNSAT certificate in O(m * n / word) time.
      * Pure XOR formula => direct O(n^3) back-substitution SAT model.
      * Mixed CNF+XOR => propagates implied units & 2-variable equivalences into
        DPLL while enforcing RREF parity equations at leaves.
"""
import time

NAME = "a01_xor_dpll"


def _extract_xors(clauses):
    """Return (xor_rows, covered_clause_indices).

    Each xor_row is an int bitmask where bit v (1..nvars) is v's coefficient in GF(2)
    and bit 0 is the RHS parity.
    """
    groups = {}  # tuple(sorted_vars) -> {neg_parity: {sign_mask: [clause_idxs]}}
    for idx, cl in enumerate(clauses):
        # Deduplicate literals; skip tautological clauses
        vmap = {}
        taut = False
        for lit in cl:
            v = abs(lit)
            s = 1 if lit > 0 else -1
            if v in vmap and vmap[v] != s:
                taut = True
                break
            vmap[v] = s
        if taut:
            continue
        k = len(vmap)
        if k == 1:
            v, s = next(iter(vmap.items()))
            rhs = 1 if s > 0 else 0
            groups.setdefault((v,), {}).setdefault(1 - rhs, {})[0] = [idx]
        elif 2 <= k <= 4:
            vs = tuple(sorted(vmap))
            neg_mask = 0
            neg_count = 0
            for bit_i, v in enumerate(vs):
                if vmap[v] < 0:
                    neg_mask |= (1 << bit_i)
                    neg_count ^= 1
            groups.setdefault(vs, {}).setdefault(neg_count, {}).setdefault(neg_mask, []).append(idx)

    xor_rows = []
    covered = set()
    for vs, by_par in groups.items():
        k = len(vs)
        need = 1 if k == 1 else (1 << (k - 1))
        if 0 in by_par and 1 in by_par and len(by_par[0]) == need and len(by_par[1]) == need:
            # All 2^k clauses on vs present => immediate UNSAT (both parities forbidden)
            xor_rows.append(1)  # 0 = 1
            return xor_rows, covered
        for par, masks in by_par.items():
            if len(masks) == need:
                rhs = 1 - par
                row = rhs
                for v in vs:
                    row |= (1 << v)
                xor_rows.append(row)
                for idxs in masks.values():
                    covered.update(idxs)
    return xor_rows, covered


def _rref_gf2(rows, nvars):
    """In-place RREF over GF(2). Returns (consistent: bool, pivots: list[(pivot_var, row)])."""
    pivots = []
    used = []
    rows = [r for r in rows if r]
    for v in range(1, nvars + 1):
        bit = 1 << v
        piv_idx = None
        for i, r in enumerate(rows):
            if r & bit:
                piv_idx = i
                break
        if piv_idx is None:
            continue
        piv_row = rows.pop(piv_idx)
        # Eliminate bit from all other rows and already-chosen pivots
        for i in range(len(rows)):
            if rows[i] & bit:
                rows[i] ^= piv_row
        for i in range(len(used)):
            if used[i][1] & bit:
                used[i] = (used[i][0], used[i][1] ^ piv_row)
        used.append((v, piv_row))
    for r in rows:
        if r == 1:  # 0 = 1 contradiction
            return False, []
    return True, used


def solve(clauses, nvars, timeout_s=1.0, **kw):
    deadline = time.perf_counter() + timeout_s
    for cl in clauses:
        if not cl:
            return "unsat", None

    xor_rows, covered = _extract_xors(clauses)
    ok, pivots = _rref_gf2(xor_rows, nvars)
    if not ok:
        return "unsat", None

    residual = [cl for i, cl in enumerate(clauses) if i not in covered]
    if not residual:
        # Pure XOR system (every CNF clause entailed by RREF): solve directly in O(n)
        assign = {v: 0 for v in range(1, nvars + 1)}
        for pv, row in pivots:
            rhs = row & 1
            rest = row >> 1
            val = rhs
            # pv bit in `rest` is currently 0 in `assign`, so popcount of (rest & true_mask) gives sum
            for u in range(1, nvars + 1):
                if u != pv and ((row >> u) & 1) and assign[u]:
                    val ^= 1
            assign[pv] = val
        model = [v if assign[v] else -v for v in range(1, nvars + 1)]
        return "sat", model

    # Extract implied units and 2-variable equivalences from RREF to simplify residual CNF
    assign = {}
    equiv = {}  # pivot_var -> (free_var, xor_rhs) meaning pv = fv ^ rhs
    for pv, row in pivots:
        rhs = row & 1
        vars_mask = row >> 1
        deg = vars_mask.bit_count()
        if deg == 1:
            assign[pv] = 1 if rhs else -1
        elif deg == 2:
            other_mask = vars_mask ^ (1 << pv)
            fv = other_mask.bit_length()
            equiv[pv] = (fv, rhs)

    def remap_lit(lit):
        v = abs(lit)
        sign = 1 if lit > 0 else -1
        if v in equiv:
            fv, rhs = equiv[v]
            # pv_bool == fv_bool ^ rhs; if rhs == 1, pv_lit == -fv_lit
            if rhs == 1:
                sign = -sign
            v = fv
        return v if sign > 0 else -v

    simp_clauses = []
    for cl in clauses:
        new_cl = []
        taut = False
        seen = {}
        for lit in cl:
            ml = remap_lit(lit)
            mv = abs(ml)
            ms = 1 if ml > 0 else -1
            if mv in assign:
                if assign[mv] == ms:
                    taut = True
                    break
                continue
            if mv in seen:
                if seen[mv] != ms:
                    taut = True
                    break
                continue
            seen[mv] = ms
            new_cl.append(ml)
        if taut:
            continue
        if not new_cl:
            return "unsat", None
        simp_clauses.append(new_cl)

    def check_xor_pivots(cur_assign):
        for pv, row in pivots:
            parity = row & 1
            m = row >> 1
            u = 1
            while m:
                if m & 1:
                    val = cur_assign.get(u, 1)
                    if val > 0:
                        parity ^= 1
                m >>= 1
                u += 1
            if parity != 0:
                return False
        return True

    def expand_full(cur_assign):
        full = dict(cur_assign)
        for pv, (fv, rhs) in equiv.items():
            fval = full.get(fv, 1)
            full[pv] = -fval if rhs == 1 else fval
        for pv, row in pivots:
            if pv in full:
                continue
            rhs = row & 1
            val = rhs
            for u in range(1, nvars + 1):
                if u != pv and ((row >> u) & 1) and full.get(u, 1) > 0:
                    val ^= 1
            full[pv] = 1 if val else -1
        return full

    pivot_higher = {pv for pv, row in pivots if (row >> 1).bit_count() >= 3}

    def propagate():
        changed = True
        while changed:
            changed = False
            if time.perf_counter() > deadline:
                raise TimeoutError
            for cl in simp_clauses:
                unassigned = []
                satisfied = False
                for lit in cl:
                    val = assign.get(abs(lit))
                    if val is None:
                        unassigned.append(lit)
                    elif (val > 0) == (lit > 0):
                        satisfied = True
                        break
                if satisfied:
                    continue
                if not unassigned:
                    return False
                if len(unassigned) == 1:
                    lit = unassigned[0]
                    assign[abs(lit)] = 1 if lit > 0 else -1
                    changed = True
        return True

    def pick():
        score = {}
        for cl in simp_clauses:
            un = [l for l in cl if abs(l) not in assign]
            if not un:
                continue
            w = 2.0 ** -len(un)
            for lit in un:
                score[lit] = score.get(lit, 0.0) + w
        if not score:
            return None
        return abs(max(score, key=score.get))

    def search():
        if not propagate():
            return False
        v = pick()
        if v is None:
            if not pivot_higher:
                return True
            full = expand_full(assign)
            return check_xor_pivots(full)
        for val in (1, -1):
            trail = dict(assign)
            assign[v] = val
            if search():
                return True
            assign.clear()
            assign.update(trail)
            if time.perf_counter() > deadline:
                raise TimeoutError
        return False

    try:
        if search():
            full = expand_full(assign)
            model = [v if full.get(v, 1) > 0 else -v for v in range(1, nvars + 1)]
            return "sat", model
        return "unsat", None
    except (TimeoutError, RecursionError):
        return "unknown", None
