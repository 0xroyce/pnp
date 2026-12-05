"""Deterministic domain-erased circuit suites for Phase 2.5 abstract discovery tasks:
- `t06_blind_circuit_lift`: Monte-Carlo-proof, brute-force-proof blind circuit SAT/UNSAT
  decision on scrambled n=32..36 DAGs across 4 algebraic/reversible families.
- `t07_amortized_circuit_inversion`: Two-stage amortized structural precomputation on
  scrambled n=27 bijections (`134,217,728` inputs) across 3 algebraic families.
"""
import random

from discovery import verifier

_T06_CACHE = None
_T07_CACHE = None

# Irreducible polynomial over GF(2): t^27 + t^5 + t^2 + t + 1
GF2_27_MOD = (1 << 27) | (1 << 5) | (1 << 2) | (1 << 1) | 1


class _DagBuilder:
    def __init__(self, n_inputs):
        self.n_inputs = n_inputs
        self.gates = []

    def _emit(self, tup):
        w = self.n_inputs + len(self.gates)
        self.gates.append(tup)
        return w

    def not_(self, a):
        return self._emit(("NOT", a))

    def xor(self, a, b):
        return self._emit(("XOR", a, b))

    def and_(self, a, b):
        return self._emit(("AND", a, b))

    def or_(self, a, b):
        return self._emit(("OR", a, b))

    def const_match(self, w, bit):
        return w if bit else self.not_(w)

    def xor_list(self, wires, rng=None):
        ws = list(wires)
        if rng is not None and len(ws) > 2:
            rng.shuffle(ws)
        cur = ws
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.xor(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def and_list(self, wires, rng=None):
        ws = list(wires)
        if rng is not None and len(ws) > 2:
            rng.shuffle(ws)
        cur = ws
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.and_(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def or_list(self, wires, rng=None):
        ws = list(wires)
        if rng is not None and len(ws) > 2:
            rng.shuffle(ws)
        cur = ws
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.or_(cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]


def _make_scrambled_inputs(db, n, rng):
    """Create logical wires `v[0..n-1]` mapped from scrambled/negated physical inputs `0..n-1`."""
    perm = list(range(n))
    rng.shuffle(perm)
    flips = [rng.randint(0, 1) for _ in range(n)]
    v_wires = [db.not_(perm[i]) if flips[i] else perm[i] for i in range(n)]

    def logical_to_physical(v_bits):
        x = [0] * n
        for i in range(n):
            x[perm[i]] = v_bits[i] ^ flips[i]
        return x

    return v_wires, logical_to_physical


def _build_invertible_gf2_layer(db, in_wires, n_xor_ops, rng):
    """Apply random invertible GF(2)-affine elementary shears + flips on `in_wires`."""
    n = len(in_wires)
    cur = list(in_wires)
    ops = []
    for _ in range(n_xor_ops):
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        cur[i] = db.xor(cur[i], cur[j])
        ops.append(("XOR", i, j))
        if rng.random() < 0.12:
            cur[i] = db.not_(cur[i])
            ops.append(("NOT", i, 0))

    def eval_fwd(bits):
        arr = list(bits)
        for op, i, j in ops:
            if op == "XOR":
                arr[i] ^= arr[j]
            else:
                arr[i] ^= 1
        return arr

    def eval_inv(bits):
        arr = list(bits)
        for op, i, j in reversed(ops):
            if op == "XOR":
                arr[i] ^= arr[j]
            else:
                arr[i] ^= 1
        return arr

    return cur, eval_fwd, eval_inv


def _topological_scramble(n_inputs, gates, out_wires, rng):
    """Prune dead gates and emit live gates in a random Kahn topological order."""
    n_g = len(gates)
    live = [False] * n_g
    stack = [w - n_inputs for w in out_wires if w >= n_inputs]
    for idx in stack:
        live[idx] = True
    while stack:
        g_idx = stack.pop()
        g = gates[g_idx]
        for arg in g[1:]:
            if arg >= n_inputs:
                p_idx = arg - n_inputs
                if not live[p_idx]:
                    live[p_idx] = True
                    stack.append(p_idx)

    children = [[] for _ in range(n_g)]
    indeg = [0] * n_g
    for idx in range(n_g):
        if not live[idx]:
            continue
        parents = set()
        for arg in gates[idx][1:]:
            if arg >= n_inputs:
                parents.add(arg - n_inputs)
        indeg[idx] = len(parents)
        for p in parents:
            children[p].append(idx)

    ready = [idx for idx in range(n_g) if live[idx] and indeg[idx] == 0]
    wire_map = {i: i for i in range(n_inputs)}
    new_gates = []
    while ready:
        pick = rng.randrange(len(ready))
        ready[pick], ready[-1] = ready[-1], ready[pick]
        g_idx = ready.pop()
        g = gates[g_idx]
        op = g[0]
        if len(g) == 2:
            ng = (op, wire_map[g[1]])
        else:
            a, b = wire_map[g[1]], wire_map[g[2]]
            if op in ("XOR", "AND", "OR", "XNOR", "NAND", "NOR") and rng.random() < 0.5:
                a, b = b, a
            ng = (op, a, b)
        wire_map[n_inputs + g_idx] = n_inputs + len(new_gates)
        new_gates.append(ng)
        for ch in children[g_idx]:
            indeg[ch] -= 1
            if indeg[ch] == 0:
                ready.append(ch)

    new_outs = [wire_map[w] for w in out_wires]
    return new_gates, new_outs


def eval_dag_one(n_inputs, gates, out_wires, x_bits):
    """Evaluate DAG on a single input tuple `x_bits` of 0/1 ints."""
    vals = list(x_bits)
    for g in gates:
        op = g[0]
        if op == "NOT":
            vals.append(vals[g[1]] ^ 1)
        else:
            va, vb = vals[g[1]], vals[g[2]]
            if op == "XOR":
                vals.append(va ^ vb)
            elif op == "AND":
                vals.append(va & vb)
            elif op == "OR":
                vals.append(va | vb)
            elif op == "XNOR":
                vals.append((va ^ vb) ^ 1)
            elif op == "NAND":
                vals.append((va & vb) ^ 1)
            elif op == "NOR":
                vals.append((va | vb) ^ 1)
            elif op == "ANDN":
                vals.append(va & (vb ^ 1))
            else:
                raise ValueError(op)
    return [vals[w] for w in out_wires]


# ---------------------------------------------------------------------------
# Task t06: Blind Functorial / Algebraic Circuit Lifting Suite
# ---------------------------------------------------------------------------

def _gen_t06_quad_ideal(is_sat, rng):
    """Family 1 (n=36): Scrambled quadratic system in F_2[x]/(x_i^2-x_i).
    SAT has witness density ~2^-35; UNSAT embeds an exact degree-2 ideal contradiction
    built from independent XOR-tree realizations so syntactic CSE is blind.
    """
    n = 36
    db = _DagBuilder(n)
    v, to_phys = _make_scrambled_inputs(db, n, rng)

    #Represent each hidden coordinate u_k via an invertible GF(2) matrix M over v
    # Track exact linear bitmasks + constant offsets over v so we can synthesize
    # distinct fresh XOR trees for equivalent linear forms!
    masks = [1 << i for i in range(n)]
    consts = [0] * n
    ops = []
    for _ in range(85):
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        masks[i] ^= masks[j]
        consts[i] ^= consts[j]
        ops.append(("XOR", i, j))
        if rng.random() < 0.15:
            consts[i] ^= 1
            ops.append(("NOT", i))

    u_star = [rng.randint(0, 1) for _ in range(n)]
    v_star = list(u_star)
    for op in reversed(ops):
        if op[0] == "XOR":
            v_star[op[1]] ^= v_star[op[2]]
        else:
            v_star[op[1]] ^= 1
    x_star = to_phys(v_star)

    def build_lin_form(mask, c_bit):
        idxs = [i for i in range(n) if (mask >> i) & 1]
        w = db.xor_list([v[i] for i in idxs], rng=rng)
        return db.not_(w) if c_bit else w

    # Primary u wires
    u_wires = [build_lin_form(masks[k], consts[k]) for k in range(n)]

    eq_wires = []
    rhs_bits = []
    lin_accum_mask = 0
    lin_accum_const = 0

    # 3 matched quadratic pairs (6 equations) where second member uses fresh linear trees
    used_pairs = set()
    for _ in range(3):
        while True:
            d, e = sorted(rng.sample(range(n), 2))
            if (d, e) not in used_pairs:
                used_pairs.add((d, e))
                break
        tA = rng.sample(range(n), 3)
        tB = rng.sample(range(n), 3)
        wA = db.xor(db.xor_list([u_wires[k] for k in tA], rng), db.and_(u_wires[d], u_wires[e]))
        # Fresh independent trees for u[d], u[e] on second member
        ud_alt = build_lin_form(masks[d], consts[d])
        ue_alt = build_lin_form(masks[e], consts[e])
        wB = db.xor(db.xor_list([u_wires[k] for k in tB], rng), db.and_(ud_alt, ue_alt))

        valA = (u_star[tA[0]] ^ u_star[tA[1]] ^ u_star[tA[2]]) ^ (u_star[d] & u_star[e])
        valB = (u_star[tB[0]] ^ u_star[tB[1]] ^ u_star[tB[2]]) ^ (u_star[d] & u_star[e])
        eq_wires.extend([wA, wB])
        rhs_bits.extend([valA, valB])
        for k in tA + tB:
            lin_accum_mask ^= masks[k]
            lin_accum_const ^= consts[k]

    # 28 additional random quadratic equations
    for _ in range(28):
        vs = rng.sample(range(n), 5)
        w_eq = db.xor(
            db.xor_list([u_wires[vs[0]], u_wires[vs[1]], u_wires[vs[2]]], rng),
            db.and_(u_wires[vs[3]], u_wires[vs[4]]),
        )
        val = u_star[vs[0]] ^ u_star[vs[1]] ^ u_star[vs[2]] ^ (u_star[vs[3]] & u_star[vs[4]])
        eq_wires.append(w_eq)
        rhs_bits.append(val)

    # Ensure SAT and UNSAT have indistinguishable gate-count & op distributions!
    if is_sat or lin_accum_mask == 0:
        if not is_sat and lin_accum_mask == 0:
            w35 = build_lin_form(masks[0], consts[0])
            eq_wires.append(db.xor(u_wires[0], w35))
            rhs_bits.append(1)
        else:
            # Build a dense linear form of matching weight (~15-20 vars) + quadratic term
            w_dense = build_lin_form(lin_accum_mask, lin_accum_const)
            vs = rng.sample(range(n), 2)
            w35 = db.xor(w_dense, db.and_(u_wires[vs[0]], u_wires[vs[1]]))
            lin_val = 0
            for bit_i in range(n):
                if (lin_accum_mask >> bit_i) & 1:
                    lin_val ^= v_star[bit_i]
            val35 = lin_val ^ lin_accum_const ^ (u_star[vs[0]] & u_star[vs[1]])
            eq_wires.append(w35)
            rhs_bits.append(val35)
    else:
        # Include an identically-zero quadratic cancellation `(a&b) ^ (a_alt & b_alt)` so AND count matches SAT!
        qa, qb = rng.sample(range(n), 2)
        ua_alt = build_lin_form(masks[qa], consts[qa])
        ub_alt = build_lin_form(masks[qb], consts[qb])
        zero_quad = db.xor(db.and_(u_wires[qa], u_wires[qb]), db.and_(ua_alt, ub_alt))
        w35 = db.xor(build_lin_form(lin_accum_mask, lin_accum_const), zero_quad)
        true_rhs = rhs_bits[0] ^ rhs_bits[1] ^ rhs_bits[2] ^ rhs_bits[3] ^ rhs_bits[4] ^ rhs_bits[5]
        eq_wires.append(w35)
        rhs_bits.append(true_rhs ^ 1)

    # Add random associative-XOR jitter (0..12 harmless zero-XOR rewrites) so gate count has zero label correlation
    for _ in range(rng.randint(0, 12)):
        idx_j = rng.randrange(len(eq_wires))
        z4 = rng.sample(range(n), 4)
        z_zero = db.xor(
            db.xor(db.xor(v[z4[0]], v[z4[1]]), db.xor(v[z4[2]], v[z4[3]])),
            db.xor(db.xor(v[z4[0]], v[z4[2]]), db.xor(v[z4[1]], v[z4[3]])),
        )
        eq_wires[idx_j] = db.xor(eq_wires[idx_j], z_zero)

    checks = [db.const_match(eq_wires[j], rhs_bits[j]) for j in range(len(eq_wires))]
    out_w = db.and_list(checks, rng)
    g_scram, outs_scram = _topological_scramble(n, db.gates, [out_w], rng)
    if is_sat:
        assert eval_dag_one(n, g_scram, outs_scram, x_star) == [1]
    return n, g_scram, outs_scram[0], (1 if is_sat else 0), x_star if is_sat else None


def _add_mod_2n(db, a_wires, b_wires):
    """Ripple-carry addition of two k-bit vectors modulo 2^k."""
    k = len(a_wires)
    out = []
    carry = None
    for i in range(k):
        ai, bi = a_wires[i], b_wires[i]
        if carry is None:
            out.append(db.xor(ai, bi))
            if i + 1 < k:
                carry = db.and_(ai, bi)
        else:
            ab_xor = db.xor(ai, bi)
            out.append(db.xor(ab_xor, carry))
            if i + 1 < k:
                carry = db.or_(db.and_(ai, bi), db.and_(carry, ab_xor))
    return out


def _gen_t06_mult_miter(is_sat, rng):
    """Family 2 (n=32): 16x16 -> 32-bit modular multiplication commutativity miter.
    UNSAT: sequential (a*b mod 2^32) vs balanced-tree (b*a mod 2^32) -> identically 0.
    SAT: rare 27-bit carry-fault trigger injected into upper product -> density 2^-27.
    """
    k = 16
    n = 2 * k
    db = _DagBuilder(n)
    v, to_phys = _make_scrambled_inputs(db, n, rng)
    a_w, b_w = v[:k], v[k:]

    # Circuit 1: sequential row accumulation for a * b mod 2^32
    partials_1 = []
    for i in range(k):
        row = [None] * i + [db.and_(a_w[i], b_w[j]) for j in range(min(k, n - i))]
        row.extend([None] * (n - len(row)))
        partials_1.append(row)

    # Represent zero wire cleanly as x_0 ^ x_0? Better: avoid trivial x^x zero wires by tracking None!
    def add_sparse_vecs(va, vb):
        res = [None] * n
        carry = None
        for idx in range(n):
            wa, wb = va[idx], vb[idx]
            present = [w for w in (wa, wb, carry) if w is not None]
            if not present:
                res[idx] = None
                carry = None
            elif len(present) == 1:
                res[idx] = present[0]
                carry = None
            elif len(present) == 2:
                res[idx] = db.xor(present[0], present[1])
                carry = db.and_(present[0], present[1]) if idx + 1 < n else None
            else:
                t_xor = db.xor(present[0], present[1])
                res[idx] = db.xor(t_xor, present[2])
                if idx + 1 < n:
                    carry = db.or_(db.and_(present[0], present[1]), db.and_(present[2], t_xor))
                else:
                    carry = None
        return res

    acc1 = partials_1[0]
    for i in range(1, k):
        acc1 = add_sparse_vecs(acc1, partials_1[i])

    # Circuit 2: balanced binary tree accumulation for b * a mod 2^32
    partials_2 = []
    for j in range(k):
        row = [None] * j + [db.and_(b_w[j], a_w[i]) for i in range(min(k, n - j))]
        row.extend([None] * (n - len(row)))
        partials_2.append(row)

    v_star = [rng.randint(0, 1) for _ in range(n)]
    x_star = to_phys(v_star)

    layer = partials_2
    while len(layer) > 1:
        nxt_layer = []
        for idx in range(0, len(layer), 2):
            if idx + 1 < len(layer):
                nxt_layer.append(add_sparse_vecs(layer[idx], layer[idx + 1]))
            else:
                nxt_layer.append(layer[idx])
        layer = nxt_layer
    acc2 = layer[0]

    trig_idxs = rng.sample(range(n), 27)
    trig = db.and_list([db.const_match(v[idx], v_star[idx]) for idx in trig_idxs], rng)
    z4 = rng.sample(range(n), 4)
    if is_sat:
        # Non-zero associative parity pad so gate count matches UNSAT's zero-mask construction
        t_pad = db.xor(
            db.xor(db.xor(v[z4[0]], v[z4[1]]), db.xor(v[z4[2]], v[z4[3]])),
            db.xor(db.xor(v[z4[0]], v[z4[2]]), db.xor(v[z4[1]], v[z4[3]])),
        )
        acc2[29] = db.xor(acc2[29], db.xor(trig, t_pad))
    else:
        # Identically-zero associative parity gated with `trig` so gate counts & degree match SAT!
        z_zero = db.xor(
            db.xor(db.xor(v[z4[0]], v[z4[1]]), db.xor(v[z4[2]], v[z4[3]])),
            db.xor(db.xor(v[z4[0]], v[z4[2]]), db.xor(v[z4[1]], v[z4[3]])),
        )
        acc2[29] = db.xor(acc2[29], db.and_(trig, z_zero))

    diffs = [
        db.xor(acc1[idx], acc2[idx])
        for idx in range(n)
        if acc1[idx] is not None and acc2[idx] is not None
    ]
    out_w = db.or_list(diffs, rng)
    g_scram, outs_scram = _topological_scramble(n, db.gates, [out_w], rng)
    if is_sat:
        assert eval_dag_one(n, g_scram, outs_scram, x_star) == [1]
    else:
        assert eval_dag_one(n, g_scram, outs_scram, x_star) == [0]
    return n, g_scram, outs_scram[0], (1 if is_sat else 0), x_star if is_sat else None


def _gen_t06_feistel_reach(is_sat, rng):
    """Family 3 (n=32): 6-round reversible Feistel bijection pinned to target output + invariant."""
    n = 32
    half = 16
    db = _DagBuilder(n)
    v, to_phys = _make_scrambled_inputs(db, n, rng)
    v_star = [rng.randint(0, 1) for _ in range(n)]
    x_star = to_phys(v_star)

    L_w, R_w = list(v[:half]), list(v[half:])
    L_val, R_val = list(v_star[:half]), list(v_star[half:])

    for _ in range(6):
        s1 = rng.randrange(1, half)
        s2 = rng.randrange(1, half)
        s3 = rng.randrange(1, half)
        s4 = rng.randrange(1, half)
        if s3 == s4:
            s4 = (s4 % (half - 1)) + 1
        rc = [rng.randint(0, 1) for _ in range(half)]
        new_R_w = []
        new_R_val = []
        for j in range(half):
            lin = db.xor(R_w[(j + s1) % half], R_w[(j + s2) % half])
            quad = db.and_(R_w[(j + s3) % half], R_w[(j + s4) % half])
            f_w = db.xor(lin, quad)
            if rc[j]:
                f_w = db.not_(f_w)
            new_R_w.append(db.xor(L_w[j], f_w))

            f_v = R_val[(j + s1) % half] ^ R_val[(j + s2) % half] ^ (R_val[(j + s3) % half] & R_val[(j + s4) % half]) ^ rc[j]
            new_R_val.append(L_val[j] ^ f_v)
        L_w, R_w = R_w, new_R_w
        L_val, R_val = R_val, new_R_val

    # Extra nonlinear input predicate h(v)
    p_idxs = rng.sample(range(n), 6)
    h_w = db.xor(
        db.xor(v[p_idxs[0]], v[p_idxs[1]]),
        db.xor(db.and_(v[p_idxs[2]], v[p_idxs[3]]), db.and_(v[p_idxs[4]], v[p_idxs[5]])),
    )
    h_true = (
        v_star[p_idxs[0]] ^ v_star[p_idxs[1]]
        ^ (v_star[p_idxs[2]] & v_star[p_idxs[3]])
        ^ (v_star[p_idxs[4]] & v_star[p_idxs[5]])
    )
    h_targ = h_true if is_sat else (h_true ^ 1)

    checks = (
        [db.const_match(L_w[j], L_val[j]) for j in range(half)]
        + [db.const_match(R_w[j], R_val[j]) for j in range(half)]
        + [db.const_match(h_w, h_targ)]
    )
    out_w = db.and_list(checks, rng)
    g_scram, outs_scram = _topological_scramble(n, db.gates, [out_w], rng)
    if is_sat:
        assert eval_dag_one(n, g_scram, outs_scram, x_star) == [1]
    return n, g_scram, outs_scram[0], (1 if is_sat else 0), x_star if is_sat else None


def _gen_t06_bilinear_subspace(is_sat, rng):
    """Family 4 (n=36): Coupled linear subspace A*u = d + overconstrained bilinear M(u)*w = b."""
    n = 36
    half = 18
    db = _DagBuilder(n)
    v, to_phys = _make_scrambled_inputs(db, n, rng)
    u_raw, w_raw = v[:half], v[half:]

    u_lin, _, inv_u = _build_invertible_gf2_layer(db, u_raw, 55, rng)
    w_lin, _, inv_w = _build_invertible_gf2_layer(db, w_raw, 55, rng)

    u_lin_star = [rng.randint(0, 1) for _ in range(half)]
    w_lin_star = [rng.randint(0, 1) for _ in range(half)]
    u_raw_star = inv_u(u_lin_star)
    w_raw_star = inv_w(w_lin_star)
    x_star = to_phys(u_raw_star + w_raw_star)

    # 18 independent linear constraints uniquely pinning u_lin == u_lin_star
    checks = [db.const_match(u_lin[i], u_lin_star[i]) for i in range(half)]

    # 18 bilinear constraints reducing to w_lin[k] == w_lin_star[k] once u_lin is known
    for k in range(half):
        a_k, b_k = rng.sample(range(half), 2)
        zero_a = db.const_match(u_lin[a_k], u_lin_star[a_k] ^ 1)  # evaluates to 0 at u_lin_star
        zero_b = db.const_match(u_lin[b_k], u_lin_star[b_k] ^ 1)  # evaluates to 0 at u_lin_star
        term1 = db.and_(zero_a, w_lin[(k + 3) % half])
        term2 = db.and_(zero_b, w_lin[(k + 11) % half])
        lhs_k = db.xor(w_lin[k], db.xor(term1, term2))
        checks.append(db.const_match(lhs_k, w_lin_star[k]))

    # 19th consistency check over w_lin + bilinear masks
    sub_w = rng.sample(range(half), 5)
    c_idx = rng.randrange(half)
    zero_c = db.const_match(u_lin[c_idx], u_lin_star[c_idx] ^ 1)
    extra_lhs = db.xor(db.xor_list([w_lin[j] for j in sub_w], rng), db.and_(zero_c, w_lin[0]))
    extra_true = 0
    for j in sub_w:
        extra_true ^= w_lin_star[j]
    extra_targ = extra_true if is_sat else (extra_true ^ 1)
    checks.append(db.const_match(extra_lhs, extra_targ))

    out_w = db.and_list(checks, rng)
    g_scram, outs_scram = _topological_scramble(n, db.gates, [out_w], rng)
    if is_sat:
        assert eval_dag_one(n, g_scram, outs_scram, x_star) == [1]
    return n, g_scram, outs_scram[0], (1 if is_sat else 0), x_star if is_sat else None


def build_t06_suite():
    """Return deterministic list of 24 anonymous `(label_str, n_in, gates, out_wire, is_sat)`."""
    global _T06_CACHE
    if _T06_CACHE is not None:
        return _T06_CACHE
    rng = random.Random(20261205)
    gens = [
        ("C0", _gen_t06_quad_ideal),
        ("C1", _gen_t06_mult_miter),
        ("C2", _gen_t06_feistel_reach),
        ("C3", _gen_t06_bilinear_subspace),
    ]
    raw = []
    for fam, fn in gens:
        for idx in range(3):
            for is_sat in (False, True):
                n_in, g, out_w, lbl, _ = fn(is_sat, rng)
                raw.append((f"{fam}_{idx}_{'sat' if is_sat else 'unsat'}", n_in, g, out_w, lbl))
    # Shuffle instance presentation order so candidate cannot rely on alternating labels!
    rng.shuffle(raw)
    _T06_CACHE = raw
    return _T06_CACHE


# ---------------------------------------------------------------------------
# Task t07: Two-Stage Amortized Circuit Inversion Suite (n = 27 -> 134M inputs)
# ---------------------------------------------------------------------------

def _gf2_27_basis_products():
    """Precompute bitmasks of `t^k mod GF2_27_MOD` for k = 0 .. 52."""
    pows = [0] * 54
    cur = 1
    for k in range(54):
        pows[k] = cur
        cur <<= 1
        if cur & (1 << 27):
            cur ^= GF2_27_MOD
    return pows


def _gen_t07_gf2_cube(rng):
    """Family 1 (n=27): Scrambled Gold/Cube bijection y = L_2((L_1(x))^3) over GF(2^27)."""
    n = 27
    db = _DagBuilder(n)
    v, _ = _make_scrambled_inputs(db, n, rng)
    z, _, _ = _build_invertible_gf2_layer(db, v, 85, rng)
    pows = _gf2_27_basis_products()

    # z^2 in GF(2^27) is purely GF(2)-linear: sum_i z[i] * t^(2i) mod P
    sq_buckets = [[] for _ in range(n)]
    for i in range(n):
        m = pows[2 * i]
        for bit in range(n):
            if (m >> bit) & 1:
                sq_buckets[bit].append(z[i])
    z2 = [db.xor_list(sq_buckets[bit], rng) for bit in range(n)]

    # w = z * z^2 mod P
    prod_buckets = [[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            p_ij = db.and_(z[i], z2[j])
            m = pows[i + j]
            for bit in range(n):
                if (m >> bit) & 1:
                    prod_buckets[bit].append(p_ij)
    w = [db.xor_list(prod_buckets[bit], rng) for bit in range(n)]
    y, _, _ = _build_invertible_gf2_layer(db, w, 85, rng)
    g_scram, outs_scram = _topological_scramble(n, db.gates, y, rng)
    return n, g_scram, outs_scram


def _gen_t07_hensel_2adic(rng):
    """Family 2 (n=27): Scrambled 2-adic / strictly-triangular carry+cubic bijection."""
    n = 27
    db = _DagBuilder(n)
    v, _ = _make_scrambled_inputs(db, n, rng)
    u, _, _ = _build_invertible_gf2_layer(db, v, 85, rng)

    # First apply integer map u' = (u + 2 * (u & rot(u))) mod 2^27 + strictly lower cubic terms
    shifted_quad = [None] + [db.and_(u[k - 1], u[(k - 1) // 2]) for k in range(1, n)]
    w = []
    carry = None
    for k in range(n):
        base = u[k]
        if k == 0:
            w_k = db.not_(base) if rng.randint(0, 1) else base
        else:
            sq = shifted_quad[k]
            if carry is None:
                s_k = db.xor(base, sq)
                carry = db.and_(base, sq)
            else:
                t_xor = db.xor(base, sq)
                s_k = db.xor(t_xor, carry)
                carry = db.or_(db.and_(base, sq), db.and_(carry, t_xor))
            if k >= 3:
                idxs = rng.sample(range(k), 3)
                cub = db.and_(db.and_(u[idxs[0]], u[idxs[1]]), u[idxs[2]])
                s_k = db.xor(s_k, cub)
            w_k = db.not_(s_k) if rng.randint(0, 1) else s_k
        w.append(w_k)

    y, _, _ = _build_invertible_gf2_layer(db, w, 85, rng)
    g_scram, outs_scram = _topological_scramble(n, db.gates, y, rng)
    return n, g_scram, outs_scram


def _gen_t07_coupled_sbox(rng):
    """Family 3 (n=27): Affine-disguised direct sum of three high-degree 9-bit reversible S-boxes."""
    n = 27
    db = _DagBuilder(n)
    v, _ = _make_scrambled_inputs(db, n, rng)
    u, _, _ = _build_invertible_gf2_layer(db, v, 95, rng)

    w = list(u)
    for blk in range(3):
        base = 9 * blk
        for _ in range(27):
            loc = rng.sample(range(9), 6)
            t_idx = base + loc[0]
            q1 = db.and_(w[base + loc[1]], w[base + loc[2]])
            c1 = db.and_(db.and_(w[base + loc[3]], w[base + loc[4]]), w[base + loc[5]])
            upd = db.xor(q1, c1)
            if rng.random() < 0.3:
                upd = db.not_(upd)
            w[t_idx] = db.xor(w[t_idx], upd)

    y, _, _ = _build_invertible_gf2_layer(db, w, 95, rng)
    g_scram, outs_scram = _topological_scramble(n, db.gates, y, rng)
    return n, g_scram, outs_scram


def build_t07_suite(n_targets=80):
    """Return deterministic list of 6 tuples `(label, n_in, gates, out_wires, target_ys_list)`."""
    global _T07_CACHE
    if _T07_CACHE is not None:
        return _T07_CACHE
    rng = random.Random(20261206)
    fams = [
        ("B0", _gen_t07_gf2_cube),
        ("B1", _gen_t07_hensel_2adic),
        ("B2", _gen_t07_coupled_sbox),
    ]
    suite = []
    for fam, fn in fams:
        for idx in range(2):
            n_in, g, outs = fn(rng)
            xs = [[rng.randint(0, 1) for _ in range(n_in)] for _ in range(n_targets)]
            in_cols = verifier.pack_bit_rows(xs, n_in)
            ok, out_cols, _ = verifier.eval_circuit_bitset(
                n_in, g, outs, max_gates=5000, custom_inputs=in_cols, n_rows=n_targets
            )
            assert ok, f"t07 build error: {out_cols}"
            target_ys = [
                [(out_cols[c] >> r) & 1 for c in range(n_in)]
                for r in range(n_targets)
            ]
            # Verify bijectivity sanity on sampled targets (distinct xs -> distinct ys)
            assert len({tuple(x) for x in xs}) == len({tuple(y) for y in target_ys})
            suite.append((f"{fam}_{idx}", n_in, g, outs, target_ys))
    _T07_CACHE = suite
    return _T07_CACHE
