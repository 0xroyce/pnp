# Champion for t07_amortized_circuit_inversion
# Score: 1.1  |  exact=480/480 (100.0%), bit_acc=1.000, pre=0.55s, inv=128.7ms ({'B0': '160/160', 'B1': '160/160', 'B2': '160/160'})
# Origin: gen=64 island=1 (Prune dead dual_quad_x and deg3_inv fallbacks and replace black-box finite-difference Jacobians with exact formal gate-level Leibniz automatic differentiation over GF(2) (with random-combination invertible base Jacobian) for MeatAxe block-diagonal and block-flag decomposition.)

"""Two-Stage Amortized Structural Circuit Inverter (`t07_amortized_circuit_inversion`)."""
import random

_OP_MAP = {"XOR": 0, "AND": 1, "OR": 2, "XNOR": 3, "NAND": 4, "NOR": 5, "ANDN": 6, "NOT": 7}


def _compile_circuit(n_inputs, gates, out_wires):
    comp = [(_OP_MAP[g[0]], g[1], 0 if g[0] == "NOT" else g[2]) for g in gates]
    return (n_inputs, comp, tuple(out_wires))


def _eval_batch(compiled, x_list):
    n_inputs, comp, out_wires = compiled
    m = len(x_list)
    if m == 0:
        return []
    mask = (1 << m) - 1
    vals = [0] * (n_inputs + len(comp))
    for idx, x in enumerate(x_list):
        bit = 1 << idx
        tmp = x
        while tmp:
            lsb = tmp & -tmp
            vals[lsb.bit_length() - 1] |= bit
            tmp ^= lsb
    pos = n_inputs
    for op_id, a, b in comp:
        va = vals[a]
        if op_id == 0: vals[pos] = va ^ vals[b]
        elif op_id == 1: vals[pos] = va & vals[b]
        elif op_id == 2: vals[pos] = va | vals[b]
        elif op_id == 3: vals[pos] = (va ^ vals[b]) ^ mask
        elif op_id == 4: vals[pos] = (va & vals[b]) ^ mask
        elif op_id == 5: vals[pos] = (va | vals[b]) ^ mask
        elif op_id == 6: vals[pos] = va & (vals[b] ^ mask)
        else: vals[pos] = va ^ mask
        pos += 1
    ys = [0] * m
    for j, w in enumerate(out_wires):
        vw = vals[w]
        jbit = 1 << j
        while vw:
            lsb = vw & -vw
            ys[lsb.bit_length() - 1] |= jbit
            vw ^= lsb
    return ys


def _eval_single(compiled, x_int):
    n_inputs, comp, out_wires = compiled
    vals = [0] * (n_inputs + len(comp))
    for i in range(n_inputs):
        vals[i] = (x_int >> i) & 1
    pos = n_inputs
    for op_id, a, b in comp:
        va = vals[a]
        if op_id == 0: vals[pos] = va ^ vals[b]
        elif op_id == 1: vals[pos] = va & vals[b]
        elif op_id == 2: vals[pos] = va | vals[b]
        elif op_id == 3: vals[pos] = (va ^ vals[b]) ^ 1
        elif op_id == 4: vals[pos] = (va & vals[b]) ^ 1
        elif op_id == 5: vals[pos] = (va | vals[b]) ^ 1
        elif op_id == 6: vals[pos] = va & (vals[b] ^ 1)
        else: vals[pos] = va ^ 1
        pos += 1
    y = 0
    for j, w in enumerate(out_wires):
        if vals[w]:
            y |= (1 << j)
    return y


def _formal_jacobian_cols(compiled, n, x_int):
    """Exact formal gate-level Leibniz AD over GF(2), returning DF(x) as column bitmasks."""
    n_inputs, comp, out_wires = compiled
    vals = [0] * (n_inputs + len(comp))
    dvals = [0] * (n_inputs + len(comp))
    for i in range(n_inputs):
        vals[i] = (x_int >> i) & 1
        dvals[i] = 1 << i
    pos = n_inputs
    for op_id, a, b in comp:
        va = vals[a]
        da = dvals[a]
        if op_id == 0:
            vals[pos] = va ^ vals[b]
            dvals[pos] = da ^ dvals[b]
        elif op_id == 1:
            vb = vals[b]
            vals[pos] = va & vb
            dvals[pos] = (dvals[b] if va else 0) ^ (da if vb else 0)
        elif op_id == 2:
            vb = vals[b]
            vals[pos] = va | vb
            dvals[pos] = (da if not vb else 0) ^ (dvals[b] if not va else 0)
        elif op_id == 3:
            vals[pos] = (va ^ vals[b]) ^ 1
            dvals[pos] = da ^ dvals[b]
        elif op_id == 4:
            vb = vals[b]
            vals[pos] = (va & vb) ^ 1
            dvals[pos] = (dvals[b] if va else 0) ^ (da if vb else 0)
        elif op_id == 5:
            vb = vals[b]
            vals[pos] = (va | vb) ^ 1
            dvals[pos] = (da if not vb else 0) ^ (dvals[b] if not va else 0)
        elif op_id == 6:
            vb = vals[b]
            vals[pos] = va & (vb ^ 1)
            dvals[pos] = (da if not vb else 0) ^ (dvals[b] if va else 0)
        else:
            vals[pos] = va ^ 1
            dvals[pos] = da
        pos += 1
    return _transpose_rows([dvals[w] for w in out_wires], n)


def _right_nullspace(rows, n_cols):
    pivots = {}
    for r in rows:
        cur = r
        while cur:
            lsb = (cur & -cur).bit_length() - 1
            if lsb in pivots:
                cur ^= pivots[lsb]
            else:
                pivots[lsb] = cur
                break
    p_cols = sorted(pivots.keys(), reverse=True)
    for p in p_cols:
        prow = pivots[p]
        for q in p_cols:
            if q < p and ((pivots[q] >> p) & 1):
                pivots[q] ^= prow
    basis = []
    for f in range(n_cols):
        if f not in pivots:
            vec = 1 << f
            for p, prow in pivots.items():
                if (prow >> f) & 1:
                    vec |= (1 << p)
            basis.append(vec)
    return basis


def _solve_gf2_system_ns(rows, rhs_bits, n_vars):
    pivots = {}
    rhs_bit = 1 << n_vars
    var_mask = rhs_bit - 1
    for row, b in zip(rows, rhs_bits):
        cur = row | (rhs_bit if b else 0)
        while True:
            c = cur & var_mask
            if c == 0:
                if cur & rhs_bit:
                    return None, None
                break
            lsb = (c & -c).bit_length() - 1
            if lsb in pivots:
                cur ^= pivots[lsb]
            else:
                pivots[lsb] = cur
                break
    p_cols = sorted(pivots.keys(), reverse=True)
    for p in p_cols:
        prow = pivots[p]
        for q in p_cols:
            if q < p and ((pivots[q] >> p) & 1):
                pivots[q] ^= prow
    x0 = 0
    for p, prow in pivots.items():
        if prow & rhs_bit:
            x0 |= (1 << p)
    ns = []
    for f in range(n_vars):
        if f not in pivots:
            vec = 1 << f
            for p, prow in pivots.items():
                if (prow >> f) & 1:
                    vec |= (1 << p)
            ns.append(vec)
    return x0, ns


def _mat_vec(mat_rows, v):
    res = 0
    for i, row in enumerate(mat_rows):
        if (row & v).bit_count() & 1:
            res |= (1 << i)
    return res


def _make_mat_lut(mat_rows, n):
    """Build 4-byte lookup tables for fast GF(2) matrix-vector multiplication (n <= 32)."""
    t0 = [_mat_vec(mat_rows, b) for b in range(256)]
    t1 = [_mat_vec(mat_rows, b << 8) for b in range(256)]
    t2 = [_mat_vec(mat_rows, b << 16) for b in range(256)]
    top_bits = max(1, n - 24)
    t3 = [_mat_vec(mat_rows, b << 24) for b in range(1 << top_bits)]
    return (t0, t1, t2, t3)


def _mat_vec_lut(lut, v):
    return lut[0][v & 255] ^ lut[1][(v >> 8) & 255] ^ lut[2][(v >> 16) & 255] ^ lut[3][v >> 24]


def _transpose_rows(mat_rows, n):
    t_rows = [0] * n
    for i, row in enumerate(mat_rows):
        ibit = 1 << i
        tmp = row
        while tmp:
            lsb = tmp & -tmp
            t_rows[lsb.bit_length() - 1] |= ibit
            tmp ^= lsb
    return t_rows


def _invert_gf2_matrix_cols(cols, n):
    rows = [0] * n
    for j, col in enumerate(cols):
        jbit = 1 << j
        tmp = col
        while tmp:
            lsb = tmp & -tmp
            rows[lsb.bit_length() - 1] |= jbit
            tmp ^= lsb
    aug = [rows[i] | (1 << (n + i)) for i in range(n)]
    for col in range(n):
        piv = -1
        for r in range(col, n):
            if (aug[r] >> col) & 1:
                piv = r
                break
        if piv == -1:
            return None
        aug[col], aug[piv] = aug[piv], aug[col]
        prow = aug[col]
        for r in range(n):
            if r != col and ((aug[r] >> col) & 1):
                aug[r] ^= prow
    return [aug[i] >> n for i in range(n)]


def _mat_mul_rows_cols(a_rows, b_cols, n):
    res_rows = [0] * n
    for j, col in enumerate(b_cols):
        jbit = 1 << j
        for i, arow in enumerate(a_rows):
            if (arow & col).bit_count() & 1:
                res_rows[i] |= jbit
    return res_rows


def _try_implicit(compiled, n, rng, include_quad_y=False):
    off_x, off_y, off_1 = n * n, n * n + n, n * n + 2 * n
    n_cols = off_1 + 1
    quad_off = None
    if include_quad_y:
        quad_off = []
        pos = n_cols
        for j in range(n - 1):
            quad_off.append(pos)
            pos += (n - 1 - j)
        n_cols = pos
    n_samples = n_cols + 48
    xs = [rng.getrandbits(n) for _ in range(n_samples)]
    ys = []
    for start in range(0, n_samples, 256):
        ys.extend(_eval_batch(compiled, xs[start:start + 256]))

    def _build_row(x, y):
        r = (1 << off_1) | (x << off_x) | (y << off_y)
        tmp_y = y
        while tmp_y:
            lsb = tmp_y & -tmp_y
            j = lsb.bit_length() - 1
            r |= (x << (j * n))
            if include_quad_y and j < n - 1:
                r |= ((y >> (j + 1)) << quad_off[j])
            tmp_y ^= lsb
        return r

    null_vecs = _right_nullspace([_build_row(x, y) for x, y in zip(xs, ys)], n_cols)
    if len(null_vecs) < 8:
        return None
    v_xs = [rng.getrandbits(n) for _ in range(32)]
    v_ys = _eval_batch(compiled, v_xs)
    v_rows = [_build_row(x, y) for x, y in zip(v_xs, v_ys)]
    valid_eqs = []
    n_mask = (1 << n) - 1
    for vec in null_vecs:
        if any((vec & vr).bit_count() & 1 for vr in v_rows):
            continue
        a_cols = [(vec >> (j * n)) & n_mask for j in range(n)]
        b_mask = (vec >> off_x) & n_mask
        if b_mask == 0 and not any(a_cols):
            continue
        c_mask = (vec >> off_y) & n_mask
        d_bit = (vec >> off_1) & 1
        yy_masks = [((vec >> quad_off[j]) & ((1 << (n - 1 - j)) - 1)) << (j + 1) for j in range(n - 1)] if include_quad_y else None
        valid_eqs.append((a_cols, b_mask, c_mask, d_bit, yy_masks))
    if len(valid_eqs) < 8:
        return None
    state = {
        "mode": "implicit", "n": n, "compiled": compiled,
        "eqs": valid_eqs[:n + 6], "include_quad_y": include_quad_y, "affine_coset": False,
    }
    if len(valid_eqs) >= n - 8:
        ok = True
        for i in range(4):
            if _invert_implicit(state, v_ys[i]) != v_xs[i]:
                ok = False
                break
        if ok:
            return state
    state["affine_coset"] = True
    for i in range(4):
        if _invert_implicit(state, v_ys[i]) != v_xs[i]:
            return None
    return state


def _invert_implicit(state, y_int):
    n, eqs, include_quad_y = state["n"], state["eqs"], state["include_quad_y"]
    active_y = []
    tmp_y = y_int
    while tmp_y:
        lsb = tmp_y & -tmp_y
        active_y.append(lsb.bit_length() - 1)
        tmp_y ^= lsb
    rows, rhs = [], []
    for a_cols, b_mask, c_mask, d_bit, yy_masks in eqs:
        row = b_mask
        for j in active_y:
            row ^= a_cols[j]
        rbit = d_bit ^ ((c_mask & y_int).bit_count() & 1)
        if include_quad_y:
            for j in active_y:
                if j < n - 1:
                    rbit ^= (yy_masks[j] & y_int).bit_count() & 1
        rows.append(row)
        rhs.append(rbit)
    x0, ns = _solve_gf2_system_ns(rows, rhs, n)
    if x0 is None or not ns:
        return 0 if x0 is None else x0
    if state["affine_coset"]:
        d = len(ns)
        pts = [x0] + [x0 ^ v for v in ns]
        ys = _eval_batch(state["compiled"], pts)
        y0 = ys[0]
        dy_target = y_int ^ y0
        a_rows = [0] * n
        for k in range(d):
            col = ys[k + 1] ^ y0
            kbit = 1 << k
            tmp = col
            while tmp:
                lsb = tmp & -tmp
                a_rows[lsb.bit_length() - 1] |= kbit
                tmp ^= lsb
        a_rhs = [(dy_target >> i) & 1 for i in range(n)]
        c0, _ = _solve_gf2_system_ns(a_rows, a_rhs, d)
        if c0 is None:
            return x0
        x_res = x0
        tmp = c0
        while tmp:
            lsb = tmp & -tmp
            x_res ^= ns[lsb.bit_length() - 1]
            tmp ^= lsb
        return x_res
    if len(ns) > 8:
        return x0
    cands = [x0]
    for v in ns:
        cands.extend([c ^ v for c in cands])
    for c, yc in zip(cands, _eval_batch(state["compiled"], cands)):
        if yc == y_int:
            return c
    return x0


def _try_triangular(compiled, n, rng):
    v_perp_basis = [1 << i for i in range(n)]
    w_pivots = {}
    steps = []
    n_mask = (1 << n) - 1
    while v_perp_basis:
        k = len(v_perp_basis)
        n_samples = n + k + 32
        xs = [rng.getrandbits(n) for _ in range(n_samples)]
        d_coords = [rng.getrandbits(k) for _ in range(n_samples)]
        xds = []
        for x, dc in zip(xs, d_coords):
            d = 0
            tmp = dc
            while tmp:
                lsb = tmp & -tmp
                d ^= v_perp_basis[lsb.bit_length() - 1]
                tmp ^= lsb
            xds.append(x ^ d)
        ys1 = _eval_batch(compiled, xs)
        ys2 = _eval_batch(compiled, xds)
        null_vecs = _right_nullspace([(y1 ^ y2) | (dc << n) for y1, y2, dc in zip(ys1, ys2, d_coords)], n + k)
        new_pairs = []
        for vec in null_vecs:
            w, u = vec & n_mask, vec >> n
            if u == 0:
                continue
            cur_w = w
            while cur_w:
                lsb = (cur_w & -cur_w).bit_length() - 1
                if lsb in w_pivots: cur_w ^= w_pivots[lsb]
                else: break
            if cur_w != 0:
                ok = True
                for _ in range(16):
                    tx, tdc = rng.getrandbits(n), rng.getrandbits(k)
                    td, tmp = 0, tdc
                    while tmp:
                        lsb = tmp & -tmp
                        td ^= v_perp_basis[lsb.bit_length() - 1]
                        tmp ^= lsb
                    ty1, ty2 = _eval_batch(compiled, [tx, tx ^ td])
                    if (((ty1 ^ ty2) & w).bit_count() ^ (tdc & u).bit_count()) & 1:
                        ok = False
                        break
                if ok:
                    w_pivots[(cur_w & -cur_w).bit_length() - 1] = cur_w
                    new_pairs.append((w, u))
        if not new_pairs:
            return None
        r = len(new_pairs)
        u_rows = [u for _, u in new_pairs]
        piv_cols, piv_map = [], {}
        for ur in u_rows:
            cur = ur
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb in piv_map: cur ^= piv_map[lsb]
                else:
                    piv_map[lsb] = cur
                    piv_cols.append(lsb)
                    break
        if len(piv_cols) < r:
            return None
        sub_cols = [0] * r
        for j, pc in enumerate(piv_cols):
            for i in range(r):
                if (u_rows[i] >> pc) & 1:
                    sub_cols[j] |= (1 << i)
        sub_inv = _invert_gf2_matrix_cols(sub_cols, r)
        if sub_inv is None:
            return None
        step_pairs = []
        for j in range(r):
            delta = 0
            for i in range(r):
                if (sub_inv[i] >> j) & 1:
                    delta ^= v_perp_basis[piv_cols[i]]
            step_pairs.append((new_pairs[j][0], delta))
        steps.append(step_pairs)
        next_basis = []
        for c in _right_nullspace(u_rows, k):
            vec, tmp = 0, c
            while tmp:
                lsb = tmp & -tmp
                vec ^= v_perp_basis[lsb.bit_length() - 1]
                tmp ^= lsb
            next_basis.append(vec)
        v_perp_basis = next_basis
    state = {"mode": "triangular", "n": n, "compiled": compiled, "steps": steps}
    t_xs = [rng.getrandbits(n) for _ in range(4)]
    for tx, ty in zip(t_xs, _eval_batch(compiled, t_xs)):
        if _invert_triangular(state, ty) != tx:
            return None
    return state


def _invert_triangular(state, y_int):
    compiled = state["compiled"]
    x_cur = 0
    for step_pairs in state["steps"]:
        dy = y_int ^ _eval_single(compiled, x_cur)
        for w_mask, delta in step_pairs:
            if (w_mask & dy).bit_count() & 1:
                x_cur ^= delta
    return x_cur


def _subspace_closure(v, mat_list):
    pivots, queue = {}, [v]
    while queue:
        cur = queue.pop()
        while cur:
            lsb = (cur & -cur).bit_length() - 1
            if lsb in pivots: cur ^= pivots[lsb]
            else:
                pivots[lsb] = cur
                for m in mat_list:
                    queue.append(_mat_vec(m, cur))
                break
    return pivots


def _subspace_intersect(piv_a, piv_b, n):
    ba, bb = list(piv_a.values()), list(piv_b.values())
    ka, kb = len(ba), len(bb)
    rows = []
    for bit in range(n):
        r = 0
        for i, v in enumerate(ba):
            if (v >> bit) & 1: r |= (1 << i)
        for j, v in enumerate(bb):
            if (v >> bit) & 1: r |= (1 << (ka + j))
        rows.append(r)
    pivs = {}
    for vec in _right_nullspace(rows, ka + kb):
        u, tmp = 0, vec & ((1 << ka) - 1)
        while tmp:
            lsb = tmp & -tmp
            u ^= ba[lsb.bit_length() - 1]
            tmp ^= lsb
        while u:
            lsb = (u & -u).bit_length() - 1
            if lsb in pivs: u ^= pivs[lsb]
            else:
                pivs[lsb] = u
                break
    return pivs


def _subspace_sum(piv_a, piv_b):
    pivs = dict(piv_a)
    for v in piv_b.values():
        cur = v
        while cur:
            lsb = (cur & -cur).bit_length() - 1
            if lsb in pivs: cur ^= pivs[lsb]
            else:
                pivs[lsb] = cur
                break
    return pivs


def _orth_pivots(piv_sub, n):
    pivs = {}
    for v in _right_nullspace(list(piv_sub.values()), n):
        cur = v
        while cur:
            lsb = (cur & -cur).bit_length() - 1
            if lsb in pivs: cur ^= pivs[lsb]
            else:
                pivs[lsb] = cur
                break
    return pivs


def _try_block_structure(compiled, n, rng):
    j_samples = [_formal_jacobian_cols(compiled, n, rng.getrandbits(n)) for _ in range(14)]
    j0_cols = j0_inv = None
    for cols in j_samples:
        inv = _invert_gf2_matrix_cols(cols, n)
        if inv is not None:
            j0_cols, j0_inv = cols, inv
            break
    if j0_inv is None:
        for _ in range(32):
            c_mask = rng.getrandbits(len(j_samples))
            if c_mask == 0:
                continue
            cols = [0] * n
            for k_idx, jc in enumerate(j_samples):
                if (c_mask >> k_idx) & 1:
                    for j in range(n):
                        cols[j] ^= jc[j]
            inv = _invert_gf2_matrix_cols(cols, n)
            if inv is not None:
                j0_cols, j0_inv = cols, inv
                break
    if j0_inv is None:
        return None
    m_list = [_mat_mul_rows_cols(j0_inv, jc, n) for jc in j_samples]
    mt_list = [_transpose_rows(m, n) for m in m_list]
    inv_subs, seen_keys = [], set()

    def _add_sub(sub):
        if 0 < len(sub) < n:
            key = tuple(sorted(sub.items()))
            if key not in seen_keys:
                seen_keys.add(key)
                inv_subs.append(sub)

    for _ in range(48):
        c_mask = rng.getrandbits(len(m_list))
        if c_mask == 0:
            continue
        comb, comb_t = [0] * n, [0] * n
        if rng.randint(0, 1):
            for i in range(n):
                comb[i] ^= (1 << i)
                comb_t[i] ^= (1 << i)
        for k_idx in range(len(m_list)):
            if (c_mask >> k_idx) & 1:
                mk, mtk = m_list[k_idx], mt_list[k_idx]
                for i in range(n):
                    comb[i] ^= mk[i]
                    comb_t[i] ^= mtk[i]
        for v in _right_nullspace(comb, n):
            _add_sub(_subspace_closure(v, m_list))
        for v in _right_nullspace(comb_t, n):
            dual_sub = _subspace_closure(v, mt_list)
            if 0 < len(dual_sub) < n:
                _add_sub(_orth_pivots(dual_sub, n))
    if not inv_subs:
        return None
    changed = True
    while changed and len(inv_subs) < 48:
        changed = False
        cur_list = list(inv_subs)
        for i in range(len(cur_list)):
            for j in range(i + 1, len(cur_list)):
                inter = _subspace_intersect(cur_list[i], cur_list[j], n)
                if 0 < len(inter) < min(len(cur_list[i]), len(cur_list[j])):
                    key = tuple(sorted(inter.items()))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        inv_subs.append(inter)
                        changed = True
                        if len(inv_subs) >= 48: break
            if len(inv_subs) >= 48: break
    inv_subs.sort(key=len)
    chosen, span_pivs = [], {}
    for sub in inv_subs:
        if len(sub) > 12 or (span_pivs and len(_subspace_intersect(span_pivs, sub, n)) > 0):
            continue
        chosen.append(list(sub.values()))
        span_pivs = _subspace_sum(span_pivs, sub)
        if len(span_pivs) == n: break
    if len(span_pivs) == n:
        state = _build_block_diag_state(compiled, n, chosen, rng)
        if state is not None:
            return state
    flag_pivs, cur_pivs = [{}], {}
    while len(cur_pivs) < n:
        best_next, best_dim = None, n + 1
        for sub in inv_subs:
            cand = _subspace_sum(cur_pivs, sub)
            if len(cur_pivs) < len(cand) < best_dim:
                best_dim, best_next = len(cand), cand
        if best_next is None:
            best_next = {i: (1 << i) for i in range(n)}
        if len(best_next) - len(cur_pivs) > 12:
            return None
        flag_pivs.append(best_next)
        cur_pivs = best_next
    if len(flag_pivs) <= 2:
        return None
    return _build_block_flag_state(compiled, n, j0_cols, flag_pivs, rng)


def _build_block_diag_state(compiled, n, chosen, rng):
    all_w_cols = []
    for u_basis in chosen:
        w_pivs = {}
        for _ in range(4):
            rx = rng.getrandbits(n)
            ys = _eval_batch(compiled, [rx] + [rx ^ u for u in u_basis])
            for y1 in ys[1:]:
                cur = ys[0] ^ y1
                while cur:
                    lsb = (cur & -cur).bit_length() - 1
                    if lsb in w_pivs: cur ^= w_pivs[lsb]
                    else:
                        w_pivs[lsb] = cur
                        break
        if len(w_pivs) != len(u_basis):
            return None
        all_w_cols.extend(w_pivs.values())
    w_inv = _invert_gf2_matrix_cols(all_w_cols, n)
    if w_inv is None:
        return None
    w_inv_lut = _make_mat_lut(w_inv, n)
    y_zero = _eval_single(compiled, 0)
    blocks, shift = [], 0
    for u_basis in chosen:
        b = len(u_basis)
        b_mask, size = (1 << b) - 1, 1 << b
        u_inputs = [0]
        for u in u_basis:
            u_inputs.extend([c ^ u for c in u_inputs])
        y_outs = []
        for start in range(0, size, 256):
            y_outs.extend(_eval_batch(compiled, u_inputs[start:start + 256]))
        lut, seen_out = [0] * size, [False] * size
        for u, y in zip(u_inputs, y_outs):
            yc = (_mat_vec_lut(w_inv_lut, y ^ y_zero) >> shift) & b_mask
            if seen_out[yc]: return None
            seen_out[yc] = True
            lut[yc] = u
        blocks.append((shift, b_mask, lut))
        shift += b
    state = {"mode": "block_diag", "n": n, "w_inv_lut": w_inv_lut, "y_zero": y_zero, "blocks": blocks}
    t_xs = [rng.getrandbits(n) for _ in range(4)]
    for tx, ty in zip(t_xs, _eval_batch(compiled, t_xs)):
        if _invert_block_diag(state, ty) != tx:
            return None
    return state


def _invert_block_diag(state, y_int):
    yc = _mat_vec_lut(state["w_inv_lut"], y_int ^ state["y_zero"])
    x = 0
    for shift, b_mask, lut in state["blocks"]:
        x ^= lut[(yc >> shift) & b_mask]
    return x


def _build_block_flag_state(compiled, n, j0_cols, flag_pivs, rng):
    u_blocks = []
    for idx in range(1, len(flag_pivs)):
        prev_pivs, u_basis = dict(flag_pivs[idx - 1]), []
        for v in flag_pivs[idx].values():
            cur = v
            while cur:
                lsb = (cur & -cur).bit_length() - 1
                if lsb in prev_pivs: cur ^= prev_pivs[lsb]
                else:
                    prev_pivs[lsb] = cur
                    u_basis.append(v)
                    break
        u_blocks.append(u_basis)
    all_w_cols = []
    for u_basis in u_blocks:
        for u in u_basis:
            w, tmp = 0, u
            while tmp:
                lsb = tmp & -tmp
                w ^= j0_cols[lsb.bit_length() - 1]
                tmp ^= lsb
            all_w_cols.append(w)
    w_inv = _invert_gf2_matrix_cols(all_w_cols, n)
    if w_inv is None:
        return None
    w_inv_lut = _make_mat_lut(w_inv, n)
    offsets, off = [], 0
    for u_basis in u_blocks:
        offsets.append((off, len(u_basis)))
        off += len(u_basis)
    steps, y_zero = [], _eval_single(compiled, 0)
    for b_idx in range(len(u_blocks) - 1, -1, -1):
        u_basis = u_blocks[b_idx]
        shift, b = offsets[b_idx]
        b_mask, size = (1 << b) - 1, 1 << b
        u_inputs = [0]
        for u in u_basis:
            u_inputs.extend([c ^ u for c in u_inputs])
        x_indep = True
        for _ in range(3):
            rx, ru = rng.getrandbits(n), u_inputs[rng.randrange(size)]
            ys = _eval_batch(compiled, [0, ru, rx, rx ^ ru])
            if ((_mat_vec_lut(w_inv_lut, ys[0] ^ ys[1]) ^ _mat_vec_lut(w_inv_lut, ys[2] ^ ys[3])) >> shift) & b_mask:
                x_indep = False
                break
        if x_indep:
            y_outs = []
            for start in range(0, size, 256):
                y_outs.extend(_eval_batch(compiled, u_inputs[start:start + 256]))
            lut, seen = [0] * size, [False] * size
            for u, y in zip(u_inputs, y_outs):
                yc = (_mat_vec_lut(w_inv_lut, y ^ y_zero) >> shift) & b_mask
                if seen[yc]: return None
                seen[yc] = True
                lut[yc] = u
            steps.append(("lut", shift, b_mask, lut))
        else:
            if b > 9:
                return None
            steps.append(("dyn", shift, b_mask, u_inputs))
    state = {"mode": "block_flag", "n": n, "compiled": compiled, "w_inv_lut": w_inv_lut, "steps": steps}
    t_xs = [rng.getrandbits(n) for _ in range(4)]
    for tx, ty in zip(t_xs, _eval_batch(compiled, t_xs)):
        if _invert_block_flag(state, ty) != tx:
            return None
    return state


def _invert_block_flag(state, y_int):
    compiled, w_inv_lut, x_cur = state["compiled"], state["w_inv_lut"], 0
    for kind, shift, b_mask, data in state["steps"]:
        if kind == "lut":
            dy_blk = (_mat_vec_lut(w_inv_lut, y_int ^ _eval_single(compiled, x_cur)) >> shift) & b_mask
            x_cur ^= data[dy_blk]
        else:
            cands = [x_cur ^ u for u in data]
            ys = []
            for start in range(0, len(cands), 256):
                ys.extend(_eval_batch(compiled, cands[start:start + 256]))
            for c, yc in zip(cands, ys):
                if ((_mat_vec_lut(w_inv_lut, y_int ^ yc) >> shift) & b_mask) == 0:
                    x_cur = c
                    break
    return x_cur


def _fit_affine_fallback(compiled, n, rng):
    xs = [rng.getrandbits(n) for _ in range(n * 3 + 16)]
    ys = _eval_batch(compiled, xs)
    pivots = {}
    for xmask, ymask in zip(xs, ys):
        cur_y, cur_x = ymask | (1 << n), xmask
        for p_bit, (py, px) in pivots.items():
            if (cur_y >> p_bit) & 1:
                cur_y ^= py
                cur_x ^= px
        if cur_y:
            lsb = (cur_y & -cur_y).bit_length() - 1
            for p_bit in list(pivots.keys()):
                py, px = pivots[p_bit]
                if (py >> lsb) & 1:
                    pivots[p_bit] = (py ^ cur_y, px ^ cur_x)
            pivots[lsb] = (cur_y, cur_x)
            if len(pivots) == n + 1:
                break
    return {"mode": "affine", "n": n, "col_x": [pivots[j][1] if j in pivots else 0 for j in range(n + 1)]}


def precompute_circuit(n_inputs, gates, out_wires):
    rng = random.Random(42)
    n = len(out_wires)
    compiled = _compile_circuit(n_inputs, gates, out_wires)
    for fn in (
        lambda: _try_implicit(compiled, n, rng, False),
        lambda: _try_triangular(compiled, n, rng),
        lambda: _try_block_structure(compiled, n, rng),
        lambda: _try_implicit(compiled, n, rng, True),
    ):
        state = fn()
        if state is not None:
            return state
    return _fit_affine_fallback(compiled, n, rng)


def invert_target(state, target_y):
    n = state["n"]
    y_int = 0
    for j, bit in enumerate(target_y):
        if bit:
            y_int |= (1 << j)
    mode = state["mode"]
    if mode == "implicit": x_int = _invert_implicit(state, y_int)
    elif mode == "triangular": x_int = _invert_triangular(state, y_int)
    elif mode == "block_diag": x_int = _invert_block_diag(state, y_int)
    elif mode == "block_flag": x_int = _invert_block_flag(state, y_int)
    else:
        col_x = state["col_x"]
        x_int, tmp = col_x[n], y_int
        while tmp:
            lsb = tmp & -tmp
            x_int ^= col_x[lsb.bit_length() - 1]
            tmp ^= lsb
    return [(x_int >> i) & 1 for i in range(n)]
