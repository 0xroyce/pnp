# Champion for t03_goldreich_p5_distinguisher
# Score: 0.549056  |  mean_adv=0.54906 (n10=0.6171, n12=0.5536, n14=0.4765)
# Origin: gen=99 island=2 (Extend the GF(2) vertex-cover syndrome solver to exact affine-subspace Dickson rank-1 and rank-2 equations (allowing non-zero linear residuals in the span of the anchor neighborhoods) and upgrade the 2-stage hierarchical combiner to select second-stage soft-LLR wires by exact 4-bit joint TVD with k up to 12.)

"""General bounded-size circuit compiler distinguishing Goldreich P5 at linear stretch m = 2n.
Given `eqs` (list of `m` 5-tuples `(i0, i1, i2, i3, i4)` defining y_j = x_i0 ^ x_i1 ^ x_i2 ^ (x_i3 & x_i4)),
return `(gates, [out_wire])` taking `m` input wires `0..m-1` with `len(gates) <= max_gates`.
"""

import random
import numpy as np


_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.uint8)
_BITS8 = ((np.arange(256, dtype=np.uint8)[:, None] >> np.arange(8, dtype=np.uint8)) & 1).astype(np.float64)
_SHIFTS8 = np.arange(0, 64, 8, dtype=np.uint64)
_COLS8 = np.arange(8, dtype=np.intp)
_U64_ALL = np.uint64(0xFFFFFFFFFFFFFFFF)


def _popcount_u64(arr):
    return int(_POP16[arr.view(np.uint16)].sum())


def _popcount_u64_vec(arr):
    """Elementwise popcount of a 1D uint64 numpy array."""
    v16 = arr.view(np.uint16).reshape(-1, 4)
    return _POP16[v16].sum(axis=1, dtype=np.uint8)


def _eval_outputs_u64(eqs, n):
    """Evaluate all m outputs on all 2^n seeds, packed into uint64 bitvectors."""
    N = 1 << n
    xs = np.arange(N, dtype=np.uint32)
    m = len(eqs)
    W = N // 64
    Y_bits = np.empty((m, N), dtype=np.uint8)
    for j, (i0, i1, i2, i3, i4) in enumerate(eqs):
        Y_bits[j] = (((xs >> i0) ^ (xs >> i1) ^ (xs >> i2) ^ ((xs >> i3) & (xs >> i4))) & 1).astype(np.uint8)
    powers = np.uint64(1) << np.arange(64, dtype=np.uint64)
    Y_u64 = (Y_bits.reshape(m, W, 64).astype(np.uint64) * powers).sum(axis=2, dtype=np.uint64)
    return Y_bits, Y_u64


def _rref_nullspace(lin_rows, row_order):
    """Compute pivots and left-nullspace basis of the m x n linear matrix using given row order."""
    pivots = {}
    null_basis = []
    for r in row_order:
        lm = lin_rows[r]
        cm = 1 << r
        while lm:
            p = lm.bit_length() - 1
            if p in pivots:
                plm, pcm = pivots[p]
                lm ^= plm
                cm ^= pcm
            else:
                pivots[p] = (lm, cm)
                break
        else:
            if cm:
                null_basis.append(cm)
    return pivots, null_basis


def _reduce_basis(basis):
    """Greedily reduce Hamming weights of basis vectors via pairwise XOR."""
    b = list(basis)
    k = len(b)
    for _ in range(4):
        improved = False
        for i in range(k):
            wi = b[i].bit_count()
            for j in range(k):
                if i == j:
                    continue
                cand = b[i] ^ b[j]
                wc = cand.bit_count()
                if wc < wi and cand != 0:
                    b[i] = cand
                    wi = wc
                    improved = True
        if not improved:
            break
    b.sort(key=lambda v: v.bit_count())
    return b


def _reduce_vector(cm, basis):
    """Greedily reduce Hamming weight of cm using nullspace basis."""
    w = cm.bit_count()
    for _ in range(2):
        improved = False
        for b in basis:
            cand = cm ^ b
            wc = cand.bit_count()
            if wc < w and cand != 0:
                cm = cand
                w = wc
                improved = True
        if not improved:
            break
    return cm


def _mask_xor_u64(mask, Y_u64):
    acc = np.zeros(Y_u64.shape[1], dtype=np.uint64)
    x = mask
    while x:
        lsb = x & -x
        idx = lsb.bit_length() - 1
        acc ^= Y_u64[idx]
        x ^= lsb
    return acc


def _exact_nullspace_syndromes(basis, eqs, n):
    """Vectorized exact Dickson-rank enumeration of up to 2^16 nullspace syndromes."""
    d = len(basis)
    if d == 0:
        return [], []

    d_enum = min(d, 16)
    b_vecs = basis[:d_enum]
    K = 1 << d_enum

    b_mats = np.zeros((d_enum, n), dtype=np.uint32)
    b_lins = np.zeros(d_enum, dtype=np.uint32)
    for idx, bv in enumerate(b_vecs):
        tmp = bv
        while tmp:
            lsb = tmp & -tmp
            j = lsb.bit_length() - 1
            tmp ^= lsb
            a, b = eqs[j][3], eqs[j][4]
            if a == b:
                b_lins[idx] ^= np.uint32(1 << a)
            else:
                b_mats[idx, a] ^= np.uint32(1 << b)
                b_mats[idx, b] ^= np.uint32(1 << a)

    V = np.zeros(K, dtype=np.uint64)
    M = np.zeros((K, n), dtype=np.uint32)
    L = np.zeros(K, dtype=np.uint32)
    for i in range(d_enum):
        half = 1 << i
        end = half << 1
        V[half:end] = V[:half] ^ np.uint64(b_vecs[i])
        M[half:end] = M[:half] ^ b_mats[i]
        L[half:end] = L[:half] ^ b_lins[i]

    weights = _popcount_u64_vec(V)
    keep_idx = np.flatnonzero((weights > 0) & (weights <= 18))
    if keep_idx.size == 0:
        keep_idx = np.arange(1, K)

    V_k = V[keep_idx]
    W_k = weights[keep_idx]
    M_k = M[keep_idx]
    L_k = L[keep_idx]
    nk = keep_idx.size

    rank = np.zeros(nk, dtype=np.uint8)
    rows_arange = np.arange(nk)
    zero32 = np.uint32(0)
    for bit in range(n):
        has_b = ((M_k >> bit) & 1).astype(bool)
        any_b = has_b.any(axis=1)
        if not any_b.any():
            continue
        piv_idx = np.argmax(has_b, axis=1)
        piv_row = np.where(any_b, M_k[rows_arange, piv_idx], zero32)
        rank += any_b
        M_k ^= np.where(has_b, piv_row[:, None], zero32)
        l_has = ((L_k >> bit) & 1).astype(bool) & any_b
        L_k ^= np.where(l_has, piv_row, zero32)

    in_span = (L_k == 0)
    r_dickson = (rank >> 1).astype(np.int32)

    scored_null = []
    low_w_null = []
    biased_idx = np.flatnonzero(in_span)
    if biased_idx.size > 0:
        r_b = r_dickson[biased_idx]
        w_b = W_k[biased_idx].astype(np.int32)
        biases = np.ldexp(1.0, -(r_b + 1))
        eff = biases / np.maximum(1, w_b - 1)

        top_b = np.argsort(-biases + 1e-6 * w_b)[:40]
        top_e = np.argsort(-eff - 1e-6 * biases)[:40]
        chosen = np.unique(np.concatenate((top_b, top_e)))
        for ci in chosen:
            gi = biased_idx[ci]
            scored_null.append((float(biases[ci]), int(W_k[gi]), int(V_k[gi])))

    unbiased_low = np.flatnonzero((~in_span) & (W_k <= 6))
    if unbiased_low.size > 0:
        order_u = unbiased_low[np.argsort(W_k[unbiased_low])[:10]]
        for gi in order_u:
            low_w_null.append((0.0, int(W_k[gi]), int(V_k[gi])))

    return scored_null, low_w_null


def _solve_target_lin(target_lm, pivots):
    lm = target_lm
    cm = 0
    while lm:
        p = lm.bit_length() - 1
        if p in pivots:
            plm, pcm = pivots[p]
            lm ^= plm
            cm ^= pcm
        else:
            return None
    return cm


def _vertex_cover_rank_syndromes(eqs, lin_rows, n):
    """Exact GF(2) solver for affine-subspace rank-1/2 and vertex-cover rank<=3 quadratic forms."""
    inc_eqs = [[] for _ in range(n)]
    by_qpair = {}
    q_other = []
    for j, (_i0, _i1, _i2, i3, i4) in enumerate(eqs):
        inc_eqs[i3].append(j)
        if i4 != i3:
            inc_eqs[i4].append(j)
        qp = (min(i3, i4), max(i3, i4))
        by_qpair.setdefault(qp, []).append(j)
        q_other.append((i3, i4))

    cancelled = []
    for js in by_qpair.values():
        if len(js) >= 2:
            j0 = js[0]
            for jk in js[1:]:
                cancelled.append((lin_rows[j0] ^ lin_rows[jk], (1 << j0) | (1 << jk)))

    all_bits = (1 << n) - 1
    cands = set()

    def run_rref(rows_cm, keep_mask):
        pivots = {}
        nb = []
        for lm_raw, cm in rows_cm:
            lm = lm_raw & keep_mask
            while lm:
                p = lm.bit_length() - 1
                if p in pivots:
                    plm, pcm = pivots[p]
                    lm ^= plm
                    cm ^= pcm
                else:
                    pivots[p] = (lm, cm)
                    break
            else:
                if cm:
                    nb.append(cm)
        for clm, ccm in cancelled:
            lm = clm & keep_mask
            cm = ccm
            while lm:
                p = lm.bit_length() - 1
                if p in pivots:
                    plm, pcm = pivots[p]
                    lm ^= plm
                    cm ^= pcm
                else:
                    pivots[p] = (lm, cm)
                    break
            else:
                if cm:
                    nb.append(cm)
        if not nb:
            return
        if len(nb) > 1:
            nb = _reduce_basis(nb)
        for v in nb:
            if v.bit_count() <= 14:
                cands.add(v)
        lim = min(4, len(nb))
        for a in range(lim):
            for b in range(a + 1, lim):
                v = nb[a] ^ nb[b]
                if 0 < v.bit_count() <= 12:
                    cands.add(v)

    inc_sets = [set(lst) for lst in inc_eqs]
    # 1-anchor exact Dickson rank-1: L_outside = alpha * L_u(x) for alpha in {0, 1}
    for u in range(n):
        su = inc_sets[u]
        if len(su) + len(cancelled) < 2:
            continue
        km = all_bits ^ (1 << u)
        rows0 = [(lin_rows[j], 1 << j) for j in su]
        run_rref(rows0, km)
        rows1 = []
        for j in su:
            a, b = q_other[j]
            oth = b if a == u else a
            rows1.append((lin_rows[j] ^ (1 << oth), 1 << j))
        run_rref(rows1, km)

    # 2-anchor exact Dickson rank-2: L_outside = a1*L_u + a2*L_v for (a1, a2) in {0,1}^2
    for u in range(n):
        su = inc_sets[u]
        bu = 1 << u
        for v in range(u + 1, n):
            suv = su | inc_sets[v]
            if len(suv) + len(cancelled) < 2:
                continue
            km = all_bits ^ (bu | (1 << v))
            for a1, a2 in ((0, 0), (1, 0), (0, 1), (1, 1)):
                rows = []
                for j in suv:
                    p, q = q_other[j]
                    lm = lin_rows[j]
                    if p == u and q != v:
                        if a1:
                            lm ^= (1 << q)
                    elif q == u and p != v:
                        if a1:
                            lm ^= (1 << p)
                    elif p == v and q != u:
                        if a2:
                            lm ^= (1 << q)
                    elif q == v and p != u:
                        if a2:
                            lm ^= (1 << p)
                    rows.append((lm, 1 << j))
                run_rref(rows, km)

    # 3-anchor vertex covers (alpha = 0)
    for u in range(n):
        su = inc_sets[u]
        bu = 1 << u
        for v in range(u + 1, n):
            suv = su | inc_sets[v]
            buv = bu | (1 << v)
            for w in range(v + 1, n):
                suvw = suv | inc_sets[w]
                if len(suvw) + len(cancelled) >= n - 2:
                    km = all_bits ^ (buv | (1 << w))
                    run_rref([(lin_rows[j], 1 << j) for j in suvw], km)
    return cands


def _cancelled_and_rank1_syndromes(eqs, lin_rows, basis0, m):
    """Solve GF(2) RREF over cancelled-quadratic pairs (purely linear) and rank-1 shared-variable pairs."""
    by_qpair = {}
    by_qvar = {}
    for j, (_i0, _i1, _i2, i3, i4) in enumerate(eqs):
        qp = (min(i3, i4), max(i3, i4))
        by_qpair.setdefault(qp, []).append(j)
        by_qvar.setdefault(i3, []).append((j, i4))
        if i4 != i3:
            by_qvar.setdefault(i4, []).append((j, i3))

    pivots_p = {}
    cands = set()
    for js in by_qpair.values():
        if len(js) < 2:
            continue
        j0 = js[0]
        for jk in js[1:]:
            lm = lin_rows[j0] ^ lin_rows[jk]
            cm = (1 << j0) | (1 << jk)
            while lm:
                p = lm.bit_length() - 1
                if p in pivots_p:
                    plm, pcm = pivots_p[p]
                    lm ^= plm
                    cm ^= pcm
                else:
                    pivots_p[p] = (lm, cm)
                    break
            else:
                if cm:
                    cands.add(_reduce_vector(cm, basis0))

    if pivots_p:
        for j, (_i0, _i1, _i2, i3, i4) in enumerate(eqs):
            b3, b4 = 1 << i3, 1 << i4
            lj = lin_rows[j]
            bit_j = 1 << j
            for res in (0, b3, b4, b3 ^ b4):
                sol = _solve_target_lin(lj ^ res, pivots_p)
                if sol is not None:
                    cm = sol ^ bit_j
                    if cm:
                        cands.add(_reduce_vector(cm, basis0))

        for shared_v, lst in by_qvar.items():
            if len(lst) < 2:
                continue
            bv = 1 << shared_v
            n_l = len(lst)
            for a_idx in range(n_l):
                j1, o1 = lst[a_idx]
                for b_idx in range(a_idx + 1, n_l):
                    j2, o2 = lst[b_idx]
                    if j1 == j2 or o1 == o2:
                        continue
                    lm12 = lin_rows[j1] ^ lin_rows[j2]
                    bo = (1 << o1) ^ (1 << o2)
                    b12 = (1 << j1) | (1 << j2)
                    for res in (0, bv, bo, bv ^ bo):
                        sol = _solve_target_lin(lm12 ^ res, pivots_p)
                        if sol is not None:
                            cm = sol ^ b12
                            if cm:
                                cands.add(_reduce_vector(cm, basis0))

    pivots_pr = dict(pivots_p)
    for shared_v, lst in by_qvar.items():
        if len(lst) < 2:
            continue
        j0, o0 = lst[0]
        for jk, ok in lst[1:]:
            if jk == j0 or ok == o0:
                continue
            lm = lin_rows[j0] ^ lin_rows[jk]
            cm = (1 << j0) | (1 << jk)
            while lm:
                p = lm.bit_length() - 1
                if p in pivots_pr:
                    plm, pcm = pivots_pr[p]
                    lm ^= plm
                    cm ^= pcm
                else:
                    pivots_pr[p] = (lm, cm)
                    break
            else:
                if cm:
                    cands.add(_reduce_vector(cm, basis0))

    return cands


def _mitm_low_weight_residuals(lin_rows, quad_masks, quad_vars, eqs, m):
    """Meet-in-the-middle search for low-weight combinations with 0/1/rank-1 linear residuals."""
    cands = set()
    single_lin = {}
    single_lin_1 = {}
    for i in range(m):
        lm = lin_rows[i]
        single_lin.setdefault(lm, []).append(i)
        qm = quad_masks[i]
        x = qm
        while x:
            lsb = x & -x
            v = lsb.bit_length() - 1
            x ^= lsb
            single_lin_1.setdefault(lm ^ (1 << v), []).append((i, v))

    pair_lin = {}
    for j in range(m):
        lj = lin_rows[j]
        qj = quad_masks[j]
        for k in range(j + 1, m):
            lm = lj ^ lin_rows[k]
            qm = qj | quad_masks[k]
            if lm == 0 or (lm.bit_count() == 1 and (lm & qm)):
                cands.add((1 << j) | (1 << k))
            elif lm == qj or lm == quad_masks[k]:
                cands.add((1 << j) | (1 << k))
            if lm in single_lin:
                for i in single_lin[lm]:
                    if i > k:
                        cands.add((1 << i) | (1 << j) | (1 << k))
            x = qm
            while x:
                lsb = x & -x
                target = lm ^ lsb
                if target in single_lin:
                    for i in single_lin[target]:
                        if i != j and i != k:
                            cands.add((1 << i) | (1 << j) | (1 << k))
                x ^= lsb
            if lm in single_lin_1:
                for i, _v in single_lin_1[lm]:
                    if i != j and i != k:
                        cands.add((1 << i) | (1 << j) | (1 << k))
            lst = pair_lin.setdefault(lm, [])
            if len(lst) < 4:
                lst.append((j, k, qm))

    by_qpair = {}
    by_qvar = {}
    for j, (_i0, _i1, _i2, i3, i4) in enumerate(eqs):
        qp = (min(i3, i4), max(i3, i4))
        by_qpair.setdefault(qp, []).append(j)
        by_qvar.setdefault(i3, []).append((j, i4))
        if i4 != i3:
            by_qvar.setdefault(i4, []).append((j, i3))

    for js in by_qpair.values():
        if len(js) >= 2:
            for a_idx in range(len(js)):
                j1 = js[a_idx]
                for b_idx in range(a_idx + 1, len(js)):
                    j2 = js[b_idx]
                    lm = lin_rows[j1] ^ lin_rows[j2]
                    base_m = (1 << j1) | (1 << j2)
                    if lm in pair_lin:
                        for c, d, _qcd in pair_lin[lm]:
                            if c != j1 and c != j2 and d != j1 and d != j2:
                                cands.add(base_m | (1 << c) | (1 << d))

    for shared_v, lst in by_qvar.items():
        if len(lst) >= 2:
            sv_bit = 1 << shared_v
            for a_idx in range(len(lst)):
                j1, o1 = lst[a_idx]
                for b_idx in range(a_idx + 1, len(lst)):
                    j2, o2 = lst[b_idx]
                    if j1 == j2 or o1 == o2:
                        continue
                    lm = lin_rows[j1] ^ lin_rows[j2]
                    other_mask = (1 << o1) ^ (1 << o2)
                    base_m = (1 << j1) | (1 << j2)
                    for res_t in (0, sv_bit, other_mask, sv_bit ^ other_mask):
                        t = lm ^ res_t
                        if t == 0:
                            cands.add(base_m)
                        elif t in single_lin:
                            for i in single_lin[t]:
                                if i != j1 and i != j2:
                                    cands.add(base_m | (1 << i))

    w4_added = 0
    for lm, pairs_a in pair_lin.items():
        for v in quad_vars:
            t = lm ^ (1 << v)
            if t > lm and t in pair_lin:
                vbit = 1 << v
                for a, b, qab in pairs_a[:2]:
                    for c, d, qcd in pair_lin[t][:2]:
                        if a != c and a != d and b != c and b != d:
                            if (qab | qcd) & vbit:
                                cands.add((1 << a) | (1 << b) | (1 << c) | (1 << d))
                                w4_added += 1
                                if w4_added >= 160:
                                    return cands
    return cands


def _find_candidate_syndromes(eqs, n, m, Y_u64):
    """Discover low-weight nullspace, affine-subspace rank-1/2/3, and linear-residual biased syndromes."""
    N = 1 << n
    half = N * 0.5
    lin_rows = []
    quad_masks = []
    quad_vars = set()
    quad_pairs = set()
    for (i0, i1, i2, i3, i4) in eqs:
        lin_rows.append((1 << i0) ^ (1 << i1) ^ (1 << i2))
        quad_masks.append((1 << i3) | (1 << i4))
        quad_vars.add(i3)
        quad_vars.add(i4)
        if i3 != i4:
            quad_pairs.add((min(i3, i4), max(i3, i4)))

    pivots0, raw_basis0 = _rref_nullspace(lin_rows, list(range(m)))
    basis0 = _reduce_basis(raw_basis0)
    scored_null, low_w_null = _exact_nullspace_syndromes(basis0, eqs, n)

    rng = random.Random(42)
    res1_map = {}
    res2_cands = set()
    extra_null = set()
    base_order = list(range(m))
    n_trials = 10 if len(basis0) > 16 else 6

    for trial in range(n_trials):
        order = list(base_order)
        if trial > 0:
            rng.shuffle(order)
        pivots, raw_basis = _rref_nullspace(lin_rows, order)
        basis = _reduce_basis(raw_basis)
        if len(basis0) > 16:
            for b in basis:
                if b.bit_count() <= 14:
                    extra_null.add(b)
        if trial < 6:
            for a in quad_vars:
                cm = _solve_target_lin(1 << a, pivots)
                if cm:
                    cm = _reduce_vector(cm, basis)
                    if cm.bit_count() <= 7:
                        res1_map.setdefault(a, set()).add(cm)
            if trial < 3:
                for a, b in quad_pairs:
                    cm = _solve_target_lin((1 << a) ^ (1 << b), pivots)
                    if cm:
                        cm = _reduce_vector(cm, basis)
                        if cm.bit_count() <= 7:
                            res2_cands.add(cm)

    for cm in extra_null:
        vec = _mask_xor_u64(cm, Y_u64)
        bias = abs(_popcount_u64(vec) - half) / N
        if bias > 1e-9:
            scored_null.append((bias, cm.bit_count(), cm))

    res_cands = _mitm_low_weight_residuals(lin_rows, quad_masks, quad_vars, eqs, m)
    res_cands.update(_cancelled_and_rank1_syndromes(eqs, lin_rows, basis0, m))
    res_cands.update(_vertex_cover_rank_syndromes(eqs, lin_rows, n))
    res_cands.update(res2_cands)

    best_res1_per_var = {}
    for a, cms in res1_map.items():
        sorted_cms = sorted(cms, key=lambda v: v.bit_count())[:2]
        best_res1_per_var[a] = sorted_cms[0]
        for cm in sorted_cms:
            res_cands.add(cm)
            for bvec in basis0[:8]:
                shifted = cm ^ bvec
                if 0 < shifted.bit_count() <= 8:
                    res_cands.add(shifted)
        if len(sorted_cms) == 2:
            diff = sorted_cms[0] ^ sorted_cms[1]
            if 0 < diff.bit_count() <= 8:
                res_cands.add(diff)

    for a, b in quad_pairs:
        va = best_res1_per_var.get(a)
        vb = best_res1_per_var.get(b)
        if va and vb:
            cm = _reduce_vector(va ^ vb, basis0)
            if 0 < cm.bit_count() <= 8:
                res_cands.add(cm)

    res_biased = []
    res_low_w = []
    for cm in res_cands:
        w = cm.bit_count()
        vec = _mask_xor_u64(cm, Y_u64)
        bias = abs(_popcount_u64(vec) - half) / N
        if bias > 1e-9:
            res_biased.append((bias, w, cm))
        elif w <= 5:
            res_low_w.append((0.0, w, cm))

    all_biased = scored_null + res_biased
    by_bias = sorted(all_biased, key=lambda t: (-t[0], t[1]))[:44]
    by_eff = sorted(all_biased, key=lambda t: (-t[0] / max(1, t[1] - 1), -t[0]))[:44]
    low_w_null.sort(key=lambda t: t[1])
    res_low_w.sort(key=lambda t: t[1])

    seen = set()
    pool = []
    for item in by_bias + by_eff + low_w_null[:8] + res_low_w[:8]:
        if item[2] not in seen:
            seen.add(item[2])
            pool.append(item)
    return pool[:76]


def _is_independent(basis_pivots, mask):
    x = mask
    while x:
        p = x.bit_length() - 1
        if p in basis_pivots:
            x ^= basis_pivots[p]
        else:
            return True, p, x
    return False, -1, 0


def _compile_xors_paar(masks, m):
    """Compile a list of bitmasks over 0..m-1 into XOR gates using Paar's greedy pair sharing."""
    cur = list(masks)
    gates = []
    nxt = m
    while True:
        multi = [i for i, cm in enumerate(cur) if cm.bit_count() > 1]
        if not multi:
            break
        pair_counts = {}
        pair_bonus = {}
        for i in multi:
            cm = cur[i]
            bits = []
            x = cm
            while x:
                lsb = x & -x
                bits.append(lsb.bit_length() - 1)
                x ^= lsb
            nb = len(bits)
            inv_w = 1.0 / nb
            for a in range(nb):
                ba = bits[a]
                for b in range(a + 1, nb):
                    pair = (ba, bits[b])
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1
                    pair_bonus[pair] = pair_bonus.get(pair, 0.0) + inv_w
        best_pair = max(pair_counts.keys(), key=lambda p: (pair_counts[p], pair_bonus[p]))
        u, v = best_pair
        gates.append(("XOR", u, v))
        uv_mask = (1 << u) | (1 << v)
        new_bit = 1 << nxt
        for i in multi:
            if (cur[i] & uv_mask) == uv_mask:
                cur[i] = (cur[i] ^ uv_mask) | new_bit
        nxt += 1
    out_wires = [cm.bit_length() - 1 for cm in cur]
    return gates, out_wires


def _compile_xors_bp(masks, m):
    """Boyar-Peralta SLP XOR compiler with cancellation support; falls back to Paar if larger."""
    paar_gates, paar_wires = _compile_xors_paar(masks, m)
    if len(paar_gates) <= len(masks):
        return paar_gates, paar_wires

    used_union = 0
    for cm in masks:
        used_union |= cm
    base_wires = []
    base_masks = []
    x = used_union
    while x:
        lsb = x & -x
        base_wires.append(lsb.bit_length() - 1)
        base_masks.append(lsb)
        x ^= lsb

    mask_to_wire = {bm: bw for bm, bw in zip(base_masks, base_wires)}
    targets = list(masks)
    n_t = len(targets)
    solved = [t in mask_to_wire for t in targets]
    reps = []
    for t in targets:
        r = 0
        for idx, bm in enumerate(base_masks):
            if t & bm:
                r |= 1 << idx
        reps.append(r)

    gates = []
    nxt = m
    max_steps = len(paar_gates)

    while not all(solved) and len(gates) < max_steps:
        found_exact = None
        nb = len(base_masks)
        for ti in range(n_t):
            if solved[ti]:
                continue
            t = targets[ti]
            for u in range(nb):
                need = t ^ base_masks[u]
                if need in mask_to_wire:
                    v_wire = mask_to_wire[need]
                    found_exact = (base_wires[u], v_wire, t)
                    break
            if found_exact is not None:
                break

        if found_exact is not None:
            wu, wv, new_m = found_exact
            gates.append(("XOR", wu, wv))
            new_idx = len(base_masks)
            base_wires.append(nxt)
            base_masks.append(new_m)
            mask_to_wire[new_m] = nxt
            for ti in range(n_t):
                if not solved[ti] and targets[ti] == new_m:
                    solved[ti] = True
                    reps[ti] = 1 << new_idx
            nxt += 1
            continue

        pair_score = {}
        pair_norm = {}
        for ti in range(n_t):
            if solved[ti]:
                continue
            r = reps[ti]
            bits = []
            tmp = r
            while tmp:
                lsb = tmp & -tmp
                bits.append(lsb.bit_length() - 1)
                tmp ^= lsb
            nb_t = len(bits)
            inv_w = 1.0 / nb_t
            for a in range(nb_t):
                ba = bits[a]
                for b in range(a + 1, nb_t):
                    pair = (ba, bits[b])
                    pair_score[pair] = pair_score.get(pair, 0) + 1
                    pair_norm[pair] = pair_norm.get(pair, 0.0) + inv_w

        if not pair_score:
            break
        best_u, best_v = max(pair_score.keys(), key=lambda p: (pair_score[p], pair_norm[p]))
        new_m = base_masks[best_u] ^ base_masks[best_v]
        gates.append(("XOR", base_wires[best_u], base_wires[best_v]))
        new_idx = len(base_masks)
        base_wires.append(nxt)
        base_masks.append(new_m)
        mask_to_wire[new_m] = nxt
        uv_bit = (1 << best_u) | (1 << best_v)
        new_bit = 1 << new_idx
        for ti in range(n_t):
            if solved[ti]:
                continue
            if targets[ti] == new_m:
                solved[ti] = True
                reps[ti] = new_bit
            elif (reps[ti] & uv_bit) == uv_bit:
                reps[ti] = (reps[ti] ^ uv_bit) | new_bit
        nxt += 1

    if all(solved) and len(gates) < len(paar_gates):
        out_wires = [mask_to_wire[t] for t in targets]
        return gates, out_wires
    return paar_gates, paar_wires


def _beam_select_syndromes(pool, Y_bits, n, m, max_gates):
    """Diverse beam search for linearly independent syndrome subsets up to k=12 with 1-swap refinement."""
    N = 1 << n
    k_beam_max = min(8, len(pool))
    if k_beam_max == 0:
        return []

    syn_bits = []
    mask_to_idx = {}
    for idx_p, (_bias, _w, cm) in enumerate(pool):
        acc = np.zeros(N, dtype=np.uint8)
        x = cm
        while x:
            lsb = x & -x
            acc ^= Y_bits[lsb.bit_length() - 1]
            x ^= lsb
        syn_bits.append(acc)
        mask_to_idx[cm] = idx_p

    xor_cost_cache = {}

    def get_xor_cost(masks_tuple):
        key = tuple(sorted(masks_tuple))
        c = xor_cost_cache.get(key)
        if c is None:
            gates_xor, _ = _compile_xors_paar(masks_tuple, m)
            c = len(gates_xor)
            xor_cost_cache[key] = c
        return c

    beam = [(0.0, 0, (), {}, np.zeros(N, dtype=np.int32))]
    selected_by_k = {}

    for k in range(1, k_beam_max + 1):
        next_beam = []
        seen_sets = set()
        inv_2k = 1.0 / (1 << k)
        min_rem = 0 if k == 1 else min(5, k - 1)
        for _tv_prev, _xc_prev, masks_t, pivots, idx_arr in beam:
            for i, (_bias, _w, cm) in enumerate(pool):
                if cm in masks_t:
                    continue
                indep, p, rem = _is_independent(pivots, cm)
                if not indep:
                    continue
                key = tuple(sorted(masks_t + (cm,)))
                if key in seen_sets:
                    continue
                seen_sets.add(key)
                new_masks = masks_t + (cm,)
                xor_cost = get_xor_cost(new_masks)
                if xor_cost > max_gates - min_rem:
                    continue
                new_idx = (idx_arr << 1) | syn_bits[i]
                counts = np.bincount(new_idx, minlength=(1 << k))
                tv = float(0.5 * np.abs(counts * (1.0 / N) - inv_2k).sum())
                new_pivots = dict(pivots)
                new_pivots[p] = rem
                next_beam.append((tv, xor_cost, new_masks, new_pivots, new_idx, counts))
        if not next_beam:
            break

        by_tv = sorted(next_beam, key=lambda t: (-t[0], t[1]))
        by_eff = sorted(next_beam, key=lambda t: -(t[0] - 0.005 * t[1]))
        beam_next = []
        beam_seen = set()
        for t in by_tv[:3] + by_eff[:3]:
            if t[2] not in beam_seen:
                beam_seen.add(t[2])
                beam_next.append((t[0], t[1], t[2], t[3], t[4]))
        beam = beam_next[:6]

        k_list = []
        k_seen = set()
        for t in by_tv[:2] + by_eff[:2]:
            if t[2] not in k_seen:
                k_seen.add(t[2])
                k_list.append((t[0], t[1], t[2], t[5]))
        selected_by_k[k] = k_list

    max_k_ext = 12 if max_gates >= 52 else (11 if max_gates >= 48 else (10 if max_gates >= 44 else 8))
    if max_k_ext > 8 and len(pool) >= 9 and beam:
        ext_beam = beam[:2]
        for k in range(9, min(max_k_ext + 1, len(pool) + 1)):
            next_ext = []
            seen_sets = set()
            inv_2k = 1.0 / (1 << k)
            min_rem = 8
            for tv_prev, xc_prev, masks_t, pivots, idx_arr in ext_beam:
                for i, (_bias, _w, cm) in enumerate(pool):
                    if cm in masks_t:
                        continue
                    indep, p, rem = _is_independent(pivots, cm)
                    if not indep:
                        continue
                    key = tuple(sorted(masks_t + (cm,)))
                    if key in seen_sets:
                        continue
                    seen_sets.add(key)
                    new_masks = masks_t + (cm,)
                    xor_cost = get_xor_cost(new_masks)
                    if xor_cost > max_gates - min_rem:
                        continue
                    new_idx = (idx_arr << 1) | syn_bits[i]
                    counts = np.bincount(new_idx, minlength=(1 << k))
                    tv = float(0.5 * np.abs(counts * (1.0 / N) - inv_2k).sum())
                    gain = tv - tv_prev
                    if gain <= 1e-6:
                        continue
                    d_xc = max(1, xor_cost - xc_prev)
                    new_pivots = dict(pivots)
                    new_pivots[p] = rem
                    next_ext.append((tv, gain / d_xc, xor_cost, new_masks, new_pivots, new_idx, counts))
            if not next_ext:
                break
            by_tv = sorted(next_ext, key=lambda t: (-t[0], t[2]))
            by_ratio = sorted(next_ext, key=lambda t: (-t[1], -t[0]))
            ext_next = []
            ext_seen = set()
            k_list = []
            for t in by_tv[:2] + by_ratio[:2]:
                if t[3] not in ext_seen:
                    ext_seen.add(t[3])
                    ext_next.append((t[0], t[2], t[3], t[4], t[5]))
                    k_list.append((t[0], t[2], t[3], t[6]))
            selected_by_k[k] = k_list
            ext_beam = ext_next[:2]

    chosen = []
    seen_m = set()
    all_items = []
    for k in sorted(selected_by_k.keys()):
        k_items = selected_by_k[k]
        all_items.extend(k_items)
        for item in k_items[:2]:
            if item[2] not in seen_m:
                seen_m.add(item[2])
                chosen.append(item)
    all_items.sort(key=lambda t: -(t[0] - 0.002 * t[1]))
    for item in all_items:
        if len(chosen) >= 24:
            break
        if item[2] not in seen_m:
            seen_m.add(item[2])
            chosen.append(item)

    chosen.sort(key=lambda t: -(t[0] - 0.002 * t[1]))
    swap_added = []
    pool_lim = min(24, len(pool))
    for tv0, xc0, masks_t, _cnt0 in chosen[:4]:
        k = len(masks_t)
        if k < 4:
            continue
        inv_2k = 1.0 / (1 << k)
        min_rem = min(5, k - 1) if k <= 8 else 8
        best_sc = tv0 - 0.003 * xc0
        best_item = None
        for pos in range(k):
            rest = masks_t[:pos] + masks_t[pos + 1:]
            pivs = {}
            idx_rest = np.zeros(N, dtype=np.int32)
            for rm in rest:
                _ind, p, rem = _is_independent(pivs, rm)
                pivs[p] = rem
                idx_rest = (idx_rest << 1) | syn_bits[mask_to_idx[rm]]
            for i in range(pool_lim):
                cm = pool[i][2]
                if cm in masks_t:
                    continue
                indep, _p, _rem = _is_independent(pivs, cm)
                if not indep:
                    continue
                new_masks = rest + (cm,)
                xc = get_xor_cost(new_masks)
                if xc > max_gates - min_rem:
                    continue
                new_idx = (idx_rest << 1) | syn_bits[i]
                counts = np.bincount(new_idx, minlength=(1 << k))
                tv = float(0.5 * np.abs(counts * (1.0 / N) - inv_2k).sum())
                sc = tv - 0.003 * xc
                if sc > best_sc + 1e-6:
                    best_sc = sc
                    best_item = (tv, xc, new_masks, counts)
        if best_item is not None and best_item[2] not in seen_m:
            seen_m.add(best_item[2])
            swap_added.append(best_item)

    chosen.extend(swap_added)
    chosen.sort(key=lambda t: -(t[0] - 0.002 * t[1]))
    return [(t[0], t[2], t[3]) for t in chosen]


def _score_u64_batch(tts_u64, lut):
    """Compute signed dot products with d for a 1D uint64 array of truth tables (k <= 6)."""
    b = ((tts_u64[:, None] >> _SHIFTS8) & np.uint64(0xFF)).astype(np.intp)
    return lut[_COLS8, b].sum(axis=1)


def _score_u64_multi(tts_u64, lut, cols):
    """Compute signed dot products with d for a 2D (N, W) uint64 array of truth tables (k >= 7)."""
    b = ((tts_u64[:, :, None] >> _SHIFTS8) & np.uint64(0xFF)).reshape(tts_u64.shape[0], -1).astype(np.intp)
    return lut[cols, b].sum(axis=1)


def _compile_dt_node(node, gates, k):
    """Compile a decision tree node into (wire, is_neg) or ('CONST', val)."""
    if node[0] == "LEAF":
        return ("CONST", node[1])
    var, c0, c1 = node[1], node[2], node[3]
    r0 = _compile_dt_node(c0, gates, k)
    r1 = _compile_dt_node(c1, gates, k)
    if r0 == r1:
        return r0
    if r0[0] == "CONST" and r1[0] == "CONST":
        return (var, r0[1] == 1)
    if r0[0] == "CONST":
        w1, neg1 = r1
        if r0[1] == 0:
            op = "ANDN" if neg1 else "AND"
            gates.append((op, var, w1))
            return (k + len(gates) - 1, False)
        else:
            op = "AND" if neg1 else "ANDN"
            gates.append((op, var, w1))
            return (k + len(gates) - 1, True)
    if r1[0] == "CONST":
        w0, neg0 = r0
        if r1[1] == 0:
            if not neg0:
                gates.append(("ANDN", w0, var))
                return (k + len(gates) - 1, False)
            else:
                gates.append(("OR", var, w0))
                return (k + len(gates) - 1, True)
        else:
            if not neg0:
                gates.append(("OR", var, w0))
                return (k + len(gates) - 1, False)
            else:
                gates.append(("ANDN", w0, var))
                return (k + len(gates) - 1, True)

    w0, neg0 = r0
    w1, neg1 = r1
    if w0 == w1:
        gates.append(("XOR", var, w0))
        return (k + len(gates) - 1, neg0)

    gates.append(("XOR", w0, w1))
    t1 = k + len(gates) - 1
    diff_neg = neg0 ^ neg1
    gates.append(("ANDN" if diff_neg else "AND", var, t1))
    t2 = k + len(gates) - 1
    gates.append(("XOR", w0, t2))
    t3 = k + len(gates) - 1
    return (t3, neg0)


def _synthesize_shannon(d, k, rem_gates):
    """Top-down Neyman-Pearson Shannon/ITE decision-tree synthesizer."""
    if rem_gates <= 0 or k <= 1:
        return [], 0, -1.0
    M = 1 << k
    zs = np.arange(M, dtype=np.int32)
    var_masks = [((zs >> (k - 1 - i)) & 1).astype(bool) for i in range(k)]

    s0 = float(d.sum())
    root = ["LEAF", 1 if s0 > 0.0 else 0, np.arange(M, dtype=np.int32), tuple(range(k))]
    leaves = [root]

    best_adv = -1.0
    best_gates = []
    best_wire = 0
    cur_adv = max(0.0, s0)

    max_splits = min(28, rem_gates + 2)
    for _ in range(max_splits):
        best_gain = 1e-12
        best_choice = None
        for li, leaf in enumerate(leaves):
            idxs = leaf[2]
            avail = leaf[3]
            if idxs.size <= 1 or not avail:
                continue
            d_sub = d[idxs]
            base_val = max(0.0, float(d_sub.sum()))
            for v in avail:
                m1 = var_masks[v][idxs]
                s1 = float(d_sub[m1].sum())
                s0_sub = float(d_sub.sum()) - s1
                gain = max(0.0, s0_sub) + max(0.0, s1) - base_val
                if gain > best_gain:
                    best_gain = gain
                    best_choice = (li, v, idxs[~m1], idxs[m1], s0_sub, s1)
        if best_choice is None:
            break

        li, v, idx0, idx1, s0_sub, s1 = best_choice
        leaf = leaves.pop(li)
        new_avail = tuple(u for u in leaf[3] if u != v)
        c0 = ["LEAF", 1 if s0_sub > 0.0 else 0, idx0, new_avail]
        c1 = ["LEAF", 1 if s1 > 0.0 else 0, idx1, new_avail]
        leaf[0] = "NODE"
        leaf[1] = v
        leaf[2] = c0
        leaf[3] = c1
        leaves.append(c0)
        leaves.append(c1)
        cur_adv += best_gain

        gates = []
        res = _compile_dt_node(root, gates, k)
        if res[0] != "CONST" and len(gates) <= rem_gates:
            if cur_adv > best_adv + 1e-12:
                best_adv = cur_adv
                best_gates = gates
                best_wire = res[0]
        elif len(gates) > rem_gates:
            break

    return best_gates, best_wire, best_adv


def _synthesize_combiner_u64_from_d(d, k, rem_gates):
    """Beam-search DAG synthesizer on k<=6 inputs given exact signed weight vector d."""
    M = 1 << k
    tv = 0.5 * float(np.abs(d).sum())

    d64 = np.zeros(64, dtype=np.float64)
    d64[:M] = d
    lut = np.empty((8, 256), dtype=np.float64)
    for c in range(8):
        lut[c] = _BITS8 @ d64[8 * c : 8 * (c + 1)]

    mask_all = np.uint64((1 << M) - 1) if M < 64 else _U64_ALL
    zs = np.arange(M, dtype=np.uint64)
    init_tts = []
    for i in range(k):
        bits = (zs >> np.uint64(k - 1 - i)) & np.uint64(1)
        tt = np.bitwise_or.reduce(bits << zs)
        init_tts.append(tt)
    init_tts = tuple(init_tts)

    init_scores = np.abs(_score_u64_batch(np.array(init_tts, dtype=np.uint64), lut))
    best_wire = int(np.argmax(init_scores))
    best_adv = float(init_scores[best_wire])
    best_gates = ()

    if rem_gates <= 0 or best_adv >= tv - 1e-12:
        return list(best_gates), best_wire, best_adv

    sh_gates, sh_wire, sh_adv = _synthesize_shannon(d, k, rem_gates)
    if sh_adv > best_adv + 1e-12:
        best_adv = sh_adv
        best_gates = tuple(sh_gates)
        best_wire = sh_wire
        if best_adv >= tv - 1e-12:
            return list(best_gates), best_wire, best_adv

    init_seen = frozenset(int(min(t, mask_all ^ t)) for t in init_tts)
    beam = [(float(init_scores[int(np.argmax(init_scores))]), (), init_tts, int(np.argmax(init_scores)), init_seen)]
    beam_width = 6

    for step in range(rem_gates):
        gates_left = rem_gates - step
        next_cands = []
        for st_adv, st_gates, st_tts, st_bw, st_seen in beam:
            W = len(st_tts)
            cand_tts = []
            cand_meta = []
            for a in range(W):
                ta = st_tts[a]
                na = mask_all ^ ta
                for b in range(a + 1, W):
                    tb = st_tts[b]
                    nb = mask_all ^ tb
                    for op, u, v, tt in (
                        ("AND", a, b, ta & tb),
                        ("OR", a, b, ta | tb),
                        ("XOR", a, b, ta ^ tb),
                        ("ANDN", a, b, ta & nb),
                        ("ANDN", b, a, tb & na),
                    ):
                        canon = int(tt if tt < (mask_all ^ tt) else (mask_all ^ tt))
                        if canon not in st_seen:
                            cand_tts.append(tt)
                            cand_meta.append((op, u, v, canon))
            if not cand_tts:
                continue

            arr = np.array(cand_tts, dtype=np.uint64)
            s1 = np.abs(_score_u64_batch(arr, lut))
            top1 = np.argsort(-s1)[:4]

            chosen = set(int(x) for x in top1)
            s2 = None
            if gates_left >= 2:
                tb_best = st_tts[st_bw]
                nb_best = mask_all ^ tb_best
                s2_0 = np.abs(_score_u64_batch(tb_best & arr, lut))
                s2_1 = np.abs(_score_u64_batch(tb_best | arr, lut))
                s2_2 = np.abs(_score_u64_batch(tb_best ^ arr, lut))
                s2_3 = np.abs(_score_u64_batch(tb_best & (mask_all ^ arr), lut))
                s2_4 = np.abs(_score_u64_batch(arr & nb_best, lut))
                s2 = np.maximum(np.maximum(np.maximum(s2_0, s2_1), np.maximum(s2_2, s2_3)), s2_4)
                top2 = np.argsort(-s2)[:4]
                for x in top2:
                    chosen.add(int(x))

            for idx in chosen:
                op, u, v, canon = cand_meta[idx]
                tt = arr[idx]
                adv1 = float(s1[idx])
                new_w = W
                new_gates = st_gates + ((op, u, v),)
                new_tts = st_tts + (tt,)
                new_seen = st_seen | {canon}
                if adv1 > st_adv:
                    new_adv = adv1
                    new_bw = new_w
                else:
                    new_adv = st_adv
                    new_bw = st_bw

                if new_adv > best_adv + 1e-12:
                    best_adv = new_adv
                    best_gates = new_gates
                    best_wire = new_bw
                    if best_adv >= tv - 1e-12:
                        return list(best_gates), best_wire, best_adv

                look = float(s2[idx]) if s2 is not None else new_adv
                next_cands.append((new_adv, look, new_gates, new_tts, new_bw, new_seen))

        if not next_cands:
            break

        by_adv = sorted(next_cands, key=lambda t: (-t[0], -t[1]))
        by_look = sorted(next_cands, key=lambda t: (-t[1], -t[0]))
        new_beam = []
        seen_states = set()
        for t in by_adv[:3] + by_look[:3]:
            if t[5] not in seen_states:
                seen_states.add(t[5])
                new_beam.append((t[0], t[2], t[3], t[4], t[5]))
                if len(new_beam) >= beam_width:
                    break
        beam = new_beam

    return list(best_gates), best_wire, best_adv


def _eval_local_circuit(gates, k):
    """Evaluate all wire truth tables of a local k-input circuit over {0,1}^k."""
    M = 1 << k
    zs = np.arange(M, dtype=np.uint32)
    vals = [((zs >> (k - 1 - i)) & 1).astype(np.uint8) for i in range(k)]
    for g in gates:
        op = g[0]
        a = vals[g[1]]
        if op == "NOT":
            vals.append(1 ^ a)
        else:
            b = vals[g[2]]
            if op == "AND":
                vals.append(a & b)
            elif op == "OR":
                vals.append(a | b)
            elif op == "XOR":
                vals.append(a ^ b)
            elif op == "ANDN":
                vals.append(a & (1 ^ b))
            elif op == "NAND":
                vals.append(1 ^ (a & b))
            elif op == "NOR":
                vals.append(1 ^ (a | b))
            elif op == "XNOR":
                vals.append(1 ^ (a ^ b))
    return vals


def _pick_second_wires_joint(vals_A, out_A1, vals_B, out_B1, counts_p, N, M):
    """Coordinate-ascent selection of soft-LLR second wires (out_A2, out_B2) maximizing exact 4-bit TVD."""
    inv_N = 1.0 / N
    inv_M = 1.0 / M
    cp_f = counts_p.ravel().astype(np.float64)
    fA1 = vals_A[out_A1].astype(np.int32) << 3
    fB1 = vals_B[out_B1].astype(np.int32) << 1

    out_A2 = 0 if out_A1 != 0 else 1
    out_B2 = 0 if out_B1 != 0 else 1

    for _ in range(2):
        code_B = fB1 | vals_B[out_B2].astype(np.int32)
        best_tv = -1.0
        for wA, vA in enumerate(vals_A):
            if wA == out_A1:
                continue
            code_A = fA1 | (vA.astype(np.int32) << 2)
            code_4 = (code_A[:, None] | code_B[None, :]).ravel()
            cg = np.bincount(code_4, weights=cp_f, minlength=16) * inv_N
            cu = np.bincount(code_4, minlength=16).astype(np.float64) * inv_M
            tv = 0.5 * float(np.abs(cg - cu).sum())
            if tv > best_tv:
                best_tv = tv
                out_A2 = wA

        code_A = fA1 | (vals_A[out_A2].astype(np.int32) << 2)
        best_tv = -1.0
        for wB, vB in enumerate(vals_B):
            if wB == out_B1:
                continue
            code_B = fB1 | vB.astype(np.int32)
            code_4 = (code_A[:, None] | code_B[None, :]).ravel()
            cg = np.bincount(code_4, weights=cp_f, minlength=16) * inv_N
            cu = np.bincount(code_4, minlength=16).astype(np.float64) * inv_M
            tv = 0.5 * float(np.abs(cg - cu).sum())
            if tv > best_tv:
                best_tv = tv
                out_B2 = wB
    return out_A2, out_B2


def _marginal_tv(counts_nd, axes_keep, N):
    """Compute marginal TVD over the kept axes of an n-dim counts tensor."""
    k = counts_nd.ndim
    drop = tuple(i for i in range(k) if i not in axes_keep)
    marg = counts_nd.sum(axis=drop) if drop else counts_nd
    M_sub = 1 << len(axes_keep)
    return 0.5 * float(np.abs(marg.astype(np.float64) * (1.0 / N) - (1.0 / M_sub)).sum())


def _choose_synergy_partition(counts_nd, k, k1, N):
    """Select a (k1, k-k1) partition maximizing TV(A) + TV(B) via greedy synergy clustering."""
    cand_As = [tuple(range(k1)), tuple(range(0, k, 2))[:k1]]
    best_v = max(range(k), key=lambda i: _marginal_tv(counts_nd, (i,), N))
    grp = [best_v]
    while len(grp) < k1:
        best_next = None
        best_tv = -1.0
        for i in range(k):
            if i in grp:
                continue
            tv = _marginal_tv(counts_nd, tuple(grp + [i]), N)
            if tv > best_tv:
                best_tv = tv
                best_next = i
        grp.append(best_next)
    cand_As.append(tuple(sorted(grp)))

    best_perm = None
    best_score = -1.0
    seen = set()
    for A in cand_As:
        if A in seen:
            continue
        seen.add(A)
        B = tuple(i for i in range(k) if i not in A)
        sc = _marginal_tv(counts_nd, A, N) + _marginal_tv(counts_nd, B, N)
        if sc > best_score:
            best_score = sc
            best_perm = (A, B)
    return best_perm


def _synthesize_hierarchical(counts, k, n, rem_gates):
    """2-stage hierarchical combiner for k in {7..12} with joint 4-bit TVD soft-LLR wire selection."""
    if rem_gates < 5 or k < 7 or k > 12:
        return [], 0, -1.0
    N = 1 << n
    M = 1 << k
    k1 = (k + 1) // 2
    k2 = k - k1
    counts_nd = counts.reshape((2,) * k)
    A_idx, B_idx = _choose_synergy_partition(counts_nd, k, k1, N)
    perm = A_idx + B_idx
    counts_p = np.transpose(counts_nd, perm).reshape(1 << k1, 1 << k2)
    counts_A = counts_p.sum(axis=1)
    counts_B = counts_p.sum(axis=0)

    d_A = counts_A.astype(np.float64) * (1.0 / N) - (1.0 / (1 << k1))
    d_B = counts_B.astype(np.float64) * (1.0 / N) - (1.0 / (1 << k2))

    best_res = ([], 0, -1.0)
    budgets = sorted({max(2, rem_gates // 3), max(2, (rem_gates - 3) // 2)})
    for b_sub in budgets:
        gates_A, out_A1, _ = _synthesize_combiner_u64_from_d(d_A, k1, b_sub)
        gates_B, out_B1, _ = _synthesize_combiner_u64_from_d(d_B, k2, b_sub)

        rem_top = rem_gates - len(gates_A) - len(gates_B)
        if rem_top <= 0:
            continue

        vals_A = _eval_local_circuit(gates_A, k1)
        vals_B = _eval_local_circuit(gates_B, k2)
        out_A2, out_B2 = _pick_second_wires_joint(vals_A, out_A1, vals_B, out_B1, counts_p, N, M)

        code_A = (vals_A[out_A1].astype(np.int32) << 3) | (vals_A[out_A2].astype(np.int32) << 2)
        code_B = (vals_B[out_B1].astype(np.int32) << 1) | vals_B[out_B2].astype(np.int32)
        code_4 = (code_A[:, None] | code_B[None, :]).ravel()

        cg_4 = np.bincount(code_4, weights=counts_p.ravel().astype(np.float64), minlength=16) * (1.0 / N)
        cu_4 = np.bincount(code_4, minlength=16).astype(np.float64) * (1.0 / M)
        d_4 = cg_4 - cu_4

        gates_top, out_top, adv_top = _synthesize_combiner_u64_from_d(d_4, 4, rem_top)
        if adv_top <= best_res[2] + 1e-12:
            continue

        full_gates = []
        map_A = {i: A_idx[i] for i in range(k1)}
        for idx, g in enumerate(gates_A):
            if len(g) == 2:
                full_gates.append((g[0], map_A[g[1]]))
            else:
                full_gates.append((g[0], map_A[g[1]], map_A[g[2]]))
            map_A[k1 + idx] = k + len(full_gates) - 1

        map_B = {i: B_idx[i] for i in range(k2)}
        for idx, g in enumerate(gates_B):
            if len(g) == 2:
                full_gates.append((g[0], map_B[g[1]]))
            else:
                full_gates.append((g[0], map_B[g[1]], map_B[g[2]]))
            map_B[k2 + idx] = k + len(full_gates) - 1

        map_top = {0: map_A[out_A1], 1: map_A[out_A2], 2: map_B[out_B1], 3: map_B[out_B2]}
        for idx, g in enumerate(gates_top):
            if len(g) == 2:
                full_gates.append((g[0], map_top[g[1]]))
            else:
                full_gates.append((g[0], map_top[g[1]], map_top[g[2]]))
            map_top[4 + idx] = k + len(full_gates) - 1

        best_res = (full_gates, map_top[out_top], adv_top)

    return best_res


def _synthesize_combiner_multi(counts, k, n, rem_gates):
    """Multi-word uint64 beam-search + Shannon/ITE + hierarchical DAG synthesizer for k >= 7."""
    N = 1 << n
    M = 1 << k
    n_words = M // 64
    n_bytes = 8 * n_words
    d = counts.astype(np.float64) * (1.0 / N) - (1.0 / M)
    tv = 0.5 * float(np.abs(d).sum())

    lut = np.empty((n_bytes, 256), dtype=np.float64)
    for c in range(n_bytes):
        lut[c] = _BITS8 @ d[8 * c : 8 * (c + 1)]
    cols = np.arange(n_bytes, dtype=np.intp)

    zs = np.arange(M, dtype=np.uint32)
    powers = np.uint64(1) << np.arange(64, dtype=np.uint64)
    init_tts = []
    for i in range(k):
        bits = ((zs >> (k - 1 - i)) & 1).reshape(n_words, 64).astype(np.uint64)
        tt = (bits * powers).sum(axis=1, dtype=np.uint64)
        init_tts.append(tt)

    init_arr = np.stack(init_tts, axis=0)
    init_scores = np.abs(_score_u64_multi(init_arr, lut, cols))
    best_wire = int(np.argmax(init_scores))
    best_adv = float(init_scores[best_wire])
    best_gates = ()

    if rem_gates <= 0 or best_adv >= tv - 1e-12:
        return list(best_gates), best_wire, best_adv

    sh_gates, sh_wire, sh_adv = _synthesize_shannon(d, k, rem_gates)
    if sh_adv > best_adv + 1e-12:
        best_adv = sh_adv
        best_gates = tuple(sh_gates)
        best_wire = sh_wire
        if best_adv >= tv - 1e-12:
            return list(best_gates), best_wire, best_adv

    h_gates, h_wire, h_adv = _synthesize_hierarchical(counts, k, n, rem_gates)
    if h_adv > best_adv + 1e-12:
        best_adv = h_adv
        best_gates = tuple(h_gates)
        best_wire = h_wire
        if best_adv >= tv - 1e-12:
            return list(best_gates), best_wire, best_adv

    if k >= 11:
        return list(best_gates), best_wire, best_adv

    def canon_key(tt_vec):
        t1 = tuple(int(x) for x in tt_vec)
        t2 = tuple(int(x ^ _U64_ALL) for x in tt_vec)
        return t1 if t1 < t2 else t2

    init_seen = frozenset(canon_key(t) for t in init_tts)
    beam = [(float(init_scores[int(np.argmax(init_scores))]), (), tuple(init_tts), int(np.argmax(init_scores)), init_seen)]
    beam_width = 4 if k == 7 else (3 if k == 8 else 2)
    max_steps = min(rem_gates, 24 if k <= 8 else 16)

    for step in range(max_steps):
        gates_left = rem_gates - step
        next_cands = []
        for st_adv, st_gates, st_tts, st_bw, st_seen in beam:
            W = len(st_tts)
            cand_tts = []
            cand_meta = []
            for a in range(W):
                ta = st_tts[a]
                na = _U64_ALL ^ ta
                for b in range(a + 1, W):
                    tb = st_tts[b]
                    nb = _U64_ALL ^ tb
                    for op, u, v, tt in (
                        ("AND", a, b, ta & tb),
                        ("OR", a, b, ta | tb),
                        ("XOR", a, b, ta ^ tb),
                        ("ANDN", a, b, ta & nb),
                        ("ANDN", b, a, tb & na),
                    ):
                        ck = canon_key(tt)
                        if ck not in st_seen:
                            cand_tts.append(tt)
                            cand_meta.append((op, u, v, ck))
            if not cand_tts:
                continue

            arr = np.stack(cand_tts, axis=0)
            s1 = np.abs(_score_u64_multi(arr, lut, cols))
            top1 = np.argsort(-s1)[:3]
            chosen = set(int(x) for x in top1)
            s2 = None
            if gates_left >= 2:
                tb_best = st_tts[st_bw][None, :]
                nb_best = _U64_ALL ^ tb_best
                s2_0 = np.abs(_score_u64_multi(tb_best & arr, lut, cols))
                s2_1 = np.abs(_score_u64_multi(tb_best | arr, lut, cols))
                s2_2 = np.abs(_score_u64_multi(tb_best ^ arr, lut, cols))
                s2_3 = np.abs(_score_u64_multi(tb_best & (_U64_ALL ^ arr), lut, cols))
                s2_4 = np.abs(_score_u64_multi(arr & nb_best, lut, cols))
                s2 = np.maximum(np.maximum(np.maximum(s2_0, s2_1), np.maximum(s2_2, s2_3)), s2_4)
                top2 = np.argsort(-s2)[:3]
                for x in top2:
                    chosen.add(int(x))

            for idx in chosen:
                op, u, v, ck = cand_meta[idx]
                tt = arr[idx]
                adv1 = float(s1[idx])
                new_w = W
                new_gates = st_gates + ((op, u, v),)
                new_tts = st_tts + (tt,)
                new_seen = st_seen | {ck}
                if adv1 > st_adv:
                    new_adv = adv1
                    new_bw = new_w
                else:
                    new_adv = st_adv
                    new_bw = st_bw

                if new_adv > best_adv + 1e-12:
                    best_adv = new_adv
                    best_gates = new_gates
                    best_wire = new_bw
                    if best_adv >= tv - 1e-12:
                        return list(best_gates), best_wire, best_adv

                look = float(s2[idx]) if s2 is not None else new_adv
                next_cands.append((new_adv, look, new_gates, new_tts, new_bw, new_seen))

        if not next_cands:
            break

        by_adv = sorted(next_cands, key=lambda t: (-t[0], -t[1]))
        by_look = sorted(next_cands, key=lambda t: (-t[1], -t[0]))
        new_beam = []
        seen_states = set()
        for t in by_adv[:2] + by_look[:2]:
            if t[5] not in seen_states:
                seen_states.add(t[5])
                new_beam.append((t[0], t[2], t[3], t[4], t[5]))
                if len(new_beam) >= beam_width:
                    break
        beam = new_beam

    return list(best_gates), best_wire, best_adv


def _synthesize_combiner(counts, k, n, rem_gates):
    """Synthesize a <= rem_gates boolean circuit on k inputs."""
    if k <= 6:
        N = 1 << n
        M = 1 << k
        d = counts.astype(np.float64) * (1.0 / N) - (1.0 / M)
        return _synthesize_combiner_u64_from_d(d, k, rem_gates)
    return _synthesize_combiner_multi(counts, k, n, rem_gates)


def _prune_circuit(gates, out_wire, m):
    """Prune unused gates and remap wire indices cleanly."""
    needed = {out_wire}
    for idx in range(len(gates) - 1, -1, -1):
        w = m + idx
        if w in needed:
            g = gates[idx]
            needed.add(g[1])
            if len(g) > 2:
                needed.add(g[2])

    remap = {i: i for i in range(m)}
    new_gates = []
    nxt = m
    for idx, g in enumerate(gates):
        w = m + idx
        if w in needed:
            if len(g) == 2:
                new_gates.append((g[0], remap[g[1]]))
            else:
                new_gates.append((g[0], remap[g[1]], remap[g[2]]))
            remap[w] = nxt
            nxt += 1
    return new_gates, remap[out_wire]


def build_p5_distinguisher(eqs, n, m, max_gates):
    """Compile a <= max_gates circuit distinguishing Goldreich P5 from uniform."""
    if max_gates <= 0:
        return [], [0]
    Y_bits, Y_u64 = _eval_outputs_u64(eqs, n)
    pool = _find_candidate_syndromes(eqs, n, m, Y_u64)
    if not pool:
        return [("XOR", 0, 1)], [m]

    top_subsets = _beam_select_syndromes(pool, Y_bits, n, m, max_gates)
    if not top_subsets:
        gates_xor, out_wires = _compile_xors_bp([pool[0][2]], m)
        if len(gates_xor) <= max_gates:
            return gates_xor, [out_wires[0]]
        return [("XOR", 0, 1)], [m]

    best_overall_adv = -1.0
    best_circuit = None

    for tv, masks_t, counts in top_subsets:
        if tv <= best_overall_adv + 1e-12:
            continue
        gates_xor, syn_wires = _compile_xors_bp(masks_t, m)
        rem_gates = max_gates - len(gates_xor)
        if rem_gates < 0:
            continue
        comb_gates, comb_out, adv = _synthesize_combiner(counts, len(masks_t), n, rem_gates)
        if adv > best_overall_adv:
            k = len(masks_t)
            full_gates = list(gates_xor)
            base = m + len(gates_xor)
            wire_map = {i: syn_wires[i] for i in range(k)}
            for idx, g in enumerate(comb_gates):
                if len(g) == 2:
                    full_gates.append((g[0], wire_map[g[1]]))
                else:
                    full_gates.append((g[0], wire_map[g[1]], wire_map[g[2]]))
                wire_map[k + idx] = base + idx
            out_w = wire_map[comb_out]
            pruned_gates, pruned_out = _prune_circuit(full_gates, out_w, m)
            if len(pruned_gates) <= max_gates:
                best_overall_adv = adv
                best_circuit = (pruned_gates, [pruned_out])

    if best_circuit is None:
        return [("XOR", 0, 1)], [m]
    return best_circuit
