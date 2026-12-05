# Champion for t05_ptf_interference_clique
# Score: -526.5  |  sparsity=266 (R5=37, R6=83, R7=146), w_cost=526.5, exp=4.080
# Origin: gen=83 island=1 (Preserve g50's clean baseline-only IRLS and greedy backward elimination, then add dual-KKT margin-gradient prioritized 2-out-1-in (and 3-out-2-in on N=5) combinatorial exchange over E, P_2, K_3, 2K_2, and C_4 characters, plus faster cutting-plane rounds and multi-restart randomized IRLS backward elimination on N=7.)

"""Sparse Destructive-Interference Polynomial Threshold Representation for K_3 (N=5,6,7).
Fuses in-place radix-4 FWHT, damped Newton squared-hinge active-set optimization,
symmetry-breaking IRLS L0-reweighted L1, greedy backward elimination, multi-restart
IRLS pruning for N=7, and dual-KKT prioritized 2-out-1-in / 3-out-2-in combinatorial
exchange with 2K_2 and C_4 interference characters on N=5,6.
"""
from collections import defaultdict
import time
import numpy as np


def _fwht_radix4_inplace(arr):
    """In-place radix-4 Fast Walsh-Hadamard Transform on 1D power-of-2 numpy array."""
    n = arr.shape[0]
    h = 1
    while (h << 2) <= n:
        view = arr.reshape(-1, 4, h)
        a = view[:, 0, :]
        b = view[:, 1, :]
        c = view[:, 2, :]
        d = view[:, 3, :]
        apb = a + b
        amb = a - b
        cpd = c + d
        cmd = c - d
        view[:, 0, :] = apb + cpd
        view[:, 1, :] = amb + cmd
        view[:, 2, :] = apb - cpd
        view[:, 3, :] = amb - cmd
        h <<= 2
    if h < n:
        half = n >> 1
        x = arr[:half].copy()
        y = arr[half:]
        arr[:half] = x + y
        arr[half:] = x - y
    return arr


def _eval_all_buf(buf, masks, weights):
    buf.fill(0)
    buf[masks] = weights
    return _fwht_radix4_inplace(buf)


def _compute_phi(xs, masks):
    """Compute design matrix Phi[i, j] = (-1)^popcount(xs[i] & masks[j]) with bias col -1."""
    v = xs[:, None] & masks[None, :]
    v = v ^ (v >> 16)
    v ^= (v >> 8)
    v ^= (v >> 4)
    v ^= (v >> 2)
    v ^= (v >> 1)
    parity = v & 1
    phi = np.empty((len(xs), len(masks) + 1), dtype=np.float64)
    phi[:, :-1] = 1.0 - 2.0 * parity
    phi[:, -1] = -1.0
    return phi


def _solve_newton(phi, y, w_init=None, reg_vec=None, max_iter=25):
    """Damped Newton solver for regularized squared-hinge loss on active set."""
    _, d = phi.shape
    w = np.zeros(d, dtype=np.float64) if w_init is None else w_init.copy()
    if reg_vec is None:
        reg_vec = np.full(d, 1e-6, dtype=np.float64)
        reg_vec[-1] = 1e-9

    diag_idx = np.arange(d)
    for _ in range(max_iter):
        margins = 1.0 - y * (phi @ w)
        active = margins > 0.0
        if not np.any(active):
            return w, True
        phi_a = phi[active]
        ym_a = y[active] * margins[active]
        grad = -(phi_a.T @ ym_a) + reg_vec * w
        if np.linalg.norm(grad) < 1e-8:
            break
        h_mat = phi_a.T @ phi_a
        h_mat[diag_idx, diag_idx] += reg_vec
        try:
            dw = -np.linalg.solve(h_mat, grad)
        except np.linalg.LinAlgError:
            h_mat[diag_idx, diag_idx] += 1e-4
            dw = -np.linalg.solve(h_mat, grad)

        cur_loss = 0.5 * np.dot(margins[active], margins[active]) + 0.5 * np.dot(reg_vec * w, w)
        step = 1.0
        improved = False
        for _ in range(10):
            w_new = w + step * dw
            m_new = 1.0 - y * (phi @ w_new)
            act_new = m_new > 0.0
            new_loss = 0.5 * np.dot(m_new[act_new], m_new[act_new]) + 0.5 * np.dot(reg_vec * w_new, w_new)
            if new_loss <= cur_loss + 1e-12:
                w = w_new
                improved = True
                break
            step *= 0.5
        if not improved:
            break

    margins = 1.0 - y * (phi @ w)
    return w, bool(np.all(margins <= 1e-5))


def _round_and_verify(masks, w, phi_sub, active_y, has_k3, fwht_int_buf):
    """Round float weights to exact int32, pre-screen on active set, and verify via FWHT."""
    w_feat = w[:-1]
    max_abs = float(np.max(np.abs(w_feat))) if len(w_feat) > 0 else 0.0
    if max_abs == 0.0:
        return None
    w_norm = w_feat / max_abs
    pos_act = active_y > 0.0
    neg_act = ~pos_act
    phi_feat = phi_sub[:, :-1]
    for scale in (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024, 2048, 4096):
        w_int = np.round(w_norm * scale).astype(np.int32)
        nz = w_int != 0
        if not np.any(nz):
            continue
        act_vals = phi_feat @ w_int.astype(np.float64)
        if act_vals[pos_act].min() <= act_vals[neg_act].max():
            continue
        vals = _eval_all_buf(fwht_int_buf, masks[nz], w_int[nz])
        min_pos = int(vals[has_k3].min())
        max_neg = int(vals[~has_k3].max())
        if min_pos > max_neg:
            w_nz = w_int[nz]
            g = int(np.gcd.reduce(np.abs(w_nz)))
            if g > 1:
                w_nz = w_nz // g
                max_neg //= g
            terms = [(int(m), int(c)) for m, c in zip(masks[nz], w_nz)]
            return terms, int(max_neg), nz
    return None


def _baseline_ptf(n_verts):
    edges = [(u, v) for u in range(n_verts) for v in range(u + 1, n_verts)]
    e_bit = {e: (1 << i) for i, e in enumerate(edges)}
    coeffs = defaultdict(int)
    const_term = 0
    tri_masks = []
    for u in range(n_verts):
        for v in range(u + 1, n_verts):
            b1 = e_bit[(u, v)]
            for w in range(v + 1, n_verts):
                b2 = e_bit[(u, w)]
                b3 = e_bit[(v, w)]
                tri_masks.append(b1 | b2 | b3)
                const_term += 1
                coeffs[b1] -= 1
                coeffs[b2] -= 1
                coeffs[b3] -= 1
                coeffs[b1 ^ b2] += 1
                coeffs[b1 ^ b3] += 1
                coeffs[b2 ^ b3] += 1
                coeffs[b1 ^ b2 ^ b3] -= 1
    terms = [(m, c) for m, c in coeffs.items() if m != 0 and c != 0]
    threshold = -const_term
    return terms, threshold, tri_masks, edges, e_bit


def _symmetry_break_weights(masks, edges, n_verts, shift=0, rng=None):
    """Vertex-order symmetry-breaking multipliers for IRLS."""
    n_edges = len(edges)
    if rng is None:
        perm = [(u + shift) % n_verts for u in range(n_verts)]
    else:
        perm = rng.permutation(n_verts).tolist()
    edge_score = np.empty(n_edges, dtype=np.float64)
    for i, (u, v) in enumerate(edges):
        edge_score[i] = (perm[u] + perm[v] + 1.0) / (2.0 * n_verts)
    sb = np.ones(len(masks), dtype=np.float64)
    for idx, m in enumerate(masks):
        mm = int(m)
        s = 0.0
        cnt = 0
        while mm:
            lsb = mm & -mm
            e_i = lsb.bit_length() - 1
            s += edge_score[e_i]
            cnt += 1
            mm ^= lsb
        avg_s = s / max(1, cnt)
        sb[idx] = 0.85 + 0.30 * avg_s + 0.04 * (cnt - 1)
    return sb


def _extra_interference_masks(n_verts, edges, e_bit, base_set):
    """Generate degree-2 disjoint edge pairs (2K_2) and degree-4 4-cycles (C_4) for N=5,6."""
    extra = []
    seen = set(base_set)
    n_edges = len(edges)
    # 2K_2: disjoint edge pairs
    for i in range(n_edges):
        u1, v1 = edges[i]
        b1 = 1 << i
        for j in range(i + 1, n_edges):
            u2, v2 = edges[j]
            if u1 != u2 and u1 != v2 and v1 != u2 and v1 != v2:
                m = b1 | (1 << j)
                if m not in seen:
                    seen.add(m)
                    extra.append(m)
    # C_4: 4-cycles on every 4-vertex subset
    for a in range(n_verts):
        for b in range(a + 1, n_verts):
            for c in range(b + 1, n_verts):
                for d in range(c + 1, n_verts):
                    for cyc in (
                        e_bit[(a, b)] | e_bit[(b, c)] | e_bit[(c, d)] | e_bit[(a, d)],
                        e_bit[(a, b)] | e_bit[(b, d)] | e_bit[(c, d)] | e_bit[(a, c)],
                        e_bit[(a, c)] | e_bit[(b, c)] | e_bit[(b, d)] | e_bit[(a, d)],
                    ):
                        if cyc not in seen:
                            seen.add(cyc)
                            extra.append(cyc)
    return extra


def build_triangle_ptf(n_verts):
    """Return `(terms, threshold)` where `terms` is a list of `(edge_bitmask_int, int_weight)`
    with `1 <= mask < (1 << n_edges)` and `threshold` is an int.
    """
    t_start = time.perf_counter()
    best_terms, best_threshold, tri_masks, edges, e_bit = _baseline_ptf(n_verts)
    n_edges = len(edges)
    if n_verts < 4 or n_verts > 7:
        return best_terms, best_threshold

    budget = {4: 0.8, 5: 2.2, 6: 5.5, 7: 17.3}.get(n_verts, 3.0)
    deadline = t_start + budget
    n_graphs = 1 << n_edges
    x_all = np.arange(n_graphs, dtype=np.uint32)
    has_k3 = np.zeros(n_graphs, dtype=np.bool_)
    for tm in tri_masks:
        has_k3 |= ((x_all & tm) == tm)
    no_k3 = ~has_k3

    fwht_f32_buf = np.empty(n_graphs, dtype=np.float32)
    fwht_i32_buf = np.empty(n_graphs, dtype=np.int32)

    base_masks = [m for m, _ in best_terms]
    n_base = len(base_masks)
    w_base = np.array([c for _, c in best_terms], dtype=np.float64)

    extra_masks = _extra_interference_masks(n_verts, edges, e_bit, base_masks) if n_verts in (5, 6) else []
    masks = np.array(base_masks + extra_masks, dtype=np.uint32)
    n_masks = len(masks)

    # Build initial active set
    if n_verts <= 5:
        active_xs = x_all.copy()
        active_set = set(range(n_graphs))
    else:
        base_vals = _eval_all_buf(fwht_i32_buf, masks[:n_base], w_base.astype(np.int32))
        pos_boundary = np.flatnonzero(has_k3 & (base_vals == best_threshold + 8))
        neg_all = np.flatnonzero(no_k3)
        max_init = 350 if n_verts == 6 else 420
        if len(pos_boundary) > max_init:
            pos_sel = pos_boundary[np.linspace(0, len(pos_boundary) - 1, max_init, dtype=np.int64)]
        else:
            pos_sel = pos_boundary
        if len(neg_all) > max_init:
            neg_sel = neg_all[np.linspace(0, len(neg_all) - 1, max_init, dtype=np.int64)]
        else:
            neg_sel = neg_all
        seeds = [0] + [1 << i for i in range(n_edges)] + tri_masks
        active_set = set(seeds) | set(int(i) for i in pos_sel) | set(int(i) for i in neg_sel)
        active_xs = np.array(sorted(active_set), dtype=np.uint32)

    active_y = np.where(has_k3[active_xs], 1.0, -1.0)
    phi_full = _compute_phi(active_xs, masks)

    # Phase 0: Clean baseline-only symmetry-breaking IRLS L0-reweighted L1
    sb_base = _symmetry_break_weights(masks[:n_base], edges, n_verts, shift=0)
    col_base = np.append(np.arange(n_base, dtype=np.int64), n_masks)
    phi_base = phi_full[:, col_base]
    w_cur = np.append(w_base / 4.0, best_threshold / 4.0)
    for _ in range(4):
        reg = np.empty(n_base + 1, dtype=np.float64)
        reg[:-1] = (2e-3 * sb_base) / np.power(np.abs(w_cur[:-1]) + 1e-2, 1.5)
        reg[-1] = 1e-9
        w_cur, _ = _solve_newton(phi_base, active_y, w_init=w_cur, reg_vec=reg, max_iter=20)

    default_rounds = 1 if n_verts <= 5 else (6 if n_verts == 6 else 7)
    k_add_default = 24 if n_verts == 6 else 40

    def test_subset(keep_idx, w_warm=None, max_rounds=default_rounds):
        nonlocal active_xs, active_y, phi_full
        sub_masks = masks[keep_idx]
        col_idx = np.append(keep_idx, n_masks)
        w_try = w_warm
        rounds = 1 if n_verts <= 5 else max_rounds
        for _ in range(rounds):
            if time.perf_counter() >= deadline:
                return None, None, None
            phi_sub = phi_full[:, col_idx]
            w_try, feas = _solve_newton(phi_sub, active_y, w_init=w_try, max_iter=25)
            if not feas:
                return None, None, None
            if n_verts <= 5:
                res = _round_and_verify(sub_masks, w_try, phi_sub, active_y, has_k3, fwht_i32_buf)
                if res is not None:
                    terms_new, thr_new, nz = res
                    return (terms_new, thr_new), keep_idx[nz], np.append(w_try[:-1][nz], w_try[-1])
                return None, None, None
            vals_f = _eval_all_buf(fwht_f32_buf, sub_masks, w_try[:-1].astype(np.float32))
            min_pos = float(vals_f[has_k3].min())
            max_neg = float(vals_f[no_k3].max())
            if min_pos > max_neg:
                res = _round_and_verify(sub_masks, w_try, phi_sub, active_y, has_k3, fwht_i32_buf)
                if res is not None:
                    terms_new, thr_new, nz = res
                    return (terms_new, thr_new), keep_idx[nz], np.append(w_try[:-1][nz], w_try[-1])
                return None, None, None
            mid = 0.5 * (min_pos + max_neg)
            pos_viol = np.flatnonzero(has_k3 & (vals_f <= mid))
            neg_viol = np.flatnonzero(no_k3 & (vals_f >= mid))
            new_pts = []
            k_add = k_add_default
            if len(pos_viol) > 0:
                if len(pos_viol) > k_add:
                    top = np.argpartition(vals_f[pos_viol], k_add)[:k_add]
                    pos_viol = pos_viol[top]
                new_pts.extend(int(i) for i in pos_viol if int(i) not in active_set)
            if len(neg_viol) > 0:
                if len(neg_viol) > k_add:
                    top = np.argpartition(-vals_f[neg_viol], k_add)[:k_add]
                    neg_viol = neg_viol[top]
                new_pts.extend(int(i) for i in neg_viol if int(i) not in active_set)
            if not new_pts:
                return None, None, None
            for pt in new_pts:
                active_set.add(pt)
            new_arr = np.array(new_pts, dtype=np.uint32)
            new_y = np.where(has_k3[new_arr], 1.0, -1.0)
            new_phi = _compute_phi(new_arr, masks)
            active_xs = np.concatenate([active_xs, new_arr])
            active_y = np.concatenate([active_y, new_y])
            phi_full = np.vstack([phi_full, new_phi])
        return None, None, None

    keep = np.arange(n_base, dtype=np.int64)
    w_keep = w_cur.copy()

    # Phase 1: Batch pruning from smallest |w| upward
    batch = max(1, len(keep) // 8)
    while batch >= 1 and time.perf_counter() < t_start + budget * 0.32:
        order = np.argsort(np.abs(w_keep[:-1]))
        if len(keep) <= batch + 1:
            batch //= 2
            continue
        cand_mask = np.ones(len(keep), dtype=np.bool_)
        cand_mask[order[:batch]] = False
        cand_keep = keep[cand_mask]
        w_warm = np.append(w_keep[:-1][cand_mask], w_keep[-1])
        res, keep_nz, w_new = test_subset(cand_keep, w_warm=w_warm)
        if res is not None:
            terms_new, thr_new = res
            if len(terms_new) < len(best_terms):
                best_terms, best_threshold = terms_new, thr_new
            keep = keep_nz
            w_keep = w_new
        else:
            batch //= 2

    def greedy_1drop(max_check=None, rng_order=None):
        nonlocal best_terms, best_threshold, keep, w_keep
        any_improved = False
        changed = True
        while changed and time.perf_counter() < deadline:
            changed = False
            order = np.argsort(np.abs(w_keep[:-1]))
            if rng_order is not None and len(order) > 8:
                top_m = min(32, len(order))
                order[:top_m] = rng_order.permutation(order[:top_m])
            if max_check is not None:
                order = order[:max_check]
            for pos in order:
                if time.perf_counter() >= deadline or len(keep) <= 1:
                    break
                cand_mask = np.ones(len(keep), dtype=np.bool_)
                cand_mask[pos] = False
                cand_keep = keep[cand_mask]
                w_warm = np.append(w_keep[:-1][cand_mask], w_keep[-1])
                res, keep_nz, w_new = test_subset(cand_keep, w_warm=w_warm)
                if res is not None:
                    terms_new, thr_new = res
                    if len(terms_new) < len(best_terms):
                        best_terms, best_threshold = terms_new, thr_new
                    keep = keep_nz
                    w_keep = w_new
                    changed = True
                    any_improved = True
                    break
        return any_improved

    # Phase 2: Initial greedy backward elimination
    greedy_1drop(max_check=55 if n_verts == 7 else None)

    # Phase 3: Multi-shift/randomized IRLS + dual-KKT prioritized combinatorial exchange
    rng = np.random.default_rng(1337 + n_verts)
    irls_schedule = [
        (5e-3, 1), (2e-2, 2), (6e-2, 3), (1.5e-1, 4),
        (1e-2, 5), (4e-2, 6), (1e-1, 0), (3e-2, -1), (8e-2, -2),
    ]
    sched_idx = 0

    def rank_dropped_kkt(base_keep, base_w, bias, dropped_arr):
        pred = phi_full[:, base_keep] @ base_w - bias
        viol = np.maximum(0.0, 1.2 - active_y * pred)
        if not np.any(viol > 0.0):
            viol = np.exp(-np.maximum(0.0, active_y * pred))
        r = active_y * viol
        scores = np.abs(phi_full[:, dropped_arr].T @ r)
        return dropped_arr[np.argsort(-scores)]

    while time.perf_counter() < deadline:
        improved = False

        # 3a: Symmetry-breaking / randomized IRLS re-weighting on current support
        if sched_idx < len(irls_schedule):
            alpha, shift = irls_schedule[sched_idx]
            sched_idx += 1
            col_idx = np.append(keep, n_masks)
            phi_sub = phi_full[:, col_idx]
            sb_sub = _symmetry_break_weights(
                masks[keep], edges, n_verts, shift=max(0, shift), rng=(rng if shift < 0 else None)
            )
            w_irls = w_keep.copy()
            for _ in range(3):
                reg = np.empty(len(keep) + 1, dtype=np.float64)
                reg[:-1] = (alpha * sb_sub) / np.power(np.abs(w_irls[:-1]) + 1e-2, 1.5)
                reg[-1] = 1e-9
                w_irls, _ = _solve_newton(phi_sub, active_y, w_init=w_irls, reg_vec=reg, max_iter=20)
            order = np.argsort(np.abs(w_irls[:-1]))[:min(24, len(keep))]
            for pos in order:
                if time.perf_counter() >= deadline:
                    break
                cand_mask = np.ones(len(keep), dtype=np.bool_)
                cand_mask[pos] = False
                cand_keep = keep[cand_mask]
                w_warm = np.append(w_irls[:-1][cand_mask], w_irls[-1])
                res, keep_nz, w_new = test_subset(cand_keep, w_warm=w_warm)
                if res is not None:
                    terms_new, thr_new = res
                    if len(terms_new) < len(best_terms):
                        best_terms, best_threshold = terms_new, thr_new
                    keep = keep_nz
                    w_keep = w_new
                    improved = True
                    sched_idx = 0
                    greedy_1drop(max_check=45 if n_verts == 7 else None, rng_order=(rng if n_verts == 7 else None))
                    break
            if improved:
                continue

        # 3b: Dual-KKT prioritized 2-out-1-in swap search
        keep_set = set(int(i) for i in keep)
        dropped_arr = np.array([i for i in range(n_masks) if i not in keep_set], dtype=np.int64)
        if len(dropped_arr) == 0 or len(keep) <= 2:
            break
        small_pos = np.argsort(np.abs(w_keep[:-1]))[:min(12 if n_verts <= 6 else 10, len(keep))]
        top_k = min(len(dropped_arr), 16 if n_verts <= 6 else 8)
        found_swap = False
        for i_idx in range(len(small_pos)):
            if time.perf_counter() >= deadline or found_swap:
                break
            p1 = int(small_pos[i_idx])
            for j_idx in range(i_idx + 1, len(small_pos)):
                if time.perf_counter() >= deadline or found_swap:
                    break
                p2 = int(small_pos[j_idx])
                cand_mask = np.ones(len(keep), dtype=np.bool_)
                cand_mask[p1] = False
                cand_mask[p2] = False
                base_keep = keep[cand_mask]
                base_w = w_keep[:-1][cand_mask]
                ranked_in = rank_dropped_kkt(base_keep, base_w, w_keep[-1], dropped_arr)[:top_k]
                for k_add in ranked_in:
                    if time.perf_counter() >= deadline:
                        break
                    cand_keep = np.append(base_keep, k_add)
                    w_warm = np.concatenate([base_w, np.array([0.0, w_keep[-1]])])
                    res, keep_nz, w_new = test_subset(cand_keep, w_warm=w_warm, max_rounds=3)
                    if res is not None:
                        terms_new, thr_new = res
                        if len(terms_new) < len(best_terms):
                            best_terms, best_threshold = terms_new, thr_new
                        keep = keep_nz
                        w_keep = w_new
                        found_swap = True
                        sched_idx = 0
                        greedy_1drop(max_check=45 if n_verts == 7 else None)
                        break
        if found_swap:
            continue

        # 3c: Dual-KKT prioritized 3-out-2-in swap search on N=5
        if n_verts == 5 and len(dropped_arr) >= 2 and len(keep) > 3 and time.perf_counter() < deadline:
            s3 = np.argsort(np.abs(w_keep[:-1]))[:min(8, len(keep))]
            found_32 = False
            for i1 in range(len(s3)):
                if time.perf_counter() >= deadline or found_32:
                    break
                for i2 in range(i1 + 1, len(s3)):
                    if time.perf_counter() >= deadline or found_32:
                        break
                    for i3 in range(i2 + 1, len(s3)):
                        if time.perf_counter() >= deadline or found_32:
                            break
                        cand_mask = np.ones(len(keep), dtype=np.bool_)
                        cand_mask[int(s3[i1])] = False
                        cand_mask[int(s3[i2])] = False
                        cand_mask[int(s3[i3])] = False
                        base_keep = keep[cand_mask]
                        base_w = w_keep[:-1][cand_mask]
                        ranked_in = rank_dropped_kkt(base_keep, base_w, w_keep[-1], dropped_arr)[:6]
                        for a_idx in range(len(ranked_in)):
                            if time.perf_counter() >= deadline or found_32:
                                break
                            for b_idx in range(a_idx + 1, len(ranked_in)):
                                if time.perf_counter() >= deadline:
                                    break
                                cand_keep = np.concatenate([base_keep, ranked_in[[a_idx, b_idx]]])
                                w_warm = np.concatenate([base_w, np.array([0.0, 0.0, w_keep[-1]])])
                                res, keep_nz, w_new = test_subset(cand_keep, w_warm=w_warm, max_rounds=1)
                                if res is not None:
                                    terms_new, thr_new = res
                                    if len(terms_new) < len(best_terms):
                                        best_terms, best_threshold = terms_new, thr_new
                                    keep = keep_nz
                                    w_keep = w_new
                                    found_32 = True
                                    sched_idx = 0
                                    greedy_1drop()
                                    break
            if found_32:
                continue

        break

    return best_terms, int(best_threshold)
