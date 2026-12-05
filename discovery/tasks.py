"""Exact constructive discovery tasks for Phase 2 (FunSearch / AlphaTensor style)."""
import importlib.util
import json
import math
import pathlib
import random
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from discovery import abstract_suites, verifier


# ---------------------------------------------------------------------------
# Task specifications & exact target truth-table / benchmark builders
# ---------------------------------------------------------------------------

def _triangle_target_mask(n_verts):
    """Exact truth-table bitmask for Triangle Detection (K_3 subgraph) on `n_verts` vertices.
    Edge variables ordered lexicographically `(u, v)` with `0 <= u < v < n_verts`.
    """
    edges = [(u, v) for u in range(n_verts) for v in range(u + 1, n_verts)]
    e_idx = {e: i for i, e in enumerate(edges)}
    in_masks, _ = verifier.input_masks(len(edges))
    out = 0
    for u in range(n_verts):
        for v in range(u + 1, n_verts):
            m_uv = in_masks[e_idx[(u, v)]]
            for w in range(v + 1, n_verts):
                out |= m_uv & in_masks[e_idx[(u, w)]] & in_masks[e_idx[(v, w)]]
    return len(edges), out


def _bmm3_target_masks():
    """Exact truth-table bitmasks for 3x3 Boolean Matrix Multiplication C = A OR-AND B.
    Inputs 0..8: A[0,0]..A[2,2] row-major; Inputs 9..17: B[0,0]..B[2,2] row-major.
    Outputs 0..8: C[0,0]..C[2,2] row-major where C[i,j] = OR_k (A[i,k] AND B[k,j]).
    """
    in_masks, _ = verifier.input_masks(18)
    outs = []
    for i in range(3):
        for j in range(3):
            acc = 0
            for k in range(3):
                acc |= in_masks[3 * i + k] & in_masks[9 + 3 * k + j]
            outs.append(acc)
    return 18, outs


def _gen_p5_hypergraph(n, m, rng):
    """Return list of `m` tuples `(i0, i1, i2, i3, i4)` on `0..n-1` for Goldreich P5."""
    eqs = []
    for _ in range(m):
        vs = rng.sample(range(n), 5)
        if vs[3] > vs[4]:
            vs[3], vs[4] = vs[4], vs[3]
        eqs.append(tuple(vs))
    return eqs


def _eval_p5_all_seeds(eqs, n):
    """Pack all 2^n PRG outputs y = G(x) into `m` bitmasks of length 2^n."""
    x_masks, _ = verifier.input_masks(n)
    y_cols = []
    for i0, i1, i2, i3, i4 in eqs:
        y_cols.append(x_masks[i0] ^ x_masks[i1] ^ x_masks[i2] ^ (x_masks[i3] & x_masks[i4]))
    return y_cols, (1 << n)


def _sample_uniform_cols(m, n_samples, rng):
    cols = []
    for _ in range(m):
        cols.append(rng.getrandbits(n_samples))
    return cols


def _build_ef_suite():
    """Deterministic hard small UNSAT suite + SAT soundness controls for Extended-Frege discovery."""
    rng = random.Random(20261204)
    unsat_suite = []
    sat_controls = []

    def permute(clauses, nv):
        perm = list(range(1, nv + 1))
        rng.shuffle(perm)
        signs = [1 if rng.random() < 0.5 else -1 for _ in range(nv)]
        out = []
        for c in clauses:
            out.append([signs[abs(l) - 1] * perm[abs(l) - 1] * (1 if l > 0 else -1) for l in c])
        rng.shuffle(out)
        return out

    # 1. Permuted PHP(8, 7) — 56 vars, classic Resolution barrier (short EF proof via transposition!)
    for t in range(2):
        m = 7
        nv = (m + 1) * m
        cl = [[p * m + h + 1 for h in range(m)] for p in range(m + 1)]
        for h in range(m):
            for p in range(m + 1):
                for q in range(p + 1, m + 1):
                    cl.append([-(p * m + h + 1), -(q * m + h + 1)])
        unsat_suite.append((f"php8_7_{t}", permute(cl, nv), nv))

    # 2. Permuted Clique-Coloring CC(7, 5, 4) — Cutting-Planes + Resolution barrier
    for t in range(2):
        n_v, k_c, cols = 7, 5, 4
        vid = 1
        edge, qv, cv = {}, {}, {}
        for u in range(n_v):
            for v in range(u + 1, n_v):
                edge[(u, v)] = vid; vid += 1
        for i in range(k_c):
            for v in range(n_v):
                qv[(i, v)] = vid; vid += 1
        for v in range(n_v):
            for r in range(cols):
                cv[(v, r)] = vid; vid += 1
        nv = vid - 1
        cl = []
        for i in range(k_c):
            cl.append([qv[(i, v)] for v in range(n_v)])
            for u in range(n_v):
                for v in range(u + 1, n_v):
                    cl.append([-qv[(i, u)], -qv[(i, v)]])
        for i in range(k_c):
            for j in range(i + 1, k_c):
                for v in range(n_v):
                    cl.append([-qv[(i, v)], -qv[(j, v)]])
                for u in range(n_v):
                    for v in range(n_v):
                        if u != v:
                            a, b = (u, v) if u < v else (v, u)
                            cl.append([-qv[(i, u)], -qv[(j, v)], edge[(a, b)]])
        for v in range(n_v):
            cl.append([cv[(v, r)] for r in range(cols)])
        for u in range(n_v):
            for v in range(u + 1, n_v):
                for r in range(cols):
                    cl.append([-edge[(u, v)], -cv[(u, r)], -cv[(v, r)]])
        unsat_suite.append((f"cc7_5_{t}", permute(cl, nv), nv))

    # 3. Permuted Unplanted UNSAT Goldreich P5 (n=36, m=72) + Planted SAT controls
    for t in range(2):
        n_g, m_g = 36, 72
        for is_sat in (False, True):
            asg = [rng.randint(0, 1) for _ in range(n_g)] if is_sat else None
            cl = []
            nxt = n_g + 1
            for _ in range(m_g):
                vs = rng.sample(range(n_g), 5)
                y = (asg[vs[0]] ^ asg[vs[1]] ^ asg[vs[2]] ^ (asg[vs[3]] & asg[vs[4]])) if is_sat else rng.randint(0, 1)
                tv = nxt; nxt += 1
                v0, v1, v2, v3, v4 = [u + 1 for u in vs]
                cl.extend([[-tv, v3], [-tv, v4], [tv, -v3, -v4]])
                lits = (v0, v1, v2, tv)
                for bits in range(16):
                    if (((bits >> 0) ^ (bits >> 1) ^ (bits >> 2) ^ (bits >> 3)) & 1) != y:
                        cl.append([-lits[j] if ((bits >> j) & 1) else lits[j] for j in range(4)])
            pcl = permute(cl, nxt - 1)
            if is_sat:
                sat_controls.append((f"p5_sat_{t}", pcl, nxt - 1))
            else:
                unsat_suite.append((f"p5_unsat_{t}", pcl, nxt - 1))

    return unsat_suite, sat_controls


# ---------------------------------------------------------------------------
# Baseline seed programs (100% valid starting points on Island 0)
# ---------------------------------------------------------------------------

SEED_T01 = '''"""Baseline triangle-detection circuit builder for K_3 on N=6 (15 edges) and N=7 (21 edges).
Goal: minimize `nonlinear_gates` (AND/OR count; XOR and NOT are algebraically free over GF(2)),
with total_gates as tie-breaker!
"""

def build_triangle_circuit(n_verts):
    """Return `(gates, [output_wire])` over the n_verts*(n_verts-1)//2 edge inputs.
    Inputs are indexed in lexicographic pair order `(u, v)` with `0 <= u < v < n_verts`.
    """
    edges = [(u, v) for u in range(n_verts) for v in range(u + 1, n_verts)]
    e_idx = {e: i for i, e in enumerate(edges)}
    gates = []
    nxt = len(edges)
    tri_wires = []
    for u in range(n_verts):
        for v in range(u + 1, n_verts):
            for w in range(v + 1, n_verts):
                gates.append(("AND", e_idx[(u, v)], e_idx[(u, w)]))
                t1 = nxt; nxt += 1
                gates.append(("AND", t1, e_idx[(v, w)]))
                t2 = nxt; nxt += 1
                tri_wires.append(t2)
    acc = tri_wires[0]
    for tw in tri_wires[1:]:
        gates.append(("OR", acc, tw))
        acc = nxt; nxt += 1
    return gates, [acc]
'''

SEED_T02 = '''"""Baseline 3x3 Boolean Matrix Multiplication C[i,j] = OR_k (A[i,k] AND B[k,j]).
Inputs 0..8: A row-major; Inputs 9..17: B row-major.
Goal: minimize `nonlinear_gates` (AND/OR count; XOR and NOT are free over GF(2)),
with `total_gates` as secondary tie-breaker!
Naive baseline uses 27 ANDs + 18 ORs = 45 nonlinear gates.
"""

def build_bmm3_circuit():
    """Return `(gates, output_wires_len_9)` for 3x3 Boolean matrix product."""
    gates = []
    nxt = 18
    outs = []
    for i in range(3):
        for j in range(3):
            prods = []
            for k in range(3):
                gates.append(("AND", 3 * i + k, 9 + 3 * k + j))
                prods.append(nxt); nxt += 1
            gates.append(("OR", prods[0], prods[1]))
            t = nxt; nxt += 1
            gates.append(("OR", t, prods[2]))
            outs.append(nxt); nxt += 1
    return gates, outs
'''

SEED_T03 = '''"""General bounded-size circuit compiler distinguishing Goldreich P5 at linear stretch m = 2n.
Given `eqs` (list of `m` 5-tuples `(i0, i1, i2, i3, i4)` defining y_j = x_i0 ^ x_i1 ^ x_i2 ^ (x_i3 & x_i4)),
return `(gates, [out_wire])` taking `m` input wires `0..m-1` with `len(gates) <= 4 * n`.
Goal: maximize mean absolute distinguishing advantage |P(D(G(x))=1) - P(D(U_m)=1)| across held-out hypergraphs!
"""

def build_p5_distinguisher(eqs, n, m, max_gates):
    """Baseline: XOR together pairs of outputs sharing quadratic variables, or parity of low-degree subset."""
    gates = []
    nxt = m
    by_quad = {}
    rels = []
    for j, (i0, i1, i2, i3, i4) in enumerate(eqs):
        pair = (min(i3, i4), max(i3, i4))
        if pair in by_quad and len(gates) + 1 <= max_gates:
            gates.append(("XOR", by_quad[pair], j))
            rels.append(nxt); nxt += 1
        else:
            by_quad[pair] = j
    if not rels:
        gates.append(("XOR", 0, 1))
        return gates, [nxt]
    acc = rels[0]
    for w in rels[1:]:
        if len(gates) + 1 > max_gates:
            break
        gates.append(("AND", acc, w))
        acc = nxt; nxt += 1
    return gates, [acc]
'''

SEED_T04 = '''"""Automated Extended-Frege Auxiliary-Gate Synthesizer.
Given `(clauses, nvars)`, return `(ext_defs, extra_derived_clauses)` —Wait: for 100% guaranteed
soundness without external proof checking, return ONLY `ext_defs` (up to 200 conservative Tseitin
definitions `("AND"|"OR"|"XOR"|"XOR3"|"MAJ3"|"ITE", lit1, lit2[, lit3])`) OR `(ext_defs, rewrites)`?
To guarantee 100% soundness by construction, `synthesize_extensions(clauses, nvars)` returns a list
of conservative extension definitions `ext_defs` (each defining fresh var `nvars + 1 + idx`).
Wait: pure Tseitin definitions without linking clauses to existing clauses only help CDCL if CDCL
branches on `z` AND propagates! Even stronger and STILL 100% sound: we ALSO allow returning
`learnt_clauses` ONLY if each learnt clause is verified by RUP (Reverse Unit Propagation) against
`clauses + compiled(ext_defs)`!
"""
from collections import Counter

def synthesize_extensions(clauses, nvars):
    """Return `(ext_defs, rup_clauses)` where:
    - `ext_defs` is a list of conservative gate tuples `("OR", l1, l2)`, `("XOR", l1, l2)`, etc.
      defining fresh variables `nvars + 1, nvars + 2, ...`
    - `rup_clauses` is an optional list of clauses over `1 .. nvars + len(ext_defs)` that MUST
      each be RUP-derivable in 1 step from `clauses + ext_clauses + previous_rup_clauses`!
    """
    pair_counts = Counter()
    long_clauses = [c for c in clauses if len(c) >= 3]
    for c in long_clauses:
        sc = sorted(set(c))
        if len(sc) <= 8:
            for i in range(len(sc)):
                for j in range(i + 1, len(sc)):
                    pair_counts[(sc[i], sc[j])] += 1
    ext_defs = []
    rup_clauses = []
    cur_var = nvars
    for (l1, l2), cnt in pair_counts.most_common(24):
        if cnt < 4:
            break
        ext_defs.append(("OR", l1, l2))
        cur_var += 1
        z = cur_var
        for c in long_clauses:
            if l1 in c and l2 in c:
                # Replacing (l1 v l2 v rest) with (z v rest) is RUP because -z forces -l1 and -l2!
                rup_clauses.append([z] + [x for x in c if x != l1 and x != l2])
    return ext_defs, rup_clauses
'''

SEED_T05 = '''"""Baseline Polynomial Threshold / Quantum-Interference representation of Triangle Detection (K_3).
Represent K_3(x) on N in {5, 6, 7} vertices as an exact signed Walsh-Hadamard sum:
  K_3(x) = 1  iff  sum_{(mask, w) in terms} w * (-1)^{popcount(mask & x)} > threshold
Baseline sums 8 * I[e1 & e2 & e3] over all C(N, 3) triangles (50 terms on N=5, 95 on N=6, 161 on N=7;
total=306 terms, scaling exponent log(R7/R5)/log(7/5) = 3.477).
Goal: use destructive interference (we only need sign S(x) > threshold, NOT exact triangle count!)
to minimize BOTH total spectral sparsity (R5 + R6 + R7) AND the scaling exponent from N=5 to N=7!
"""
from collections import defaultdict

def build_triangle_ptf(n_verts):
    """Return `(terms, threshold)` where `terms` is a list of `(edge_bitmask_int, int_weight)`
    with `1 <= mask < (1 << n_edges)` and `threshold` is an int.
    """
    edges = [(u, v) for u in range(n_verts) for v in range(u + 1, n_verts)]
    e_bit = {e: (1 << i) for i, e in enumerate(edges)}
    coeffs = defaultdict(int)
    const_term = 0
    for u in range(n_verts):
        for v in range(u + 1, n_verts):
            b1 = e_bit[(u, v)]
            for w in range(v + 1, n_verts):
                b2 = e_bit[(u, w)]
                b3 = e_bit[(v, w)]
                # 8 * (x1 * x2 * x3) for x_i = (1 - (-1)^{x_i})/2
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
    return terms, threshold
'''


SEED_T06 = '''"""Blind Functorial / Operator Circuit Lifting (`t06_blind_circuit_lift`).
Given an anonymous, wire-scrambled Boolean DAG `(n_inputs, gates, out_wire)` (`n_inputs = 32..36`):
- Either `C(x) == 0` for ALL `2^n` inputs (`label = 0`), OR `exists x: C(x) == 1` with rare witness
  density `<= 2^-27` (`label = 1`, so random Monte-Carlo input sampling sees 100% zeros!).
- Return a calibrated float `p in [0.0, 1.0]` estimating `P(exists x: C(x) == 1)`.
  Returning `0.5` when uncertain gives `0.25`; exact `0.0`/`1.0` decisions give `1.00`; wrong claims
  are penalized (`-1.00`).
"""

def decide_blind_circuit(n_inputs, gates, out_wire):
    """Baseline: 1-pass backward deterministic constant propagation from `out_wire = 1`."""
    known = {out_wire: 1}
    for idx in range(len(gates) - 1, -1, -1):
        w = n_inputs + idx
        if w not in known:
            continue
        val = known[w]
        g = gates[idx]
        op = g[0]
        if op == "NOT":
            req = 1 - val
            if g[1] in known and known[g[1]] != req:
                return 0.0
            known[g[1]] = req
        elif op == "AND" and val == 1:
            for a in (g[1], g[2]):
                if a in known and known[a] != 1:
                    return 0.0
                known[a] = 1
        elif op == "OR" and val == 0:
            for a in (g[1], g[2]):
                if a in known and known[a] != 0:
                    return 0.0
                known[a] = 0
        elif op == "NOR" and val == 1:
            for a in (g[1], g[2]):
                if a in known and known[a] != 0:
                    return 0.0
                known[a] = 0
        elif op == "NAND" and val == 0:
            for a in (g[1], g[2]):
                if a in known and known[a] != 1:
                    return 0.0
                known[a] = 1
    return 0.5
'''

SEED_T07 = '''"""Two-Stage Amortized Structural Circuit Precomputation (`t07_amortized_circuit_inversion`).
Models heavy one-time structural precomputation against a fixed anonymous bijection
`F: {0,1}^27 -> {0,1}^27` (`134,217,728` inputs — brute-force table is impossible!), followed by
ultra-fast per-target inversion `invert_target(state, target_y)` (`<= 2.5ms` average per target!).
"""
import random


def _eval_one(n_inputs, gates, out_wires, x_bits):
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
    return [vals[w] for w in out_wires]


def precompute_circuit(n_inputs, gates, out_wires):
    """Baseline: sample `(x, F(x))` pairs and fit a best-effort GF(2)-affine linear inverse."""
    rng = random.Random(7)
    n_out = len(out_wires)
    # Fit x_i ~= sum_j M[i][j] * y_j + c[i] over GF(2) using n_out + 1 samples
    xs, ys = [], []
    pivots = {}
    basis_rows = []
    for _ in range(n_out * 3 + 16):
        x = [rng.randint(0, 1) for _ in range(n_inputs)]
        y = _eval_one(n_inputs, gates, out_wires, x)
        # Augmented y vector of length n_out + 1 (last bit = 1)
        ymask = sum((y[j] << j) for j in range(n_out)) | (1 << n_out)
        xmask = sum((x[i] << i) for i in range(n_inputs))
        cur_y, cur_x = ymask, xmask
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
            if len(pivots) == n_out + 1:
                break
    # Extract column masks: for each y bit j in 0..n_out, col_x[j] gives x contribution
    col_x = [pivots[j][1] if j in pivots else 0 for j in range(n_out + 1)]
    return {"n_inputs": n_inputs, "n_out": n_out, "col_x": col_x}


def invert_target(state, target_y):
    """Fast O(n) bitmask linear projection per target."""
    acc = state["col_x"][state["n_out"]]
    for j, bit in enumerate(target_y):
        if bit:
            acc ^= state["col_x"][j]
    return [(acc >> i) & 1 for i in range(state["n_inputs"])]
'''


TASKS = {
    "t01_clique_xor_and": {
        "name": "t01_clique_xor_and",
        "title": "Sub-Brute-Force Multiplicative Complexity of Triangle/Clique Detection (N=6, 7)",
        "entry_fn": "build_triangle_circuit",
        "direction": "minimize",
        "goal": (
            "Discover exact straight-line {XOR, AND, OR, NOT} circuits computing K_3 triangle "
            "detection on ALL 2^15 6-vertex graphs AND ALL 2^21 7-vertex graphs with strictly "
            "fewer nonlinear (AND/OR) gates than brute-force enumeration (59 on N=6, 104 on N=7). "
            "Score = -(nonlinear_N6 + nonlinear_N7) - 0.001*(total_N6 + total_N7) (higher is better)."
        ),
        "seed_code": SEED_T01,
    },
    "t02_bool_matmul_3x3": {
        "name": "t02_bool_matmul_3x3",
        "title": "Exact 3x3 Boolean Matrix Multiplication Nonlinear Gate Minimization",
        "entry_fn": "build_bmm3_circuit",
        "direction": "minimize",
        "goal": (
            "Discover an exact {XOR, AND, OR, NOT} circuit computing all 9 entries of the 3x3 "
            "Boolean matrix product C[i,j] = OR_k(A[i,k] & B[k,j]) across ALL 2^18 = 262,144 "
            "matrix pairs using strictly fewer nonlinear (AND/OR) gates than the 45-gate naive "
            "circuit (27 AND + 18 OR). Score = -nonlinear_gates - 0.001*total_gates (higher is better)."
        ),
        "seed_code": SEED_T02,
    },
    "t03_goldreich_p5_distinguisher": {
        "name": "t03_goldreich_p5_distinguisher",
        "title": "Bounded-Size Circuit Distinguisher Compiler for Linear-Stretch Goldreich P5 (m=2n)",
        "entry_fn": "build_p5_distinguisher",
        "direction": "maximize",
        "goal": (
            "Write a general polynomial-time compiler `build_p5_distinguisher(eqs, n, m, max_gates)` "
            "producing a <=4n-gate circuit D:{0,1}^m -> {0,1} that maximizes mean exact distinguishing "
            "advantage |E[D(G(U_n))] - E[D(U_m)]| across 15 held-out random Goldreich P5 hypergraphs "
            "at m = 2n for n in {10, 12, 14}. Score = mean_advantage (higher is better)."
        ),
        "seed_code": SEED_T03,
    },
    "t04_ef_extension_synthesizer": {
        "name": "t04_ef_extension_synthesizer",
        "title": "100%-Sound RUP-Verified Extended-Frege Auxiliary Gate Synthesizer",
        "entry_fn": "synthesize_extensions",
        "direction": "maximize",
        "goal": (
            "Write `synthesize_extensions(clauses, nvars) -> (ext_defs, rup_clauses)` (caps: "
            "`len(ext_defs) <= 400`, `len(rup_clauses) <= 2000`) generating conservative Tseitin "
            "auxiliary variables and RUP-verified derived clauses that maximize geometric-mean CDCL "
            "conflict reduction factor (orig_confs / ext_confs) across held-out permuted PHP(8,7), "
            "Clique-Coloring CC(7,5,4), and UNSAT Goldreich P5 (n=36, m=72). Every derived clause "
            "is strictly RUP-checked so unsoundness is impossible! Score = geomean_speedup_factor."
        ),
        "seed_code": SEED_T04,
    },
    "t05_ptf_interference_clique": {
        "name": "t05_ptf_interference_clique",
        "title": "Destructive-Interference Polynomial Threshold Sparsity for K_3 (N=5,6,7)",
        "entry_fn": "build_triangle_ptf",
        "direction": "minimize",
        "goal": (
            "Discover an exact signed Walsh-Hadamard / Fourier Polynomial Threshold representation "
            "`sum w_j * (-1)^parity(mask_j & x) > threshold` computing K_3 triangle detection across "
            "ALL graphs on N=5 (2^10), N=6 (2^15), and N=7 (2^21) vertices. Unlike exact #K_3 counting "
            "(50, 95, 161 terms; weighted baseline -595.0), threshold sign allows destructive Fourier "
            "interference across graphs! Score = -(1.0*R5 + 1.5*R6 + 2.5*R7) (strictly monotone: "
            "pruning characters at ANY N improves score, with 2.5x weight on asymptotic N=7)."
        ),
        "seed_code": SEED_T05,
    },
    "t06_blind_circuit_lift": {
        "name": "t06_blind_circuit_lift",
        "title": "Domain-Erased Monte-Carlo-Proof Circuit SAT/UNSAT Operator Lifting (n=32..36)",
        "entry_fn": "decide_blind_circuit",
        "direction": "maximize",
        "goal": (
            "Write a domain-blind algebraic/operator analyzer `decide_blind_circuit(n_inputs, gates, out_wire) -> float` "
            "on 24 anonymous, wire-scrambled Boolean DAGs (`n = 32..36`, 4 hidden structural clusters `C0..C3`). "
            "Half satisfy `C(x) == 0` everywhere; half are SAT with ultra-rare witness density `<= 2^-27` so "
            "random input sampling is 100% blind! Brute force (`2^32..2^36`) is impossible. Lift gates into "
            "abstract algebraic representations (ANF ideals `F_2[x]/(x_i^2-x_i)`, Macaulay elimination, degree "
            "filtration, backward reversible unrolling, topological cut-equivalence) to output calibrated "
            "`p in [0, 1]`. Score = `mean(credit - (p - label)^2)` (`0.25` baseline -> `1.00` exact)."
        ),
        "seed_code": SEED_T06,
    },
    "t07_amortized_circuit_inversion": {
        "name": "t07_amortized_circuit_inversion",
        "title": "Two-Stage Amortized Precomputation Inverter on Anonymous n=27 Bijections",
        "entry_fn": "precompute_circuit, invert_target",
        "direction": "maximize",
        "goal": (
            "Implement `precompute_circuit(n_inputs, gates, out_wires) -> state` (heavy one-time structural "
            "analysis, `<= 4.0s` per circuit) AND `invert_target(state, target_y) -> x_bits` (must invert 80 "
            "random targets in `<= 0.20s` total, i.e. `<= 2.5ms`/target!) across 6 scrambled `n=27` bijections "
            "(`2^27 = 134M` inputs, 3 hidden algebraic clusters `B0..B2`). Discover amortized trapdoors/bases "
            "against the circuit itself (e.g. implicit Kipnis-Shamir bilinear `(x,y)` equations, Jacobian/2-adic "
            "Hensel flag filtration, 2nd-order differential block-diagonalization). "
            "Score = `exact_inversion_rate + 0.1 * output_bit_agreement` (`~0.05` baseline -> `1.10` exact)."
        ),
        "seed_code": SEED_T07,
    },
}


# ---------------------------------------------------------------------------
# RUP checker + deterministic task evaluators
# ---------------------------------------------------------------------------

def _rup_check_sequence(base_clauses, rup_clauses, max_rup=600, deadline=None):
    """Verify every clause `C` in `rup_clauses` is Reverse Unit Propagation (RUP) derivable
    from `base_clauses + accepted_prefix`. 100% sound proof certificate check!
    """
    if not isinstance(rup_clauses, (list, tuple)):
        return False, "rup_clauses must be a list"
    if len(rup_clauses) > max_rup:
        return False, f"too many rup_clauses ({len(rup_clauses)} > {max_rup})"

    db = [list(c) for c in base_clauses]
    # Fast watch/occurrence RUP via PySAT Glucose4 propagate()!
    from pysat.solvers import Solver
    with Solver(name="g4", bootstrap_with=db) as s:
        for idx, cl in enumerate(rup_clauses):
            if deadline and time.perf_counter() > deadline:
                return False, f"RUP verification timed out at clause {idx}"
            if not isinstance(cl, (list, tuple)) or not all(isinstance(x, int) and x != 0 for x in cl):
                return False, f"invalid literal in rup_clause {idx}: {cl!r}"
            # Tautology is trivially valid
            s_cl = set(cl)
            if any(-x in s_cl for x in s_cl):
                continue
            assumps = [-x for x in s_cl]
            ok_no_conflict, _ = s.propagate(assumptions=assumps)
            if ok_no_conflict:
                return False, f"rup_clause {idx} ({list(cl)[:6]}) failed RUP check (not implied by UP)"
            s.add_clause(list(cl))
    return True, None


def _eval_loaded_module(task_name, mod):
    if task_name == "t01_clique_xor_and":
        fn = getattr(mod, "build_triangle_circuit", None)
        if not callable(fn):
            return {"valid": False, "error": "missing callable build_triangle_circuit(n_verts)"}
        tot_nl, tot_g = 0, 0
        per_n = {}
        for nv in (6, 7):
            n_in, target = _triangle_target_mask(nv)
            gates, outs = fn(nv)
            if not isinstance(outs, (list, tuple)) or len(outs) != 1:
                return {"valid": False, "error": f"N={nv}: outputs must be a 1-element list"}
            ok, res, stats = verifier.eval_circuit_bitset(n_in, gates, outs, max_gates=2000)
            if not ok:
                return {"valid": False, "error": f"N={nv}: {res}"}
            if res[0] != target:
                diff = (res[0] ^ target).bit_count()
                return {"valid": False, "error": f"N={nv}: wrong output on {diff}/{1 << n_in} graphs"}
            tot_nl += stats["nonlinear_gates"]
            tot_g += stats["total_gates"]
            per_n[f"N{nv}"] = stats
        score = round(-float(tot_nl) - 0.001 * float(tot_g), 6)
        return {
            "valid": True,
            "score": score,
            "primary_metric": f"nonlinear={tot_nl} (N6={per_n['N6']['nonlinear_gates']}, N7={per_n['N7']['nonlinear_gates']}), total={tot_g}",
            "details": per_n,
        }

    if task_name == "t02_bool_matmul_3x3":
        fn = getattr(mod, "build_bmm3_circuit", None)
        if not callable(fn):
            return {"valid": False, "error": "missing callable build_bmm3_circuit()"}
        n_in, targets = _bmm3_target_masks()
        gates, outs = fn()
        if not isinstance(outs, (list, tuple)) or len(outs) != 9:
            return {"valid": False, "error": "outputs must be a list of 9 wire indices"}
        ok, res, stats = verifier.eval_circuit_bitset(n_in, gates, outs, max_gates=2000)
        if not ok:
            return {"valid": False, "error": res}
        for idx in range(9):
            if res[idx] != targets[idx]:
                diff = (res[idx] ^ targets[idx]).bit_count()
                return {"valid": False, "error": f"entry C[{idx // 3},{idx % 3}] wrong on {diff}/262144 inputs"}
        nl = stats["nonlinear_gates"]
        tg = stats["total_gates"]
        score = round(-float(nl) - 0.001 * float(tg), 6)
        return {
            "valid": True,
            "score": score,
            "primary_metric": f"nonlinear={nl}, xor={stats['xor_gates']}, total={tg}",
            "details": stats,
        }

    if task_name == "t03_goldreich_p5_distinguisher":
        fn = getattr(mod, "build_p5_distinguisher", None)
        if not callable(fn):
            return {"valid": False, "error": "missing callable build_p5_distinguisher(eqs, n, m, max_gates)"}
        rng = random.Random(31415926)
        advs = []
        by_n = {}
        for n in (10, 12, 14):
            m = 2 * n
            max_g = 4 * n
            n_advs = []
            for _ in range(5):
                eqs = _gen_p5_hypergraph(n, m, rng)
                gates, outs = fn([ tuple(e) for e in eqs ], n, m, max_g)
                if not isinstance(outs, (list, tuple)) or len(outs) != 1:
                    return {"valid": False, "error": f"n={n}: outputs must be a 1-element list"}
                if len(gates) > max_g:
                    return {"valid": False, "error": f"n={n}: circuit uses {len(gates)} > max_gates={max_g}"}
                prg_cols, n_seeds = _eval_p5_all_seeds(eqs, n)
                ok1, out_prg, _ = verifier.eval_circuit_bitset(
                    m, gates, outs, max_gates=max_g, custom_inputs=prg_cols, n_rows=n_seeds
                )
                if not ok1:
                    return {"valid": False, "error": f"n={n}: {out_prg}"}
                n_unif = 32768
                unif_cols = _sample_uniform_cols(m, n_unif, rng)
                ok2, out_unif, _ = verifier.eval_circuit_bitset(
                    m, gates, outs, max_gates=max_g, custom_inputs=unif_cols, n_rows=n_unif
                )
                if not ok2:
                    return {"valid": False, "error": f"n={n}: {out_unif}"}
                p1 = out_prg[0].bit_count() / float(n_seeds)
                p0 = out_unif[0].bit_count() / float(n_unif)
                n_advs.append(abs(p1 - p0))
            mean_n = sum(n_advs) / len(n_advs)
            by_n[f"n{n}"] = round(mean_n, 5)
            advs.extend(n_advs)
        score = round(sum(advs) / len(advs), 6)
        return {
            "valid": True,
            "score": score,
            "primary_metric": f"mean_adv={score:.5f} (n10={by_n['n10']:.4f}, n12={by_n['n12']:.4f}, n14={by_n['n14']:.4f})",
            "details": by_n,
        }

    if task_name == "t04_ef_extension_synthesizer":
        fn = getattr(mod, "synthesize_extensions", None)
        if not callable(fn):
            return {"valid": False, "error": "missing callable synthesize_extensions(clauses, nvars)"}
        from pysat.solvers import Solver
        unsat_suite, sat_controls = _build_ef_suite()
        deadline = time.perf_counter() + 25.0

        # 1. Soundness gate on SAT controls
        for lbl, cl, nv in sat_controls:
            res = fn([list(c) for c in cl], nv)
            ext_defs, rup_cl = res if (isinstance(res, tuple) and len(res) == 2) else (res, [])
            ok_e, ext_cnfs, _ = verifier.verify_and_compile_extensions(nv, ext_defs, max_defs=400)
            if not ok_e:
                return {"valid": False, "error": f"{lbl}: {ext_cnfs}"}
            ok_r, r_err = _rup_check_sequence(cl + ext_cnfs, rup_cl, max_rup=2000, deadline=deadline)
            if not ok_r:
                return {"valid": False, "error": f"{lbl}: {r_err}"}
            with Solver(name="g4", bootstrap_with=cl + ext_cnfs + list(rup_cl)) as s:
                if not s.solve():
                    return {"valid": False, "error": f"UNSOUND on SAT control {lbl}"}

        # 2. Measure CDCL conflict reduction on hard UNSAT suite
        ratios = []
        by_fam = {}
        for lbl, cl, nv in unsat_suite:
            with Solver(name="g4", bootstrap_with=cl) as s0:
                s0.conf_budget(200000)
                s0.solve_limited()
                c_orig = max(1, int(s0.accum_stats().get("conflicts", 1)))

            res = fn([list(c) for c in cl], nv)
            ext_defs, rup_cl = res if (isinstance(res, tuple) and len(res) == 2) else (res, [])
            ok_e, ext_cnfs, _ = verifier.verify_and_compile_extensions(nv, ext_defs, max_defs=400)
            if not ok_e:
                return {"valid": False, "error": f"{lbl}: {ext_cnfs}"}
            ok_r, r_err = _rup_check_sequence(cl + ext_cnfs, rup_cl, max_rup=2000, deadline=deadline)
            if not ok_r:
                return {"valid": False, "error": f"{lbl}: {r_err}"}

            with Solver(name="g4", bootstrap_with=cl + ext_cnfs + list(rup_cl)) as s1:
                s1.conf_budget(200000)
                st = s1.solve_limited()
                if st is True:
                    return {"valid": False, "error": f"UNSOUND SAT on {lbl}"}
                c_ext = max(1, int(s1.accum_stats().get("conflicts", 1)))

            rat = float(c_orig) / float(c_ext)
            ratios.append(rat)
            by_fam[lbl] = {"orig_conf": c_orig, "ext_conf": c_ext, "speedup": round(rat, 3)}

        geomean = math.exp(sum(math.log(max(r, 1e-6)) for r in ratios) / len(ratios))
        score = round(geomean, 6)
        return {
            "valid": True,
            "score": score,
            "primary_metric": f"geomean_conf_reduction={score:.3f}x ({ {k: v['speedup'] for k, v in by_fam.items()} })",
            "details": by_fam,
        }

    if task_name == "t05_ptf_interference_clique":
        fn = getattr(mod, "build_triangle_ptf", None)
        if not callable(fn):
            return {"valid": False, "error": "missing callable build_triangle_ptf(n_verts)"}
        import numpy as np

        def fwht_inplace(a):
            n = a.shape[0]
            h = 1
            while h < n:
                a_view = a.reshape(-1, 2, h)
                u = a_view[:, 0, :].copy()
                v = a_view[:, 1, :]
                a_view[:, 0, :] = u + v
                a_view[:, 1, :] = u - v
                h <<= 1

        counts = {}
        for nv in (5, 6, 7):
            n_in, target_mask = _triangle_target_mask(nv)
            size = 1 << n_in
            res = fn(nv)
            if not isinstance(res, (list, tuple)) or len(res) != 2:
                return {"valid": False, "error": f"N={nv}: must return (terms, threshold)"}
            terms, theta = res
            if not isinstance(theta, int) or abs(theta) > 10**12:
                return {"valid": False, "error": f"N={nv}: threshold must be an int (|theta| <= 1e12)"}
            if not isinstance(terms, (list, tuple)) or len(terms) == 0 or len(terms) > 5000:
                return {"valid": False, "error": f"N={nv}: terms must have 1..5000 (mask, weight) pairs"}
            spec_arr = np.zeros(size, dtype=np.int64)
            active_masks = set()
            for idx, item in enumerate(terms):
                if not isinstance(item, (list, tuple)) or len(item) != 2:
                    return {"valid": False, "error": f"N={nv}: bad term at {idx}"}
                m, w = item
                if not isinstance(m, int) or not isinstance(w, int) or not (1 <= m < size):
                    return {"valid": False, "error": f"N={nv}: bad (mask, weight) at {idx}: {item!r}"}
                if abs(w) > 10**9:
                    return {"valid": False, "error": f"N={nv}: |weight| > 1e9 at {idx}"}
                if w != 0:
                    spec_arr[m] += w
                    active_masks.add(m)
            nonzero_terms = int(np.count_nonzero(spec_arr))
            if nonzero_terms == 0:
                return {"valid": False, "error": f"N={nv}: zero nonzero parity terms"}
            fwht_inplace(spec_arr)
            pred_bits = (spec_arr > theta)
            # Unpack target_mask into numpy bool array of length `size` via little-endian bytes
            raw_bytes = target_mask.to_bytes(size // 8, byteorder="little")
            targ_bits = np.unpackbits(np.frombuffer(raw_bytes, dtype=np.uint8), bitorder="little").astype(bool)
            mismatches = int(np.count_nonzero(pred_bits != targ_bits))
            if mismatches != 0:
                return {"valid": False, "error": f"N={nv}: PTF wrong on {mismatches}/{size} graphs"}
            counts[nv] = nonzero_terms

        tot_r = counts[5] + counts[6] + counts[7]
        scale_exp = math.log(max(counts[7], 1) / max(counts[5], 1)) / math.log(7.0 / 5.0)
        w_cost = 1.0 * counts[5] + 1.5 * counts[6] + 2.5 * counts[7]
        score = round(-w_cost, 6)
        return {
            "valid": True,
            "score": score,
            "primary_metric": (
                f"sparsity={tot_r} (R5={counts[5]}, R6={counts[6]}, R7={counts[7]}), "
                f"w_cost={w_cost:.1f}, exp={scale_exp:.3f}"
            ),
            "details": {
                "R5": counts[5],
                "R6": counts[6],
                "R7": counts[7],
                "weighted_cost": round(w_cost, 3),
                "scaling_exp": round(scale_exp, 4),
            },
        }

    if task_name == "t06_blind_circuit_lift":
        fn = getattr(mod, "decide_blind_circuit", None)
        if not callable(fn):
            return {"valid": False, "error": "missing callable decide_blind_circuit(n_inputs, gates, out_wire)"}
        suite = abstract_suites.build_t06_suite()
        item_scores = []
        briers = []
        decided_ok = 0
        sat_ok = 0
        unsat_ok = 0
        decided_wrong = 0
        by_clus = {"C0": [0, 0], "C1": [0, 0], "C2": [0, 0], "C3": [0, 0]}
        for lbl, n_in, g, out_w, y_true in suite:
            clus = lbl.split("_")[0]
            by_clus[clus][1] += 1
            p = fn(n_in, [tuple(gt) for gt in g], out_w)
            if isinstance(p, bool) or not isinstance(p, (int, float)) or math.isnan(p) or math.isinf(p):
                return {"valid": False, "error": f"{lbl}: must return float in [0, 1], got {p!r}"}
            p = float(p)
            if p < -1e-6 or p > 1.0 + 1e-6:
                return {"valid": False, "error": f"{lbl}: probability {p} outside [0, 1]"}
            p = min(1.0, max(0.0, p))
            if abs(p - 0.5) <= 1e-6:
                credit = 0.5
            elif (y_true == 1 and p > 0.5) or (y_true == 0 and p < 0.5):
                credit = 1.0
                decided_ok += 1
                if y_true == 1:
                    sat_ok += 1
                else:
                    unsat_ok += 1
                by_clus[clus][0] += 1
            else:
                credit = 0.0
                decided_wrong += 1
            brier = (p - float(y_true)) ** 2
            briers.append(brier)
            item_scores.append(credit - brier)

        score = round(sum(item_scores) / len(item_scores), 6)
        mean_brier = sum(briers) / len(briers)
        clus_str = {k: f"{v[0]}/{v[1]}" for k, v in by_clus.items()}
        return {
            "valid": True,
            "score": score,
            "primary_metric": (
                f"score={score:.4f} (solved={decided_ok}/24 [sat={sat_ok}/12, unsat={unsat_ok}/12], "
                f"wrong={decided_wrong}, {clus_str})"
            ),
            "details": {
                "solved": decided_ok,
                "sat_ok": sat_ok,
                "unsat_ok": unsat_ok,
                "wrong": decided_wrong,
                "mean_brier": round(mean_brier, 5),
                "clusters": clus_str,
            },
        }

    if task_name == "t07_amortized_circuit_inversion":
        pre_fn = getattr(mod, "precompute_circuit", None)
        inv_fn = getattr(mod, "invert_target", None)
        if not callable(pre_fn) or not callable(inv_fn):
            return {
                "valid": False,
                "error": "missing callable precompute_circuit(n_inputs, gates, out_wires) or invert_target(state, target_y)",
            }
        suite = abstract_suites.build_t07_suite(n_targets=80)
        tot_exact = 0
        tot_targets = 0
        bit_accs = []
        by_clus = {"B0": [0, 0], "B1": [0, 0], "B2": [0, 0]}
        pre_secs_total = 0.0
        inv_secs_total = 0.0

        for lbl, n_in, g, outs, target_ys in suite:
            clus = lbl.split("_")[0]
            n_t = len(target_ys)
            by_clus[clus][1] += n_t

            t_p0 = time.perf_counter()
            state = pre_fn(n_in, [tuple(gt) for gt in g], list(outs))
            p_dt = time.perf_counter() - t_p0
            pre_secs_total += p_dt
            if p_dt > 4.5:
                return {"valid": False, "error": f"{lbl}: precompute_circuit exceeded 4.5s cap ({p_dt:.2f}s)"}

            t_i0 = time.perf_counter()
            preds = []
            for ty in target_ys:
                preds.append(inv_fn(state, list(ty)))
            i_dt = time.perf_counter() - t_i0
            inv_secs_total += i_dt
            if i_dt > 0.20:
                return {
                    "valid": False,
                    "error": (
                        f"{lbl}: invert_target too slow ({i_dt:.3f}s > 0.20s for {n_t} targets; "
                        "amortize heavy analysis inside precompute_circuit!)"
                    ),
                }

            for idx, xp in enumerate(preds):
                if not isinstance(xp, (list, tuple)) or len(xp) != n_in:
                    return {"valid": False, "error": f"{lbl} target {idx}: must return {n_in} bits"}
                for b in xp:
                    if b not in (0, 1) and not isinstance(b, int):
                        return {"valid": False, "error": f"{lbl} target {idx}: non-binary entry {b!r}"}

            pred_cols = verifier.pack_bit_rows([[int(b) & 1 for b in xp] for xp in preds], n_in)
            ok, y_pred_cols, _ = verifier.eval_circuit_bitset(
                n_in, g, outs, max_gates=5000, custom_inputs=pred_cols, n_rows=n_t
            )
            if not ok:
                return {"valid": False, "error": f"{lbl}: verifier error {y_pred_cols}"}

            for r in range(n_t):
                ty = target_ys[r]
                matches = 0
                for c in range(n_in):
                    if ((y_pred_cols[c] >> r) & 1) == ty[c]:
                        matches += 1
                if matches == n_in:
                    tot_exact += 1
                    by_clus[clus][0] += 1
                bit_accs.append(matches / float(n_in))
            tot_targets += n_t

        exact_rate = tot_exact / float(tot_targets)
        mean_bit_acc = sum(bit_accs) / len(bit_accs)
        score = round(exact_rate + 0.1 * mean_bit_acc, 6)
        clus_str = {k: f"{v[0]}/{v[1]}" for k, v in by_clus.items()}
        return {
            "valid": True,
            "score": score,
            "primary_metric": (
                f"exact={tot_exact}/{tot_targets} ({exact_rate*100:.1f}%), bit_acc={mean_bit_acc:.3f}, "
                f"pre={pre_secs_total:.2f}s, inv={inv_secs_total*1000:.1f}ms ({clus_str})"
            ),
            "details": {
                "exact_hits": tot_exact,
                "total_targets": tot_targets,
                "exact_rate": round(exact_rate, 5),
                "mean_bit_acc": round(mean_bit_acc, 5),
                "precompute_secs": round(pre_secs_total, 4),
                "invert_ms": round(inv_secs_total * 1000.0, 2),
                "clusters": clus_str,
            },
        }

    return {"valid": False, "error": f"unknown task {task_name!r}"}


def evaluate_in_subprocess(task_name, code_str, timeout_s=35.0):
    """Run candidate Python code in an isolated subprocess with forbidden-import AST guard."""
    import ast
    try:
        tree = ast.parse(code_str, filename=f"{task_name}_cand.py")
    except SyntaxError as exc:
        return {"valid": False, "error": f"SyntaxError: {exc}"}

    forbidden = {"pysat", "core", "discovery", "subprocess", "os", "sys", "socket", "urllib"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden:
                    return {"valid": False, "error": f"forbidden import {alias.name!r}"}
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbidden:
                return {"valid": False, "error": f"forbidden import from {node.module!r}"}

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(code_str)
        cand_path = pathlib.Path(tf.name)

    driver = (
        "import importlib.util, json, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from discovery import tasks\n"
        f"spec = importlib.util.spec_from_file_location('cand', {str(cand_path)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(mod)\n"
        f"out = tasks._eval_loaded_module({task_name!r}, mod)\n"
        "print(json.dumps(out))\n"
    )
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable or "python3", "-c", driver],
            capture_output=True, text=True, timeout=timeout_s, cwd=str(ROOT),
        )
        secs = round(time.perf_counter() - t0, 3)
        if proc.returncode != 0:
            return {"valid": False, "secs": secs, "error": (proc.stderr or proc.stdout)[-400:].strip()}
        lines = [l.strip() for l in proc.stdout.splitlines() if l.strip()]
        if not lines:
            return {"valid": False, "secs": secs, "error": "empty evaluator output"}
        res = json.loads(lines[-1])
        res["secs"] = secs
        return res
    except subprocess.TimeoutExpired:
        return {"valid": False, "secs": round(timeout_s, 1), "error": f"timeout after {timeout_s}s"}
    except Exception as exc:
        return {"valid": False, "secs": round(time.perf_counter() - t0, 3), "error": str(exc)}
    finally:
        cand_path.unlink(missing_ok=True)
