# Champion for t01_clique_xor_and
# Score: -100.142  |  nonlinear=100 (N6=36, N7=64), total=142
# Origin: gen=22 island=0 (Generalize the 2x2 XOR-shared submatrix identity to 2xm bipartite blocks by reusing row-pair AND products across all column pairs, reducing N=6 from 39 to 36 nonlinear gates via a 2+4 Turan split while selecting the optimal split per N.)

"""Sub-brute-force triangle-detection circuit builder for K_3 via 2xm XOR-shared Turan covers."""


class _CircuitBuilder:
    """Straight-line circuit builder with commutative CSE deduplication."""

    def __init__(self, n_inputs):
        self.n_inputs = n_inputs
        self.gates = []
        self._cache = {}

    def add_gate(self, op, a, b=None):
        if b is None:
            key = (op, a)
            if key in self._cache:
                return self._cache[key]
            wire = self.n_inputs + len(self.gates)
            self.gates.append((op, a))
            self._cache[key] = wire
            return wire
        if op in ("AND", "OR", "XOR", "XNOR", "NAND", "NOR") and a > b:
            a, b = b, a
        key = (op, a, b)
        if key in self._cache:
            return self._cache[key]
        wire = self.n_inputs + len(self.gates)
        self.gates.append((op, a, b))
        self._cache[key] = wire
        return wire

    def or_tree(self, wires):
        """Combine a non-empty list of wires with a balanced OR tree."""
        cur = list(wires)
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    nxt.append(self.add_gate("OR", cur[i], cur[i + 1]))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def submatrix_2x2(self, x, y, z, w):
        """Compute q1 = (x&y)|(z&w) and q2 = (x&z)|(y&w) in 4 nonlinear gates."""
        xy = self.add_gate("AND", x, y)
        zw = self.add_gate("AND", z, w)
        q1 = self.add_gate("OR", xy, zw)
        xw = self.add_gate("XOR", x, w)
        yz = self.add_gate("XOR", y, z)
        diff = self.add_gate("AND", xw, yz)
        q2 = self.add_gate("XOR", q1, diff)
        return q1, q2

    def submatrix_2xm(self, row0, row1):
        """Compute row-pair OR and all column-pair ORs for a 2 x m edge matrix.

        Reuses p_j = row0[j] & row1[j] across all C(m, 2) column pairs via
        q_{j1,j2} = p_{j1} | p_{j2} and C_{j1,j2} = q_{j1,j2} ^ ((x^w)&(y^z)).
        """
        m = len(row0)
        p = [self.add_gate("AND", row0[j], row1[j]) for j in range(m)]
        col_out = {}
        q_pairs = {}
        for j1 in range(m):
            for j2 in range(j1 + 1, m):
                q = self.add_gate("OR", p[j1], p[j2])
                q_pairs[(j1, j2)] = q
                xw = self.add_gate("XOR", row0[j1], row1[j2])
                yz = self.add_gate("XOR", row1[j1], row0[j2])
                diff = self.add_gate("AND", xw, yz)
                col_out[(j1, j2)] = self.add_gate("XOR", q, diff)
        row_terms = []
        for j in range(0, m - 1, 2):
            row_terms.append(q_pairs[(j, j + 1)])
        if m % 2 == 1:
            row_terms.append(p[m - 1])
        row_out = self.or_tree(row_terms)
        return row_out, col_out


def _pair_2x2_blocks(n_a, n_b):
    """Select edge-disjoint 2x2 submatrix pairings between A-pairs and B-pairs."""
    row_pairs = [(i, j) for i in range(n_a) for j in range(i + 1, n_a)]
    col_pairs = [(i, j) for i in range(n_b) for j in range(i + 1, n_b)]
    used_cols_for_row_pair = {rp: set() for rp in row_pairs}
    used_rows_for_col_pair = {cp: set() for cp in col_pairs}
    blocks = []
    for rp in row_pairs:
        i1, i2 = rp
        for cp in col_pairs:
            j1, j2 = cp
            if (
                j1 not in used_cols_for_row_pair[rp]
                and j2 not in used_cols_for_row_pair[rp]
                and i1 not in used_rows_for_col_pair[cp]
                and i2 not in used_rows_for_col_pair[cp]
            ):
                blocks.append((rp, cp))
                used_cols_for_row_pair[rp].update((j1, j2))
                used_rows_for_col_pair[cp].update((i1, i2))
    return blocks, used_cols_for_row_pair, used_rows_for_col_pair


def _add_internal_triangles(cb, part, edge_wire, edge_terms):
    """Add all internal K_3 triangles inside `part` to `edge_terms`."""
    m = len(part)
    if m < 3:
        return
    if m == 3:
        u, v, w = part
        edge_terms[(u, v)].append(
            cb.add_gate("AND", edge_wire(u, w), edge_wire(v, w))
        )
    elif m == 4:
        b0, b1, b2, b3 = part
        q1, q2 = cb.submatrix_2x2(
            edge_wire(b0, b2),
            edge_wire(b1, b2),
            edge_wire(b0, b3),
            edge_wire(b1, b3),
        )
        edge_terms[(b0, b1)].append(q1)
        edge_terms[(b2, b3)].append(q2)
    elif m == 5:
        a0, a1 = part[0], part[1]
        sub_b = part[2:]
        row0 = [edge_wire(a0, v) for v in sub_b]
        row1 = [edge_wire(a1, v) for v in sub_b]
        row_out, col_out = cb.submatrix_2xm(row0, row1)
        edge_terms[(a0, a1)].append(row_out)
        for (j1, j2), w in col_out.items():
            edge_terms[(sub_b[j1], sub_b[j2])].append(w)
        _add_internal_triangles(cb, sub_b, edge_wire, edge_terms)
    else:
        for i in range(m):
            for j in range(i + 1, m):
                for k in range(j + 1, m):
                    u, v, w = part[i], part[j], part[k]
                    edge_terms[(u, v)].append(
                        cb.add_gate("AND", edge_wire(u, w), edge_wire(v, w))
                    )


def _build_for_split(n_verts, split):
    edges = [(u, v) for u in range(n_verts) for v in range(u + 1, n_verts)]
    e_idx = {e: i for i, e in enumerate(edges)}

    def edge_wire(u, v):
        return e_idx[(u, v) if u < v else (v, u)]

    part_a = list(range(split))
    part_b = list(range(split, n_verts))

    cover_edges = []
    for i in range(len(part_a)):
        for j in range(i + 1, len(part_a)):
            cover_edges.append((part_a[i], part_a[j]))
    for i in range(len(part_b)):
        for j in range(i + 1, len(part_b)):
            cover_edges.append((part_b[i], part_b[j]))

    cb = _CircuitBuilder(len(edges))
    edge_terms = {e: [] for e in cover_edges}

    # 1. Cross-cut triangles.
    if len(part_a) == 2 and len(part_b) >= 2:
        a0, a1 = part_a
        row0 = [edge_wire(a0, v) for v in part_b]
        row1 = [edge_wire(a1, v) for v in part_b]
        row_out, col_out = cb.submatrix_2xm(row0, row1)
        edge_terms[(a0, a1)].append(row_out)
        for (j1, j2), w in col_out.items():
            edge_terms[(part_b[j1], part_b[j2])].append(w)
    else:
        blocks, used_cols, used_rows = _pair_2x2_blocks(len(part_a), len(part_b))
        for (i1, i2), (j1, j2) in blocks:
            x = edge_wire(part_a[i1], part_b[j1])
            y = edge_wire(part_a[i2], part_b[j1])
            z = edge_wire(part_a[i1], part_b[j2])
            w = edge_wire(part_a[i2], part_b[j2])
            q1, q2 = cb.submatrix_2x2(x, y, z, w)
            edge_terms[(part_a[i1], part_a[i2])].append(q1)
            edge_terms[(part_b[j1], part_b[j2])].append(q2)

        for i1 in range(len(part_a)):
            for i2 in range(i1 + 1, len(part_a)):
                rp = (i1, i2)
                for j in range(len(part_b)):
                    if j not in used_cols[rp]:
                        t = cb.add_gate(
                            "AND",
                            edge_wire(part_a[i1], part_b[j]),
                            edge_wire(part_a[i2], part_b[j]),
                        )
                        edge_terms[(part_a[i1], part_a[i2])].append(t)

        for j1 in range(len(part_b)):
            for j2 in range(j1 + 1, len(part_b)):
                cp = (j1, j2)
                for i in range(len(part_a)):
                    if i not in used_rows[cp]:
                        t = cb.add_gate(
                            "AND",
                            edge_wire(part_a[i], part_b[j1]),
                            edge_wire(part_a[i], part_b[j2]),
                        )
                        edge_terms[(part_b[j1], part_b[j2])].append(t)

    # 2. Internal triangles inside part_a and part_b.
    _add_internal_triangles(cb, part_a, edge_wire, edge_terms)
    _add_internal_triangles(cb, part_b, edge_wire, edge_terms)

    # 3. Combine terms per cover edge and OR across cover edges.
    cover_wires = []
    for e in sorted(cover_edges):
        terms = edge_terms[e]
        if not terms:
            continue
        u, v = e
        any_common = cb.or_tree(terms)
        cover_wires.append(cb.add_gate("AND", edge_wire(u, v), any_common))

    out_wire = cb.or_tree(cover_wires)
    return cb.gates, [out_wire]


def _gate_cost(gates):
    nl = sum(1 for g in gates if g[0] in ("AND", "OR", "NAND", "NOR", "ANDN"))
    return (nl, len(gates))


def build_triangle_circuit(n_verts):
    """Return `(gates, [output_wire])` over the n_verts*(n_verts-1)//2 edge inputs.
    Inputs are indexed in lexicographic pair order `(u, v)` with `0 <= u < v < n_verts`.
    """
    best = None
    best_cost = None
    for split in range(2, n_verts // 2 + 1):
        cand = _build_for_split(n_verts, split)
        cost = _gate_cost(cand[0])
        if best_cost is None or cost < best_cost:
            best_cost = cost
            best = cand
    return best
