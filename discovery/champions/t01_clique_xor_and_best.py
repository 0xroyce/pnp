# Champion for t01_clique_xor_and
# Score: -163.163  |  nonlinear=163 (N6=59, N7=104), total=163
# Origin: gen=0 island=0 (naive baseline constructor)

"""Baseline triangle-detection circuit builder for K_3 on N=6 (15 edges) and N=7 (21 edges).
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
