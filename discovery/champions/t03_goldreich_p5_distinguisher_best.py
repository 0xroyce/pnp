# Champion for t03_goldreich_p5_distinguisher
# Score: 0.005823  |  mean_adv=0.00582 (n10=0.0077, n12=0.0079, n14=0.0018)
# Origin: gen=0 island=0 (naive baseline constructor)

"""General bounded-size circuit compiler distinguishing Goldreich P5 at linear stretch m = 2n.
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
