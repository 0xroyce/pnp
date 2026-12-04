# Champion for t02_bool_matmul_3x3
# Score: -45.045  |  nonlinear=45, xor=0, total=45
# Origin: gen=0 island=0 (naive baseline constructor)

"""Baseline 3x3 Boolean Matrix Multiplication C[i,j] = OR_k (A[i,k] AND B[k,j]).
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
