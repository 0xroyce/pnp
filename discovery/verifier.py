"""Bit-exact Boolean circuit & Extended-Frege extension verifier.

Uses native arbitrary-precision Python integer bitsets so a 100-gate circuit is
exhaustively verified across all 2^15 .. 2^21 inputs in a few milliseconds with
zero statistical error.
"""

ALLOWED_OPS = {"AND", "OR", "XOR", "NOT", "NAND", "NOR", "XNOR", "ANDN"}


def input_masks(n_inputs):
    """Return list of n_inputs ints, each of bit-length 2^n_inputs, representing x_0 .. x_{n-1}."""
    total = 1 << n_inputs
    all_ones = (1 << total) - 1
    masks = []
    for i in range(n_inputs):
        block = 1 << i
        period = block << 1
        # Repeating pattern: `block` zeros followed by `block` ones
        pat = ((1 << block) - 1) << block
        cur_len = period
        while cur_len < total:
            pat |= pat << cur_len
            cur_len <<= 1
        masks.append(pat & all_ones)
    return masks, all_ones


def eval_circuit_bitset(n_inputs, gates, outputs, max_gates=5000, custom_inputs=None, n_rows=None):
    """Evaluate a straight-line DAG circuit on either full truth table (2^n_inputs)
    or a custom bit-packed input list `custom_inputs` of `n_rows` samples.

    `gates`: list of tuples `(op, a)` for unary `NOT`, or `(op, a, b)` for binary ops,
             where `a, b` are wire indices in `0 .. n_inputs + idx - 1`.
             Wire `0 .. n_inputs - 1` are primary inputs; gate `idx` produces wire `n_inputs + idx`.
    `outputs`: list of wire indices (or `(wire_idx, invert_bool)`? Keep pure wire indices; `NOT` is free).

    Returns `(ok, error_or_output_masks, stats_dict)`.
    """
    if not isinstance(gates, (list, tuple)):
        return False, "gates must be a list of tuples", {}
    if len(gates) > max_gates:
        return False, f"circuit exceeds max_gates ({len(gates)} > {max_gates})", {}

    if custom_inputs is not None:
        if len(custom_inputs) != n_inputs or not n_rows:
            return False, "invalid custom_inputs / n_rows", {}
        wires = list(custom_inputs)
        all_ones = (1 << n_rows) - 1
    else:
        wires, all_ones = input_masks(n_inputs)

    and_count = 0
    xor_count = 0
    not_count = 0

    for idx, g in enumerate(gates):
        if not isinstance(g, (list, tuple)) or len(g) not in (2, 3):
            return False, f"invalid gate tuple at index {idx}: {g!r}", {}
        op = str(g[0]).upper()
        if op not in ALLOWED_OPS:
            return False, f"unsupported op {op!r} at gate {idx}", {}
        max_w = len(wires)
        if op == "NOT":
            if len(g) != 2 or not isinstance(g[1], int) or not (0 <= g[1] < max_w):
                return False, f"bad NOT gate at {idx}: {g!r}", {}
            wires.append(wires[g[1]] ^ all_ones)
            not_count += 1
            continue

        if len(g) != 3 or not isinstance(g[1], int) or not isinstance(g[2], int):
            return False, f"bad binary gate at {idx}: {g!r}", {}
        a, b = g[1], g[2]
        if not (0 <= a < max_w and 0 <= b < max_w):
            return False, f"wire index out of range at gate {idx}: ({a}, {b}) >= {max_w}", {}
        wa, wb = wires[a], wires[b]

        if op == "XOR":
            wires.append(wa ^ wb)
            xor_count += 1
        elif op == "XNOR":
            wires.append((wa ^ wb) ^ all_ones)
            xor_count += 1
            not_count += 1
        elif op == "AND":
            wires.append(wa & wb)
            and_count += 1
        elif op == "OR":
            wires.append(wa | wb)
            and_count += 1
        elif op == "NAND":
            wires.append((wa & wb) ^ all_ones)
            and_count += 1
            not_count += 1
        elif op == "NOR":
            wires.append((wa | wb) ^ all_ones)
            and_count += 1
            not_count += 1
        elif op == "ANDN":
            wires.append(wa & (wb ^ all_ones))
            and_count += 1
            not_count += 1

    out_masks = []
    for out_w in outputs:
        if not isinstance(out_w, int) or not (0 <= out_w < len(wires)):
            return False, f"output wire {out_w!r} out of range (0..{len(wires) - 1})", {}
        out_masks.append(wires[out_w])

    stats = {
        "total_gates": len(gates),
        "nonlinear_gates": and_count,
        "xor_gates": xor_count,
        "not_gates": not_count,
    }
    return True, out_masks, stats


def pack_bit_rows(rows, n_cols):
    """Pack a list of 0/1 tuples (len n_rows, each of len n_cols) into `n_cols` integer bitmasks."""
    cols = [0] * n_cols
    for r_idx, row in enumerate(rows):
        bit = 1 << r_idx
        for c_idx in range(n_cols):
            if row[c_idx]:
                cols[c_idx] |= bit
    return cols


def verify_and_compile_extensions(nvars, ext_defs, max_defs=512):
    """Verify Extended-Frege auxiliary variable definitions are 100% sound (conservative).

    Each definition in `ext_defs` must have the form:
      `("AND", lit1, lit2)`   -> defines fresh var `z <-> (lit1 AND lit2)`
      `("OR",  lit1, lit2)`   -> defines fresh var `z <-> (lit1 OR  lit2)`
      `("XOR", lit1, lit2)`   -> defines fresh var `z <-> (lit1 XOR lit2)`
      `("XOR3", l1, l2, l3)`  -> defines fresh var `z <-> (l1 XOR l2 XOR l3)`
      `("MAJ3", l1, l2, l3)`  -> defines fresh var `z <-> MAJ(l1, l2, l3)`
      `("ITE",  sel, l1, l2)` -> defines fresh var `z <-> (sel ? l1 : l2)`

    Every literal `lit` must refer ONLY to already-defined variables `1 .. cur_nvars`
    (strictly acyclic, functional definitions -> guaranteed equisatisfiable!).
    Returns `(ok, err_or_clauses, final_nvars)`.
    """
    if not isinstance(ext_defs, (list, tuple)):
        return False, "ext_defs must be a list", nvars
    if len(ext_defs) > max_defs:
        return False, f"too many extension definitions ({len(ext_defs)} > {max_defs})", nvars

    cur = int(nvars)
    extra = []

    def valid_lit(l):
        return isinstance(l, int) and l != 0 and abs(l) <= cur

    for idx, d in enumerate(ext_defs):
        if not isinstance(d, (list, tuple)) or len(d) < 3:
            return False, f"invalid ext_def at {idx}: {d!r}", cur
        op = str(d[0]).upper()
        args = d[1:]
        if not all(valid_lit(a) for a in args):
            return False, f"ext_def {idx} references undefined/future literal: {d!r} (cur_nvars={cur})", cur

        cur += 1
        z = cur
        if op == "AND" and len(args) == 2:
            a, b = args
            extra.extend([[-z, a], [-z, b], [z, -a, -b]])
        elif op == "OR" and len(args) == 2:
            a, b = args
            extra.extend([[z, -a], [z, -b], [-z, a, b]])
        elif op == "XOR" and len(args) == 2:
            a, b = args
            extra.extend([[-z, -a, -b], [-z, a, b], [z, -a, b], [z, a, -b]])
        elif op == "XOR3" and len(args) == 3:
            a, b, c = args
            extra.extend([
                [-z, -a, -b, -c], [-z, -a, b, c], [-z, a, -b, c], [-z, a, b, -c],
                [z, -a, -b, c], [z, -a, b, -c], [z, a, -b, -c], [z, a, b, c],
            ])
        elif op == "MAJ3" and len(args) == 3:
            a, b, c = args
            extra.extend([
                [-z, a, b], [-z, a, c], [-z, b, c],
                [z, -a, -b], [z, -a, -c], [z, -b, -c],
            ])
        elif op == "ITE" and len(args) == 3:
            s, t_lit, e_lit = args
            extra.extend([
                [-z, -s, t_lit], [z, -s, -t_lit],
                [-z, s, e_lit], [z, s, -e_lit],
            ])
        else:
            return False, f"unsupported ext_def op/arity at {idx}: {d!r}", cur

    return True, extra, cur
