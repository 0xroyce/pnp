# Champion for t06_blind_circuit_lift
# Score: 0.90625  |  score=0.9062 (solved=21/24 [sat=12/12, unsat=9/12], wrong=0, {'C0': '6/6', 'C1': '3/6', 'C2': '6/6', 'C3': '6/6'})
# Origin: gen=69 island=1 (Preserve the fast COI + hidden-XOR + GF(2) RREF + quick XOR-CDCL pipeline for C0/C2/C3, and add a topological bottom-up FRAIG equivalence sweeper using 512-bit simulation, counterexample-guided signature refinement, and compact joint-COI XOR-CDCL checks to collapse isomorphic arithmetic cones in C1.)

"""Blind Functorial / Operator Circuit Lifting (`t06_blind_circuit_lift`).
Exact algebraic + topological FRAIG + XOR-CDCL analyzer for anonymous Boolean DAGs.
"""

import time
import random


def _eval_circuit(n_inputs, gates, out_wire, x_bits):
    """Exact forward evaluation of the original circuit on input bits `x_bits`."""
    vals = [0] * (n_inputs + len(gates))
    for i in range(n_inputs):
        vals[i] = x_bits[i] & 1
    for idx, g in enumerate(gates):
        op = g[0]
        if op == "NOT":
            v = vals[g[1]] ^ 1
        else:
            a = vals[g[1]]
            b = vals[g[2]]
            if op == "AND":
                v = a & b
            elif op == "OR":
                v = a | b
            elif op == "XOR":
                v = a ^ b
            elif op == "XNOR":
                v = (a ^ b) ^ 1
            elif op == "NAND":
                v = (a & b) ^ 1
            elif op == "NOR":
                v = (a | b) ^ 1
            elif op == "ANDN":
                v = a & (b ^ 1)
            else:
                raise ValueError(f"Unknown gate {op}")
        vals[n_inputs + idx] = v
    return vals[out_wire]


def _sim_bits(n_inputs, gates, out_wire, rng, n_bits=512):
    """Bit-parallel random simulation; returns witness_or_None."""
    mask = (1 << n_bits) - 1
    sigs = [0] * (n_inputs + len(gates))
    for i in range(n_inputs):
        sigs[i] = rng.getrandbits(n_bits)
    for idx, g in enumerate(gates):
        op = g[0]
        if op == "NOT":
            v = sigs[g[1]] ^ mask
        else:
            a = sigs[g[1]]
            b = sigs[g[2]]
            if op == "AND":
                v = a & b
            elif op == "OR":
                v = a | b
            elif op == "XOR":
                v = a ^ b
            elif op == "XNOR":
                v = (a ^ b) ^ mask
            elif op == "NAND":
                v = (a & b) ^ mask
            elif op == "NOR":
                v = (a | b) ^ mask
            elif op == "ANDN":
                v = a & (b ^ mask)
            else:
                v = 0
        sigs[n_inputs + idx] = v
    out_sig = sigs[out_wire]
    if out_sig:
        bit = (out_sig & -out_sig).bit_length() - 1
        x = [(sigs[i] >> bit) & 1 for i in range(n_inputs)]
        if _eval_circuit(n_inputs, gates, out_wire, x) == 1:
            return x
    return None


def _gf2_rref(equations):
    """RREF over GF(2) on list of `(var_mask_int, rhs_bit)`."""
    pivots = {}
    for mask, rhs in equations:
        rhs &= 1
        while mask:
            p = mask.bit_length() - 1
            row = pivots.get(p)
            if row is None:
                pivots[p] = (mask, rhs)
                break
            mask ^= row[0]
            rhs ^= row[1]
        else:
            if rhs:
                return False, [], [], []

    p_sorted = sorted(pivots.keys())
    for i, p in enumerate(p_sorted):
        pmask, prhs = pivots[p]
        bit = 1 << p
        for j in range(i + 1, len(p_sorted)):
            q = p_sorted[j]
            qmask, qrhs = pivots[q]
            if qmask & bit:
                pivots[q] = (qmask ^ pmask, qrhs ^ prhs)

    units = []
    equivs = []
    basis = []
    for p in p_sorted:
        mask, rhs = pivots[p]
        basis.append((mask, rhs))
        pop = mask.bit_count()
        if pop == 1:
            units.append((p, rhs))
        elif pop == 2:
            lo = (mask & -mask).bit_length() - 1
            hi = mask.bit_length() - 1
            equivs.append((hi, lo, rhs))
    return True, units, equivs, basis


class _XORCDCL:
    """1-UIP CDCL solver with 2-watched CNF clauses and 2-watched native XOR constraints."""

    def __init__(self, n_vars, clauses, xors=None):
        self.n_vars = n_vars
        self.clauses = []
        self.watches = [[] for _ in range(2 * (n_vars + 1))]
        self.xors = []
        self.xor_watches = [[] for _ in range(n_vars + 1)]

        self.assign = [-1] * (n_vars + 1)
        self.level = [0] * (n_vars + 1)
        self.reason = [None] * (n_vars + 1)
        self.phase = [0] * (n_vars + 1)
        self.activity = [0.0] * (n_vars + 1)
        self.var_inc = 1.0
        self.trail = []
        self.trail_lim = []
        self.qhead = 0
        self.unsat = False

        for cl in clauses:
            if not self._add_initial_clause(cl):
                self.unsat = True
                return

        if xors:
            for vs, rhs in xors:
                if not self._add_xor(vs, rhs):
                    self.unsat = True
                    return

    def _lit_val(self, lit):
        v = self.assign[lit >> 1]
        if v == -1:
            return -1
        return v ^ (lit & 1)

    def _enqueue(self, lit, reason=None):
        var = lit >> 1
        val = (lit & 1) ^ 1
        cur = self.assign[var]
        if cur != -1:
            return cur == val
        self.assign[var] = val
        self.phase[var] = val
        self.level[var] = len(self.trail_lim)
        self.reason[var] = reason
        self.trail.append(lit)
        return True

    def _add_initial_clause(self, cl):
        seen = set()
        out = []
        for lit in cl:
            if (lit ^ 1) in seen:
                return True
            if lit not in seen:
                seen.add(lit)
                out.append(lit)
        if not out:
            return False
        if len(out) == 1:
            return self._enqueue(out[0], None)
        cid = len(self.clauses)
        self.clauses.append(out)
        self.watches[out[0] ^ 1].append(cid)
        self.watches[out[1] ^ 1].append(cid)
        return True

    def _add_xor(self, vs, rhs):
        vs = list(vs)
        rhs &= 1
        if not vs:
            return rhs == 0
        if len(vs) == 1:
            lit = (vs[0] << 1) | (rhs ^ 1)
            return self._enqueue(lit, None)
        xid = len(self.xors)
        self.xors.append([vs, rhs])
        self.xor_watches[vs[0]].append(xid)
        self.xor_watches[vs[1]].append(xid)
        return True

    def _propagate(self):
        clauses = self.clauses
        watches = self.watches
        xors = self.xors
        xor_watches = self.xor_watches
        assign = self.assign

        while self.qhead < len(self.trail):
            lit = self.trail[self.qhead]
            self.qhead += 1

            wlist = watches[lit]
            i = 0
            n = len(wlist)
            while i < n:
                cid = wlist[i]
                cl = clauses[cid]
                false_lit = lit ^ 1
                if cl[0] == false_lit:
                    cl[0], cl[1] = cl[1], cl[0]
                if self._lit_val(cl[0]) == 1:
                    i += 1
                    continue
                found = False
                for k in range(2, len(cl)):
                    if self._lit_val(cl[k]) != 0:
                        cl[1], cl[k] = cl[k], cl[1]
                        watches[cl[1] ^ 1].append(cid)
                        wlist[i] = wlist[n - 1]
                        wlist.pop()
                        n -= 1
                        found = True
                        break
                if found:
                    continue
                if self._lit_val(cl[0]) == 0:
                    return cl
                self._enqueue(cl[0], cl)
                i += 1

            var = lit >> 1
            xwlist = xor_watches[var]
            i = 0
            n = len(xwlist)
            while i < n:
                xid = xwlist[i]
                vs, rhs = xors[xid]
                if vs[0] == var:
                    vs[0], vs[1] = vs[1], vs[0]
                other = vs[0]
                found = False
                for k in range(2, len(vs)):
                    if assign[vs[k]] == -1:
                        vs[1], vs[k] = vs[k], vs[1]
                        xor_watches[vs[1]].append(xid)
                        xwlist[i] = xwlist[n - 1]
                        xwlist.pop()
                        n -= 1
                        found = True
                        break
                if found:
                    continue
                par = 0
                for k in range(1, len(vs)):
                    par ^= assign[vs[k]]
                if assign[other] == -1:
                    req = rhs ^ par
                    forced_lit = (other << 1) | (req ^ 1)
                    reason_cl = [forced_lit]
                    for k in range(1, len(vs)):
                        vk = vs[k]
                        reason_cl.append((vk << 1) | assign[vk])
                    self._enqueue(forced_lit, reason_cl)
                    i += 1
                else:
                    if (par ^ assign[other]) != rhs:
                        return [(vk << 1) | assign[vk] for vk in vs]
                    i += 1
        return None

    def _bump(self, var):
        self.activity[var] += self.var_inc
        if self.activity[var] > 1e100:
            for v in range(1, self.n_vars + 1):
                self.activity[v] *= 1e-100
            self.var_inc *= 1e-100

    def _analyze(self, confl):
        cur_lvl = len(self.trail_lim)
        seen = set()
        learnt = [0]
        path_c = 0
        p = None
        idx = len(self.trail) - 1
        cl = confl

        while True:
            start = 1 if p is not None else 0
            for k in range(start, len(cl)):
                lit = cl[k]
                var = lit >> 1
                if var not in seen and self.level[var] > 0:
                    seen.add(var)
                    self._bump(var)
                    if self.level[var] == cur_lvl:
                        path_c += 1
                    else:
                        learnt.append(lit)
            while (self.trail[idx] >> 1) not in seen:
                idx -= 1
            p = self.trail[idx]
            idx -= 1
            path_c -= 1
            if path_c == 0:
                break
            cl = self.reason[p >> 1]

        learnt[0] = p ^ 1
        if len(learnt) == 1:
            bt_lvl = 0
        else:
            best_i = 1
            bt_lvl = self.level[learnt[1] >> 1]
            for k in range(2, len(learnt)):
                lv = self.level[learnt[k] >> 1]
                if lv > bt_lvl:
                    bt_lvl = lv
                    best_i = k
            learnt[1], learnt[best_i] = learnt[best_i], learnt[1]
        return learnt, bt_lvl

    def _backtrack(self, lvl):
        while len(self.trail_lim) > lvl:
            lim = self.trail_lim.pop()
            while len(self.trail) > lim:
                lit = self.trail.pop()
                var = lit >> 1
                self.assign[var] = -1
                self.reason[var] = None
        self.qhead = len(self.trail)

    def _pick_branch(self):
        best_v = 0
        best_a = -1.0
        assign = self.assign
        act = self.activity
        for v in range(1, self.n_vars + 1):
            if assign[v] == -1 and act[v] > best_a:
                best_a = act[v]
                best_v = v
        return best_v

    def solve(self, max_conflicts=50000, deadline=None):
        if self.unsat:
            return "UNSAT", None

        conflicts = 0
        restart_lim = 100
        conflicts_since_restart = 0

        while True:
            confl = self._propagate()
            if confl is not None:
                conflicts += 1
                conflicts_since_restart += 1
                if not self.trail_lim:
                    return "UNSAT", None
                if conflicts >= max_conflicts:
                    return "UNKNOWN", None
                if deadline is not None and (conflicts & 63) == 0 and time.monotonic() > deadline:
                    return "UNKNOWN", None
                learnt, bt_lvl = self._analyze(confl)
                self._backtrack(bt_lvl)
                if len(learnt) == 1:
                    self._enqueue(learnt[0], None)
                else:
                    cid = len(self.clauses)
                    self.clauses.append(learnt)
                    self.watches[learnt[0] ^ 1].append(cid)
                    self.watches[learnt[1] ^ 1].append(cid)
                    self._enqueue(learnt[0], learnt)
                self.var_inc *= 1.05
                if conflicts_since_restart >= restart_lim:
                    conflicts_since_restart = 0
                    restart_lim = int(restart_lim * 1.35) + 10
                    self._backtrack(0)
            else:
                v = self._pick_branch()
                if v == 0:
                    return "SAT", self.assign[:]
                self.trail_lim.append(len(self.trail))
                lit = (v << 1) | (self.phase[v] ^ 1)
                self._enqueue(lit, None)


def _build_canonical_coi(n_inputs, gates, out_wire):
    """Extract cone of influence and canonicalize into AND/XOR gates using 1-based wire literals."""
    needed = [False] * (n_inputs + len(gates))
    needed[out_wire] = True
    for idx in range(len(gates) - 1, -1, -1):
        w = n_inputs + idx
        if not needed[w]:
            continue
        g = gates[idx]
        if g[0] == "NOT":
            needed[g[1]] = True
        else:
            needed[g[1]] = True
            needed[g[2]] = True

    wire_lit = [0] * (n_inputs + len(gates))
    next_var = 1
    in_vars = [0] * n_inputs
    for i in range(n_inputs):
        in_vars[i] = next_var
        wire_lit[i] = next_var << 1
        next_var += 1

    and_table = {}
    xor_table = {}
    and_defs = {}
    canon_gates = []

    def make_and(l1, l2):
        nonlocal next_var
        if l1 == 0 or l2 == 0 or l1 == (l2 ^ 1):
            return 0
        if l1 == 1:
            return l2
        if l2 == 1:
            return l1
        if l1 == l2:
            return l1
        if l1 > l2:
            l1, l2 = l2, l1

        if (l1 & 1) == 1 and (l2 & 1) == 1:
            d1 = and_defs.get(l1 >> 1)
            d2 = and_defs.get(l2 >> 1)
            if d1 is not None and d2 is not None:
                a1, b1 = d1
                a2, b2 = d2
                if (a1 == (a2 ^ 1) and b1 == (b2 ^ 1)) or (a1 == (b2 ^ 1) and b1 == (a2 ^ 1)):
                    return make_xor(a1, b1)
                if (a1 == a2 and b1 == (b2 ^ 1)) or (a1 == (a2 ^ 1) and b1 == b2):
                    return make_xor(a1, b1) ^ 1

        key = (l1, l2)
        v = and_table.get(key)
        if v is not None:
            return v << 1
        v = next_var
        next_var += 1
        and_table[key] = v
        and_defs[v] = key
        canon_gates.append((v, "AND", l1, l2))
        return v << 1

    def make_xor(l1, l2):
        nonlocal next_var
        if l1 == 0:
            return l2
        if l2 == 0:
            return l1
        if l1 == 1:
            return l2 ^ 1
        if l2 == 1:
            return l1 ^ 1
        if l1 == l2:
            return 0
        if l1 == (l2 ^ 1):
            return 1
        neg = (l1 & 1) ^ (l2 & 1)
        v1, v2 = l1 >> 1, l2 >> 1
        if v1 > v2:
            v1, v2 = v2, v1
        key = (v1, v2)
        v = xor_table.get(key)
        if v is not None:
            return (v << 1) | neg
        v = next_var
        next_var += 1
        xor_table[key] = v
        canon_gates.append((v, "XOR", v1, v2))
        return (v << 1) | neg

    for idx, g in enumerate(gates):
        w = n_inputs + idx
        if not needed[w]:
            continue
        op = g[0]
        if op == "NOT":
            wire_lit[w] = wire_lit[g[1]] ^ 1
        else:
            la = wire_lit[g[1]]
            lb = wire_lit[g[2]]
            if op == "AND":
                wire_lit[w] = make_and(la, lb)
            elif op == "NAND":
                wire_lit[w] = make_and(la, lb) ^ 1
            elif op == "OR":
                wire_lit[w] = make_and(la ^ 1, lb ^ 1) ^ 1
            elif op == "NOR":
                wire_lit[w] = make_and(la ^ 1, lb ^ 1)
            elif op == "ANDN":
                wire_lit[w] = make_and(la, lb ^ 1)
            elif op == "XOR":
                wire_lit[w] = make_xor(la, lb)
            elif op == "XNOR":
                wire_lit[w] = make_xor(la, lb) ^ 1

    return next_var - 1, in_vars, wire_lit, canon_gates, wire_lit[out_wire]


def _encode_and_simplify(n_vars, canon_gates, out_lit, extra_equivs=None):
    """Run fixpoint constant/equivalence propagation + GF(2) RREF."""
    rep = [v << 1 for v in range(n_vars + 1)]
    rep[0] = 0

    def find(lit):
        if lit <= 1:
            return lit
        neg = lit & 1
        v = lit >> 1
        r = rep[v]
        if r <= 1:
            return r ^ neg
        if (r >> 1) == v:
            return lit
        root = find(r)
        rep[v] = root
        return root ^ neg

    def merge(l1, l2):
        r1 = find(l1)
        r2 = find(l2)
        if r1 == r2:
            return True
        if r1 == (r2 ^ 1):
            return False
        if r1 <= 1:
            rep[r2 >> 1] = r1 ^ (r2 & 1)
            return True
        if r2 <= 1:
            rep[r1 >> 1] = r2 ^ (r1 & 1)
            return True
        if (r1 >> 1) > (r2 >> 1):
            rep[r1 >> 1] = r2 ^ (r1 & 1)
        else:
            rep[r2 >> 1] = r1 ^ (r2 & 1)
        return True

    if not merge(out_lit, 1):
        return "UNSAT", [], [], find

    if extra_equivs:
        for l1, l2 in extra_equivs:
            if not merge(l1, l2):
                return "UNSAT", [], [], find

    changed = True
    xor_basis = []
    while changed:
        changed = False
        for v, op, a, b in canon_gates:
            rv = find(v << 1)
            if op == "AND":
                ra = find(a)
                rb = find(b)
                if ra == 0 or rb == 0 or ra == (rb ^ 1):
                    if rv != 0:
                        if not merge(rv, 0):
                            return "UNSAT", [], [], find
                        changed = True
                elif ra == 1:
                    if rv != rb:
                        if not merge(rv, rb):
                            return "UNSAT", [], [], find
                        changed = True
                elif rb == 1:
                    if rv != ra:
                        if not merge(rv, ra):
                            return "UNSAT", [], [], find
                        changed = True
                elif ra == rb:
                    if rv != ra:
                        if not merge(rv, ra):
                            return "UNSAT", [], [], find
                        changed = True
                elif rv == 1:
                    if not merge(ra, 1) or not merge(rb, 1):
                        return "UNSAT", [], [], find
                    changed = True
            else:
                ra = find(a << 1)
                rb = find(b << 1)
                if ra <= 1:
                    tgt = rb ^ ra
                    if rv != tgt:
                        if not merge(rv, tgt):
                            return "UNSAT", [], [], find
                        changed = True
                elif rb <= 1:
                    tgt = ra ^ rb
                    if rv != tgt:
                        if not merge(rv, tgt):
                            return "UNSAT", [], [], find
                        changed = True
                elif rv <= 1:
                    tgt = rb ^ rv
                    if ra != tgt:
                        if not merge(ra, tgt):
                            return "UNSAT", [], [], find
                        changed = True
                elif ra == rb:
                    if rv != 0:
                        if not merge(rv, 0):
                            return "UNSAT", [], [], find
                        changed = True
                elif ra == (rb ^ 1):
                    if rv != 1:
                        if not merge(rv, 1):
                            return "UNSAT", [], [], find
                        changed = True

        eqs = []
        for v, op, a, b in canon_gates:
            if op != "XOR":
                continue
            rv = find(v << 1)
            ra = find(a << 1)
            rb = find(b << 1)
            mask = 0
            rhs = 0
            for lit in (rv, ra, rb):
                if lit <= 1:
                    rhs ^= lit
                else:
                    mask ^= 1 << (lit >> 1)
                    rhs ^= lit & 1
            if mask == 0:
                if rhs:
                    return "UNSAT", [], [], find
            else:
                eqs.append((mask, rhs))

        if eqs:
            ok, units, equivs, xor_basis = _gf2_rref(eqs)
            if not ok:
                return "UNSAT", [], [], find
            for u, val in units:
                if find(u << 1) != val:
                    if not merge(u << 1, val):
                        return "UNSAT", [], [], find
                    changed = True
            for hi, lo, c in equivs:
                if find(hi << 1) != find((lo << 1) ^ c):
                    if not merge(hi << 1, (lo << 1) ^ c):
                        return "UNSAT", [], [], find
                    changed = True

    clauses = []
    for v, op, a, b in canon_gates:
        rv = find(v << 1)
        if op == "AND":
            ra = find(a)
            rb = find(b)
            if rv == 1:
                clauses.append([ra])
                clauses.append([rb])
            elif rv == 0:
                if ra == 1 and rb == 1:
                    return "UNSAT", [], [], find
                elif ra == 1:
                    clauses.append([rb ^ 1])
                elif rb == 1:
                    clauses.append([ra ^ 1])
                elif ra > 1 and rb > 1:
                    clauses.append([ra ^ 1, rb ^ 1])
            else:
                if ra > 1 and rb > 1:
                    clauses.append([rv ^ 1, ra])
                    clauses.append([rv ^ 1, rb])
                    clauses.append([ra ^ 1, rb ^ 1, rv])
        else:
            rv = find(v << 1)
            ra = find(a << 1)
            rb = find(b << 1)
            if rv > 1 and ra > 1 and rb > 1:
                clauses.append([ra ^ 1, rb ^ 1, rv ^ 1])
                clauses.append([ra ^ 1, rb, rv])
                clauses.append([ra, rb ^ 1, rv])
                clauses.append([ra, rb, rv ^ 1])

    native_xors = []
    for mask, rhs in xor_basis:
        if mask == 0:
            if rhs:
                return "UNSAT", [], [], find
            continue
        vs = []
        m = mask
        while m:
            lsb = m & -m
            vs.append(lsb.bit_length() - 1)
            m ^= lsb
        if len(vs) >= 3:
            native_xors.append((vs, rhs))

    return "OK", clauses, native_xors, find


def _extract_input_bits(n_inputs, in_vars, find, model):
    x = [0] * n_inputs
    for i in range(n_inputs):
        lit = find(in_vars[i] << 1)
        if lit <= 1:
            x[i] = lit
        else:
            v = model[lit >> 1]
            if v == -1:
                v = 0
            x[i] = v ^ (lit & 1)
    return x


def _fraig_sweep(n_inputs, gates, out_wire, n_vars, in_vars, canon_gates, rng, deadline):
    """Bottom-up topological FRAIG sweeping on canonical DAG.
    Returns `(witness_or_None, proved_equivs)`.
    """
    n_bits = 512
    mask = (1 << n_bits) - 1
    sigs = [0] * (n_vars + 1)
    for i in range(n_inputs):
        sigs[in_vars[i]] = rng.getrandbits(n_bits)

    gate_def = {}
    for v, op, a, b in canon_gates:
        gate_def[v] = (op, a, b)
        if op == "AND":
            sa = sigs[a >> 1] ^ (mask if (a & 1) else 0)
            sb = sigs[b >> 1] ^ (mask if (b & 1) else 0)
            sigs[v] = sa & sb
        else:
            sigs[v] = sigs[a] ^ sigs[b]

    rep = [v << 1 for v in range(n_vars + 1)]
    rep[0] = 0

    def find(lit):
        if lit <= 1:
            return lit
        neg = lit & 1
        v = lit >> 1
        r = rep[v]
        if r <= 1:
            return r ^ neg
        if (r >> 1) == v:
            return lit
        root = find(r)
        rep[v] = root
        return root ^ neg

    def merge(l1, l2):
        r1 = find(l1)
        r2 = find(l2)
        if r1 == r2:
            return
        if r1 <= 1:
            rep[r2 >> 1] = r1 ^ (r2 & 1)
            return
        if r2 <= 1:
            rep[r1 >> 1] = r2 ^ (r1 & 1)
            return
        if (r1 >> 1) > (r2 >> 1):
            rep[r1 >> 1] = r2 ^ (r1 & 1)
        else:
            rep[r2 >> 1] = r1 ^ (r2 & 1)

    def check_local_equiv(l1, l2):
        """Check if l1 == l2 unconditionally via compact joint-COI XOR-CDCL."""
        r1 = find(l1)
        r2 = find(l2)
        if r1 == r2:
            return "UNSAT", None
        if r1 == (r2 ^ 1):
            return "SAT", [0] * n_inputs

        roots = []
        if r1 > 1:
            roots.append(r1 >> 1)
        if r2 > 1 and (r2 >> 1) != (r1 >> 1):
            roots.append(r2 >> 1)

        visited = set(roots)
        stack = list(roots)
        while stack:
            u = stack.pop()
            gd = gate_def.get(u)
            if gd is None:
                continue
            op, a, b = gd
            if op == "AND":
                ra = find(a)
                rb = find(b)
            else:
                ra = find(a << 1)
                rb = find(b << 1)
            if ra > 1:
                ua = ra >> 1
                if ua not in visited:
                    visited.add(ua)
                    stack.append(ua)
            if rb > 1:
                ub = rb >> 1
                if ub not in visited:
                    visited.add(ub)
                    stack.append(ub)

        if len(visited) > 600:
            return "UNKNOWN", None

        # Compact variable IDs 1..k
        v_list = sorted(visited)
        vmap = {u: idx + 1 for idx, u in enumerate(v_list)}

        def map_lit(lit):
            if lit <= 1:
                return lit
            return (vmap[lit >> 1] << 1) | (lit & 1)

        local_clauses = []
        for u in v_list:
            gd = gate_def.get(u)
            if gd is None:
                continue
            op, a, b = gd
            ru = vmap[u] << 1
            if op == "AND":
                ra = map_lit(find(a))
                rb = map_lit(find(b))
                if ra == 0 or rb == 0 or ra == (rb ^ 1):
                    local_clauses.append([ru ^ 1])
                elif ra == 1:
                    local_clauses.append([ru ^ 1, rb])
                    local_clauses.append([ru, rb ^ 1])
                elif rb == 1:
                    local_clauses.append([ru ^ 1, ra])
                    local_clauses.append([ru, ra ^ 1])
                elif ra == rb:
                    local_clauses.append([ru ^ 1, ra])
                    local_clauses.append([ru, ra ^ 1])
                else:
                    local_clauses.append([ru ^ 1, ra])
                    local_clauses.append([ru ^ 1, rb])
                    local_clauses.append([ra ^ 1, rb ^ 1, ru])
            else:
                ra = map_lit(find(a << 1))
                rb = map_lit(find(b << 1))
                if ra <= 1:
                    tgt = rb ^ ra
                    if tgt <= 1:
                        local_clauses.append([ru if tgt == 1 else (ru ^ 1)])
                    else:
                        local_clauses.append([ru ^ 1, tgt])
                        local_clauses.append([ru, tgt ^ 1])
                elif rb <= 1:
                    tgt = ra ^ rb
                    local_clauses.append([ru ^ 1, tgt])
                    local_clauses.append([ru, tgt ^ 1])
                elif ra == rb:
                    local_clauses.append([ru ^ 1])
                elif ra == (rb ^ 1):
                    local_clauses.append([ru])
                else:
                    local_clauses.append([ra ^ 1, rb ^ 1, ru ^ 1])
                    local_clauses.append([ra ^ 1, rb, ru])
                    local_clauses.append([ra, rb ^ 1, ru])
                    local_clauses.append([ra, rb, ru ^ 1])

        mr1 = map_lit(r1)
        mr2 = map_lit(r2)
        if mr1 <= 1:
            local_clauses.append([mr2 ^ mr1])
        elif mr2 <= 1:
            local_clauses.append([mr1 ^ mr2])
        else:
            local_clauses.append([mr1, mr2])
            local_clauses.append([mr1 ^ 1, mr2 ^ 1])

        solver = _XORCDCL(len(v_list), local_clauses)
        st, mdl = solver.solve(max_conflicts=150, deadline=deadline)
        if st == "UNSAT":
            return "UNSAT", None
        if st == "SAT":
            x = [0] * n_inputs
            for i in range(n_inputs):
                lit = find(in_vars[i] << 1)
                if lit <= 1:
                    x[i] = lit
                else:
                    lv = vmap.get(lit >> 1)
                    if lv is not None:
                        val = mdl[lv]
                        x[i] = (0 if val == -1 else val) ^ (lit & 1)
            return "SAT", x
        return "UNKNOWN", None

    def refine_sigs(x):
        nonlocal mask
        mask = (mask << 1) | 1
        for i in range(n_inputs):
            sigs[in_vars[i]] = (sigs[in_vars[i]] << 1) | x[i]
        for v, op, a, b in canon_gates:
            if op == "AND":
                va = (sigs[a >> 1] & 1) ^ (a & 1)
                vb = (sigs[b >> 1] & 1) ^ (b & 1)
                sigs[v] = (sigs[v] << 1) | (va & vb)
            else:
                sigs[v] = (sigs[v] << 1) | ((sigs[a] ^ sigs[b]) & 1)

    and_hash = {}
    xor_hash = {}
    sig_classes = {}
    for i in range(n_inputs):
        v = in_vars[i]
        s = sigs[v]
        pol = s & 1
        key = (s ^ mask) if pol else s
        sig_classes.setdefault(key, []).append((v << 1) ^ pol)

    proved_equivs = []
    for v, op, a, b in canon_gates:
        if time.monotonic() > deadline:
            break
        # Structural simplification under current union-find
        if op == "AND":
            ra = find(a)
            rb = find(b)
            if ra == 0 or rb == 0 or ra == (rb ^ 1):
                merge(v << 1, 0)
                proved_equivs.append((v << 1, 0))
                continue
            if ra == 1:
                merge(v << 1, rb)
                proved_equivs.append((v << 1, rb))
                continue
            if rb == 1 or ra == rb:
                merge(v << 1, ra)
                proved_equivs.append((v << 1, ra))
                continue
            if ra > rb:
                ra, rb = rb, ra
            h = and_hash.get((ra, rb))
            if h is not None:
                merge(v << 1, h)
                proved_equivs.append((v << 1, h))
                continue
            and_hash[(ra, rb)] = v << 1
        else:
            ra = find(a << 1)
            rb = find(b << 1)
            if ra <= 1:
                tgt = rb ^ ra
                merge(v << 1, tgt)
                proved_equivs.append((v << 1, tgt))
                continue
            if rb <= 1:
                tgt = ra ^ rb
                merge(v << 1, tgt)
                proved_equivs.append((v << 1, tgt))
                continue
            if ra == rb:
                merge(v << 1, 0)
                proved_equivs.append((v << 1, 0))
                continue
            if ra == (rb ^ 1):
                merge(v << 1, 1)
                proved_equivs.append((v << 1, 1))
                continue
            neg = (ra & 1) ^ (rb & 1)
            va, vb = ra >> 1, rb >> 1
            if va > vb:
                va, vb = vb, va
            h = xor_hash.get((va, vb))
            if h is not None:
                merge(v << 1, h ^ neg)
                proved_equivs.append((v << 1, h ^ neg))
                continue
            xor_hash[(va, vb)] = (v << 1) ^ neg

        # Simulation-guided equivalence check
        s = sigs[v]
        if s == 0 or s == mask:
            tgt_const = 0 if s == 0 else 1
            st, x = check_local_equiv(v << 1, tgt_const)
            if st == "UNSAT":
                merge(v << 1, tgt_const)
                proved_equivs.append((v << 1, tgt_const))
                continue
            elif st == "SAT":
                if _eval_circuit(n_inputs, gates, out_wire, x) == 1:
                    return x, proved_equivs
                refine_sigs(x)
                s = sigs[v]

        pol = s & 1
        key = (s ^ mask) if pol else s
        cands = sig_classes.get(key)
        if cands is None:
            sig_classes[key] = [(v << 1) ^ pol]
            continue

        merged = False
        for cand in cands[:3]:
            target = cand ^ pol
            st, x = check_local_equiv(v << 1, target)
            if st == "UNSAT":
                merge(v << 1, target)
                proved_equivs.append((v << 1, target))
                merged = True
                break
            elif st == "SAT":
                if _eval_circuit(n_inputs, gates, out_wire, x) == 1:
                    return x, proved_equivs
                refine_sigs(x)
                break
        if not merged:
            s = sigs[v]
            pol = s & 1
            key = (s ^ mask) if pol else s
            sig_classes.setdefault(key, []).append((v << 1) ^ pol)

    return None, proved_equivs


def decide_blind_circuit(n_inputs, gates, out_wire):
    """Exact blind circuit SAT/UNSAT analyzer with verified witnesses and proven refutations."""
    t0 = time.monotonic()

    if out_wire < n_inputs:
        x = [0] * n_inputs
        x[out_wire] = 1
        if _eval_circuit(n_inputs, gates, out_wire, x) == 1:
            return 1.0

    # Phase 1: 512-bit random simulation
    rng = random.Random(1337 + n_inputs * 31 + len(gates))
    witness = _sim_bits(n_inputs, gates, out_wire, rng, n_bits=512)
    if witness is not None:
        return 1.0

    # Phase 2: Canonical COI + hidden-XOR lifting + fixpoint simplification + GF(2) RREF
    n_vars, in_vars, _, canon_gates, out_lit = _build_canonical_coi(n_inputs, gates, out_wire)
    if out_lit == 0:
        return 0.0
    if out_lit == 1:
        x = [0] * n_inputs
        if _eval_circuit(n_inputs, gates, out_wire, x) == 1:
            return 1.0

    status, clauses, native_xors, find = _encode_and_simplify(n_vars, canon_gates, out_lit)
    if status == "UNSAT":
        return 0.0

    # Phase 3: Quick XOR-CDCL pass (solves C0/C2/C3 in <0.1s)
    quick_solver = _XORCDCL(n_vars, clauses, native_xors)
    st, mdl = quick_solver.solve(max_conflicts=2500, deadline=t0 + 0.15)
    if st == "UNSAT":
        return 0.0
    if st == "SAT":
        x = _extract_input_bits(n_inputs, in_vars, find, mdl)
        if _eval_circuit(n_inputs, gates, out_wire, x) == 1:
            return 1.0

    # Phase 4: Bottom-up topological FRAIG sweeping for deep isomorphic cones (C1)
    fraig_deadline = t0 + 1.6
    witness, proved_equivs = _fraig_sweep(
        n_inputs, gates, out_wire, n_vars, in_vars, canon_gates, rng, fraig_deadline
    )
    if witness is not None:
        return 1.0

    if proved_equivs:
        status, clauses, native_xors, find = _encode_and_simplify(
            n_vars, canon_gates, out_lit, proved_equivs
        )
        if status == "UNSAT":
            return 0.0

    # Phase 5: Full XOR-CDCL solve on simplified circuit
    final_deadline = t0 + 2.6
    solver = _XORCDCL(n_vars, clauses, native_xors)
    st, mdl = solver.solve(max_conflicts=200000, deadline=final_deadline)
    if st == "UNSAT":
        return 0.0
    if st == "SAT":
        x = _extract_input_bits(n_inputs, in_vars, find, mdl)
        if _eval_circuit(n_inputs, gates, out_wire, x) == 1:
            return 1.0

    return 0.5
