# Champion for t04_ef_extension_synthesizer
# Score: 1.151193  |  geomean_conf_reduction=1.151x ({'php8_7_0': 1.0, 'php8_7_1': 1.0, 'cc7_5_0': 1.089, 'cc7_5_1': 0.98, 'p5_unsat_0': 0.809, 'p5_unsat_1': 2.696})
# Origin: gen=0 island=0 (naive baseline constructor)

"""Automated Extended-Frege Auxiliary-Gate Synthesizer.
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
