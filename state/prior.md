## Prior (owned by the user, never overwritten by the loop)

**Working hypothesis: P = NP.**

The intuition is about practice: industrial SAT, scheduling and verification instances
are solved at scale in times that look polynomial. Worst-case blowups we can prove
(PHP, parity for resolution; multiplier miters for CDCL) look like artifacts of the proof
or search system rather than intrinsic hardness.
Note: practical easiness on industrial instances (Impagliazzo's *Heuristica*) is weaker
than worst-case P = NP, and high treewidth alone does not imply hardness for all methods
(e.g. multiplier miters have growing treewidth yet admit polynomial $\mathbb{Z}$-ring rewriting).
Experiments must separate proof-search artifacts, domain/community structure in real
industrial SAT, and families conjectured hard on average for every algorithm.

## What would move me off P = NP (or undermine the empirical basis for the prior)
- a function in NP with a proven superpolynomial circuit lower bound
- a structured family where every algorithm is exponential and a natural argument says why
- evidence that the easy-instance distribution is measure-zero
- *(empirically reachable)* practical easiness on real industrial families (scheduling, planning, dependency resolution, circuit verification) being fully explained by local/domain structure or matching proof systems (e.g. $\mathbb{Z}$-ring miters), while average-case hard families (UNSAT Goldreich $P_5$ at linear stretch, reduced-round crypto, threshold random 3-SAT) scale super-polynomially across every tested method (measured by fitted runtimes, not arbitrary timeout cliffs)

## What would move me toward it
- a poly algorithm for a problem believed hard
- a technique surviving both relativization and naturalization
- cost exponents that stay flat as n grows, across many NP-complete families
- *(empirically reachable)* a 100% sound, certificate-checked algorithm achieving verified polynomial scaling on a family **conjectured hard in the average case for all algorithms** (such as refuting UNSAT Goldreich $P_5$ at linear stretch $m = O(n)$ or refuting random 3-SAT just above threshold $r \ge 4.3$ — *not* proof-search artifacts like PHP, XOR, Clique-Coloring, or multiplier miters)

## Post-110-Cycle Note (Empirical Audit Outcome)
The *practical* motivation above has now been accounted for without requiring $P = NP$: across 110 cycles, tractability on synthetic industrial-shaped and verification families came from higher-order graph/locality structure (`e30`–`e31`) and matching algebraic proof systems (`a22` Farkas LP on PHP, `a24` $\mathbb{Z}$-ring RREF on multiplier miters), while stripping that structure or moving to low-stretch cryptographic / random 3-SAT families restored exponential scaling across every complete solver tested. Practice therefore points to Impagliazzo's *Heuristica* rather than worst-case $P = NP$; any remaining case for $P = NP$ rests on non-constructive or theoretical grounds (e.g. high-degree/undiscovered algorithms outside standard proof templates, or lower-bound barriers like natural proofs and algebrization) that finite SAT benchmarks cannot adjudicate.
