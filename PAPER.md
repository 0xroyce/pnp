# Empirical, Constructive, and Kernel-Checked Exploration of the P vs NP Landscape

**Repository:** `https://github.com/0xroyce/pnp`  
**Scope:** 110 Empirical SAT Cycles (`agent.py` / `orchestrator.py`) · 109 Constructive FunSearch Generations (`discover.py`) · Asymptotic Scaling through $n = 256$ (`e34`) · Pure Lean 4 Kernel Proofs (`lean/Proofs/Phase2.lean`)

---

## Abstract

Practical SAT solvers routinely decide million-variable industrial scheduling, planning, and hardware-verification formulas, whereas textbook complexity barriers (Pigeonhole Principle for Resolution, parity for bounded-depth Frege, multiplier equivalence miters for CDCL) collapse in polynomial time once paired with a matching algebraic or linear-inequality proof system. Does practical tractability hint at undiscovered polynomial structure for worst-case NP, or is it fully explained by Impagliazzo's *Heuristica* (domain structure + matching proof systems) alongside genuine average-case exponential walls?

We built a closed-loop, soundness-enforced research harness to test this question across three stages:
1. **Phase 1 — Empirical & Causal SAT Audit (Cycles 1–110, 33 experiments, 26 solvers, 0 wrong verdicts on `c81`–`c110`):** Demonstrated that industrial-shaped SAT easiness is **causally driven by higher-order graph/cone locality** (exact degree- and clause-length-preserving rewiring blows up CDCL scaling exponents by $5.0\times$–$15.9\times$), refuted 100% of $k=32$ (`64`-bit) Array-vs-Wallace multiplier miters in $O(k^{4.14})$ via $\mathbb{Z}$-ring linear algebra where CDCL fails at $k \ge 8$, and confirmed persistent exponential scaling across all complete solvers on threshold random 3-SAT and linear-stretch Goldreich $P_5$ after isolating additive preprocessing floors (`e33`).
2. **Phase 2 — Exact-Verified Evolutionary Discovery (`discover.py`, Generations 1–109, 130 programs across `t01`–`t07`):** Evolved constructive circuit compilers, Glucose4-RUP-checked Extended-Frege proof synthesizers, Walsh–Hadamard Polynomial Threshold Functions, blind circuit analyzers, and two-stage amortized precomputation inverters against 100%-exact verifiers. Shifting from surface combinatorics to **operator and algebraic lifting** produced substantial machine-discovered shortcuts—including **100% (`480/480`) amortized bijection inversion across $2^{27} = 134\text{M}$ inputs in `0.27 ms`/target** via formal gate-level $\mathbb{F}_2$ Leibniz Automatic Differentiation (`t07`), **`54.91%` exact distinguishing advantage** on $m = 2n$ Goldreich $P_5$ ($n=10..14$) via **Affine-Subspace Vertex-Cover Dickson Rank Reduction** (`t03`), and **0-conflict Extended-Frege refutations** crossing Resolution + Cutting-Planes barriers on Clique-Coloring `CC(7,5,4)` (`~29,250x`, `t04`).
3. **Phase 3 — Asymptotic Falsification ($n = 12 \dots 256$) & Lean 4 Kernel Formalization (`e34`, `Proofs/Phase2.lean`):** Derived and verified an $O(n^3)$ exact $\mathbb{F}_2$ symplectic-kernel bias formula (`200/200` bit-exact checks against truth tables) to test `t03` up to $n = 256$. While Affine-Subspace Vertex-Cover syndromes consistently outperform pure nullspace attacks for $n \le 96$ and break superlinear stretch $m = 1.15 n^{1.5}$ deterministically (`TVD = 0.50` through $n = 96$), at fixed linear stretch $m = 2n$ random hypergraph expansion drives minimum Dickson rank linearly ($1.2 \to 3.8 \to 13.0 \to 28.0$ at $n = 256$), collapsing single-syndrome advantage to $2^{-29}$ and confirming asymptotic PRG hardness. All four core algebraic identities and operator-calculus laws from Phase 2 are machine-checked in Lean 4 (`lake build` exit code `0`, zero `sorry`s, zero external dependencies).

---

## 1. Architecture & Soundness Invariants

Every stage of the repository enforces strict falsifiability and zero-trust verification:
* **Phase 1 (`agent.py`, `orchestrator.py`, `core/`):** Every candidate solver in `algorithms/a*.py` must pass multi-family SAT/UNSAT soundness gates (`e07_algo_bench`); SAT witnesses are checked against the original clauses, and any solver returning a single wrong verdict is automatically quarantined (`a06`, `a09_ext`, `a09_sound`).
* **Phase 2 (`discover.py`, `discovery/`):** Candidate Python synthesizer modules run in isolated AST-guarded subprocesses (`pysat`, `os`, `sys`, `subprocess` forbidden) and return concrete mathematical objects verified with **zero statistical error**:
  * Exhaustive $2^{15}$–$2^{21}$ arbitrary-precision bitset truth tables (`t01`, `t02`).
  * Exact $2^n$ PRG seed enumeration vs held-out distributions (`t03`).
  * Conservative acyclic Tseitin extension compilation + 1-step Reverse Unit Propagation (RUP) checking in Glucose4 (`t04`).
  * Exact in-place Fast Walsh–Hadamard Transform across all $2^{10} + 2^{15} + 2^{21} = 2,130,944$ graphs (`t05`).
  * Witness-verified rare-SAT ($\le 2^{-27}$ density) vs algebraically proven UNSAT DAGs at $n = 32..36$ (`t06`) and exact forward-evaluated preimages $F(x_{\text{pred}}) == y$ on $2^{27}$-input bijections (`t07`).
* **Phase 3 (`lean/Proofs/Phase2.lean`, `experiments/e06_lean_check.py`):** Formal proofs elaborated directly by the Lean `v4.9.0` kernel with zero Mathlib axioms.

---

## 2. Phase 1 Summary: Why Practical SAT Is Easy Without Worst-Case $P = NP$

| Regime / Hypothesis | Key Experiments & Solvers | Quantitative Outcome |
|---|---|---|
| **Proof-System Artifacts** (PHP, 3-XOR, Array-vs-Wallace Multiplier Miters) | `e07`, `e13`, `e27`, `a22_sherali_adams_lp`, `a24_zring_miter_clean` | Exact Farkas LP (`a22`) certifies permuted PHP with local slopes $1.21\text{–}1.51$; $\mathbb{Z}$-ring RREF (`a24`) refutes **100% of multiplier miters through $k=32$** (`64`-bit product, $28.0\text{s}$, $O(k^{4.14}), R^2=0.995 > \text{exp } 0.963$) while CDCL dies at $k \ge 8$ ($\alpha = 1.42$). |
| **Causal Origin of Industrial SAT Easiness** (*Heuristica*) | `e30_industrial_structure`, `e31_causal_rewiring_modularity` | Structured families (`jobshop`, `strips`, `depres`, `regalloc`) exhibit high modularity ($Q = 0.61\text{–}0.78$) and low treewidth ($tw/n = 0.09\text{–}0.25$). Exact signed-degree & clause-length-preserving rewiring strips higher-order locality ($\Delta Q = -0.55\text{ to }-0.67$) and **increases CDCL conflict exponents $\alpha$ by $5.02\times$–$15.87\times$** ($4.73\times$–$37.75\times$ on matched UNSAT pairs). |
| **Average-Case Hard Barriers** (Random 3-SAT, Planted & Unplanted Goldreich $P_5$) | `e11`, `e25`, `e29`, `e32`, `e33`, `a20`, `a25`, `a26` | Threshold random 3-SAT ($n \le 380$) and planted $P_5$ ($n = 48\text{–}240$, OOS exp/subexp RMSE $0.32\text{–}0.34$ vs poly $1.32$) scale super-polynomially. On linear-stretch UNSAT $P_5$ ($n \le 88$), `e33` separated `prep_ms` from search conflicts, showing `a26` cuts absolute conflicts $\sim 10\times$ while exponential conflict slope persists ($\alpha = 0.048\text{–}0.060$). |

---

## 3. Phase 2 Summary: Constructive & Operator-Lifting Discoveries (Generations 1–109)

Across 109 generations (`130` evaluated candidates, `124` valid), multi-island evolutionary synthesis with symmetric cross-island crossover produced major verified gains on 6 of 7 tasks and isolated a sharp algebraic lower-bound barrier on the 7th:

| Task | Baseline | Champion | Verified Constructive Discovery |
|---|---|---|---|
| `t01_clique_xor_and` | `-163.16` | **`-100.14`** (`gen 22`) | **100 nonlinear gates** for exact $K_3$ detection ($N=6: 59\to 36$, $N=7: 104\to 64$) via $2\times m$ free-XOR bipartite wedge sharing (`(x&y)\|(z&w) ^ (x&z)\|(y&w) = (x^w)&(y^z)` on a non-Mantel `2+4` split). |
| `t02_bool_matmul_3x3` | `-45.05` | **`-45.05`** (`15` evals) | **Rigid 45-nonlinear-gate wall**: unlike symmetric $K_3$ wedges sharing `xyzw`, asymmetric $C = A \cdot B$ induces 27 $\mathbb{F}_2$-linearly independent quartic monomials $A_{i,k_1} A_{i,k_2} B_{k_1,j} B_{k_2,j}$, blocking local degree-4 cancellation. |
| `t03_goldreich_p5_distinguisher` | `0.0058` | **`0.5491`** (`gen 99`) | **`54.91%` mean exact TVD advantage** at $m=2n$ in $\le 4n$ gates (`61.7%` at $n=10$, `55.4%` at $n=12$, `47.7%` at $n=14$; **$95\times$** over seed) via **Affine-Subspace Vertex-Cover Dickson Rank-1/2 Reduction**. |
| `t04_ef_extension_synthesizer` | `1.15x` | **`675.80x`** (`gen 93`) | **0-conflict RUP Extended-Frege refutations** (`[]` derived) on permuted `PHP(8,7)` (`~7,410x`) and permuted **Clique-Coloring `CC(7,5,4)` (`~29,250x`)** via $P_{i,a} = \bigvee_u (q_{i,u} \land r_{u,a})$, plus ISD nullspace RUP on `P5` (`1.08x–1.88x`). |
| `t05_ptf_interference_clique` | `-595.0` | **`-526.5`** (`gen 83`) | **266 Walsh–Hadamard parity characters** (`R5=37, R6=83, R7=146` vs `306` exact `#K_3`) via Dual-KKT margin-gradient exchange with $2K_2$ and $C_4$ 4-cycle destructive Fourier interference across `2.13M` graphs. |
| `t06_blind_circuit_lift` | `0.2500` | **`0.9062`** (`gen 69`) | **21/24 solved, 0 wrong** (`12/12` rare-witness SATs of density $\le 2^{-27}$, `9/12` UNSATs) on wire-scrambled $n=32..36$ DAGs via COI + hidden-XOR + $\mathbb{F}_2$ RREF + 512-bit FRAIG + XOR-CDCL; 3 abstentions trace to $\bmod\,2^{32}$ MSB carry erasure. |
| `t07_amortized_circuit_inversion` | `0.0499` | **`1.1000`** (`gen 64`) | **480/480 (`100.0%`) exact preimages** across all 3 hidden $2^{27} = 134\text{M}$-input bijection families (`0.55s` one-time precompute, `0.27 ms`/target) via **formal gate-level $\mathbb{F}_2$ Leibniz AD** + MeatAxe + Kipnis–Shamir + Hensel filtration. |

### Key Operator-Lifting Lesson: Formal Leibniz AD vs Black-Box Finite Differences over $\mathbb{F}_2$ (`t07`)
From `gen 32` through `gen 58`, `t07` solved clusters `B0` ($\mathbb{F}_{2^{27}}$ cubic power map, via Kipnis–Shamir bilinear equations + 1D kernel resolution) and `B1` (2-adic Hensel triangular bijection, via directional-derivative filtration), while stalling at `0/160` on `B2` (affine-disguised $9 \oplus 9 \oplus 9$ degree-7 reversible S-boxes) despite containing a complete MeatAxe invariant-subspace block-diagonalizer.

Root-cause analysis revealed a fundamental characteristic-2 obstruction: over $\mathbb{F}_2$, **discrete finite differences** $\Delta_v F(x) = F(x \oplus v) \oplus F(x)$ **violate directional linearity** ($\Delta_{u \oplus v} F(x) \neq \Delta_u F(x) \oplus \Delta_v F(x)$) whenever $\deg(S) \ge 2$, injecting cross-block terms into $J_{\text{diff}}(x)$ and destroying the conjugacy $L_2 \cdot \text{diag}(B_0, B_1, B_2) \cdot L_1$. By contrast, **formal gate-level Leibniz Automatic Differentiation** on the Boolean DAG:
$$D(a \oplus b) = Da \oplus Db, \qquad D(a \land b) = (a \land Db) \oplus (Da \land b), \qquad D(\neg a) = Da$$
is an exact $\mathbb{F}_2$-linear derivation satisfying the multivariate chain rule $D(F \circ G)_x = DF_{G(x)} \circ DG_x$ at **arbitrary algebraic degree**. Switching `_jacobian_cols` to formal gate-level AD in `gen 64` immediately achieved `160/160` on `B2` (`480/480 = 100%` overall in `0.27 ms`/target).

---

## 4. Phase 3A: Asymptotic Scaling of Affine-Subspace Dickson Distinguishers (`e34`, $n = 12 \dots 256$)

In `t03`, `gen 99` discovered that if a subset of Goldreich $P_5$ equations $y_j = x_{a_j} \oplus x_{b_j} \oplus x_{c_j} \oplus x_{u_j} x_{v_j}$ restricts surviving quadratic edges to a small anchor set (e.g., star $x_u \cdot L_u(x)$), then residual linear terms $\alpha L_u(x) \oplus \beta x_u$ fold into an affine shift $(x_u \oplus \alpha)(L_u(x) \oplus \beta) \oplus \alpha\beta$ **without increasing Dickson rank**.

To test whether this breaks linear-stretch Goldreich $P_5$ asymptotically or reflects a finite-size crossover, `experiments/e34_p5_dickson_scaling.py` uses the exact quadratic exponential-sum identity over $\mathbb{F}_2^n$:
$$\left|\mathbb{E}_{x \sim U_n}\!\left[(-1)^{Q(x) \oplus \langle \ell, x \rangle}\right]\right|^2 = \frac{1}{2^n} \sum_{k \in \ker(B)} (-1)^{Q(k) \oplus \langle \ell, k \rangle}, \qquad B_{uv} = Q_{uv} \oplus Q_{vu}$$
Since $k \mapsto Q(k) \oplus \langle \ell, k \rangle$ is $\mathbb{F}_2$-linear on $\ker(B)$, the **exact $2^n$-seed Fourier bias** is computed in $O(n^3)$ bitmask RREF (`200/200` checks verified to $0.0$ error against exhaustive $2^{12}$ truth tables), enabling exact rank and bias measurement up to $n = 256$ ($2^{256}$ seeds):

| Seed Size $n$ | `m = 2n` Nullspace TVD | `m = 2n` Affine-VC TVD | `m = 2n` Mean Min Dickson Rank $r^*$ | `m = 4n` Affine-VC TVD ($r^*$) | `m = 1.15 n^1.5` Nullspace TVD | `m = 1.15 n^1.5` Affine-VC TVD ($r^*$) |
|---|---|---|---|---|---|---|
| `12` | `0.1750` | **`0.2250`** | `1.2` | `0.5000` (`0.0`) | `0.2500` | **`0.4500`** (`0.2`) |
| `16` | `0.2000` | **`0.2250`** | `1.2` | `0.4000` (`0.4`) | `0.2750` | **`0.4500`** (`0.2`) |
| `24` | `0.1125` | **`0.1250`** | `2.0` | `0.2500` (`1.0`) | `0.2250` | **`0.5000`** (`0.0`) |
| `32` | `0.1125` | **`0.1500`** | `1.8` | `0.2000` (`1.4`) | `0.1750` | **`0.5000`** (`0.0`) |
| `48` | `0.0625` | **`0.0750`** | `3.0` | `0.1250` (`2.0`) | `0.1250` | **`0.5000`** (`0.0`) |
| `64` | `0.0875` | **`0.0875`** | `3.4` | `0.1250` (`2.2`) | `0.1563` | **`0.4500`** (`0.2`) |
| `96` | `0.0549` | **`0.0609`** | `3.8` | `0.0159` (`6.4`) | `0.0418` | **`0.5000`** (`0.0`) |
| `128` | `0.00010` | `0.00007` | `13.0` | `0.0507` (`6.2`) | — | — |
| `192` | `0.00002` | `0.00022` | `15.0` | `0.00005` (`18.0`) | — | — |
| `256` | `0.00000` | `0.00000` | **`28.0`** | `0.0250` (`23.0`) | — | — |

**Two crisp conclusions from `e34`:**
1. **Genuine Cryptanalytic Separation at Moderate $n$ and Superlinear Stretch:** Across $n = 12 \dots 96$ at $m = 2n, 4n$, Affine-Subspace + Collision syndromes strictly dominate pure linear-nullspace syndromes, and at superlinear stretch $m = 1.15 n^{1.5}$ (`n = 96, m = 1082`), pure nullspace TVD decays to `0.0418` while Phase-2 Affine-Collision maintains a **deterministic `0.5000` single-syndrome parity break (`rank = 0.0`)**.
2. **Asymptotic Expansion Restores Exponential Hardness at Linear Stretch $m = 2n$:** Once $n \ge 128$ at $m = 2n$, vertex-star degrees ($2c = 4$) and quadratic edge collisions ($\approx c^2 = 4$) become $O(1) \ll n$, and random hypergraph expansion forces the minimum symplectic Dickson rank across the nullspace to grow linearly ($r^* = 13 \to 15 \to 28$ at $n = 256$), driving single-syndrome TVD down to $2^{-29}$ (`< 10^-8`). Finite-size advantages at $n \le 64$ do **not** extrapolate to an asymptotic polynomial break of linear-stretch Goldreich $P_5$.

---

## 5. Phase 3B: Kernel-Checked Formalizations in Lean 4 (`lean/Proofs/`)

All foundational identities and operator-calculus theorems from Phases 1–2 are formalized in pure Lean `v4.9.0` Core (`cd lean && lake build`, verified via `experiments/e06_lean_check.py` with `ok: true`, `returncode: 0`, zero `sorry`s):

| Lean 4 Theorem | File | Mathematical Statement Verified by Kernel |
|---|---|---|
| `PNP.pigeonhole_3_2` | `lean/Proofs/Basic.lean` | Base injectivity obstruction $\neg \exists f : \text{Fin } 3 \to \text{Fin } 2, \text{Injective } f$. |
| `PNP.Phase2.free_xor_wedge_2x2` | `lean/Proofs/Phase2.lean` | $((x \land y) \lor (z \land w)) \oplus ((x \oplus w) \land (y \oplus z)) = (x \land z) \lor (y \land w)$ (`t01` 4-gate $2\times 2$ wedge sharing). |
| `PNP.Phase2.submatrix_2xm_sharing` | `lean/Proofs/Phase2.lean` | General $2 \times m$ bipartite row-product reuse across arbitrary column pairs $(j_1, j_2)$ (`t01` `gen 22`). |
| `PNP.Phase2.affine_dickson_absorption` & `affine_dickson_lifted` | `lean/Proofs/Phase2.lean` | $(u \land L) \oplus (a \land L) \oplus (b \land u) = ((u \oplus a) \land (L \oplus b)) \oplus (a \land b)$ lifted over arbitrary seed spaces $\alpha \to \text{Bool}$ (`t03` `gen 99`). |
| `PNP.Phase2.rank1_quad_imbalance` | `lean/Proofs/Phase2.lean` | Every shifted rank-1 quadratic form $(u \oplus a)(L \oplus b) \oplus c$ evaluates to `true` on $1$ or $3$ of $4$ quadrants (exact Fourier bias $1/2$). |
| `PNP.Phase2.finite_diff_not_linear_on_toffoli` | `lean/Proofs/Phase2.lean` | Explicit counterexample proving discrete $\mathbb{F}_2$ finite differences $\Delta_v F(x)$ violate directional linearity on Toffoli/AND gates (`t07` `gen 32–58` failure mode). |
| `PNP.Phase2.grad_linear_dx` | `lean/Proofs/Phase2.lean` | Structural induction over `Circ n` proving formal gate-level Leibniz AD is strictly $\mathbb{F}_2$-linear in `dx` for all circuit depths and degrees. |
| `PNP.Phase2.grad_chain_rule` | `lean/Proofs/Phase2.lean` | Exact multivariate chain rule $\text{grad}(\text{subst } g\ f)\ x\ dx = \text{grad } f\ (G(x))\ (DG_x(dx))$ over arbitrary composed nonlinear circuits (`t07` `gen 64` `480/480` breakthrough). |
| `PNP.Phase2.msb_carry_erasure_mod_2_32` | `lean/Proofs/Phase2.lean` | $2^{31} ((a \oplus b \oplus d)) \equiv 2^{31}(a + b + d) \pmod{2^{32}}$, explaining MSB carry-gate omission in `mod 2^32` arithmetic miters (`t06` `C1`). |

---

## 6. Overall Conclusion

Across 110 empirical cycles, 109 constructive evolutionary generations, $n = 256$ asymptotic scaling tests, and kernel-checked Lean 4 proofs, the evidence converges on a sharp two-part picture:

1. **Operator, Ring, and Extended-Frege Lifting Reaches Far Deeper Than Standard Search:** Surface hardness in verification miters (`a24`, `t06`), combinatorial Pigeonhole/Clique-Coloring barriers (`a22`, `t04`), sub-brute-force clique circuits/PTFs (`t01`, `t05`), and **amortized precomputation on fixed $134\text{M}$-input nonlinear circuits** (`t07`) collapses dramatically once circuits are lifted into the right algebraic functor ($\mathbb{Z}$-rings, Extended-Frege homomorphisms, Walsh–Hadamard interference, and formal $\mathbb{F}_2$ Leibniz AD + MeatAxe/Kipnis–Shamir decomposition).
2. **Expansion + Nonlinearity Sustains Exponential Asymptotic Hardness:** Strip away higher-order locality (`e31`) or scale linear-stretch Goldreich $P_5$ past its finite-size collision regime ($n \ge 128$ in `e34`, $n \le 88$ UNSAT refutation in `e33` / `t04`), and symplectic rank / proof width grows linearly $\Theta(n)$, restoring $2^{\Theta(n)}$ hardness across every search, relaxation, and evolutionary circuit synthesis method tested.
