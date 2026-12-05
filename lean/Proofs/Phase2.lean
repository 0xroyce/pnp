/-!
  Phase 2 Constructive & Operator-Lifting Theorems (Kernel-Checked in Lean 4 Core).

  Formalizes the four core algebraic mechanisms and structural obstructions uncovered
  by the Phase 2 FunSearch evolutionary engine (`discover.py`, Generations 1–109):

  1. `free_xor_wedge_2x2` & `submatrix_2xm_sharing` (`t01_clique_xor_and`, Gen 2 & 22):
     Exact GF(2) degree-4 cancellation computing paired 2x2 and 2xm Boolean dot products
     using 4 nonlinear gates instead of 6 (driving exact K_3 nonlinear gates 163 -> 100).

  2. `affine_dickson_absorption` & `rank1_quad_imbalance` (`t03_goldreich_p5_distinguisher`, Gen 94 & 99):
     Absorbing non-nullspace linear residuals inside a quadratic anchor's neighborhood
     `u*L ^ a*L ^ b*u = (u^a)*(L^b) ^ (a*b)` with zero increase in Dickson rank, preserving
     exact quadrant imbalance 1/4 or 3/4 (driving m=2n P5 advantage 0.0058 -> 0.5491).

  3. `finite_diff_not_linear_on_toffoli`, `grad_linear_dx`, & `grad_chain_rule`
     (`t07_amortized_circuit_inversion`, Gen 64):
     Proves why black-box finite differences over GF(2) violate directional linearity on
     degree>=2 gates, whereas formal gate-level Leibniz automatic differentiation is
     strictly GF(2)-linear and obeys the exact multivariate chain rule `D(F o G)_x = DF_{G(x)} o DG_x`
     across arbitrary-depth Boolean circuits (driving n=27 inversion to 480/480 = 100%).

  4. `msb_carry_erasure_mod_2_32` (`t06_blind_circuit_lift`, Cluster C1):
     Proves why modulo-2^32 arithmetic miters omit the MSB carry wire while preserving
     exact ring congruence `2^31 * (a ^ b ^ d) ≡ 2^31 * (a + b + d) (mod 2^32)`.
-/

namespace PNP.Phase2

/-- Explicit GF(2) addition (XOR) in Lean 4 Core with zero external dependencies. -/
def bxor : Bool → Bool → Bool
  | false, b => b
  | true,  b => !b

/-- Embed `Bool` into `Nat` (`false ↦ 0`, `true ↦ 1`). -/
def b2n : Bool → Nat
  | false => 0
  | true  => 1

/-! ### 1. Free-XOR 2x2 & 2xm Bipartite Wedge Sharing (`t01`, Gen 2 & Gen 22) -/

/-- Exact GF(2) bilinear wedge identity: given `q1 = (x && y) || (z && w)`, the transposed
    wedge `q2 = (x && z) || (y && w)` is recovered using a single extra `&&` gate `(x^w) && (y^z)`. -/
theorem free_xor_wedge_2x2 (x y z w : Bool) :
    bxor ((x && y) || (z && w)) (bxor x w && bxor y z) = ((x && z) || (y && w)) := by
  cases x <;> cases y <;> cases z <;> cases w <;> rfl

/-- Lifted `2 x m` bipartite sharing (`t01` Gen 22): reusing row-pair AND wires `p j = r0 j && r1 j`
    across every column pair `(j1, j2)` computes `(r0 j1 && r0 j2) || (r1 j1 && r1 j2)` in 1 extra
    `&&` gate plus `p j1 || p j2`. -/
theorem submatrix_2xm_sharing (r0 r1 : Nat → Bool) (j1 j2 : Nat) :
    bxor ((r0 j1 && r1 j1) || (r0 j2 && r1 j2))
         (bxor (r0 j1) (r1 j2) && bxor (r1 j1) (r0 j2)) =
    ((r0 j1 && r0 j2) || (r1 j1 && r1 j2)) :=
  free_xor_wedge_2x2 (r0 j1) (r1 j1) (r0 j2) (r1 j2)

/-! ### 2. Affine-Subspace Vertex-Cover Dickson Rank-1 Reduction (`t03`, Gen 94 & Gen 99) -/

/-- Linear residuals `a * L` and `b * u` adjacent to a quadratic anchor `u * L` fold into an
    affine coordinate shift `(u ^ a) * (L ^ b) ^ (a * b)` without increasing Dickson rank. -/
theorem affine_dickson_absorption (u L a b : Bool) :
    bxor (bxor (u && L) (a && L)) (b && u) =
    bxor (bxor u a && bxor L b) (a && b) := by
  cases u <;> cases L <;> cases a <;> cases b <;> rfl

/-- Pointwise lift of `affine_dickson_absorption` over any seed space `α` (e.g. `Fin n → Bool`). -/
theorem affine_dickson_lifted {α : Type} (u L : α → Bool) (a b : Bool) (x : α) :
    bxor (bxor (u x && L x) (a && L x)) (b && u x) =
    bxor (bxor (u x) a && bxor (L x) b) (a && b) :=
  affine_dickson_absorption (u x) (L x) a b

/-- Truth-table 1-count of a shifted rank-1 quadratic form over `(u, L) ∈ Bool × Bool`. -/
def rank1QuadCount (a b c : Bool) : Nat :=
  b2n (bxor (bxor false a && bxor false b) c) +
  b2n (bxor (bxor false a && bxor true  b) c) +
  b2n (bxor (bxor true  a && bxor false b) c) +
  b2n (bxor (bxor true  a && bxor true  b) c)

/-- Every rank-1 affine quadratic form takes value `true` on 1 or 3 of the 4 quadrants
    (never 2/4), guaranteeing non-zero Fourier bias `|2*P - 1| = 1/2`. -/
theorem rank1_quad_imbalance (a b c : Bool) :
    rank1QuadCount a b c = 1 ∨ rank1QuadCount a b c = 3 := by
  cases a <;> cases b <;> cases c <;> decide

/-! ### 3. Formal Gate-Level GF(2) Leibniz AD vs Finite Differences (`t07`, Gen 64) -/

/-- Reversible Toffoli/AND gate update `x0 ^ (x1 && x2)` used inside `t07` S-box blocks. -/
def toffoliBit (x0 x1 x2 : Bool) : Bool :=
  bxor x0 (x1 && x2)

/-- Discrete directional finite difference `F(x ^ d) ^ F(x)`. -/
def fdiffToffoli (x0 x1 x2 d0 d1 d2 : Bool) : Bool :=
  bxor (toffoliBit (bxor x0 d0) (bxor x1 d1) (bxor x2 d2)) (toffoliBit x0 x1 x2)

/-- Over GF(2), black-box finite differences FAIL directional linearity on degree>=2 maps,
    breaking MeatAxe Jacobian block-diagonalization (`t07` Gen 32–58). -/
theorem finite_diff_not_linear_on_toffoli :
    ∃ x0 x1 x2 u0 u1 u2 v0 v1 v2 : Bool,
      fdiffToffoli x0 x1 x2 (bxor u0 v0) (bxor u1 v1) (bxor u2 v2) ≠
      bxor (fdiffToffoli x0 x1 x2 u0 u1 u2) (fdiffToffoli x0 x1 x2 v0 v1 v2) :=
  ⟨false, false, false, false, true, false, false, false, true, by decide⟩

/-- Straight-line / tree Boolean circuit AST over `n` input wires. -/
inductive Circ (n : Nat) where
  | var  : Fin n → Circ n
  | not_ : Circ n → Circ n
  | xor_ : Circ n → Circ n → Circ n
  | and_ : Circ n → Circ n → Circ n
  | or_  : Circ n → Circ n → Circ n

/-- Standard Boolean evaluation of `Circ n`. -/
def eval {n : Nat} : Circ n → (Fin n → Bool) → Bool
  | .var i,      x => x i
  | .not_ c,     x => !(eval c x)
  | .xor_ c1 c2, x => bxor (eval c1 x) (eval c2 x)
  | .and_ c1 c2, x => eval c1 x && eval c2 x
  | .or_  c1 c2, x => eval c1 x || eval c2 x

/-- Formal gate-level Leibniz automatic differentiation over GF(2) (`t07` Gen 64). -/
def grad {n : Nat} : Circ n → (Fin n → Bool) → (Fin n → Bool) → Bool
  | .var i,      _, dx => dx i
  | .not_ c,     x, dx => grad c x dx
  | .xor_ c1 c2, x, dx => bxor (grad c1 x dx) (grad c2 x dx)
  | .and_ c1 c2, x, dx => bxor (eval c1 x && grad c2 x dx) (grad c1 x dx && eval c2 x)
  | .or_  c1 c2, x, dx => bxor ((!eval c2 x) && grad c1 x dx) ((!eval c1 x) && grad c2 x dx)

private theorem xor_grad_lin (a1 b1 a2 b2 : Bool) :
    bxor (bxor a1 b1) (bxor a2 b2) = bxor (bxor a1 a2) (bxor b1 b2) := by
  cases a1 <;> cases b1 <;> cases a2 <;> cases b2 <;> rfl

private theorem and_grad_lin (v1 v2 a1 b1 a2 b2 : Bool) :
    bxor (v1 && bxor a2 b2) (bxor a1 b1 && v2) =
    bxor (bxor (v1 && a2) (a1 && v2)) (bxor (v1 && b2) (b1 && v2)) := by
  cases v1 <;> cases v2 <;> cases a1 <;> cases b1 <;> cases a2 <;> cases b2 <;> rfl

private theorem or_grad_lin (v1 v2 a1 b1 a2 b2 : Bool) :
    bxor ((!v2) && bxor a1 b1) ((!v1) && bxor a2 b2) =
    bxor (bxor ((!v2) && a1) ((!v1) && a2)) (bxor ((!v2) && b1) ((!v1) && b2)) := by
  cases v1 <;> cases v2 <;> cases a1 <;> cases b1 <;> cases a2 <;> cases b2 <;> rfl

/-- Universal GF(2)-linearity of formal gate-level Leibniz AD in the tangent vector `dx`
    for EVERY circuit `c : Circ n` of arbitrary depth and algebraic degree. -/
theorem grad_linear_dx {n : Nat} (c : Circ n) (x u v : Fin n → Bool) :
    grad c x (fun i => bxor (u i) (v i)) = bxor (grad c x u) (grad c x v) := by
  induction c with
  | var _ => rfl
  | not_ _ ih => exact ih
  | xor_ c1 c2 ih1 ih2 =>
    dsimp [grad]
    rw [ih1, ih2]
    exact xor_grad_lin (grad c1 x u) (grad c1 x v) (grad c2 x u) (grad c2 x v)
  | and_ c1 c2 ih1 ih2 =>
    dsimp [grad]
    rw [ih1, ih2]
    exact and_grad_lin (eval c1 x) (eval c2 x) (grad c1 x u) (grad c1 x v) (grad c2 x u) (grad c2 x v)
  | or_ c1 c2 ih1 ih2 =>
    dsimp [grad]
    rw [ih1, ih2]
    exact or_grad_lin (eval c1 x) (eval c2 x) (grad c1 x u) (grad c1 x v) (grad c2 x u) (grad c2 x v)

/-- Circuit composition `F ∘ G` substituting `g i : Circ n` for each input wire `i` of `f : Circ m`. -/
def subst {m n : Nat} (g : Fin m → Circ n) : Circ m → Circ n
  | .var i      => g i
  | .not_ c     => .not_ (subst g c)
  | .xor_ c1 c2 => .xor_ (subst g c1) (subst g c2)
  | .and_ c1 c2 => .and_ (subst g c1) (subst g c2)
  | .or_  c1 c2 => .or_  (subst g c1) (subst g c2)

/-- Evaluation semantics of composed circuits `subst g f`. -/
theorem eval_subst {m n : Nat} (f : Circ m) (g : Fin m → Circ n) (x : Fin n → Bool) :
    eval (subst g f) x = eval f (fun i => eval (g i) x) := by
  induction f with
  | var _ => rfl
  | not_ _ ih => dsimp [subst, eval]; rw [ih]
  | xor_ _ _ ih1 ih2 => dsimp [subst, eval]; rw [ih1, ih2]
  | and_ _ _ ih1 ih2 => dsimp [subst, eval]; rw [ih1, ih2]
  | or_ _ _ ih1 ih2 => dsimp [subst, eval]; rw [ih1, ih2]

/-- Exact Multivariate Chain Rule for formal gate-level Leibniz AD over GF(2):
    `D(F ∘ G)_x(dx) = DF_{G(x)}(DG_x(dx))` for arbitrary nonlinear circuits `f` and `g`.
    Explains why `DF(x) = L_2 · diag(DS_b) · L_1` holds identically on `t07` Cluster B2. -/
theorem grad_chain_rule {m n : Nat} (f : Circ m) (g : Fin m → Circ n)
    (x dx : Fin n → Bool) :
    grad (subst g f) x dx =
    grad f (fun i => eval (g i) x) (fun i => grad (g i) x dx) := by
  induction f with
  | var _ => rfl
  | not_ _ ih => exact ih
  | xor_ _ _ ih1 ih2 =>
    dsimp [subst, grad]
    rw [ih1, ih2]
  | and_ c1 c2 ih1 ih2 =>
    have h1 : eval (subst g c1) x = eval c1 (fun i => eval (g i) x) := eval_subst c1 g x
    have h2 : eval (subst g c2) x = eval c2 (fun i => eval (g i) x) := eval_subst c2 g x
    dsimp [subst, grad]
    rw [h1, h2, ih1, ih2]
  | or_ c1 c2 ih1 ih2 =>
    have h1 : eval (subst g c1) x = eval c1 (fun i => eval (g i) x) := eval_subst c1 g x
    have h2 : eval (subst g c2) x = eval c2 (fun i => eval (g i) x) := eval_subst c2 g x
    dsimp [subst, grad]
    rw [h1, h2, ih1, ih2]

/-! ### 4. Modulo-2^32 MSB Carry Erasure (`t06` Cluster C1 Obstruction) -/

/-- At bit 31 of a `mod 2^32` multiplier, omitting the carry-out gate preserves exact
    modular arithmetic `2^31 * (a ^ b ^ d) ≡ 2^31 * (a + b + d) (mod 2^32)`. -/
theorem msb_carry_erasure_mod_2_32 (a b d : Bool) :
    (2 ^ 31 * b2n (bxor (bxor a b) d)) % (2 ^ 32) =
    (2 ^ 31 * (b2n a + b2n b + b2n d)) % (2 ^ 32) := by
  cases a <;> cases b <;> cases d <;> rfl

end PNP.Phase2
