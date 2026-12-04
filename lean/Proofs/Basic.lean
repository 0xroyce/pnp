/-!
  Kernel-checked ground truth for the pnp loop.

  Nothing here is deep. The point is that `lake build` either exits 0 or it does
  not, and that verdict is appended to the ledger like any other measurement.
  A fluent paragraph about P vs NP cannot survive a failed elaboration.
-/

namespace PNP

/-- Closed term, checked by the kernel alone. -/
theorem two_add_two : 2 + 2 = 4 := rfl

/-- Exhaustive case analysis: both branches are checked. -/
theorem not_not_bool : ∀ b : Bool, !(!b) = b := by
  intro b
  cases b <;> rfl

/-- Injectivity defined in Lean 4 Core (no Mathlib dependency). -/
def Injective {α β : Type} (f : α → β) : Prop :=
  ∀ a b, f a = f b → a = b

/-- `Fin 3 → Fin 2` cannot be injective: pigeonhole, smallest instance.
Checked directly by the Lean 4 kernel with no external libraries. -/
theorem pigeonhole_3_2 : ¬ ∃ f : Fin 3 → Fin 2, Injective f := by
  intro ⟨f, hf⟩
  have h01 : f 0 ≠ f 1 := fun h => by have := hf 0 1 h; cases this
  have h02 : f 0 ≠ f 2 := fun h => by have := hf 0 2 h; cases this
  have h12 : f 1 ≠ f 2 := fun h => by have := hf 1 2 h; cases this
  match a : f 0, b : f 1, c : f 2 with
  | ⟨0, _⟩, ⟨0, _⟩, _ => exact h01 (by rw [a, b])
  | ⟨1, _⟩, ⟨1, _⟩, _ => exact h01 (by rw [a, b])
  | ⟨0, _⟩, ⟨1, _⟩, ⟨0, _⟩ => exact h02 (by rw [a, c])
  | ⟨0, _⟩, ⟨1, _⟩, ⟨1, _⟩ => exact h12 (by rw [b, c])
  | ⟨1, _⟩, ⟨0, _⟩, ⟨0, _⟩ => exact h12 (by rw [b, c])
  | ⟨1, _⟩, ⟨0, _⟩, ⟨1, _⟩ => exact h02 (by rw [a, c])

end PNP
