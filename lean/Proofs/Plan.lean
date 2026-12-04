/-!
  What to formalize next, in order of cost.

  1. `CookLevin`: SAT is NP-complete. The tableaux/machine encoding is the grind;
     the payoff is that every later reduction has a target.
  2. `PH collapse`: `P = NP → PH = P`, by induction on the quantifier prefix.
  3. `PH collapse`: `NP = coNP → PH` collapses to level 1.
  4. Resolution lower bound for pigeonhole (Haken). Finite, combinatorial, and a
     real theorem — the first place the loop's numbers could meet a proof.
-/

namespace PNP

/-- Placeholder so the module is not empty; replace as the above land. -/
theorem plan_is_empty : ([] : List Nat) = [] := rfl

end PNP
