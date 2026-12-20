import Mathlib.Data.Fintype.BigOperators
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
Finite leave-one-out count. Each position is an entire context.
For a fixed target, g is the reset check, b an adverse family prefix,
and m a change on the recorded state. We assume only m i → b i.
-/
namespace ContextCheck

variable {k : ℕ} (g : Prop) (b m : Fin (k + 1) → Prop)

/-- A pass after omitting i, together with an adverse event at i. -/
def miss (i : Fin (k + 1)) : Prop :=
  g ∧ (∀ j, j ≠ i → ¬ b j) ∧ m i

theorem unique_miss (sub : ∀ i, m i → b i) {i j : Fin (k + 1)}
    (hi : miss g b m i) (hj : miss g b m j) : i = j := by
  by_contra h
  exact hj.2.1 i h (sub i hi.2.2)

open scoped Classical

/-- For every k and every configuration, at most one omitted position
can yield a pass on all retained checks and a miss on the omitted one. -/
theorem sum_miss_le_one (sub : ∀ i, m i → b i) :
    (∑ i, if miss g b m i then (1 : ℕ) else 0) ≤ 1 := by
  by_cases h : ∃ i, miss g b m i
  · obtain ⟨i, hi⟩ := h
    rw [Finset.sum_eq_single i]
    · simp [hi]
    · intro j _ hne
      exact if_neg (fun hj => hne (unique_miss g b m sub hj hi))
    · simp
  · have hz : ∀ i, ¬ miss g b m i := fun i hi => h ⟨i, hi⟩
    simp [hz]

theorem family_count :
    (∑ i, if miss g b b i then (1 : ℕ) else 0) ≤ 1 :=
  sum_miss_le_one g b b (fun _ h => h)

theorem matched_count_le_family_count (sub : ∀ i, m i → b i) :
    (∑ i, if miss g b m i then (1 : ℕ) else 0) ≤
    (∑ i, if miss g b b i then (1 : ℕ) else 0) := by
  apply Finset.sum_le_sum
  intro i _
  by_cases h : miss g b m i
  · have hb : miss g b b i := ⟨h.1, h.2.1, sub i h.2.2⟩
    simp [h, hb]
  · simp [h]

#print axioms unique_miss
#print axioms sum_miss_le_one
#print axioms family_count
#print axioms matched_count_le_family_count
end ContextCheck
