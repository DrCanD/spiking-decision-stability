import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-! Signed input, subtractive reset, one spike per time step.
D is the positive integer denominator. S is a cumulative signed integer current.
The real initial state multiplied by D is reduced by flooring to an integer.
The count coefficients below are constant in time. -/
noncomputable section
namespace SignedIFGrid

def update (D S v n : ℤ) : ℤ :=
  if D * (n+1) ≤ S + v then n+1 else n

theorem real_step (D S n : ℤ) (v : ℝ) :
    (if ((D * (n+1) : ℤ) : ℝ) ≤ (S : ℝ) + v then n+1 else n) =
      update D S ⌊v⌋ n := by
  have he : ((D * (n+1) : ℤ) : ℝ) ≤ (S : ℝ) + v ↔ D * (n+1) ≤ S + ⌊v⌋ := by
    rw [← sub_le_iff_le_add', ← sub_le_iff_le_add', Int.le_floor, Int.cast_sub]
  unfold update
  exact if_congr he rfl rfl

theorem mono_step (D S v w n m : ℤ) (h : v ≤ w) (h' : n ≤ m) :
    update D S v n ≤ update D S w m := by
  rcases lt_or_eq_of_le h' with a | a
  · unfold update
    split <;> split <;> omega
  · subst m
    unfold update
    split <;> split <;> omega

def count (D : ℤ) (S : ℕ → ℤ) (v : ℤ) : ℕ → ℤ
  | 0 => 0
  | t+1 => update D (S t) v (count D S v t)

theorem mono_count (D : ℤ) (S : ℕ → ℤ) (v w : ℤ) (h : v ≤ w) (t : ℕ) :
    count D S v t ≤ count D S w t := by
  induction t with
  | zero => exact le_rfl
  | succ t ih => exact mono_step _ _ _ _ _ _ h ih

theorem bounded_real (D : ℤ) (u : ℝ) (hd : 0 < (D : ℝ)) (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    (0:ℤ) ≤ ⌊u * (D : ℝ)⌋ ∧ ⌊u * (D : ℝ)⌋ ≤ D-1 := by
  constructor
  · apply Int.le_floor.mpr
    rw [Int.cast_zero]
    exact mul_nonneg hu.1 hd.le
  · have h : ⌊u * (D : ℝ)⌋ < D := by
      rw [Int.floor_lt]
      exact mul_lt_of_lt_one_left hd hu.2
    omega

variable {I : Type} [Fintype I]

def pick (l h : I → ℤ) (w : I → ℝ) (i : I) := if 0 ≤ w i then l i else h i

theorem exact_min (D : ℤ) (S : I → ℕ → ℤ) (l h v : I → ℤ) (w : I → ℝ) (b : ℝ) (t : ℕ)
    (hv : ∀ i, l i ≤ v i ∧ v i ≤ h i) :
    (∀ i, l i ≤ pick l h w i ∧ pick l h w i ≤ h i) ∧
    b + (∑ i, w i * (count D (S i) (pick l h w i) t : ℝ)) ≤
    b + (∑ i, w i * (count D (S i) (v i) t : ℝ)) := by
  constructor
  · intro i
    have hh := le_trans (hv i).1 (hv i).2
    unfold pick
    split <;> exact ⟨by omega,by omega⟩
  · apply add_le_add_left
    apply Finset.sum_le_sum
    intro i _
    unfold pick
    split
    · exact mul_le_mul_of_nonneg_left (Int.cast_le.mpr (mono_count _ _ _ _ (hv i).1 _)) (by assumption)
    · exact mul_le_mul_of_nonpos_left (Int.cast_le.mpr (mono_count _ _ _ _ (hv i).2 _)) (le_of_not_ge (by assumption))
end SignedIFGrid
#print axioms SignedIFGrid.real_step
#print axioms SignedIFGrid.mono_step
#print axioms SignedIFGrid.mono_count
#print axioms SignedIFGrid.bounded_real
#print axioms SignedIFGrid.exact_min
