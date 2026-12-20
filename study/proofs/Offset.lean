import Sharp
import Mathlib.Data.Fintype.BigOperators

/-!
One constant offset per row. Time runs from 0 through T - 1. Each
row has the extra coefficient k T = 0, including for an empty horizon.
The scores in the final section have fixed linear margin coefficients.
-/

noncomputable section
namespace CRISP

def offsetCount (p : ℕ → ℝ) (u : ℝ) (t : ℕ) : ℝ := ↑⌊cumulative p t + u⌋

def offsetSpike (p : ℕ → ℝ) (u : ℝ) (t : ℕ) : ℝ :=
  offsetCount p u (t+1) - offsetCount p u t

def offsetError (p : ℕ → ℝ) (u : ℝ) (t : ℕ) : ℝ :=
  offsetCount p u t - cumulative p t

def rowError (T : ℕ) (k p : ℕ → ℝ) (u : ℝ) : ℝ :=
  ∑ t ∈ Finset.range T, k t * (offsetSpike p u t - p t)

theorem offset_half (p : ℕ → ℝ) : offsetSpike p (1/2) = roundedSpike p := rfl

theorem offset_zero (p : ℕ → ℝ) {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    offsetCount p u 0 = 0 ∧ offsetError p u 0 = 0 := by
  have hf : ⌊u⌋ = 0 := by
    rw [Int.floor_eq_iff, Int.cast_zero, zero_add]
    exact hu
  simp [offsetError, offsetCount, (rounding_zero p).1, hf]

theorem offset_error_range (p : ℕ → ℝ) (u : ℝ) (t : ℕ) :
    u - 1 < offsetError p u t ∧ offsetError p u t ≤ u := by
  unfold offsetError offsetCount
  constructor
  · linarith only [Int.lt_floor_add_one (cumulative p t + u)]
  · linarith only [Int.floor_le (cumulative p t + u)]

theorem offset_binary (p : ℕ → ℝ) (u : ℝ) (t : ℕ) (hp : p t ∈ Set.Icc (0 : ℝ) 1) :
    offsetSpike p u t = 0 ∨ offsetSpike p u t = 1 := by
  have lo : ⌊cumulative p t + u⌋ ≤ ⌊cumulative p (t+1) + u⌋ := by
    apply Int.floor_mono
    rw [cumulative_succ]
    linarith only [hp.1]
  have hi : ⌊cumulative p (t+1) + u⌋ ≤ ⌊cumulative p t + u⌋ + 1 := by
    rw [← Int.floor_add_one]
    apply Int.floor_mono
    rw [cumulative_succ]
    linarith only [hp.2]
  have eq : ⌊cumulative p (t+1) + u⌋ = ⌊cumulative p t + u⌋ ∨
      ⌊cumulative p (t+1) + u⌋ = ⌊cumulative p t + u⌋ + 1 := by omega
  unfold offsetSpike offsetCount
  rcases eq with h | h
  · left
    rw [h, sub_self]
  · right
    rw [h, Int.cast_add, Int.cast_one, add_sub_cancel_left]

theorem offset_prefix (p : ℕ → ℝ) {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) (T : ℕ) :
    (∑ t ∈ Finset.range T, offsetSpike p u t) = offsetCount p u T := by
  unfold offsetSpike
  rw [Finset.sum_range_sub, (offset_zero p hu).1, sub_zero]

theorem offset_summation (T : ℕ) (k p : ℕ → ℝ) {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1)
    (hk : k T = 0) :
    rowError T k p u =
      ∑ t ∈ Finset.range T, (k t - k (t+1)) * offsetError p u (t+1) := by
  apply weighted_error_identity T k p (offsetSpike p u) (offsetError p u)
    hk (offset_zero p hu).2
  intro t _
  unfold offsetSpike offsetError
  rw [cumulative_succ]
  ring

theorem jumps_sum (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0) :
    (∑ t ∈ Finset.range T, (k t - k (t+1))) = k 0 := by
  have h := Finset.sum_range_sub (fun t => - k t) T
  simpa only [neg_sub_neg, hk, neg_zero, zero_sub, neg_neg] using h

theorem first_le_variation (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0) :
    |k 0| ≤ variation T k := by
  have h := Finset.abs_sum_le_sum_abs (fun t => k t - k (t+1)) (Finset.range T)
  rw [jumps_sum T k hk] at h
  exact h

theorem centered_row (T : ℕ) (k p : ℕ → ℝ) {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1)
    (hk : k T = 0) :
    rowError T k p u - (u - 1/2) * k 0 =
      ∑ t ∈ Finset.range T, (k t - k (t+1)) * (offsetError p u (t+1) - (u - 1/2)) := by
  simp only [mul_sub (k _ - k _), Finset.sum_sub_distrib, ← Finset.sum_mul,
    jumps_sum T k hk, offset_summation T k p hu hk]
  ring

theorem centered_row_bound (T : ℕ) (k p : ℕ → ℝ) {u : ℝ}
    (hu : u ∈ Set.Ico (0 : ℝ) 1) (hk : k T = 0) :
    |rowError T k p u - (u - 1/2) * k 0| ≤ (1/2) * variation T k := by
  rw [centered_row T k p hu hk]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  unfold variation
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum ?_
  intro t _
  rw [abs_mul, mul_comm]
  apply mul_le_mul_of_nonneg_right _ (abs_nonneg _)
  obtain ⟨a,b⟩ := offset_error_range p u (t+1)
  exact abs_le.mpr ⟨by linarith, by linarith⟩

theorem offset_weighted_bound (T : ℕ) (k p : ℕ → ℝ) {u : ℝ}
    (hu : u ∈ Set.Ico (0 : ℝ) 1) (hk : k T = 0) :
    |rowError T k p u| ≤ (1/2) * variation T k + |u - 1/2| * |k 0| := by
  have h := abs_sub_abs_le_abs_sub (rowError T k p u) ((u - 1/2) * k 0)
  rw [abs_mul] at h
  linarith only [h, centered_row_bound T k p hu hk]

theorem uniform_row_bound (T : ℕ) (k p : ℕ → ℝ) {u : ℝ}
    (hu : u ∈ Set.Ico (0 : ℝ) 1) (hk : k T = 0) :
    |rowError T k p u| ≤ variation T k := by
  have h : |u - 1/2| ≤ 1/2 := abs_le.mpr ⟨by linarith [hu.1], by linarith [hu.2]⟩
  have h' := mul_le_mul_of_nonneg_right h (abs_nonneg (k 0))
  linarith only [h', offset_weighted_bound T k p hu hk, first_le_variation T k hk]

variable {ι : Type} [Fintype ι] {C : Type}

def offsetMargin (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) (u : ι → ℝ) : ℝ :=
  M + ∑ i, rowError T (k i) (p i) (u i)

def halfBudget (T : ℕ) (k : ι → ℕ → ℝ) : ℝ := (1/2) * ∑ i, variation T (k i)

theorem uniform_margin_bound (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ)
    (hk : ∀ i, k i T = 0) (u : ι → ℝ) (hu : ∀ i, u i ∈ Set.Ico (0 : ℝ) 1) :
    |offsetMargin T M k p u - M| ≤ 2 * halfBudget T k := by
  rw [offsetMargin, add_sub_cancel_left, halfBudget, ← mul_assoc]
  norm_num
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  exact Finset.sum_le_sum fun i _ => uniform_row_bound T (k i) (p i) (hu i) (hk i)

/-- For each rival, the mixed score gap is M. Its change is a sum of
fixed row errors. Offsets are constant in time but may differ across rows. -/
theorem double_budget_winner (T : ℕ) (c : C) (M : C → ℝ) (k : C → ι → ℕ → ℝ)
    (p : ι → ℕ → ℝ) (scores : (ι → ℝ) → C → ℝ)
    (hk : ∀ j, j ≠ c → ∀ i, k j i T = 0)
    (link : ∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) → ∀ j, j ≠ c →
      scores u c - scores u j = offsetMargin T (M j) (k j) p u)
    (margin : ∀ j, j ≠ c → 2 * halfBudget T (k j) < M j) :
    ∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) → ∀ j, j ≠ c → scores u j < scores u c := by
  intro u hu j hj
  have bound := (abs_le.mp (uniform_margin_bound T (M j) (k j) p (hk j hj) u hu)).1
  apply sub_pos.mp
  rw [link u hu j hj]
  linarith only [bound, margin j hj]

end CRISP
end

#print axioms CRISP.offset_half
#print axioms CRISP.offset_zero
#print axioms CRISP.offset_error_range
#print axioms CRISP.offset_binary
#print axioms CRISP.offset_prefix
#print axioms CRISP.offset_summation
#print axioms CRISP.jumps_sum
#print axioms CRISP.first_le_variation
#print axioms CRISP.centered_row
#print axioms CRISP.centered_row_bound
#print axioms CRISP.offset_weighted_bound
#print axioms CRISP.uniform_row_bound
#print axioms CRISP.uniform_margin_bound
#print axioms CRISP.double_budget_winner
