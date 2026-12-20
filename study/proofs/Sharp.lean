import Rounding
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Order.ConditionallyCompleteLattice.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum

/-!
Equation (9). The T coefficients have indices 0 through T-1. The terminal
condition k T = 0 appends one zero, so the variation includes the final
jump to zero. The prefix error at t+1 includes the input at index t.

The upper bound only needs bounded prefix errors. Sharpness additionally
uses the half-up rounding rule and constructs an actual input in [0,1].
-/

noncomputable section
namespace CRISP

def variation (T : ℕ) (k : ℕ → ℝ) : ℝ :=
  ∑ t ∈ Finset.range T, |k t - k (t+1)|

theorem variation_nonneg (T : ℕ) (k : ℕ → ℝ) : 0 ≤ variation T k :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

theorem weighted_error_identity (T : ℕ) (k p z E : ℕ → ℝ)
    (hk : k T = 0) (h0 : E 0 = 0)
    (hd : ∀ t < T, z t - p t = E (t+1) - E t) :
    (∑ t ∈ Finset.range T, k t * (z t - p t)) =
      ∑ t ∈ Finset.range T, (k t - k (t+1)) * E (t+1) := by
  have htel : (∑ t ∈ Finset.range T, (k (t+1) * E (t+1) - k t * E t)) =
      k T * E T - k 0 * E 0 :=
    Finset.sum_range_sub (fun t => k t * E t) T
  calc
    _ = ∑ t ∈ Finset.range T, ((k t - k (t+1)) * E (t+1) +
        (k (t+1) * E (t+1) - k t * E t)) := by
      refine Finset.sum_congr rfl ?_
      intro t ht
      rw [hd t (Finset.mem_range.mp ht)]
      ring
    _ = _ := by rw [Finset.sum_add_distrib, htel]; simp [hk, h0]

theorem weighted_error_bound (T : ℕ) (k p z E : ℕ → ℝ)
    (hk : k T = 0) (h0 : E 0 = 0)
    (hd : ∀ t < T, z t - p t = E (t+1) - E t)
    (hb : ∀ t < T, |E (t+1)| ≤ 1/2) :
    |∑ t ∈ Finset.range T, k t * (z t - p t)| ≤ (1/2) * variation T k := by
  rw [weighted_error_identity T k p z E hk h0 hd]
  calc
    _ ≤ ∑ t ∈ Finset.range T, |(k t - k (t+1)) * E (t+1)| :=
      Finset.abs_sum_le_sum_abs _ _
    _ ≤ _ := by
      unfold variation
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum ?_
      intro t ht
      rw [abs_mul, mul_comm]
      exact mul_le_mul_of_nonneg_right (hb t (Finset.mem_range.mp ht)) (abs_nonneg _)

theorem rounded_summation_by_parts (T : ℕ) (k p : ℕ → ℝ) (hk : k T = 0) :
    (∑ t ∈ Finset.range T, k t * (roundedSpike p t - p t)) =
      ∑ t ∈ Finset.range T, (k t - k (t+1)) * roundingError p (t+1) :=
  weighted_error_identity T k p (roundedSpike p) (roundingError p) hk
    (roundingError_zero p) (fun t _ => roundingError_diff p t)

theorem rounded_weighted_bound (T : ℕ) (k p : ℕ → ℝ) (hk : k T = 0) :
    |∑ t ∈ Finset.range T, k t * (roundedSpike p t - p t)| ≤
      (1/2) * variation T k :=
  weighted_error_bound T k p (roundedSpike p) (roundingError p) hk
    (roundingError_zero p) (fun t _ => roundingError_diff p t)
    (fun t _ => roundingError_abs p (t+1))

/-- Input realizing a prescribed interior prefix-error path. An upward
change increases the count by one. Every other change keeps it fixed. -/
def errorRealizingInput (e : ℕ → ℝ) (t : ℕ) : ℝ :=
  (if e t < e (t+1) then 1 else 0) - (e (t+1) - e t)

theorem interior_errors_achievable (e : ℕ → ℝ) (h0 : e 0 = 0)
    (inside : ∀ t, |e t| < 1/2) :
    (∀ t, errorRealizingInput e t ∈ Set.Icc (0 : ℝ) 1) ∧
    ∀ t, roundingError (errorRealizingInput e) t = e t := by
  constructor
  · intro t
    obtain ⟨a, b⟩ := abs_lt.mp (inside t)
    obtain ⟨c, d⟩ := abs_lt.mp (inside (t+1))
    rw [Set.mem_Icc, errorRealizingInput]
    split <;> constructor <;> linarith
  · have hcum : ∀ t, ∃ n : ℤ, cumulative (errorRealizingInput e) t + e t = (n : ℝ) := by
      intro t
      induction t with
      | zero => exact ⟨0, by simp [cumulative, h0]⟩
      | succ t ih =>
        obtain ⟨n, hn⟩ := ih
        rw [cumulative_succ, errorRealizingInput]
        split
        · refine ⟨n+1, ?_⟩
          rw [Int.cast_add, Int.cast_one]
          linarith
        · exact ⟨n, by linarith⟩
    intro t
    obtain ⟨n, hn⟩ := hcum t
    obtain ⟨a, b⟩ := abs_lt.mp (inside t)
    have hf : ⌊cumulative (errorRealizingInput e) t + 1/2⌋ = n := by
      apply Int.floor_eq_iff.mpr
      constructor <;> linarith
    rw [roundingError, roundedCount, hf]
    linarith

/-- Only the first T input entries are constrained or observed. -/
def attainableErrors (T : ℕ) (k : ℕ → ℝ) : Set ℝ :=
  {v | ∃ p : ℕ → ℝ, (∀ t < T, p t ∈ Set.Icc (0 : ℝ) 1) ∧
    v = |∑ t ∈ Finset.range T, k t * (roundedSpike p t - p t)|}

/-- Either sign works at a zero coefficient difference. -/
def signedProfile (k : ℕ → ℝ) (r : ℝ) : ℕ → ℝ
  | 0 => 0
  | t+1 => if 0 ≤ k t - k (t+1) then r else -r

theorem attainable_scaled_variation (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0)
    (r : ℝ) (hr : 0 ≤ r) (hr' : r < 1/2) :
    r * variation T k ∈ attainableErrors T k := by
  have hi : ∀ t, |signedProfile k r t| < 1/2 := by
    intro t
    cases t with
    | zero => norm_num [signedProfile]
    | succ t =>
      rw [signedProfile]
      split <;> simp only [abs_neg, abs_of_nonneg hr, hr']
  obtain ⟨hp, he⟩ := interior_errors_achievable (signedProfile k r) rfl hi
  refine ⟨errorRealizingInput (signedProfile k r), fun t _ => hp t, ?_⟩
  rw [rounded_summation_by_parts T k _ hk]
  have hval : (∑ t ∈ Finset.range T, (k t - k (t+1)) *
      roundingError (errorRealizingInput (signedProfile k r)) (t+1)) = r * variation T k := by
    unfold variation
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro t _
    rw [he (t+1), signedProfile]
    split
    · rename_i h
      rw [abs_of_nonneg h, mul_comm]
    · rename_i h
      rw [abs_of_neg (lt_of_not_ge h)]
      ring
  rw [hval, abs_of_nonneg (mul_nonneg hr (variation_nonneg T k))]

/-- No positive-variation or nonempty-time hypothesis is required. -/
theorem sharp_isLUB (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0) :
    IsLUB (attainableErrors T k) ((1/2) * variation T k) := by
  constructor
  · rintro _ ⟨p, _, rfl⟩
    exact rounded_weighted_bound T k p hk
  · intro b hb
    have zero : 0 ≤ b := by
      simpa only [zero_mul] using
        hb (attainable_scaled_variation T k hk 0 le_rfl (by norm_num))
    by_contra h
    have hlt : b < 1/2 * variation T k := lt_of_not_ge h
    have vh : 0 < variation T k := by linarith
    obtain ⟨r, hlo, hhi⟩ := exists_between ((div_lt_iff₀ vh).mpr hlt)
    have rpos : 0 ≤ r := le_trans (div_nonneg zero vh.le) hlo.le
    exact (not_lt_of_ge (hb (attainable_scaled_variation T k hk r rpos hhi)))
      ((div_lt_iff₀ vh).mp hlo)

/-- Exact supremum for arbitrary real coefficients with a terminal zero. -/
theorem sharp_weighted_error (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0) :
    sSup (attainableErrors T k) = (1/2) * variation T k :=
  (sharp_isLUB T k hk).csSup_eq
    ⟨_, attainable_scaled_variation T k hk 0 le_rfl (by norm_num)⟩

end CRISP
end

#print axioms CRISP.variation_nonneg
#print axioms CRISP.weighted_error_identity
#print axioms CRISP.weighted_error_bound
#print axioms CRISP.rounded_summation_by_parts
#print axioms CRISP.rounded_weighted_bound
#print axioms CRISP.interior_errors_achievable
#print axioms CRISP.attainable_scaled_variation
#print axioms CRISP.sharp_isLUB
#print axioms CRISP.sharp_weighted_error
