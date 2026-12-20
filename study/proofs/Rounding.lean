import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith

/-!
Equation (8). Inputs and outputs are indexed from 0. A prefix of length t
contains precisely the samples 0, ..., t-1. Consequently roundedSpike p t is
the change in count from prefix length t to length t+1. No distributional
assumptions on successive inputs are used.
-/

noncomputable section
namespace CRISP

def cumulative (p : ℕ → ℝ) (t : ℕ) : ℝ := ∑ s ∈ Finset.range t, p s

def roundedCount (p : ℕ → ℝ) (t : ℕ) : ℝ := ↑⌊cumulative p t + 1/2⌋

def roundedSpike (p : ℕ → ℝ) (t : ℕ) : ℝ :=
  roundedCount p (t+1) - roundedCount p t

def roundingError (p : ℕ → ℝ) (t : ℕ) : ℝ :=
  roundedCount p t - cumulative p t

theorem cumulative_succ (p : ℕ → ℝ) (t : ℕ) :
    cumulative p (t+1) = cumulative p t + p t :=
  Finset.sum_range_succ p t

theorem rounding_zero (p : ℕ → ℝ) :
    cumulative p 0 = 0 ∧ roundedCount p 0 = 0 := by
  have h : cumulative p 0 = 0 := by simp [cumulative]
  refine ⟨h, ?_⟩
  have hz : ⌊cumulative p 0 + 1/2⌋ = 0 := by
    rw [Int.floor_eq_iff, h, Int.cast_zero]
    constructor <;> linarith
  rw [roundedCount, hz, Int.cast_zero]

theorem roundingError_zero (p : ℕ → ℝ) : roundingError p 0 = 0 := by
  rw [roundingError, (rounding_zero p).1, (rounding_zero p).2, sub_zero]

theorem roundingError_diff (p : ℕ → ℝ) (t : ℕ) :
    roundedSpike p t - p t = roundingError p (t+1) - roundingError p t := by
  unfold roundedSpike roundingError
  rw [cumulative_succ]
  abel

theorem roundingError_range (p : ℕ → ℝ) (t : ℕ) :
    -(1/2) < roundingError p t ∧ roundingError p t ≤ 1/2 := by
  unfold roundingError roundedCount
  constructor
  · linarith only [Int.lt_floor_add_one (cumulative p t + 1/2)]
  · linarith only [Int.floor_le (cumulative p t + 1/2)]

theorem roundingError_abs (p : ℕ → ℝ) (t : ℕ) : |roundingError p t| ≤ 1/2 := by
  obtain ⟨lo, hi⟩ := roundingError_range p t
  exact abs_le.mpr ⟨lo.le, hi⟩

/-- A tie at an integer plus one half is resolved in the increasing direction. -/
theorem rounding_tie (p : ℕ → ℝ) (t : ℕ) (m : ℤ)
    (h : cumulative p t = (m : ℝ) + 1/2) :
    roundedCount p t = (m : ℝ) + 1 ∧ roundingError p t = 1/2 := by
  have he : cumulative p t + 1/2 = ((m+1 : ℤ) : ℝ) := by
    rw [Int.cast_add, Int.cast_one, h]
    linarith
  have hc : roundedCount p t = (m : ℝ) + 1 := by
    rw [roundedCount, he, Int.floor_intCast, Int.cast_add, Int.cast_one]
  exact ⟨hc, by rw [roundingError, hc, h]; linarith⟩

/-- The range restriction is needed only at this one sample. -/
theorem roundedSpike_binary (p : ℕ → ℝ) (t : ℕ) (hp : 0 ≤ p t ∧ p t ≤ 1) :
    roundedSpike p t = 0 ∨ roundedSpike p t = 1 := by
  have hlow : ⌊cumulative p t + 1/2⌋ ≤ ⌊cumulative p (t+1) + 1/2⌋ := by
    apply Int.floor_mono
    rw [cumulative_succ]
    linarith only [hp.1]
  have hhigh : ⌊cumulative p (t+1) + 1/2⌋ ≤ ⌊cumulative p t + 1/2⌋ + 1 := by
    rw [← Int.floor_add_one]
    apply Int.floor_mono
    rw [cumulative_succ]
    linarith only [hp.2]
  have he : ⌊cumulative p (t+1) + 1/2⌋ = ⌊cumulative p t + 1/2⌋ ∨
      ⌊cumulative p (t+1) + 1/2⌋ = ⌊cumulative p t + 1/2⌋ + 1 := by omega
  unfold roundedSpike roundedCount
  rcases he with h | h
  · left
    rw [h, sub_self]
  · right
    rw [h, Int.cast_add, Int.cast_one, add_sub_cancel_left]

/-- The emitted spikes actually sum to the rounded count on every prefix. -/
theorem roundedSpike_sum (p : ℕ → ℝ) (T : ℕ) :
    (∑ t ∈ Finset.range T, roundedSpike p t) = roundedCount p T := by
  induction T with
  | zero => rw [Finset.sum_range_zero, (rounding_zero p).2]
  | succ t ih =>
    rw [Finset.sum_range_succ, ih, roundedSpike]
    abel

theorem rounding_prefix (p : ℕ → ℝ) (T : ℕ) (hp : ∀ t < T, 0 ≤ p t ∧ p t ≤ 1) :
    (∀ t < T, roundedSpike p t = 0 ∨ roundedSpike p t = 1) ∧
    (∀ t ≤ T, (∑ s ∈ Finset.range t, roundedSpike p s) =
        (↑⌊cumulative p t + 1/2⌋ : ℝ) ∧
      -(1/2) < roundingError p t ∧ roundingError p t ≤ 1/2) :=
  ⟨fun t ht => roundedSpike_binary p t (hp t ht),
    fun t _ => ⟨roundedSpike_sum p t, roundingError_range p t⟩⟩

end CRISP
end

#print axioms CRISP.cumulative_succ
#print axioms CRISP.rounding_zero
#print axioms CRISP.roundingError_zero
#print axioms CRISP.roundingError_diff
#print axioms CRISP.roundingError_range
#print axioms CRISP.roundingError_abs
#print axioms CRISP.rounding_tie
#print axioms CRISP.roundedSpike_binary
#print axioms CRISP.roundedSpike_sum
#print axioms CRISP.rounding_prefix
