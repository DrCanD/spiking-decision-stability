import Sharp
import PathIntegral
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators

/-!
Equation (11). At each stage F maps a complete array of neuron outputs to
the margin against one fixed rival. Its values at the two endpoints must
agree with the margins immediately before and after the layer replacement.

The proof computes the weights from F by the path integral in (10).
The variation uses one final change to zero. Neither the path identity
nor the weighted error estimate is assumed in the winner theorem.
-/

noncomputable section
namespace CRISP

section Layer

variable {ι : Type} [DecidableEq ι]

def layerInput (T : ℕ) (p : ι → ℕ → ℝ) (a : ι × Fin T) : ℝ := p a.1 a.2.val

def layerOutput (T : ℕ) (p : ι → ℕ → ℝ) (a : ι × Fin T) : ℝ :=
  roundedSpike (p a.1) a.2.val

/-- Zero extend the integrated weight, including at the first time outside the array. -/
def pathRow (T : ℕ) (F : (ι × Fin T → ℝ) → ℝ)
    (p : ι → ℕ → ℝ) (i : ι) (t : ℕ) : ℝ :=
  if ht : t < T then
    PathIntegral.weight F (layerInput T p) (layerOutput T p) (i, ⟨t, ht⟩)
  else 0

theorem pathRow_end (T : ℕ) (F : (ι × Fin T → ℝ) → ℝ)
    (p : ι → ℕ → ℝ) (i : ι) : pathRow T F p i T = 0 := by
  simp [pathRow]

variable [Fintype ι]

/-- Reindex the integral identity over the product of neurons and time samples. -/
theorem layer_change (T : ℕ) (F : (ι × Fin T → ℝ) → ℝ)
    (hF : ContDiff ℝ 1 F) (p : ι → ℕ → ℝ) :
    F (layerOutput T p) - F (layerInput T p) =
      ∑ i : ι, ∑ t ∈ Finset.range T, pathRow T F p i t * (roundedSpike (p i) t - p i t) := by
  rw [PathIntegral.margin_change F hF (layerInput T p) (layerOutput T p),
      Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro i _
  rw [Finset.sum_range]
  apply Finset.sum_congr rfl
  intro t _
  simp only [pathRow, dif_pos t.isLt, Fin.eta, layerInput, layerOutput]

/-- The continuous path may have different weights for every neuron and every time. -/
theorem layer_variation_bound (T : ℕ) (F : (ι × Fin T → ℝ) → ℝ)
    (hF : ContDiff ℝ 1 F) (p : ι → ℕ → ℝ) :
    |F (layerOutput T p) - F (layerInput T p)| ≤
      (1/2) * ∑ i : ι, variation T (pathRow T F p i) := by
  rw [layer_change T F hF p, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  apply Finset.sum_le_sum
  intro i _
  exact rounded_weighted_bound T (pathRow T F p i) (p i) (pathRow_end T F p i)

end Layer

section Network

variable {N : ℕ → Type} [∀ l, Fintype (N l)] [∀ l, DecidableEq (N l)]

/-- Consecutive layer changes telescope. Layer widths need not be the same. -/
theorem path_variation_bound (T L : ℕ) (m : ℕ → ℝ)
    (p : (l : ℕ) → N l → ℕ → ℝ)
    (F : (l : ℕ) → (N l × Fin T → ℝ) → ℝ)
    (smooth : ∀ l < L, ContDiff ℝ 1 (F l))
    (ends : ∀ l < L, F l (layerInput T (p l)) = m l ∧
                     F l (layerOutput T (p l)) = m (l+1)) :
    |m L - m 0| ≤
      (1/2) * ∑ l ∈ Finset.range L, ∑ i : N l, variation T (pathRow T (F l) (p l) i) := by
  rw [← Finset.sum_range_sub m L, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
  apply Finset.sum_le_sum
  intro l hl
  have lt := Finset.mem_range.mp hl
  obtain ⟨before, after⟩ := ends l lt
  rw [← before, ← after]
  exact layer_variation_bound T (F l) (smooth l lt) (p l)

variable {Class : Type}

def gap (s : Class → ℝ) (c j : Class) : ℝ := s c - s j

/-- Stage 0 follows the change in the time grid. Stage L is the final classifier.
The candidate c is held fixed when evaluating every intermediate margin. -/
theorem unique_winner (T L : ℕ) (c : Class) (original : Class → ℝ)
    (score : ℕ → Class → ℝ)
    (p : (l : ℕ) → N l → ℕ → ℝ)
    (F : Class → (l : ℕ) → (N l × Fin T → ℝ) → ℝ)
    (smooth : ∀ j, j ≠ c → ∀ l < L, ContDiff ℝ 1 (F j l))
    (ends : ∀ j, j ≠ c → ∀ l < L,
      F j l (layerInput T (p l)) = gap (score l) c j ∧
      F j l (layerOutput T (p l)) = gap (score (l+1)) c j)
    (margin : ∀ j, j ≠ c →
      gap original c j > |gap (score 0) c j - gap original c j| +
        (1/2) * ∑ l ∈ Finset.range L, ∑ i : N l, variation T (pathRow T (F j l) (p l) i)) :
    (∀ j, j ≠ c → score L j < score L c) ∧
    (∃! w, ∀ j, score L j ≤ score L w) := by
  have win : ∀ j, j ≠ c → score L j < score L c := by
    intro j hj
    have bound := path_variation_bound T L (fun l => gap (score l) c j)
      p (F j) (smooth j hj) (ends j hj)
    have low := (abs_le.mp bound).1
    have grid := neg_le_abs (gap (score 0) c j - gap original c j)
    have final : 0 < gap (score L) c j := by
      linarith only [margin j hj, low, grid]
    exact sub_pos.mp final
  refine ⟨win, c, ?_, ?_⟩
  · intro j
    by_cases h : j = c
    · exact le_of_eq (congrArg (score L) h)
    · exact (win j h).le
  · intro w hw
    by_contra h
    exact (not_lt_of_ge (hw c)) (win w h)

end Network
end CRISP
end

#print axioms CRISP.pathRow_end
#print axioms CRISP.layer_change
#print axioms CRISP.layer_variation_bound
#print axioms CRISP.path_variation_bound
#print axioms CRISP.unique_winner
