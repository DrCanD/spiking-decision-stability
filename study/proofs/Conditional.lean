import Margin

/-!
A post hoc calculation at one fixed time grid. The candidate c is fixed
throughout. The first layer has already been rounded in the mixed scores.
Only the final layer changes in the comparison below. The readout map can
be any continuously differentiable function satisfying the endpoint links.
-/

noncomputable section
namespace CRISP
variable {ι : Type} [Fintype ι] [DecidableEq ι] {Class : Type}

theorem conditional_winner (T : ℕ) (c : Class) (mixed final : Class → ℝ)
    (p : ι → ℕ → ℝ) (F : Class → (ι × Fin T → ℝ) → ℝ)
    (smooth : ∀ j, j ≠ c → ContDiff ℝ 1 (F j))
    (ends : ∀ j, j ≠ c →
      F j (layerInput T p) = gap mixed c j ∧
      F j (layerOutput T p) = gap final c j)
    (margin : ∀ j, j ≠ c →
      gap mixed c j > (1 / 2) * ∑ i : ι, variation T (pathRow T (F j) p i)) :
    ∀ j, j ≠ c → final j < final c := by
  intro j hj
  have bound := layer_variation_bound T (F j) (smooth j hj) p
  rw [(ends j hj).1, (ends j hj).2] at bound
  have lower := (abs_le.mp bound).1
  have positive : 0 < gap final c j := by
    linarith only [margin j hj, lower]
  exact sub_pos.mp positive

/-- A two-layer budget implies the conditional test at the same time grid. -/
theorem full_implies_conditional (c : Class) (original mixed : Class → ℝ)
    (B₁ B₂ : Class → ℝ)
    (change : ∀ j, j ≠ c → |gap mixed c j - gap original c j| ≤ B₁ j)
    (margin : ∀ j, j ≠ c → gap original c j > B₁ j + B₂ j) :
    ∀ j, j ≠ c → gap mixed c j > B₂ j := by
  intro j hj
  have lower := (abs_le.mp (change j hj)).1
  linarith only [margin j hj, lower]

end CRISP
end

#print axioms CRISP.conditional_winner
#print axioms CRISP.full_implies_conditional
