import OffsetFamily

/-!
The same all-zero vector minimizes the total number of last-layer spikes
for every time prefix. The reference decision is preserved at this vector
when the full independent family is certified.
-/

noncomputable section
namespace CRISP

theorem zero_start_prefix (p : ℕ → ℝ) {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1)
    (n : ℕ) :
    (∑ t ∈ Finset.range n, offsetSpike p u t) =
      (∑ t ∈ Finset.range n, offsetSpike p 0 t) +
        (if offsetThreshold (cumulative p n) ≤ u then 1 else 0) := by
  have hz : (0 : ℝ) ∈ Set.Ico (0 : ℝ) 1 := ⟨le_rfl, zero_lt_one⟩
  rw [offset_prefix p hu n, offset_prefix p hz n, offsetCount, offsetCount,
    add_zero, threshold_step _ hu]

variable {ι : Type} [Fintype ι] {C : Type}

def totalSpikes (p : ι → ℕ → ℝ) (u : ι → ℝ) (n : ℕ) : ℝ :=
  ∑ i, ∑ t ∈ Finset.range n, offsetSpike (p i) (u i) t

theorem total_prefix_excess (p : ι → ℕ → ℝ) (u : ι → ℝ)
    (hu : ∀ i, u i ∈ Set.Ico (0 : ℝ) 1) (n : ℕ) :
    totalSpikes p u n = totalSpikes p (fun _ => 0) n +
      ∑ i, (if offsetThreshold (cumulative (p i) n) ≤ u i then (1 : ℝ) else 0) := by
  unfold totalSpikes
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => zero_start_prefix (p i) (hu i) n

theorem zero_start_optimal (p : ι → ℕ → ℝ) (u : ι → ℝ)
    (hu : ∀ i, u i ∈ Set.Ico (0 : ℝ) 1) (n : ℕ) :
    totalSpikes p (fun _ => 0) n ≤ totalSpikes p u n ∧
    totalSpikes p u n ≤ totalSpikes p (fun _ => 0) n + Fintype.card ι := by
  rw [total_prefix_excess p u hu n]
  constructor
  · apply le_add_of_nonneg_right
    apply Finset.sum_nonneg
    intro i _
    split <;> norm_num
  · have h : (∑ i : ι, (if offsetThreshold (cumulative (p i) n) ≤ u i then (1 : ℝ) else 0))
        ≤ ∑ _i : ι, (1 : ℝ) := by
      apply Finset.sum_le_sum
      intro i _
      split <;> norm_num
    simpa using add_le_add (le_refl (totalSpikes p (fun _ => 0) n)) h

theorem certified_zero_start (T : ℕ) (c : C) (M : C → ℝ) (k : C → ι → ℕ → ℝ)
    (p : ι → ℕ → ℝ) (scores : (ι → ℝ) → C → ℝ)
    (link : ∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) → ∀ j, j ≠ c →
      scores u c - scores u j = offsetMargin T (M j) (k j) p u)
    (cert : ∀ j, j ≠ c → 0 < worstMargin T (M j) (k j) p) :
    (∀ j, j ≠ c → scores (fun _ => 0) j < scores (fun _ => 0) c) ∧
    (∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) → ∀ n ≤ T,
      totalSpikes p (fun _ => 0) n ≤ totalSpikes p u n) := by
  constructor
  · exact (offset_winner_iff T c M k p scores link).mpr cert (fun _ => 0)
      (fun _ => ⟨le_rfl, zero_lt_one⟩)
  · exact fun u hu n _ => (zero_start_optimal p u hu n).1

end CRISP
end

#print axioms CRISP.zero_start_prefix
#print axioms CRISP.total_prefix_excess
#print axioms CRISP.zero_start_optimal
#print axioms CRISP.certified_zero_start
