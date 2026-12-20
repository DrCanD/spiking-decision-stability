import OffsetFamily

/-!
A cardinality budget for changing counters from one half. Fix one rival.
The finite set S is supplied with a proof of the ordering property.
Equal losses may be resolved either way. No particular sorting code is assumed.
-/

noncomputable section
namespace CRISP

variable {ι : Type}

/-- No set of at most the same size can have a larger sum. -/
theorem top_sum_dominates (f : ι → ℝ) (nonneg : ∀ i, 0 ≤ f i) (S : Finset ι)
    (top : ∀ i ∈ S, ∀ j ∉ S, f j ≤ f i) (A : Finset ι) (size : A.card ≤ S.card) :
    (∑ i ∈ A, f i) ≤ ∑ i ∈ S, f i := by
  classical
  let U := A ∩ S
  have ha : U ⊆ A := Finset.inter_subset_left
  have hs : U ⊆ S := Finset.inter_subset_right
  rw [← Finset.sum_sdiff ha, ← Finset.sum_sdiff hs]
  apply add_le_add _ le_rfl
  by_cases h : (A \ U).Nonempty
  · obtain ⟨j,hj,largest⟩ := Finset.exists_max_image (A \ U) f h
    have out : j ∉ S := by
      intro hj'
      exact (Finset.mem_sdiff.mp hj).2 (Finset.mem_inter.mpr
        ⟨(Finset.mem_sdiff.mp hj).1,hj'⟩)
    have cards : (A \ U).card ≤ (S \ U).card := by
      rw [Finset.card_sdiff ha, Finset.card_sdiff hs]
      exact Nat.sub_le_sub_right size _
    calc
      _ ≤ ∑ _i ∈ A \ U, f j := Finset.sum_le_sum largest
      _ ≤ ∑ _i ∈ S \ U, f j := by
        rw [Finset.sum_const, Finset.sum_const, nsmul_eq_mul, nsmul_eq_mul]
        exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr cards) (nonneg j)
      _ ≤ _ := Finset.sum_le_sum fun i hi => top i (Finset.mem_sdiff.mp hi).1 j out
  · rw [Finset.not_nonempty_iff_eq_empty.mp h, Finset.sum_empty]
    exact Finset.sum_nonneg fun i _ => nonneg i

def counterLoss (T : ℕ) (k p : ι → ℕ → ℝ) (i : ι) : ℝ :=
  rowError T (k i) (p i) (1/2) - rowMinimum T (k i) (p i)

theorem counter_loss_nonneg (T : ℕ) (k p : ι → ℕ → ℝ) (i : ι) :
    0 ≤ counterLoss T k p i := by
  obtain ⟨_,_,_,low⟩ := row_minimum_witness T (k i) (p i)
  exact sub_nonneg.mpr (low (1/2) (by norm_num))

variable [Fintype ι]

def limitedCounters (budget : ℕ) (u : ι → ℝ) : Prop :=
  (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) ∧
  ∃ A : Finset ι, A.card ≤ budget ∧ ∀ i ∉ A, u i = 1/2

theorem loss_on_changed_subset (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ)
    (u : ι → ℝ) (A : Finset ι) (rest : ∀ i ∉ A, u i = 1/2) :
    offsetMargin T M k p (fun _ => 1/2) - offsetMargin T M k p u =
    ∑ i ∈ A, (rowError T (k i) (p i) (1/2) - rowError T (k i) (p i) (u i)) := by
  unfold offsetMargin
  rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
  symm
  apply Finset.sum_subset (Finset.subset_univ A)
  intro i _ hi
  rw [rest i hi, sub_self]

/-- Every selected row can realize its minimum simultaneously. -/
theorem subset_loss_witness (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) (S : Finset ι) :
    ∃ u, limitedCounters S.card u ∧ (∀ i ∉ S, u i = 1/2) ∧
    (∀ i ∈ S, u i ∈ offsetCandidates T (p i)) ∧
    offsetMargin T M k p (fun _ => 1/2) - offsetMargin T M k p u =
      ∑ i ∈ S, counterLoss T k p i := by
  classical
  have rows := fun i => row_minimum_witness T (k i) (p i)
  have spec := fun i => Classical.choose_spec (rows i)
  let u := fun i => if i ∈ S then Classical.choose (rows i) else (1/2 : ℝ)
  have rest : ∀ i ∉ S, u i = 1/2 := fun i hi => if_neg hi
  have cand : ∀ i ∈ S, u i ∈ offsetCandidates T (p i) := by
    intro i hi
    simp only [u, if_pos hi]
    exact (spec i).1
  have valid : ∀ i, u i ∈ Set.Ico (0 : ℝ) 1 := by
    intro i
    by_cases h : i ∈ S
    · exact candidate_valid T (p i) (cand i h)
    · rw [rest i h]
      norm_num
  refine ⟨u,⟨valid,S,le_rfl,rest⟩,rest,cand,?_⟩
  rw [loss_on_changed_subset T M k p u S rest]
  apply Finset.sum_congr rfl
  intro i hi
  simp only [u, if_pos hi, counterLoss, (spec i).2.1]

/-- The sum of the largest row losses is an attained maximum under the
budget. It measures loss from the all-half margin for this rival. -/
theorem largest_counter_loss (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) (S : Finset ι)
    (top : ∀ i ∈ S, ∀ j ∉ S, counterLoss T k p j ≤ counterLoss T k p i) :
    IsGreatest {v | ∃ u, limitedCounters S.card u ∧
      v = offsetMargin T M k p (fun _ => 1/2) - offsetMargin T M k p u}
      (∑ i ∈ S, counterLoss T k p i) := by
  obtain ⟨v,hv,_,_,eq⟩ := subset_loss_witness T M k p S
  refine ⟨⟨v,hv,eq.symm⟩,?_⟩
  rintro _ ⟨u,⟨hu,A,ha,rest⟩,rfl⟩
  rw [loss_on_changed_subset T M k p u A rest]
  refine le_trans ?_ (top_sum_dominates _ (counter_loss_nonneg T k p) S top A ha)
  apply Finset.sum_le_sum
  intro i _
  obtain ⟨_,_,_,low⟩ := row_minimum_witness T (k i) (p i)
  exact sub_le_sub_left (low (u i) (hu i)) _

theorem strict_reversal_iff (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) (S : Finset ι)
    (top : ∀ i ∈ S, ∀ j ∉ S, counterLoss T k p j ≤ counterLoss T k p i) :
    (∃ u, limitedCounters S.card u ∧ offsetMargin T M k p u < 0) ↔
    offsetMargin T M k p (fun _ => 1/2) < ∑ i ∈ S, counterLoss T k p i := by
  obtain ⟨⟨v,hv,eq⟩,bound⟩ := largest_counter_loss T M k p S top
  constructor
  · rintro ⟨u,hu,neg⟩
    have h := bound (show offsetMargin T M k p (fun _ => 1/2) - offsetMargin T M k p u ∈
      {x | ∃ t, limitedCounters S.card t ∧
        x = offsetMargin T M k p (fun _ => 1/2) - offsetMargin T M k p t} from ⟨u,hu,rfl⟩)
    linarith only [h,neg]
  · intro h
    exact ⟨v,hv,by linarith only [eq,h]⟩

end CRISP
end

#print axioms CRISP.top_sum_dominates
#print axioms CRISP.counter_loss_nonneg
#print axioms CRISP.loss_on_changed_subset
#print axioms CRISP.subset_loss_witness
#print axioms CRISP.largest_counter_loss
#print axioms CRISP.strict_reversal_iff
