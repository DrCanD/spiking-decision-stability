import Offset
import Mathlib.Data.Finset.Max

/-!
Fix the input and let each row choose an offset in [0,1).
Every count is constant between successive distinct thresholds and the
value at the threshold belongs to the interval on its right. We use the
greatest threshold at most u, with 0 also a candidate. Equal thresholds
are handled together. No Cartesian product needs to be enumerated.
-/

noncomputable section
namespace CRISP

def offsetThreshold (x : ℝ) : ℝ := 1 - Int.fract x

theorem threshold_range (x : ℝ) :
    0 < offsetThreshold x ∧ offsetThreshold x ≤ 1 := by
  unfold offsetThreshold
  constructor
  · linarith only [Int.fract_lt_one x]
  · linarith only [Int.fract_nonneg x]

/-- At an integer prefix the threshold is 1 and can never be reached. -/
theorem threshold_step (x : ℝ) {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    (↑⌊x + u⌋ : ℝ) = ↑⌊x⌋ + (if offsetThreshold x ≤ u then 1 else 0) := by
  have hx := Int.floor_le x
  have hx' := Int.lt_floor_add_one x
  split
  · rename_i h
    unfold offsetThreshold Int.fract at h
    have eq : ⌊x + u⌋ = ⌊x⌋ + 1 := by
      rw [Int.floor_eq_iff, Int.cast_add, Int.cast_one]
      constructor <;> linarith [hu.2]
    rw [eq, Int.cast_add, Int.cast_one]
  · rename_i h
    unfold offsetThreshold Int.fract at h
    have eq : ⌊x + u⌋ = ⌊x⌋ := by
      rw [Int.floor_eq_iff]
      constructor <;> linarith [hu.1]
    rw [eq, add_zero]

/-- The change from offset zero is a cumulative sum over threshold jumps. -/
theorem threshold_jump_sum (T : ℕ) (k p : ℕ → ℝ) (hk : k T = 0)
    {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    rowError T k p u = rowError T k p 0 +
      ∑ t ∈ Finset.range T, (if offsetThreshold (cumulative p (t+1)) ≤ u
        then k t - k (t+1) else 0) := by
  have hzero : (0 : ℝ) ∈ Set.Ico (0 : ℝ) 1 := ⟨le_rfl, zero_lt_one⟩
  rw [offset_summation T k p hu hk, offset_summation T k p hzero hk,
    ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl ?_
  intro t _
  unfold offsetError offsetCount
  rw [threshold_step _ hu, add_zero]
  split <;> ring

def offsetCandidates (T : ℕ) (p : ℕ → ℝ) : Finset ℝ :=
  insert 0 (((Finset.range T).image (fun t => offsetThreshold (cumulative p (t+1)))).filter
    (fun v => v < 1))

theorem zero_candidate (T : ℕ) (p : ℕ → ℝ) : 0 ∈ offsetCandidates T p :=
  Finset.mem_insert_self _ _

theorem candidate_valid (T : ℕ) (p : ℕ → ℝ) {v : ℝ} (hv : v ∈ offsetCandidates T p) :
    v ∈ Set.Ico (0 : ℝ) 1 := by
  rcases Finset.mem_insert.mp hv with h | h
  · rw [h]
    exact ⟨le_rfl, zero_lt_one⟩
  obtain ⟨him, hlt⟩ := Finset.mem_filter.mp h
  obtain ⟨t, _, rfl⟩ := Finset.mem_image.mp him
  exact ⟨(threshold_range _).1.le, hlt⟩

/-- A single candidate gives the original row error simultaneously for
every rival, since its threshold comparisons agree at all sampled times. -/
theorem threshold_representative (T : ℕ) (p : ℕ → ℝ) {u : ℝ}
    (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    ∃ v ∈ offsetCandidates T p, v ≤ u ∧
      (∀ t < T, offsetSpike p u t = offsetSpike p v t) ∧
      ∀ k, rowError T k p u = rowError T k p v := by
  let S := (offsetCandidates T p).filter (fun x => x ≤ u)
  have hn : S.Nonempty := ⟨0, Finset.mem_filter.mpr ⟨zero_candidate T p, hu.1⟩⟩
  obtain ⟨v, hv, hmax⟩ := Finset.exists_max_image S (fun x => x) hn
  obtain ⟨hc, hvu⟩ := Finset.mem_filter.mp hv
  have hv' := candidate_valid T p hc
  have counts : ∀ t ≤ T, offsetCount p u t = offsetCount p v t := by
    intro t ht
    cases t with
    | zero => rw [(offset_zero p hu).1, (offset_zero p hv').1]
    | succ t =>
      have iff : offsetThreshold (cumulative p (t+1)) ≤ u ↔
          offsetThreshold (cumulative p (t+1)) ≤ v := by
        constructor
        · intro h
          apply hmax
          refine Finset.mem_filter.mpr ⟨Finset.mem_insert.mpr (Or.inr ?_), h⟩
          exact Finset.mem_filter.mpr ⟨Finset.mem_image.mpr
            ⟨t, Finset.mem_range.mpr ht, rfl⟩, lt_of_le_of_lt h hu.2⟩
        · intro h
          exact le_trans h hvu
      unfold offsetCount
      rw [threshold_step _ hu, threshold_step _ hv', if_congr iff rfl rfl]
  have spikes : ∀ t < T, offsetSpike p u t = offsetSpike p v t := by
    intro t ht
    unfold offsetSpike
    rw [counts (t+1) ht, counts t ht.le]
  refine ⟨v, hc, hvu, spikes, ?_⟩
  intro k
  refine Finset.sum_congr rfl ?_
  intro t ht
  rw [spikes t (Finset.mem_range.mp ht)]

def rowMinimum (T : ℕ) (k p : ℕ → ℝ) : ℝ :=
  sInf {x | ∃ u ∈ Set.Ico (0 : ℝ) 1, x = rowError T k p u}

theorem row_minimum_witness (T : ℕ) (k p : ℕ → ℝ) :
    ∃ v ∈ offsetCandidates T p, rowError T k p v = rowMinimum T k p ∧
      ∀ u ∈ Set.Ico (0 : ℝ) 1, rowMinimum T k p ≤ rowError T k p u := by
  obtain ⟨v,hv,low⟩ := Finset.exists_min_image (offsetCandidates T p) (rowError T k p)
    ⟨0, zero_candidate T p⟩
  have hall : ∀ u ∈ Set.Ico (0 : ℝ) 1, rowError T k p v ≤ rowError T k p u := by
    intro u hu
    obtain ⟨w,hw,_,_,eq⟩ := threshold_representative T p hu
    rw [eq k]
    exact low w hw
  have least : IsLeast {x | ∃ u ∈ Set.Ico (0 : ℝ) 1, x = rowError T k p u}
      (rowError T k p v) := by
    refine ⟨⟨v,candidate_valid T p hv,rfl⟩,?_⟩
    rintro _ ⟨u,hu,rfl⟩
    exact hall u hu
  refine ⟨v,hv,least.csInf_eq.symm,?_⟩
  rw [rowMinimum, least.csInf_eq]
  exact hall

variable {ι : Type} [Fintype ι] {C : Type}

def worstMargin (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) : ℝ :=
  M + ∑ i, rowMinimum T (k i) (p i)

/-- Minima separate because offsets are independently selectable.
The minimizing vector is allowed to depend on the rival. -/
theorem independent_minimum (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) :
    (∃ u, (∀ i, u i ∈ offsetCandidates T (p i)) ∧
      offsetMargin T M k p u = worstMargin T M k p) ∧
    (∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) → worstMargin T M k p ≤ offsetMargin T M k p u) := by
  have rows := fun i => row_minimum_witness T (k i) (p i)
  let v := fun i => Classical.choose (rows i)
  have spec := fun i => Classical.choose_spec (rows i)
  constructor
  · refine ⟨v, fun i => (spec i).1, ?_⟩
    unfold offsetMargin worstMargin
    exact congrArg (M + ·) (Finset.sum_congr rfl fun i _ => (spec i).2.1)
  · intro u hu
    unfold offsetMargin worstMargin
    exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => (spec i).2.2 (u i) (hu i))

theorem independent_infimum (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) :
    sInf {x | ∃ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) ∧ x = offsetMargin T M k p u} =
      M + ∑ i, rowMinimum T (k i) (p i) := by
  obtain ⟨⟨u,hu,eq⟩,low⟩ := independent_minimum T M k p
  apply IsLeast.csInf_eq
  refine ⟨⟨u, fun i => candidate_valid T (p i) (hu i), eq.symm⟩, ?_⟩
  rintro _ ⟨w,hw,rfl⟩
  exact low w hw

theorem offset_winner_iff (T : ℕ) (c : C) (M : C → ℝ) (k : C → ι → ℕ → ℝ)
    (p : ι → ℕ → ℝ) (scores : (ι → ℝ) → C → ℝ)
    (link : ∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) → ∀ j, j ≠ c →
      scores u c - scores u j = offsetMargin T (M j) (k j) p u) :
    (∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) → ∀ j, j ≠ c → scores u j < scores u c) ↔
    (∀ j, j ≠ c → 0 < worstMargin T (M j) (k j) p) := by
  constructor
  · intro h j hj
    obtain ⟨u,hu,eq⟩ := (independent_minimum T (M j) (k j) p).1
    have hv := fun i => candidate_valid T (p i) (hu i)
    rw [← eq, ← link u hv j hj]
    exact sub_pos.mpr (h u hv j hj)
  · intro h u hu j hj
    apply sub_pos.mp
    rw [link u hu j hj]
    exact lt_of_lt_of_le (h j hj) ((independent_minimum T (M j) (k j) p).2 u hu)

/-- A zero minimum gives a tie, while a negative one gives a strict loss
against this rival. The rival need not itself win the whole competition. -/
theorem offset_rival_witness (T : ℕ) (c j : C) (M : ℝ) (k p : ι → ℕ → ℝ)
    (scores : (ι → ℝ) → C → ℝ)
    (link : ∀ u, (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) →
      scores u c - scores u j = offsetMargin T M k p u) :
    ∃ u, (∀ i, u i ∈ offsetCandidates T (p i)) ∧
      (∀ i, u i ∈ Set.Ico (0 : ℝ) 1) ∧
      scores u c - scores u j = worstMargin T M k p ∧
      (scores u c = scores u j ↔ worstMargin T M k p = 0) ∧
      (scores u c < scores u j ↔ worstMargin T M k p < 0) := by
  obtain ⟨u,hu,eq⟩ := (independent_minimum T M k p).1
  have hv := fun i => candidate_valid T (p i) (hu i)
  have h := (link u hv).trans eq
  refine ⟨u,hu,hv,h,?_,?_⟩
  · rw [← h, sub_eq_zero]
  · rw [← h, sub_neg]

end CRISP
end

#print axioms CRISP.threshold_range
#print axioms CRISP.threshold_step
#print axioms CRISP.threshold_jump_sum
#print axioms CRISP.zero_candidate
#print axioms CRISP.candidate_valid
#print axioms CRISP.threshold_representative
#print axioms CRISP.row_minimum_witness
#print axioms CRISP.independent_minimum
#print axioms CRISP.independent_infimum
#print axioms CRISP.offset_winner_iff
#print axioms CRISP.offset_rival_witness
