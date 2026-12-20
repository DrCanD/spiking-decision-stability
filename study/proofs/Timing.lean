import OffsetFamily

/-!
One constant initial value per last-layer neuron. The admissible family
keeps each neuron's final event count equal to the count at one half.
This file imports hash-identical local copies of v8 definitions and lemmas.
-/
noncomputable section
namespace Timing
open CRISP

def keep (T : ℕ) (p : ℕ → ℝ) (u : ℝ) : Prop :=
  u ∈ Set.Ico (0 : ℝ) 1 ∧ offsetCount p u T = offsetCount p (1/2) T

def left (T : ℕ) (p : ℕ → ℝ) : ℝ :=
  max 0 (offsetCount p (1/2) T - cumulative p T)

def right (T : ℕ) (p : ℕ → ℝ) : ℝ :=
  min 1 (offsetCount p (1/2) T + 1 - cumulative p T)

theorem center_kept (T : ℕ) (p : ℕ → ℝ) : keep T p (1/2) := by
  exact ⟨by constructor <;> norm_num, rfl⟩

theorem keep_interval (T : ℕ) (p : ℕ → ℝ) (u : ℝ) :
    keep T p u ↔ u ∈ Set.Ico (left T p) (right T p) := by
  unfold keep left right offsetCount
  rw [Set.mem_Ico, Set.mem_Ico, Int.cast_inj, Int.floor_eq_iff, max_le_iff, lt_min_iff]
  constructor
  · rintro ⟨⟨ha,hb⟩,hc,hd⟩
    exact ⟨⟨ha,by linarith⟩,hb,by linarith⟩
  · rintro ⟨⟨ha,hb⟩,hc,hd⟩
    exact ⟨⟨ha,hc⟩,by linarith,by linarith⟩

theorem first_kept (T : ℕ) (p : ℕ → ℝ) : keep T p (left T p) := by
  have h := (keep_interval T p _).mp (center_kept T p)
  exact (keep_interval T p _).mpr ⟨le_rfl, lt_of_le_of_lt h.1 h.2⟩

theorem unchanged_total {T : ℕ} {p : ℕ → ℝ} {u : ℝ} (hu : keep T p u) :
    (∑ t ∈ Finset.range T, offsetSpike p u t) =
      ∑ t ∈ Finset.range T, offsetSpike p (1/2) t := by
  rw [offset_prefix p hu.1 T, offset_prefix p (center_kept T p).1 T, hu.2]

theorem constant_readout {T : ℕ} {p : ℕ → ℝ} {u : ℝ} (hu : keep T p u) (a : ℝ) :
    (∑ t ∈ Finset.range T, a * offsetSpike p u t) =
      ∑ t ∈ Finset.range T, a * offsetSpike p (1/2) t := by
  rw [← Finset.mul_sum, ← Finset.mul_sum, unchanged_total hu]

/-- The half-open interval includes its left end. Only thresholds strictly
inside that interval can be crossed. The other endpoint is the last
reachable cell, not the excluded upper endpoint. -/
def cuts (T : ℕ) (p : ℕ → ℝ) : Finset ℝ :=
  insert (left T p) ((offsetCandidates T p).filter (fun v =>
    left T p ≤ v ∧ v < right T p))

theorem cut_kept {T : ℕ} {p : ℕ → ℝ} {v : ℝ} (hv : v ∈ cuts T p) : keep T p v := by
  rcases Finset.mem_insert.mp hv with he | hs
  · rw [he]
    exact first_kept T p
  · exact (keep_interval T p v).mpr (Finset.mem_filter.mp hs).2

theorem last_cell (T : ℕ) (p : ℕ → ℝ) :
    ∃ v, keep T p v ∧ ∀ t < T,
      (offsetThreshold (cumulative p (t+1)) ≤ v ↔
        offsetThreshold (cumulative p (t+1)) < right T p) := by
  have hn : (cuts T p).Nonempty := ⟨_, Finset.mem_insert_self _ _⟩
  obtain ⟨v,hv,hmax⟩ := Finset.exists_max_image (cuts T p) (fun x => x) hn
  have hk := cut_kept hv
  have hi := (keep_interval T p v).mp hk
  refine ⟨v,hk,?_⟩
  intro t ht
  constructor
  · intro h
    exact lt_of_le_of_lt h hi.2
  · intro h
    by_cases small : offsetThreshold (cumulative p (t+1)) ≤ left T p
    · exact le_trans small hi.1
    have hlt := lt_of_not_ge small
    apply hmax
    refine Finset.mem_insert.mpr (Or.inr (Finset.mem_filter.mpr ⟨?_,hlt.le,h⟩))
    refine Finset.mem_insert.mpr (Or.inr (Finset.mem_filter.mpr ⟨?_,?_⟩))
    · exact Finset.mem_image.mpr ⟨t, Finset.mem_range.mpr ht, rfl⟩
    · exact lt_of_lt_of_le h (min_le_left _ _)

def exactMin (T : ℕ) (k p : ℕ → ℝ) : ℝ :=
  sInf {x | ∃ u, keep T p u ∧ x = rowError T k p u}

theorem constrained_minimum (T : ℕ) (k p : ℕ → ℝ) :
    ∃ v ∈ cuts T p, rowError T k p v = exactMin T k p ∧
      ∀ u, keep T p u → exactMin T k p ≤ rowError T k p u := by
  have hn : (cuts T p).Nonempty := ⟨_, Finset.mem_insert_self _ _⟩
  obtain ⟨v,hv,hmin⟩ := Finset.exists_min_image (cuts T p) (rowError T k p) hn
  have hall : ∀ u, keep T p u → rowError T k p v ≤ rowError T k p u := by
    intro u hu
    obtain ⟨w,hw,_,spikes,eq⟩ := threshold_representative T p hu.1
    have hw' := candidate_valid T p hw
    have hkeep : keep T p w := by
      refine ⟨hw',?_⟩
      rw [← hu.2, ← offset_prefix p hw' T, ← offset_prefix p hu.1 T]
      exact Finset.sum_congr rfl fun t ht => (spikes t (Finset.mem_range.mp ht)).symm
    rw [eq k]
    exact hmin w (Finset.mem_insert.mpr (Or.inr (Finset.mem_filter.mpr
      ⟨hw,(keep_interval T p w).mp hkeep⟩)))
  have least : IsLeast {x | ∃ u, keep T p u ∧ x = rowError T k p u}
      (rowError T k p v) := by
    refine ⟨⟨v,cut_kept hv,rfl⟩,?_⟩
    rintro _ ⟨u,hu,rfl⟩
    exact hall u hu
  refine ⟨v,hv,least.csInf_eq.symm,?_⟩
  rw [exactMin, least.csInf_eq]
  exact hall

def relaxed (T : ℕ) (k p : ℕ → ℝ) : ℝ :=
  rowError T k p (left T p) +
    ∑ t ∈ Finset.range T, if left T p < offsetThreshold (cumulative p (t+1)) ∧
      offsetThreshold (cumulative p (t+1)) < right T p then min (k t - k (t+1)) 0 else 0

theorem relaxation (T : ℕ) (k p : ℕ → ℝ) (hk : k T = 0)
    {u : ℝ} (hu : keep T p u) : relaxed T k p ≤ rowError T k p u := by
  have hint := (keep_interval T p u).mp hu
  rw [relaxed,threshold_jump_sum T k p hk (first_kept T p).1,
    threshold_jump_sum T k p hk hu.1,add_assoc,← Finset.sum_add_distrib]
  apply add_le_add le_rfl
  apply Finset.sum_le_sum
  intro t _
  let θ := offsetThreshold (cumulative p (t+1))
  by_cases h : θ ≤ left T p
  · have h' := le_trans h hint.1
    rw [if_pos h, if_neg (fun hs => not_lt_of_ge h hs.1), if_pos h', add_zero]
  · have h' := lt_of_not_ge h
    rw [if_neg h,zero_add]
    by_cases hu' : θ ≤ u
    · rw [if_pos hu', if_pos ⟨h',lt_of_le_of_lt hu' hint.2⟩]
      exact min_le_left _ _
    · rw [if_neg hu']
      split
      · exact min_le_right _ _
      · exact le_rfl

theorem two_sided (T : ℕ) (k p : ℕ → ℝ) (hk : k T = 0) {v : ℝ}
    (hv : keep T p v) :
    relaxed T k p ≤ exactMin T k p ∧
    exactMin T k p ≤ min (rowError T k p (left T p)) (rowError T k p v) := by
  obtain ⟨u,hu,eq,low⟩ := constrained_minimum T k p
  exact ⟨le_trans (relaxation T k p hk (cut_kept hu)) eq.le,
    le_min (low _ (first_kept T p)) (low _ hv)⟩

variable {ι : Type} [Fintype ι]

theorem fixed_family (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) :
    (∃ u, (∀ i, keep T (p i) (u i)) ∧
      offsetMargin T M k p u = M + ∑ i, exactMin T (k i) (p i)) ∧
    (∀ u, (∀ i, keep T (p i) (u i)) →
      M + ∑ i, exactMin T (k i) (p i) ≤ offsetMargin T M k p u) := by
  let rows := fun i => constrained_minimum T (k i) (p i)
  let v := fun i => Classical.choose (rows i)
  have spec := fun i => Classical.choose_spec (rows i)
  constructor
  · refine ⟨v, fun i => cut_kept (spec i).1, ?_⟩
    unfold offsetMargin
    exact congrArg (M + ·) (Finset.sum_congr rfl fun i _ => (spec i).2.1)
  · intro u hu
    unfold offsetMargin
    exact add_le_add le_rfl (Finset.sum_le_sum fun i _ => (spec i).2.2 (u i) (hu i))

theorem family_bounds (T : ℕ) (M : ℝ) (k p : ι → ℕ → ℝ) (hk : ∀ i, k i T = 0)
    {v : ι → ℝ} (hv : ∀ i, keep T (p i) (v i)) :
    (M + ∑ i, relaxed T (k i) (p i)) ≤ M + ∑ i, exactMin T (k i) (p i) ∧
    (M + ∑ i, exactMin T (k i) (p i)) ≤ M + ∑ i,
      min (rowError T (k i) (p i) (left T (p i))) (rowError T (k i) (p i) (v i)) := by
  have h := fun i => two_sided T (k i) (p i) (hk i) (hv i)
  exact ⟨add_le_add le_rfl (Finset.sum_le_sum fun i _ => (h i).1),
    add_le_add le_rfl (Finset.sum_le_sum fun i _ => (h i).2)⟩

end Timing
end

#print axioms Timing.center_kept
#print axioms Timing.keep_interval
#print axioms Timing.first_kept
#print axioms Timing.unchanged_total
#print axioms Timing.constant_readout
#print axioms Timing.cut_kept
#print axioms Timing.last_cell
#print axioms Timing.constrained_minimum
#print axioms Timing.relaxation
#print axioms Timing.two_sided
#print axioms Timing.fixed_family
#print axioms Timing.family_bounds
