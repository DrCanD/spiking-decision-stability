import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
One spike per tick, threshold 1, subtractive reset. The two trajectories share their
signed external current and their (possibly time-varying) leak multiplier.
This is real arithmetic. No claim is made for rounded membrane updates.
-/
noncomputable section
namespace SignedLIF

structure State where
  v : ℝ
  n : ℕ

def emit (s : ℝ) : ℕ := if 1 ≤ s then 1 else 0

def advance (a x : ℝ) (p : State) : State :=
  let y := a * p.v + x
  ⟨y - (emit y : ℝ), p.n + emit y⟩

def path (a x : ℕ → ℝ) (u : ℝ) : ℕ → State
  | 0 => ⟨u,0⟩
  | t+1 => advance (a t) (x t) (path a x u t)

def count (a x : ℕ → ℝ) (u : ℝ) (t : ℕ) : ℕ := (path a x u t).n
def spike (a x : ℕ → ℝ) (u : ℝ) (t : ℕ) : ℕ :=
  emit (a t * (path a x u t).v + x t)

theorem spike_count (a x : ℕ → ℝ) (u : ℝ) (t : ℕ) :
    ∑ s ∈ Finset.range t, spike a x u s = count a x u t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [Finset.sum_range_succ, ih]
    rfl

def gap (p q : State) : ℝ := q.v - p.v + ((q.n : ℝ) - (p.n : ℝ))

theorem gap_step (p q : State) (a x : ℝ) :
    gap (advance a x p) (advance a x q) =
    a * gap p q + (1-a) * ((q.n : ℝ) - (p.n : ℝ)) := by
  simp only [advance, gap, Nat.cast_add]
  ring

lemma emission_mono {x y : ℝ} (h : x ≤ y) : emit x ≤ emit y := by
  unfold emit
  split_ifs <;> first | omega | linarith

lemma emission_bound (x : ℝ) : emit x ≤ 1 := by
  unfold emit
  split <;> omega

theorem lower_step {p q : State} {a : ℝ} (ha : 0 ≤ a) (hb : a ≤ 1)
    (x : ℝ) (hn : p.n ≤ q.n) (hg : 0 ≤ gap p q) :
    (advance a x p).n ≤ (advance a x q).n ∧
    0 ≤ gap (advance a x p) (advance a x q) := by
  constructor
  · change p.n + emit (a * p.v + x) ≤ q.n + emit (a * q.v + x)
    rcases hn.eq_or_lt with e|lt
    · have hv : p.v ≤ q.v := by
        unfold gap at hg
        rw [e] at hg
        linarith
      exact Nat.add_le_add hn (emission_mono (add_le_add_right (mul_le_mul_of_nonneg_left hv ha) _))
    · have := emission_bound (a * p.v + x)
      omega
  · rw [gap_step]
    have h : (p.n : ℝ) ≤ q.n := Nat.cast_le.mpr hn
    exact add_nonneg (mul_nonneg ha hg) (mul_nonneg (sub_nonneg.mpr hb) (sub_nonneg.mpr h))

theorem upper_step {p q : State} {a : ℝ} (ha : 0 ≤ a) (hb : a ≤ 1)
    (x : ℝ) (hn : q.n ≤ p.n+1) (hg : gap p q ≤ 1) :
    (advance a x q).n ≤ (advance a x p).n + 1 ∧
    gap (advance a x p) (advance a x q) ≤ 1 := by
  constructor
  · change q.n + emit (a * q.v + x) ≤ p.n + emit (a * p.v + x) + 1
    rcases hn.eq_or_lt with e|lt
    · have hv : q.v ≤ p.v := by
        unfold gap at hg
        rw [e, Nat.cast_add, Nat.cast_one] at hg
        linarith
      have h : emit (a * q.v + x) ≤ emit (a * p.v + x) :=
        emission_mono (add_le_add_right (mul_le_mul_of_nonneg_left hv ha) _)
      omega
    · have := emission_bound (a * q.v + x)
      omega
  · rw [gap_step]
    have h : (q.n : ℝ) ≤ (p.n : ℝ)+1 := by exact_mod_cast hn
    have h' : (q.n : ℝ) - (p.n : ℝ) ≤ 1 := by linarith
    linarith only [mul_le_mul_of_nonneg_left hg ha, mul_le_mul_of_nonneg_left h' (sub_nonneg.mpr hb)]

theorem lower_invariant (a x : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s ∧ a s ≤ 1)
    {u v : ℝ} (h : u ≤ v) (t : ℕ) :
    count a x u t ≤ count a x v t ∧ 0 ≤ gap (path a x u t) (path a x v t) := by
  induction t with
  | zero => simp [count, path, gap, h]
  | succ t ih => exact lower_step (ha t).1 (ha t).2 (x t) ih.1 ih.2

theorem upper_invariant (a x : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s ∧ a s ≤ 1)
    {u v : ℝ} (h : v-u ≤ 1) (t : ℕ) :
    count a x v t ≤ count a x u t + 1 ∧ gap (path a x u t) (path a x v t) ≤ 1 := by
  induction t with
  | zero => simp [count,path,gap,h]
  | succ t ih => exact upper_step (ha t).1 (ha t).2 (x t) ih.1 ih.2

theorem count_difference (a x : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s ∧ a s ≤ 1)
    {u v : ℝ} (hu : u ≤ v) (hv : v-u ≤ 1) (t : ℕ) :
    count a x v t = count a x u t ∨ count a x v t = count a x u t + 1 := by
  have hl := (lower_invariant a x ha hu t).1
  have hh := (upper_invariant a x ha hv t).1
  omega

theorem constant_readout (a x : ℕ → ℝ) (u k : ℝ) (t : ℕ) :
    ∑ s ∈ Finset.range t, k * (spike a x u s : ℝ) =
    k * (count a x u t : ℝ) := by
  rw [← Finset.mul_sum, ← spike_count, Nat.cast_sum]

/-- The maximum count on the half-open unit interval is attained, even for
arbitrary signed currents. The point attaining it need not be exactly one. -/
theorem attained_max (a x : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s ∧ a s ≤ 1) (t : ℕ) :
    ∃ h : ℝ, (0 ≤ h ∧ h < 1) ∧
      ∀ u : ℝ, 0 ≤ u → u < 1 → count a x u t ≤ count a x h t := by
  by_cases he : ∃ v : ℝ, 0 ≤ v ∧ v < 1 ∧ count a x 0 t < count a x v t
  · obtain ⟨v,hv,hv1,hcount⟩ := he
    refine ⟨v, ⟨hv,hv1⟩, ?_⟩
    intro u _ hu
    have hb := (upper_invariant a x ha (u := 0) (v := u) (by linarith) t).1
    exact hb.trans (Nat.succ_le_iff.mpr hcount)
  · refine ⟨0, ⟨le_rfl,zero_lt_one⟩, ?_⟩
    intro u hu hu1
    exact le_of_not_gt (fun h => he ⟨u,hu,hu1,h⟩)

section Decision
variable {I : Type} [Fintype I]
def box (l h u : I → ℝ) : Prop := ∀ i, l i ≤ u i ∧ u i ≤ h i
def pick (l h k : I → ℝ) (i : I) : ℝ := if 0 ≤ k i then l i else h i
def margin (a x : I → ℕ → ℝ) (t : ℕ) (k : I → ℝ) (b : ℝ) (u : I → ℝ) : ℝ :=
  b + ∑ i, k i * (count (a i) (x i) (u i) t : ℝ)

omit [Fintype I] in
theorem feasible (l h k : I → ℝ) (hl : ∀ i, l i ≤ h i) : box l h (pick l h k) := by
  intro i
  unfold pick
  split <;> simp [hl i]

theorem endpoint_min (a x : I → ℕ → ℝ) (ha : ∀ i s, 0 ≤ a i s ∧ a i s ≤ 1)
    (l h k u : I → ℝ) (t : ℕ) (b : ℝ) (hu : box l h u) :
    margin a x t k b (pick l h k) ≤ margin a x t k b u := by
  unfold margin
  apply add_le_add_left
  apply Finset.sum_le_sum
  intro i _
  unfold pick
  split
  · apply mul_le_mul_of_nonneg_left _ (by assumption)
    exact Nat.cast_le.mpr (lower_invariant (a i) (x i) (ha i) (hu i).1 t).1
  · apply mul_le_mul_of_nonpos_left _ (le_of_not_ge (by assumption))
    exact Nat.cast_le.mpr (lower_invariant (a i) (x i) (ha i) (hu i).2 t).1

/-- A candidate wins equality exactly when its class index is earlier than this rival. -/
def wins (priority : Prop) [Decidable priority] (m : ℝ) : Prop :=
  if priority then 0 ≤ m else 0 < m

theorem endpoint_iff (a x : I → ℕ → ℝ) (ha : ∀ i s, 0 ≤ a i s ∧ a i s ≤ 1)
    (l h k : I → ℝ) (t : ℕ) (b : ℝ) (hl : ∀ i, l i ≤ h i)
    (priority : Prop) [Decidable priority] :
    (∀ u, box l h u → wins priority (margin a x t k b u)) ↔
    wins priority (margin a x t k b (pick l h k)) := by
  constructor
  · intro hgood
    exact hgood _ (feasible l h k hl)
  · intro hg u hu
    have hm := endpoint_min a x ha l h k u t b hu
    unfold wins at *
    split_ifs at * <;> linarith

theorem witness (a x : I → ℕ → ℝ) (l h k : I → ℝ) (t : ℕ) (b : ℝ)
    (hl : ∀ i, l i ≤ h i) (priority : Prop) [Decidable priority]
    (bad : ¬ wins priority (margin a x t k b (pick l h k))) :
    ∃ u, box l h u ∧ ¬ wins priority (margin a x t k b u) :=
  ⟨pick l h k, feasible l h k hl, bad⟩

theorem class_test (a x : I → ℕ → ℝ) (ha : ∀ i s, 0 ≤ a i s ∧ a i s ≤ 1)
    (l h : I → ℝ) (t : ℕ) (hl : ∀ i, l i ≤ h i) (c : ℕ)
    (k : ℕ → I → ℝ) (b : ℕ → ℝ) (rivals : Finset ℕ) :
    (∀ u, box l h u → ∀ j ∈ rivals, wins (c < j) (margin a x t (k j) (b j) u)) ↔
    (∀ j ∈ rivals, wins (c < j) (margin a x t (k j) (b j) (pick l h (k j)))) := by
  constructor
  · intro hgood j hj
    exact hgood _ (feasible l h (k j) hl) j hj
  · intro hgood u hu j hj
    exact (endpoint_iff a x ha l h (k j) t (b j) hl (c < j)).mpr (hgood j hj) u hu
end Decision

#print axioms spike_count
#print axioms gap_step
#print axioms lower_invariant
#print axioms upper_invariant
#print axioms count_difference
#print axioms constant_readout
#print axioms attained_max
#print axioms endpoint_min
#print axioms endpoint_iff
#print axioms witness
#print axioms class_test
end SignedLIF

