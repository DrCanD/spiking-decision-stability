import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith

/-!
Soft-reset, one event at most per tick, threshold 1. Current increments may be
negative or exceed one. S (t+1) denotes the accumulated current after tick t.
No assumption of monotonicity in time is used to compare initial offsets.
-/
noncomputable section
namespace SignedIF

def step (x : ℝ) (n : ℕ) : ℕ := if (n : ℝ) + 1 ≤ x then n+1 else n

def count (S : ℕ → ℝ) (u : ℝ) : ℕ → ℕ
  | 0 => 0
  | t+1 => step (u + S (t+1)) (count S u t)

theorem step_mono {x y : ℝ} {n m : ℕ} (hxy : x ≤ y) (hn : n ≤ m) :
    step x n ≤ step y m := by
  rcases hn.eq_or_lt with e|h
  · subst m
    unfold step
    by_cases hx : (n:ℝ) + 1 ≤ x
    · rw [if_pos hx, if_pos (hx.trans hxy)]
    · rw [if_neg hx]
      split
      · exact Nat.le_succ _
      · exact le_rfl
  · have hL : step x n ≤ n+1 := by
      unfold step
      split
      · exact le_rfl
      · exact Nat.le_succ _
    have hR : m ≤ step y m := by
      unfold step
      split
      · exact Nat.le_succ _
      · exact le_rfl
    exact hL.trans ((Nat.succ_le_iff.mpr h).trans hR)

theorem step_shift (x : ℝ) (n : ℕ) : step (x+1) (n+1) = step x n + 1 := by
  unfold step
  simp only [Nat.cast_add, Nat.cast_one, add_le_add_iff_right]
  split <;> rfl

theorem count_mono (S : ℕ → ℝ) {u v : ℝ} (h : u ≤ v) (t : ℕ) :
    count S u t ≤ count S v t := by
  induction t with
  | zero => exact le_rfl
  | succ t ih =>
    rw [count, count]
    exact step_mono (add_le_add_right h _) ih

theorem count_spread (S : ℕ → ℝ) {u v : ℝ} (h : v-u ≤ 1) (t : ℕ) :
    count S v t ≤ count S u t + 1 := by
  induction t with
  | zero => exact Nat.zero_le _
  | succ t ih =>
    rw [count, count, ← step_shift]
    exact step_mono (by linarith only [h]) ih

theorem count_difference (S : ℕ → ℝ) {u v : ℝ} (hu : u ≤ v) (hv : v-u ≤ 1) (t : ℕ) :
    0 ≤ (count S v t : ℝ) - count S u t ∧ (count S v t : ℝ) - count S u t ≤ 1 := by
  have hm : (count S u t : ℝ) ≤ count S v t := by exact_mod_cast count_mono S hu t
  have hs : (count S v t : ℝ) ≤ count S u t + 1 := by exact_mod_cast count_spread S hv t
  constructor <;> linarith only [hm, hs]


/-- Real accumulated current up to but not including t. -/
def totalCurrent (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t+1 => totalCurrent x t + x t

/-- One unit is subtracted on an event, even for a very large signed input. -/
def membrane (x : ℕ → ℝ) (u : ℝ) : ℕ → ℝ
  | 0 => u
  | t+1 =>
      let v := membrane x u t + x t
      if 1 ≤ v then v - 1 else v

def spike (x : ℕ → ℝ) (u : ℝ) (t : ℕ) : ℕ :=
  if 1 ≤ membrane x u t + x t then 1 else 0

theorem membrane_balance (x : ℕ → ℝ) (u : ℝ) (t : ℕ) :
    membrane x u t = u + totalCurrent x t - (count (totalCurrent x) u t : ℝ) := by
  induction t with
  | zero => simp [membrane,totalCurrent,count]
  | succ t ih =>
    rw [membrane, count, totalCurrent, step]
    rw [ih]
    split_ifs <;> (try simp only [Nat.cast_add, Nat.cast_one]) <;> linarith

theorem spike_count (x : ℕ → ℝ) (u : ℝ) (t : ℕ) :
    ∑ k ∈ Finset.range t, spike x u k = count (totalCurrent x) u t := by
  induction t with
  | zero => simp [count]
  | succ t ih =>
    rw [Finset.sum_range_succ, ih, count, totalCurrent, step, spike, membrane_balance]
    split_ifs <;> first | rfl | exfalso; linarith

theorem endpoint_minimum (S : ℕ → ℝ) (k l u h : ℝ) (t : ℕ) (hl : l ≤ u) (hu : u ≤ h) :
    k * (count S (if 0 ≤ k then l else h) t : ℝ) ≤ k * (count S u t : ℝ) := by
  split
  · apply mul_le_mul_of_nonneg_left _ (by assumption)
    exact Nat.cast_le.mpr (count_mono S hl t)
  · apply mul_le_mul_of_nonpos_left _ (le_of_not_ge (by assumption))
    exact Nat.cast_le.mpr (count_mono S hu t)

theorem independent_minimum {I : Type} [Fintype I] (S : I → ℕ → ℝ)
    (k l u h : I → ℝ) (t : ℕ) (b : ℝ)
    (hbox : ∀ i, l i ≤ u i ∧ u i ≤ h i) :
    b + ∑ i, k i * (count (S i) (if 0 ≤ k i then l i else h i) t : ℝ) ≤
    b + ∑ i, k i * (count (S i) (u i) t : ℝ) := by
  apply add_le_add_left
  apply Finset.sum_le_sum
  intro i _
  exact endpoint_minimum _ _ _ _ _ t (hbox i).1 (hbox i).2

/-- A quantized current lies at or below an integer, or at least one grid step above it. -/
def gap (S : ℕ → ℝ) (δ : ℝ) : Prop :=
  ∀ t n : ℕ, S t ≤ n ∨ (n:ℝ) + δ ≤ S t

theorem grid_gap (S : ℕ → ℝ) (D : ℕ) (hD : 0 < D)
    (hs : ∀ t, ∃ a : ℤ, S t = (a:ℝ) / D) :
    gap S (1 / D) := by
  intro t n
  obtain ⟨a,ha⟩ := hs t
  have hd : (0:ℝ) < D := by exact_mod_cast hD
  rw [ha]
  rcases le_or_gt a ((n:ℤ) * D) with h|h
  · left
    apply (div_le_iff₀ hd).mpr
    exact_mod_cast h
  · right
    apply (le_div_iff₀ hd).mpr
    rw [add_mul, div_mul_cancel₀ _ hd.ne']
    have h' : (n:ℤ)*D + 1 ≤ a := h
    exact_mod_cast h'

theorem last_interval (S : ℕ → ℝ) {δ : ℝ} (hs : gap S δ) {u : ℝ}
    (hl : 1 - δ ≤ u) (hu : u < 1) (t : ℕ) :
    count S u t = count S (1-δ) t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    rw [count,count,ih]
    unfold step
    rcases hs (t+1) (count S (1-δ) t) with hm|hm
    · rw [if_neg (by linarith), if_neg (by linarith)]
    · rw [if_pos (by linarith), if_pos (by linarith)]

theorem half_open_minimum (S : ℕ → ℝ) {δ : ℝ} (hs : gap S δ)
    (hδ : 0 < δ) (h1 : δ ≤ 1) (k u : ℝ) (t : ℕ) (hu : 0 ≤ u) (hx : u < 1) :
    let pick := if 0 ≤ k then (0:ℝ) else 1-δ
    (0 ≤ pick ∧ pick < 1) ∧ k * (count S pick t : ℝ) ≤ k * (count S u t : ℝ) := by
  dsimp only
  constructor
  · split <;> constructor <;> linarith
  · rcases le_or_gt u (1 - δ) with hv|hv
    · exact endpoint_minimum S k _ u _ t hu hv
    · rw [last_interval S hs hv.le hx t]
      exact endpoint_minimum S k 0 (1-δ) (1-δ) t (by linarith) le_rfl


/-- One-sided maximum on [0,1) without a quantization hypothesis. -/
theorem attained_high (S : ℕ → ℝ) (t : ℕ) :
    ∃ h : ℝ, (0 ≤ h ∧ h < 1) ∧
      ∀ u : ℝ, 0 ≤ u → u < 1 → count S u t ≤ count S h t := by
  by_cases he : ∃ v : ℝ, 0 ≤ v ∧ v < 1 ∧ count S 0 t < count S v t
  · obtain ⟨v,hv,hv1,hcount⟩ := he
    refine ⟨v, ⟨hv,hv1⟩, ?_⟩
    intro u _ hu
    have h := count_spread S (u := 0) (v := u) (by linarith) t
    exact h.trans (Nat.succ_le_iff.mpr hcount)
  · refine ⟨0, ⟨le_rfl,zero_lt_one⟩, ?_⟩
    intro u hu hu1
    exact le_of_not_gt (fun h => he ⟨u,hu,hu1,h⟩)

/-- The time-independent readout coefficient may be pulled through the physical spike sum. -/
theorem constant_readout (x : ℕ → ℝ) (u k : ℝ) (t : ℕ) :
    ∑ i ∈ Finset.range t, k * (spike x u i : ℝ) =
    k * (count (totalCurrent x) u t : ℝ) := by
  rw [← Finset.mul_sum, ← spike_count, Nat.cast_sum]

#print axioms attained_high
#print axioms constant_readout
#print axioms membrane_balance
#print axioms spike_count
#print axioms endpoint_minimum
#print axioms independent_minimum
#print axioms grid_gap
#print axioms last_interval
#print axioms half_open_minimum

#print axioms count_mono
#print axioms count_spread
#print axioms count_difference
end SignedIF



