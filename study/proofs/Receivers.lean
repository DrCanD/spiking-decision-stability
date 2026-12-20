import Sharp
import Mathlib.Tactic.IntervalCases

/-!
Two receivers in equation (9) and the eight-step example in Figure 1.
The sample labelled 1 in the figure has index 0 here. A state at prefix
length t already includes the first t samples.
-/

noncomputable section
namespace CRISP

/-- Sum the internal jumps of a nondecreasing row and then its last drop. -/
theorem monotone_row_variation (n : ℕ) (k : ℕ → ℝ)
    (hk : k (n+1) = 0) (hn : 0 ≤ k n) (hm : ∀ t < n, k t ≤ k (t+1)) :
    variation (n+1) k = k n - k 0 + k n := by
  have h : (∑ t ∈ Finset.range n, |k t - k (t+1)|) = k n - k 0 := by
    rw [← Finset.sum_range_sub k n]
    refine Finset.sum_congr rfl ?_
    intro t ht
    rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (hm t (Finset.mem_range.mp ht)))]
  rw [variation, Finset.sum_range_succ, h, hk, sub_zero, abs_of_nonneg hn]

def meanRow (T t : ℕ) : ℝ := if t < T then 1 / (T : ℝ) else 0

theorem mean_variation (T : ℕ) (hT : 0 < T) :
    variation T (meanRow T) = 1 / (T : ℝ) := by
  cases T with
  | zero => omega
  | succ n =>
    have h : ∀ t < n+1, meanRow (n+1) t = 1 / (↑(n+1 : ℕ) : ℝ) :=
      fun _ ht => if_pos ht
    have hn := h n (Nat.lt_succ_self n)
    have hpos : 0 ≤ meanRow (n+1) n := by
      rw [hn]
      exact div_nonneg zero_le_one (Nat.cast_nonneg _)
    have hm : ∀ t < n, meanRow (n+1) t ≤ meanRow (n+1) (t+1) := by
      intro t ht
      rw [h t (by omega), h (t+1) (by omega)]
    rw [monotone_row_variation n _ (by simp [meanRow]) hpos hm, hn, h 0 hT, sub_self, zero_add]

theorem mean_sharp_bound (T : ℕ) (hT : 0 < T) :
    sSup (attainableErrors T (meanRow T)) = 1 / (2 * (T : ℝ)) := by
  rw [sharp_weighted_error T _ (by simp [meanRow]), mean_variation T hT]
  ring

def terminalRow (T : ℕ) (d a : ℝ) (t : ℕ) : ℝ :=
  if t < T then d * a ^ (T - 1 - t) else 0

theorem terminal_variation (T : ℕ) (hT : 0 < T) (d a : ℝ)
    (hd : 0 < d) (ha : 0 < a) (ha1 : a < 1) :
    variation T (terminalRow T d a) = d - d * a ^ (T-1) + d := by
  cases T with
  | zero => omega
  | succ n =>
    have h : ∀ t < n+1, terminalRow (n+1) d a t = d * a ^ (n-t) :=
      fun _ ht => if_pos ht
    have hn : terminalRow (n+1) d a n = d := by
      rw [h n (Nat.lt_succ_self n), Nat.sub_self, pow_zero, mul_one]
    have hm : ∀ t < n, terminalRow (n+1) d a t ≤ terminalRow (n+1) d a (t+1) := by
      intro t ht
      rw [h t (by omega), h (t+1) (by omega), show n-t = n-(t+1)+1 by omega, pow_succ]
      exact mul_le_mul_of_nonneg_left
        (mul_le_of_le_one_right (pow_nonneg ha.le _) ha1.le) hd.le
    rw [monotone_row_variation n _ (by simp [terminalRow]) (by rw [hn]; exact hd.le) hm,
      hn, h 0 hT, Nat.sub_zero, Nat.add_sub_cancel]

theorem terminal_sharp_bound (T : ℕ) (hT : 0 < T) (d a : ℝ)
    (hd : 0 < d) (ha : 0 < a) (ha1 : a < 1) :
    sSup (attainableErrors T (terminalRow T d a)) = d * (1 - a ^ (T-1) / 2) := by
  rw [sharp_weighted_error T _ (by simp [terminalRow]), terminal_variation T hT d a hd ha ha1]
  ring

def sampleMean (T : ℕ) (x : ℕ → ℝ) : ℝ := (∑ t ∈ Finset.range T, x t) / (T : ℝ)

theorem mean_rounding_bound (T : ℕ) (hT : 0 < T) (p : ℕ → ℝ) :
    |sampleMean T (roundedSpike p) - sampleMean T p| ≤ 1 / (2 * (T : ℝ)) := by
  have hw := rounded_weighted_bound T (meanRow T) p (by simp [meanRow])
  have hid : (∑ t ∈ Finset.range T, meanRow T t * (roundedSpike p t - p t)) =
      sampleMean T (roundedSpike p) - sampleMean T p := by
    unfold sampleMean
    simp only [div_eq_mul_inv, Finset.sum_mul, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl ?_
    intro t ht
    rw [meanRow, if_pos (Finset.mem_range.mp ht)]
    ring
  rw [hid, mean_variation T hT, show (1/2 : ℝ) * (1 / (T : ℝ)) = 1 / (2 * (T : ℝ)) by ring] at hw
  exact hw

/-- The same original mean guarantees the same decision for an arithmetic
mean receiver, independently of the arrangement of the eight inputs. -/
theorem mean_eight_decision (p : ℕ → ℝ) (hm : sampleMean 8 p = 1/4) :
    sampleMean 8 p < 2/5 ∧ sampleMean 8 (roundedSpike p) < 2/5 := by
  have h := (abs_le.mp (mean_rounding_bound 8 (by decide) p)).2
  norm_num at h
  constructor <;> linarith

def halfReceiver (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t+1 => (1/2) * halfReceiver x t + x t

def quarterInput (_ : ℕ) : ℝ := 1/4

theorem quarter_count (t : ℕ) (n : ℤ)
    (h : (n : ℝ) ≤ (t : ℝ) / 4 + 1/2 ∧ (t : ℝ) / 4 + 1/2 < (n : ℝ) + 1) :
    roundedCount quarterInput t = (n : ℝ) := by
  have hc : cumulative quarterInput t = (t : ℝ) / 4 := by
    simp [cumulative, quarterInput, div_eq_mul_inv]
  rw [roundedCount, hc, Int.floor_eq_iff.mpr h]

/-- At mean one quarter the output spikes occur at steps two and six. -/
theorem quarter_spikes (t : ℕ) (ht : t < 8) :
    roundedSpike quarterInput t = if t = 1 ∨ t = 5 then 1 else 0 := by
  have c0 := quarter_count 0 0 (by norm_num)
  have c1 := quarter_count 1 0 (by norm_num)
  have c2 := quarter_count 2 1 (by norm_num)
  have c3 := quarter_count 3 1 (by norm_num)
  have c4 := quarter_count 4 1 (by norm_num)
  have c5 := quarter_count 5 1 (by norm_num)
  have c6 := quarter_count 6 2 (by norm_num)
  have c7 := quarter_count 7 2 (by norm_num)
  have c8 := quarter_count 8 2 (by norm_num)
  interval_cases t <;> norm_num [roundedSpike, c0, c1, c2, c3, c4, c5, c6, c7, c8]

/-- The two totals coincide, but the terminal states straddle the threshold. -/
theorem receiver_example :
    cumulative quarterInput 8 = 2 ∧
    (∑ t ∈ Finset.range 8, roundedSpike quarterInput t) = 2 ∧
    halfReceiver quarterInput 8 = 255/512 ∧
    halfReceiver (roundedSpike quarterInput) 8 = 17/64 ∧
    2/5 < halfReceiver quarterInput 8 ∧
    halfReceiver (roundedSpike quarterInput) 8 < 2/5 := by
  have hm : halfReceiver quarterInput 8 = 255/512 := by
    norm_num [halfReceiver, quarterInput]
  have hs : halfReceiver (roundedSpike quarterInput) 8 = 17/64 := by
    norm_num [halfReceiver, quarter_spikes 0 (by decide), quarter_spikes 1 (by decide),
      quarter_spikes 2 (by decide), quarter_spikes 3 (by decide), quarter_spikes 4 (by decide),
      quarter_spikes 5 (by decide), quarter_spikes 6 (by decide), quarter_spikes 7 (by decide)]
  refine ⟨?_, ?_, hm, hs, by rw [hm]; norm_num, by rw [hs]; norm_num⟩
  · norm_num [cumulative, quarterInput]
  · rw [roundedSpike_sum, quarter_count 8 2 (by norm_num)]
    norm_num

end CRISP
end

#print axioms CRISP.monotone_row_variation
#print axioms CRISP.mean_variation
#print axioms CRISP.mean_sharp_bound
#print axioms CRISP.terminal_variation
#print axioms CRISP.terminal_sharp_bound
#print axioms CRISP.mean_rounding_bound
#print axioms CRISP.mean_eight_decision
#print axioms CRISP.quarter_count
#print axioms CRISP.quarter_spikes
#print axioms CRISP.receiver_example
