import Offset

/-!
Here k and u are fixed. The input p varies over [0,1]^T.
The signed endpoints need not be attained. An entire prescribed path
of prefix errors can be realized in the half-open interval (u - 1,u].
-/

noncomputable section
namespace CRISP

theorem offset_errors_achievable (u : ℝ) (e : ℕ → ℝ) (h0 : e 0 = 0)
    (inside : ∀ t, u - 1 < e t ∧ e t ≤ u) :
    (∀ t, errorRealizingInput e t ∈ Set.Icc (0 : ℝ) 1) ∧
    ∀ t, offsetError (errorRealizingInput e) u t = e t := by
  constructor
  · intro t
    obtain ⟨a,b⟩ := inside t
    obtain ⟨c,d⟩ := inside (t+1)
    rw [Set.mem_Icc, errorRealizingInput]
    split <;> constructor <;> linarith
  · have hcum : ∀ t, ∃ n : ℤ, cumulative (errorRealizingInput e) t + e t = (n : ℝ) := by
      intro t
      induction t with
      | zero => exact ⟨0, by simp [cumulative, h0]⟩
      | succ t ih =>
        obtain ⟨n, hn⟩ := ih
        rw [cumulative_succ, errorRealizingInput]
        split
        · refine ⟨n+1, ?_⟩
          rw [Int.cast_add, Int.cast_one]
          linarith
        · exact ⟨n, by linarith⟩
    intro t
    obtain ⟨n, hn⟩ := hcum t
    obtain ⟨a,b⟩ := inside t
    have hf : ⌊cumulative (errorRealizingInput e) t + u⌋ = n := by
      apply Int.floor_eq_iff.mpr
      constructor <;> linarith
    rw [offsetError, offsetCount, hf]
    linarith

def offsetAttainable (T : ℕ) (k : ℕ → ℝ) (u : ℝ) : Set ℝ :=
  {v | ∃ p : ℕ → ℝ, (∀ t < T, p t ∈ Set.Icc (0 : ℝ) 1) ∧ v = rowError T k p u}

def offsetMagnitudes (T : ℕ) (k : ℕ → ℝ) (u : ℝ) : Set ℝ :=
  {v | ∃ x ∈ offsetAttainable T k u, v = |x|}

/-- Both signs of r are allowed. The initial prefix error is always zero. -/
theorem offset_attainable_scaled (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0)
    {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) (r : ℝ) (hr : |r| < 1/2) :
    (u - 1/2) * k 0 + r * variation T k ∈ offsetAttainable T k u := by
  let e := fun t => if t = 0 then 0 else (u - 1/2) + signedProfile k r t
  have h0 : e 0 = 0 := if_pos rfl
  have inside : ∀ t, u - 1 < e t ∧ e t ≤ u := by
    intro t
    cases t with
    | zero => rw [h0]; exact ⟨by linarith only [hu.2],hu.1⟩
    | succ t =>
      obtain ⟨a,b⟩ := abs_lt.mp hr
      simp only [e, Nat.succ_ne_zero, if_false, signedProfile]
      split <;> constructor <;> linarith
  obtain ⟨hp, he⟩ := offset_errors_achievable u e h0 inside
  refine ⟨errorRealizingInput e, fun t _ => hp t, ?_⟩
  have val : rowError T k (errorRealizingInput e) u - (u - 1/2) * k 0 =
      r * variation T k := by
    rw [centered_row T k _ hu hk, variation, Finset.mul_sum]
    refine Finset.sum_congr rfl ?_
    intro t _
    rw [he (t+1)]
    simp only [e, Nat.succ_ne_zero, if_false, signedProfile, add_sub_cancel_left]
    split
    · rename_i h
      rw [abs_of_nonneg h, mul_comm]
    · rename_i h
      rw [abs_of_neg (lt_of_not_ge h)]
      ring
  linarith only [val]

theorem offset_attainable_abs_scaled (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0)
    {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) (r : ℝ) (hr : 0 ≤ r) (hr' : r < 1/2) :
    |u - 1/2| * |k 0| + r * variation T k ∈ offsetMagnitudes T k u := by
  rw [← abs_mul]
  have pos := mul_nonneg hr (variation_nonneg T k)
  by_cases h : 0 ≤ (u - 1/2) * k 0
  · refine ⟨_,offset_attainable_scaled T k hk hu r (by rwa [abs_of_nonneg hr]),?_⟩
    rw [abs_of_nonneg h, abs_of_nonneg (add_nonneg h pos)]
  · have neg := lt_of_not_ge h
    refine ⟨_,offset_attainable_scaled T k hk hu (-r) (by rwa [abs_neg, abs_of_nonneg hr]),?_⟩
    rw [abs_of_neg neg, neg_mul, abs_of_neg (by linarith only [neg,pos])]
    ring

/-- A common order argument, applicable also to a zero variation. -/
theorem half_limit_le (a V b : ℝ) (hV : 0 ≤ V)
    (hall : ∀ r : ℝ, 0 ≤ r → r < 1/2 → a + r * V ≤ b) :
    a + (1/2) * V ≤ b := by
  have h := hall 0 le_rfl (by norm_num)
  by_contra hn
  have vpos : 0 < V := by linarith
  have ht : (b-a) / V < 1/2 := (div_lt_iff₀ vpos).mpr (by linarith)
  obtain ⟨r, lo, hi⟩ := exists_between ht
  have hr : 0 ≤ r := le_trans (div_nonneg (by linarith) hV) lo.le
  linarith only [hall r hr hi, (div_lt_iff₀ vpos).mp lo]

theorem offset_signed_bounds (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0)
    {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    IsLUB (offsetAttainable T k u) ((u - 1/2) * k 0 + (1/2) * variation T k) ∧
    IsGLB (offsetAttainable T k u) ((u - 1/2) * k 0 - (1/2) * variation T k) := by
  refine ⟨⟨?_,?_⟩,⟨?_,?_⟩⟩
  · rintro _ ⟨p,_,rfl⟩
    linarith only [(abs_le.mp (centered_row_bound T k p hu hk)).2]
  · intro b hb
    apply half_limit_le _ _ _ (variation_nonneg T k)
    intro r hr hr'
    exact hb (offset_attainable_scaled T k hk hu r (by rwa [abs_of_nonneg hr]))
  · rintro _ ⟨p,_,rfl⟩
    linarith only [(abs_le.mp (centered_row_bound T k p hu hk)).1]
  · intro b hb
    have hh : -((u - 1/2) * k 0) + (1/2) * variation T k ≤ -b := by
      apply half_limit_le _ _ _ (variation_nonneg T k)
      intro r hr hr'
      have h := hb (offset_attainable_scaled T k hk hu (-r) (by rwa [abs_neg, abs_of_nonneg hr]))
      linarith only [h]
    linarith only [hh]

theorem offset_sharp_isLUB (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0)
    {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    IsLUB (offsetMagnitudes T k u) ((1/2) * variation T k + |u - 1/2| * |k 0|) := by
  constructor
  · rintro _ ⟨_,⟨p,_,rfl⟩,rfl⟩
    exact offset_weighted_bound T k p hu hk
  · intro b hb
    rw [add_comm]
    apply half_limit_le _ _ _ (variation_nonneg T k)
    intro r hr hr'
    exact hb (offset_attainable_abs_scaled T k hk hu r hr hr')

theorem sharp_offset_error (T : ℕ) (k : ℕ → ℝ) (hk : k T = 0)
    {u : ℝ} (hu : u ∈ Set.Ico (0 : ℝ) 1) :
    sSup (offsetMagnitudes T k u) = (1/2) * variation T k + |u - 1/2| * |k 0| :=
  (offset_sharp_isLUB T k hk hu).csSup_eq
    ⟨_, offset_attainable_abs_scaled T k hk hu 0 le_rfl (by norm_num)⟩

end CRISP
end

#print axioms CRISP.offset_errors_achievable
#print axioms CRISP.offset_attainable_scaled
#print axioms CRISP.offset_attainable_abs_scaled
#print axioms CRISP.half_limit_le
#print axioms CRISP.offset_signed_bounds
#print axioms CRISP.offset_sharp_isLUB
#print axioms CRISP.sharp_offset_error
