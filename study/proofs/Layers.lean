import Mathlib.Data.Real.Archimedean
import Mathlib.Algebra.Order.Floor.Ring
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
Closed interval propagation for a network with independently initialized counters.
The vector indexes neuron × prefix, so a signed affine map of counts can represent
any signed affine map of spikes by replacing z_t with n_t - n_{t-1}.
The time set for each output coordinate is its own prefix. Offsets can be
repeated across all prefixes of a neuron. Allowing more variation is sound.
-/
noncomputable section
namespace Layers
variable {I J : Type} [Fintype I]

def low (w l h : I → ℝ) (b : ℝ) : ℝ :=
  b + ∑ i, if 0 ≤ w i then w i * l i else w i * h i

def high (w l h : I → ℝ) (b : ℝ) : ℝ :=
  b + ∑ i, if 0 ≤ w i then w i * h i else w i * l i

def lin (w x : I → ℝ) (b : ℝ) : ℝ := b + ∑ i, w i * x i

theorem affine_box (w x l h : I → ℝ) (b : ℝ) (hx : ∀ i, l i ≤ x i ∧ x i ≤ h i) :
    low w l h b ≤ lin w x b ∧ lin w x b ≤ high w l h b := by
  constructor
  · apply add_le_add_left
    apply Finset.sum_le_sum
    intro i _
    split
    · exact mul_le_mul_of_nonneg_left (hx i).1 (by assumption)
    · exact mul_le_mul_of_nonpos_left (hx i).2 (le_of_not_ge (by assumption))
  · apply add_le_add_left
    apply Finset.sum_le_sum
    intro i _
    split
    · exact mul_le_mul_of_nonneg_left (hx i).2 (by assumption)
    · exact mul_le_mul_of_nonpos_left (hx i).1 (le_of_not_ge (by assumption))

theorem independent_count (l x h u : ℝ) (hlo : l ≤ x) (hhi : x ≤ h)
    (hu : u ∈ Set.Ico (0:ℝ) 1) :
    (↑⌊l⌋ : ℝ) ≤ ↑⌊x + u⌋ ∧ (↑⌊x + u⌋ : ℝ) ≤ ↑⌈h⌉ := by
  constructor
  · exact Int.cast_le.mpr (Int.floor_mono (by linarith only [hlo,hu.1]))
  · apply Int.cast_le.mpr
    apply Int.lt_add_one_iff.mp
    rw [Int.floor_lt, Int.cast_add, Int.cast_one]
    linarith only [hhi,hu.2,Int.le_ceil h]

structure Stage (I J : Type) where
  w : I → J → I → ℝ
  b : I → J → ℝ
  ticks : I → Finset J
  f : ℝ → ℝ
  mono : Monotone f

def next (A : Stage I J) (u x : I → ℝ) (i : I) : ℝ :=
  ↑⌊(∑ t ∈ A.ticks i, A.f (lin (A.w i t) x (A.b i t))) + u i⌋
def nextLow (A : Stage I J) (l h : I → ℝ) (i : I) : ℝ :=
  ↑⌊∑ t ∈ A.ticks i, A.f (low (A.w i t) l h (A.b i t))⌋
def nextHigh (A : Stage I J) (l h : I → ℝ) (i : I) : ℝ :=
  ↑⌈∑ t ∈ A.ticks i, A.f (high (A.w i t) l h (A.b i t))⌉

theorem one_stage (A : Stage I J) (u x l h : I → ℝ)
    (hu : ∀ i, u i ∈ Set.Ico (0:ℝ) 1) (hx : ∀ i, l i ≤ x i ∧ x i ≤ h i) (i : I) :
    nextLow A l h i ≤ next A u x i ∧ next A u x i ≤ nextHigh A l h i := by
  apply independent_count _ _ _ _ _ _ (hu i)
  · apply Finset.sum_le_sum
    intro t _
    exact A.mono (affine_box (A.w i t) x l h (A.b i t) hx).1
  · apply Finset.sum_le_sum
    intro t _
    exact A.mono (affine_box (A.w i t) x l h (A.b i t) hx).2

variable (A : ℕ → Stage I J) (u : ℕ → I → ℝ) (input : I → ℝ)
def trace : ℕ → I → ℝ
  | 0 => input
  | n + 1 => next (A n) (u n) (trace n)
def boxes : ℕ → (I → ℝ) × (I → ℝ)
  | 0 => (input,input)
  | n + 1 => (nextLow (A n) (boxes n).1 (boxes n).2,
              nextHigh (A n) (boxes n).1 (boxes n).2)

theorem any_depth (hu : ∀ n i, u n i ∈ Set.Ico (0:ℝ) 1) (n : ℕ) :
    ∀ i, (boxes A input n).1 i ≤ trace A u input n i ∧
      trace A u input n i ≤ (boxes A input n).2 i := by
  induction n with
  | zero => intro i; exact ⟨le_rfl,le_rfl⟩
  | succ n ih => exact one_stage (A n) (u n) _ _ _ (hu n) ih

theorem strict_margin (n : ℕ) (w : I → ℝ) (b : ℝ)
    (hu : ∀ k i, u k i ∈ Set.Ico (0:ℝ) 1)
    (cert : 0 < low w (boxes A input n).1 (boxes A input n).2 b) :
    0 < lin w (trace A u input n) b := by
  exact lt_of_lt_of_le cert (affine_box w _ _ _ b (any_depth A u input hu n)).1

theorem nested_witness {Ω : Type} (small large : Set Ω) (inc : small ⊆ large)
    (margin : Ω → ℝ) (wit : ∃ v ∈ small, margin v < 0) :
    ∃ v ∈ large, margin v < 0 := by
  obtain ⟨v,hv,hm⟩ := wit
  exact ⟨v,inc hv,hm⟩

theorem prefix_linear (T : ℕ) (k counts : ℕ → ℝ)
    (hk : k T = 0) (h0 : counts 0 = 0) :
    (∑ t ∈ Finset.range T, k t * (counts (t+1) - counts t)) =
      ∑ t ∈ Finset.range T, (k t - k (t+1)) * counts (t+1) := by
  have ht := Finset.sum_range_sub (fun t => k t * counts t) T
  calc
    _ = ∑ t ∈ Finset.range T, ((k t - k (t+1)) * counts (t+1) +
        (k (t+1) * counts (t+1) - k t * counts t)) := by
      apply Finset.sum_congr rfl
      intro i _
      ring
    _ = _ := by rw [Finset.sum_add_distrib, ht]; simp [hk,h0]

end Layers
#print axioms Layers.affine_box
#print axioms Layers.independent_count
#print axioms Layers.one_stage
#print axioms Layers.any_depth
#print axioms Layers.strict_margin
#print axioms Layers.nested_witness
#print axioms Layers.prefix_linear
