import SignedLIF
/-!
Constructive high endpoint for the half-open interval. The limit from below
retains the derivative of the membrane with respect to the initial condition.
Once this derivative is zero, equality must again trigger a spike.
-/
noncomputable section
namespace SignedLIF

structure Limit where
  v : ℝ
  n : ℕ
  gain : ℝ

def atDistance (s : Limit) (d : ℝ) : State := ⟨s.v - d * s.gain,s.n⟩

def leftSpike (y g : ℝ) : ℕ :=
  if g = 0 then emit y else if 1 < y then 1 else 0

def width (y g : ℝ) : ℝ :=
  if 0 < g ∧ 1 < y then (y-1)/g else 1

theorem width_pos (y g : ℝ) : 0 < width y g := by
  unfold width
  split
  · rename_i h
    exact div_pos (sub_pos.mpr h.2) h.1
  · exact zero_lt_one

theorem leftSpike_exact (y g d : ℝ) (hg : 0 ≤ g) (hd : 0 < d) (hw : d ≤ width y g) :
    emit (y - d * g) = leftSpike y g := by
  unfold leftSpike
  by_cases h : g = 0
  · simp [h]
  rw [if_neg h]
  have gp : 0 < g := lt_of_le_of_ne hg (Ne.symm h)
  by_cases y1 : 1 < y
  · rw [width, if_pos ⟨gp,y1⟩] at hw
    have hm : d * g ≤ y - 1 := (le_div_iff₀ gp).mp hw
    rw [if_pos y1, emit, if_pos (by linarith)]
  · have hp := mul_pos hd gp
    rw [if_neg y1, emit, if_neg (by linarith)]

def limitStep (a x : ℝ) (s : Limit) : Limit :=
  let y := a * s.v + x
  let g := a * s.gain
  let z := leftSpike y g
  ⟨y - (z : ℝ), s.n + z, g⟩

theorem limitStep_exact (s : Limit) (a x d : ℝ) (hg : 0 ≤ a * s.gain)
    (hd : 0 < d) (hw : d ≤ width (a * s.v + x) (a * s.gain)) :
    advance a x (atDistance s d) = atDistance (limitStep a x s) d := by
  simp only [advance, atDistance, limitStep]
  rw [show a * (s.v - d * s.gain) + x = a * s.v + x - d * (a * s.gain) by ring]
  rw [leftSpike_exact _ _ _ hg hd hw]
  congr 1
  ring

def rightLimit (a x : ℕ → ℝ) : ℕ → Limit
  | 0 => ⟨1,0,1⟩
  | t+1 => limitStep (a t) (x t) (rightLimit a x t)

def radius (a x : ℕ → ℝ) : ℕ → ℝ
  | 0 => 1
  | t+1 =>
    let s := rightLimit a x t
    min (radius a x t) (width (a t * s.v + x t) (a t * s.gain))

theorem gain_nonneg (a x : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s ∧ a s ≤ 1) (t : ℕ) :
    0 ≤ (rightLimit a x t).gain := by
  induction t with
  | zero => exact zero_le_one
  | succ t ih => exact mul_nonneg (ha t).1 ih

theorem radius_valid (a x : ℕ → ℝ) (t : ℕ) : 0 < radius a x t ∧ radius a x t ≤ 1 := by
  induction t with
  | zero => exact ⟨zero_lt_one,le_rfl⟩
  | succ t ih =>
    rw [radius]
    exact ⟨lt_min ih.1 (width_pos _ _), (min_le_left _ _).trans ih.2⟩

theorem limit_exact (a x : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s ∧ a s ≤ 1)
    (t : ℕ) (d : ℝ) (hd : 0 < d) (h : d ≤ radius a x t) :
    path a x (1-d) t = atDistance (rightLimit a x t) d := by
  induction t with
  | zero => simp [path,atDistance,rightLimit]
  | succ t ih =>
    rw [radius] at h
    have hh := le_min_iff.mp h
    rw [path, rightLimit, ih hh.1]
    exact limitStep_exact _ _ _ _ (mul_nonneg (ha t).1 (gain_nonneg a x ha t)) hd hh.2

def high (a x : ℕ → ℝ) (t : ℕ) : ℝ := 1 - radius a x t

theorem high_feasible (a x : ℕ → ℝ) (t : ℕ) : 0 ≤ high a x t ∧ high a x t < 1 := by
  unfold high
  have h := radius_valid a x t
  constructor <;> linarith

theorem high_max (a x : ℕ → ℝ) (ha : ∀ s, 0 ≤ a s ∧ a s ≤ 1)
    (t : ℕ) (u : ℝ) (hu : u < 1) : count a x u t ≤ count a x (high a x t) t := by
  rcases le_or_gt u (high a x t) with h|h
  · exact (lower_invariant a x ha h t).1
  · unfold high at *
    have h₁ := limit_exact a x ha t (1-u) (by linarith) (by linarith)
    rw [show 1 - (1 - u) = u by ring] at h₁
    have h₂ := limit_exact a x ha t (radius a x t) (radius_valid a x t).1 le_rfl
    unfold count
    rw [h₁,h₂]
    exact le_rfl

section Decision
variable {I : Type} [Fintype I]
def inUnit (u : I → ℝ) : Prop := ∀ i, 0 ≤ u i ∧ u i < 1
def selectUnit (a x : I → ℕ → ℝ) (k : I → ℝ) (t : ℕ) (i : I) : ℝ :=
  if 0 ≤ k i then 0 else high (a i) (x i) t

omit [Fintype I] in
theorem select_feasible (a x : I → ℕ → ℝ) (k : I → ℝ) (t : ℕ) :
    inUnit (selectUnit a x k t) := by
  intro i
  unfold selectUnit
  split
  · exact ⟨le_rfl,zero_lt_one⟩
  · exact high_feasible _ _ _

theorem unit_min (a x : I → ℕ → ℝ) (ha : ∀ i s, 0 ≤ a i s ∧ a i s ≤ 1)
    (k u : I → ℝ) (t : ℕ) (b : ℝ) (hu : inUnit u) :
    margin a x t k b (selectUnit a x k t) ≤ margin a x t k b u := by
  unfold margin
  apply add_le_add_left
  apply Finset.sum_le_sum
  intro i _
  unfold selectUnit
  split
  · apply mul_le_mul_of_nonneg_left _ (by assumption)
    exact Nat.cast_le.mpr (lower_invariant (a i) (x i) (ha i) (hu i).1 t).1
  · apply mul_le_mul_of_nonpos_left _ (le_of_not_ge (by assumption))
    exact Nat.cast_le.mpr (high_max (a i) (x i) (ha i) t (u i) (hu i).2)

theorem unit_class_test (a x : I → ℕ → ℝ) (ha : ∀ i s, 0 ≤ a i s ∧ a i s ≤ 1)
    (t c : ℕ) (k : ℕ → I → ℝ) (b : ℕ → ℝ) (rivals : Finset ℕ) :
    (∀ u, inUnit u → ∀ j ∈ rivals, wins (c < j) (margin a x t (k j) (b j) u)) ↔
    (∀ j ∈ rivals, wins (c < j) (margin a x t (k j) (b j) (selectUnit a x (k j) t))) := by
  constructor
  · intro hgood j hj
    exact hgood _ (select_feasible a x (k j) t) j hj
  · intro hgood u hu j hj
    have hv := hgood j hj
    have hl := unit_min a x ha (k j) u t (b j) hu
    unfold wins at hv ⊢
    split_ifs at * <;> linarith

end Decision
#print axioms leftSpike_exact
#print axioms limitStep_exact
#print axioms radius_valid
#print axioms limit_exact
#print axioms high_max
#print axioms select_feasible
#print axioms unit_min
#print axioms unit_class_test
end SignedLIF

