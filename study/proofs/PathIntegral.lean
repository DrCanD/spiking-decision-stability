import Mathlib.Analysis.Calculus.ContDiff.Basic
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Comp
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
Equation (10) for a continuously differentiable scalar margin on a finite array.
The derivative, coordinate weights and path are defined from the margin and
the endpoints. The proof derives the line integral using the chain rule and
the fundamental theorem of calculus.
-/

noncomputable section
namespace PathIntegral

open MeasureTheory
variable {ι : Type*} [Fintype ι] [DecidableEq ι]

def line (p z : ι → ℝ) (s : ℝ) : ι → ℝ := p + s • (z - p)

def axis (i : ι) : ι → ℝ := Pi.single i 1

def component (F : (ι → ℝ) → ℝ) (p z : ι → ℝ) (i : ι) (s : ℝ) : ℝ :=
  fderiv ℝ F (line p z s) (axis i)

def weight (F : (ι → ℝ) → ℝ) (p z : ι → ℝ) (i : ι) : ℝ :=
  ∫ s in (0 : ℝ)..1, component F p z i s

/-- Decompose any linear derivative along the coordinate directions. -/
theorem coordinate_sum (D : (ι → ℝ) →L[ℝ] ℝ) (v : ι → ℝ) :
    D v = ∑ i, D (axis i) * v i := by
  have hv : (∑ i, v i • axis i) = v := by
    ext j
    simp [Finset.sum_apply, axis, Pi.single_apply]
  calc
    D v = D (∑ i, v i • axis i) := congrArg (fun u => D u) hv.symm
    _ = ∑ i, D (axis i) * v i := by
      rw [map_sum]
      exact Finset.sum_congr rfl fun i _ => by rw [map_smul, smul_eq_mul, mul_comm]

omit [DecidableEq ι] in
theorem line_derivative (p z : ι → ℝ) (s : ℝ) :
    HasDerivAt (line p z) (z - p) s := by
  simpa only [line, one_smul] using
    ((hasDerivAt_id' s).smul_const (z - p)).const_add p

theorem margin_derivative (F : (ι → ℝ) → ℝ) (hF : ContDiff ℝ 1 F)
    (p z : ι → ℝ) (s : ℝ) :
    HasDerivAt (F ∘ line p z) (∑ i, component F p z i s * (z i - p i)) s := by
  have h := (hF.differentiable le_rfl (line p z s)).hasFDerivAt.comp_hasDerivAt s
    (line_derivative p z s)
  rw [coordinate_sum] at h
  exact h

theorem continuous_component (F : (ι → ℝ) → ℝ) (hF : ContDiff ℝ 1 F)
    (p z : ι → ℝ) (i : ι) : Continuous (component F p z i) := by
  have path : Continuous (line p z) :=
    continuous_iff_continuousAt.mpr fun s => (line_derivative p z s).continuousAt
  exact ((hF.continuous_fderiv le_rfl).comp path).clm_apply continuous_const

/-- Apply the interval FTC, exchange the finite sum with the integral, and
factor each coordinate displacement out of its integral. -/
theorem margin_change (F : (ι → ℝ) → ℝ) (hF : ContDiff ℝ 1 F) (p z : ι → ℝ) :
    F z - F p = ∑ i, weight F p z i * (z i - p i) := by
  let g : ι → ℝ → ℝ := fun i s => component F p z i s * (z i - p i)
  have hg : ∀ i, Continuous (g i) :=
    fun i => (continuous_component F hF p z i).mul continuous_const
  have hs : Continuous (fun s => ∑ i, g i s) :=
    continuous_finset_sum _ (fun i _ => hg i)
  have hder : ∀ s ∈ Set.uIcc (0 : ℝ) 1, HasDerivAt (F ∘ line p z) (∑ i, g i s) s :=
    fun s _ => margin_derivative F hF p z s
  calc
    F z - F p = (F ∘ line p z) 1 - (F ∘ line p z) 0 := by
      simp [line]
    _ = ∫ s in (0 : ℝ)..1, ∑ i, g i s :=
      (intervalIntegral.integral_eq_sub_of_hasDerivAt hder
        (hs.intervalIntegrable 0 1)).symm
    _ = ∑ i, ∫ s in (0 : ℝ)..1, g i s :=
      intervalIntegral.integral_finset_sum fun i _ => (hg i).intervalIntegrable 0 1
    _ = ∑ i, weight F p z i * (z i - p i) := by
      refine Finset.sum_congr rfl fun i _ => ?_
      exact intervalIntegral.integral_mul_const (z i - p i) (component F p z i)

end PathIntegral

#print axioms PathIntegral.coordinate_sum
#print axioms PathIntegral.line_derivative
#print axioms PathIntegral.margin_derivative
#print axioms PathIntegral.continuous_component
#print axioms PathIntegral.margin_change
