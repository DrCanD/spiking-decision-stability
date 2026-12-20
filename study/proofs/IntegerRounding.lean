import Std

/-!
Exact arithmetic for the 8-bit rounding rule and for two ways to sum
signed weights. The input lists are arbitrary and need no independence.
The final theorem concerns mathematical integers. It does not assert a
bound on the partial sums of any fixed-width hardware implementation.
-/

namespace IntegerRounding

def emit (r k : Nat) : Nat := if 256 ≤ r + k then 1 else 0
def residue (r k : Nat) : Nat := r + k - 256 * emit r k

theorem step (r k : Nat) (hr : r < 256) (hk : k < 256) :
    (emit r k = 0 ∨ emit r k = 1) ∧
    0 ≤ residue r k ∧ residue r k < 256 ∧
    256 * emit r k + residue r k = r + k := by
  unfold residue emit
  split <;> omega

def spikes (r : Nat) : List Nat → List Nat
  | [] => []
  | k :: ks => emit r k :: spikes (residue r k) ks

def finalResidue (r : Nat) : List Nat → Nat
  | [] => r
  | k :: ks => finalResidue (residue r k) ks

theorem prefixConsistency (ks : List Nat) (r t : Nat) :
    spikes r (ks.take t) = (spikes r ks).take t := by
  induction ks generalizing r t with
  | nil => simp [spikes]
  | cons k ks ih =>
    cases t with
    | zero => simp [spikes]
    | succ t => simp [spikes, ih]

theorem conserved (ks : List Nat) :
    ∀ r : Nat, r < 256 → (∀ k ∈ ks, k < 256) →
    (spikes r ks).length = ks.length ∧
    (∀ z ∈ spikes r ks, z = 0 ∨ z = 1) ∧
    finalResidue r ks < 256 ∧
    256 * (spikes r ks).sum + finalResidue r ks = r + ks.sum := by
  induction ks with
  | nil =>
    intro r hr _
    simp [spikes, finalResidue, hr]
  | cons k ks ih =>
    intro r hr bounded
    obtain ⟨hbit, _, hnext, hstep⟩ := step r k hr (bounded k (by simp))
    obtain ⟨hlen, hall, hfinal, hsum⟩ :=
      ih (residue r k) hnext (fun x hx => bounded x (List.mem_cons_of_mem k hx))
    refine ⟨by simp [spikes, hlen], ?_, hfinal, ?_⟩
    · intro z hz
      rw [spikes, List.mem_cons] at hz
      rcases hz with h | h
      · exact h.symm ▸ hbit
      · exact hall z h
    · rw [spikes, finalResidue, List.sum_cons, List.sum_cons]
      omega

def count (ks : List Nat) : Nat := (spikes 128 ks).sum
def remainder (ks : List Nat) : Nat := finalResidue 128 ks
def scaledError (ks : List Nat) : Int := 256 * (count ks : Int) - (ks.sum : Int)

theorem rounding (ks : List Nat) (bounded : ∀ k ∈ ks, k < 256) :
    (spikes 128 ks).length = ks.length ∧
    (∀ z ∈ spikes 128 ks, z = 0 ∨ z = 1) ∧
    0 ≤ remainder ks ∧ remainder ks < 256 ∧
    256 * count ks + remainder ks = 128 + ks.sum ∧
    -128 < scaledError ks ∧ scaledError ks ≤ 128 ∧
    count ks = (128 + ks.sum) / 256 := by
  obtain ⟨hlen, hbits, hres, heq⟩ := conserved ks 128 (by decide) bounded
  unfold scaledError count remainder
  refine ⟨hlen, hbits, Nat.zero_le _, hres, heq, ?_, ?_, ?_⟩ <;> omega

theorem everyPrefix (ks : List Nat) (bounded : ∀ k ∈ ks, k < 256) (t : Nat) :
    let xs := ks.take t
    (spikes 128 xs).length = xs.length ∧
    (∀ z ∈ spikes 128 xs, z = 0 ∨ z = 1) ∧
    0 ≤ remainder xs ∧ remainder xs < 256 ∧
    256 * count xs + remainder xs = 128 + xs.sum ∧
    -128 < scaledError xs ∧ scaledError xs ≤ 128 ∧
    count xs = (128 + xs.sum) / 256 := by
  exact rounding (ks.take t) (fun k hk => bounded k (List.mem_of_mem_take hk))

def dense (xs : List (Int × Bool)) : Int :=
  (xs.map (fun p => p.1 * (if p.2 then 1 else 0))).sum

def active (xs : List (Int × Bool)) : Int :=
  ((xs.filter (fun p => p.2)).map Prod.fst).sum

theorem dense_eq_active (xs : List (Int × Bool)) : dense xs = active xs := by
  unfold dense active
  induction xs with
  | nil => rfl
  | cons p xs ih =>
    rcases p with ⟨w, bit⟩
    cases bit <;> simp [ih]

end IntegerRounding

#print axioms IntegerRounding.step
#print axioms IntegerRounding.prefixConsistency
#print axioms IntegerRounding.conserved
#print axioms IntegerRounding.rounding
#print axioms IntegerRounding.everyPrefix
#print axioms IntegerRounding.dense_eq_active
