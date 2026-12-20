# Formal verification records

The sources use Lean 4.19.0. The toolchain and dependency revisions are pinned in `lean-toolchain` and `lakefile.toml`. Mathlib is pinned to commit `c44e0c8ee63ca166450922a373c7409c5d26b00b`. The earlier records were retained with their source hashes. The new finite counting lemma was compiled with Lean 4.19.0. LeaveOneOut.txt records its theorem dependencies.

| Sources | What the proof establishes |
|---|---|
| LeaveOneOut | For any fixed list, at most one omitted position can be its sole failure. The sampling argument in the text is separate. |
| IntegerRounding | Integer rounding recurrence. |
| Rounding, Sharp, Receivers, PathIntegral, Margin, Conditional | Prefix errors, weighted bounds and sufficient conditions for a fixed decision. |
| Offset, OffsetSharp, OffsetFamily, ZeroStart, CounterBudget | Independent initial offsets, attainable breakpoints, affine margin minima, zero start and minimum counter budgets. |
| Timing | Allowed initial offsets when each neuron's total is fixed. |
| Layers | Bounds and witness transfer for nested sets of layers. |
| SignedIF, SignedIFGrid | Single-spike subtractive reset with signed current, count order and the integer-grid reduction. |
| SignedLIF, HalfOpen | Signed leaky dynamics, feasible extrema, exact independent extrema of affine count margins, and class-index tie breaking. |

The base receipt `core.json` is an extract of the existing verification record for thirteen files. It contains 97 theorem dependency checks. The archive includes `SingleScan.lean` to preserve that record. Its blockwise forward and reverse identities are supporting material. The decision tests do not depend on those identities. The original log for the rounding extensions is in `rounding.txt`. The other six sources have per-module JSON receipts and text logs. For these logs, theorem lists reflect the declarations explicitly queried in the corresponding run. The standard dependencies are propositional extensionality, choice and quotient soundness. A SHA-256 inventory covers the released files.

## Local checking

Work in a disposable copy of this directory with Lean and Lake available. Install the pinned dependencies with `lake update` and fetch the usual Mathlib build cache with `lake exe cache get` if needed. On a POSIX shell, the following commands compile in dependency order. Lean is separate from the LaTeX build.

```sh
set -e
for mod in SingleScan IntegerRounding Rounding Sharp PathIntegral Margin Conditional Receivers Offset OffsetSharp OffsetFamily ZeroStart CounterBudget Timing Layers SignedIF SignedIFGrid SignedLIF HalfOpen LeaveOneOut
do
  lake env sh -c 'export LEAN_PATH=".:$LEAN_PATH"; lean -DwarningAsError=true -o "$1.olean" "$1.lean"' check "$mod"
done
```

## Scope

Each signed neuron receives the same current trajectory for all initial states being compared. The leak multiplier lies in [0,1]. The output weights in the count test are constant over time. `SignedLIF.lower_invariant` proves order for arbitrary initial width. The at-most-one count difference additionally requires width at most one. The raw voltage boxes use only the order result. `class_test` handles closed boxes, with a separate minimizing vector for each rival. `HalfOpen` constructs an admissible upper representative for [0,1), including the case where a leak multiplier is zero.

These real and integer statements do not verify floating-point kernels, training, sensor measurements or the reachability of every independently mixed coordinate vector. Comments in older files may refer to prior equation numbers. Identify a result by the Lean declaration name.
