# Decision tests and proof records

This index links Table 2 and the numbered equations in the manuscript to declarations in the proofs directory. It describes the archived Lean 4.19.0 checks. No new proof run is implied. See [the original records](proofs/README.md) for the pinned environment. The full qualified names and dependencies appear in [the declaration inventory](proof_dependencies.csv).

| Equation or application | File and declaration | Scope of the check |
| --- | --- | --- |
| 1. Minimum margin | OffsetFamily.lean, CRISP.independent_minimum, CRISP.offset_winner_iff and CRISP.offset_rival_witness | Fixed currents, independent remainders and a finite set of neurons. The code uses rowError = q(u) minus the sum of k times p. Add the constant terms to the starting margin. The witness makes the reference class lose. The specified rival need not beat every other class. |
| 2. Cumulative count | Offset.lean, CRISP.offset_binary and CRISP.offset_prefix | The offset is in [0,1). A probability belongs to [0,1]. Time indices in the source start at zero. |
| 3. Attained thresholds | OffsetFamily.lean, CRISP.threshold_jump_sum and CRISP.threshold_representative | A finite list of offsets suffices. The last weight beyond the observation window is zero. The numerical choice of a grid representative is separate. |
| 4. Minimum number of changes | CounterBudget.lean, CRISP.largest_counter_loss and CRISP.strict_reversal_iff | A largest loss set is given. This is a test of strict reversal, distinct from an empirical ranking of reset policies. |
| 5. Sharp error bound | OffsetSharp.lean, CRISP.sharp_offset_error | Fixed weights with a zero terminal extension and a supremum over probabilities. The sharp bound need not be attained. |
| 6 and 7. Voltage dynamics and count order | SignedLIF.lean, SignedLIF.gap_step, SignedLIF.lower_invariant and SignedLIF.count_difference | The currents and the retention multipliers are fixed. Each multiplier is in [0,1]. Count order holds at any width. The difference of at most one spike needs width at most one. |
| 1 applied to images | SignedLIF.lean, SignedLIF.constant_readout and SignedLIF.class_test. HalfOpen.lean, SignedLIF.high_max and SignedLIF.unit_class_test | Weights are constant across time. The tests treat closed boxes and the half open unit interval. Each rival can have a different minimizing vector. A smaller class index wins a tie. |
| 8. Several sets | Separate mathematical step using the tests above | A finite union takes the smallest of its separate minima. Each incoming signal requires a separate test. No assertion about which combinations an input can reach. |
| 9. Filter | Definition of the experimental model | No proof of the trained network or its implementation. The single scan proof file is retained for the integrity of the original receipt. |
| Preceding argument to 10 | LeaveOneOut.lean, ContextCheck.sum_miss_le_one | At most one omitted predecessor can be the sole failure. The symmetry step needs exchangeability. The sampling formula in equation 10 is a separate calculation. |
| 11. Spike times | Direct calculation in the manuscript | The four step inversion and the exhaustive sequence check are separate from the proof of count order. |
| Fixed counts in Fig. 3d | Timing.lean, Timing.fixed_family | Family of counter choices preserving the final count in the real model. The reconstructed event times come from an integer simulation. |
| Byte counter before 12 | IntegerRounding.lean, IntegerRounding.conserved and IntegerRounding.everyPrefix | Integer conservation and the cumulative count for byte inputs. |
| 12 and 13. Integer filter and rounding | Derivation and numerical verification | The two floors, coefficient rounding, device arithmetic and circuit execution are outside the Lean statements. |

There are 97 recorded declaration checks in proofs/core.json and 59 in the seven additional logs. Each row of proof_dependencies.csv lists the recorded answer to a dependency query. An empty dependency field means the declaration did not use any axioms. Across the archive only propext, Classical.choice and Quot.sound occur. These checks do not certify training, floating point libraries, devices, data provenance or the statistical sampling assumptions.
