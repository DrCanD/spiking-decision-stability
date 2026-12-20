# Source data

Each CSV has a header. Counts are unweighted unless a grouping rule is noted below. Percentages use the denominator on the same row. A difference of two percentages is in percentage points. Blank fields denote unavailable or inapplicable quantities. MF means the mean-field prediction. A preserved decision can still be wrong. Ground-truth correctness, observed changes and guarantees against all allowed states are separate outcomes.

Table 1 selects seed pooled and reference center in ssc_history_nested.csv. The row for 32 uses holdout_comparisons.csv, forward split, pooled budget, matched outcomes and targets as the unit. Read retained for matched and family. Every row includes reset. Use matched_preserved and center_union_certified. The column certified alone excludes the reset prefix for positive K. The [nested check](../paired_evidence/ssc_nested_check.csv) provides estimates with both conventions and the speaker intervals. The primary change in accuracy is based on unrounded counts. Figure 1 shows the gains and losses as percentages of all presentations.

## Speech models

| Files | Units and interpretation |
|---|---|
| `phase_summary.csv`, `phase_audit.csv`, `phase_speaker_intervals.csv` | Frozen binary64 MF reference, central rounding and arbitrary independent final-layer phases. Use the pooled all-record rows for the large networks. The pilot and speaker subsets overlap those rows. |
| `speech_cases.csv` | One row per network and recording. The 69,778 rows join the original family test and the fixed-count analysis on dataset, seed and recording ID. Labels and predictions are zero based. Speaker ranks are pseudonyms. `archive_*` denotes the archived single-precision forward pass. `mf` and `center` denote the double-precision pass. `robust_mf` tests all final phases against MF. `fixed_change_center` and `fixed_change_mf` use separate references. |
| `ssc_original.csv` | Original archived SSC decisions with 20,382 recordings per seed. The separate double-precision rows in `phase_summary.csv` use the same recordings. |
| `phase_grid*`, `phase_scores.csv`, `phase_witness.csv`, `d28_*` | SHD reference network, seed 71001. The minimum-counter study conditions on 180 MF–center agreements that were reversible. The 8-bit grid, continuous phase test and physical integer classifier have different numerical assumptions. |
| `timing_*` | Timing here means the placement of spikes under fixed per-neuron totals. The full cohort uses all 1,840 reference SHD, 6,792 large SHD and 61,146 large SSC predictions. `random_*` contains the random search controls. |
| `ssc_carry_*`, `shd_carry_*` | For each trained network, three shuffled orders and the same three orders grouped by speaker. `orders` gives the individual permutations. `pooled` counts presentations. `across_orders` counts a network–recording pair once if any order changes it. The grouped condition restarts at every speaker boundary. `later` excludes sequence starts. |
| `ssc_risk_*`, `shd_risk_*` | At equal selection budgets compare the MF family test (`v8_adverse`) with MF and center top-two score margins. The guarantee applies when only the last layer carries over. Under full carry this comparison measures empirical risk ranking. |
| `layers_*`, `selective_*`, `conditional*` | Additional layer, restart and margin diagnostics. These controls have their own cohorts. |

### Real predecessor states on SSC

Start with `ssc_history_nested.csv`. Rows use three frozen networks with one target per held-out speaker, 498 targets per network. K = 0 is the centered-prefix control. K = 1, 4, 16 and 64 use nested groups of independent validation recordings, one per speaker. The order is experimental pairing. The primary reference is the rounded decision at center. MF is a second reference.

`matched_preserved` means all six carried layers came from the same predecessor and the decision never changed. `certified` fixes each predecessor's joint first five layers and allows every independent last-layer phase in [0,1). `witness_without_raw_flip` counts additional reversals over that enlarged family. `center_union_certified` includes the centered prefix too. `matched` counts individual pairs. `by_case` contains the target outcomes. Intervals resample the 498 speakers with all three networks together. `work` lists potential early exits. `benchmark` contains measured timings on the locked smaller subset. The post-hoc risk comparison is exploratory. `device` compares the repeat on an A100 to the RTX 4070, including intermediate numerical discrepancies.

## Activity recognition

Use `hapt_usage.csv` and `hapt_contrasts.csv` for the primary comparison. `hapt_subjects.csv` and `hapt_usage_by_subject.csv` retain public pseudonymous subject indices. The primary stream advances by 128 samples per window across continuous HAPT sessions. The ten networks share the same nine held-out participants. The fully labelled six-activity set has 1,440 windows, hence 14,400 network–window pairs. The all-window comparison includes unscored and transition windows, 2,531 windows in total. `both`, `first` and `last` identify retained counters. `center` resets both. The equal-budget comparison is post hoc. Overlap and label-index conventions are sensitivity analyses.

The exploratory comparison in `hapt_equal_budget_posthoc.csv` gives both methods the same reset budget. In the pooled stable windows, resetting the first layer instead of the last improved accuracy by 3.77 percentage points. In `hapt_usage.csv`, the reference retains both layers, giving a different comparison.

## Image models

| Files | Population and reference |
|---|---|
| `mnist_summary.csv`, `mnist_ltb_*`, `mnist_robust_*` | Two MNIST conversions, 5,000 targets and 16 disjoint predecessors. Modes 1, 2 and 3 carry the last one, two and three hidden layers. Family m uses the matched raw state. Family h retains that early state with independent final phases in [0,1). A raw potential may lie outside the interval. These families need not be nested. `mnist_runtime.csv` is a separate 200-target CPU timing subset. |
| `cifar_pc_*`, `cifar_a100_*` | DeepEISNN VGG8. The independent [0,1) final-state test covers 10,000 images. Finite histories use two disjoint groups of 5,000 images. The primary reference is each implementation's own reset prediction. `tf` and `fp` denote enabled and disabled TF32 convolutions. The PC used the original model. The A100 used an independent implementation. |
| `cifar_*metrics.csv` | A full grid has 25 million pairs. `changed` counts pairs. `vulnerable` counts targets with at least one change. Three permutations yield 15,000 pairs. Raw, half, fractional remainder and clipping are separate policies. `cifar_example.json` contains the fixed cat–dog example and `cifar_timing.json` gives run-level costs with and without shared setup. |
| `box_*cases.csv`, `box_*audit.json`, `box_cross.json` | Unclipped coordinatewise min–max boxes over the same 5,000 raw predecessor states. A box reversal can combine coordinates from several images. The reset vector need not lie in the box. The FP32 guard is conditional on the documented arithmetic assumptions. |
| `box_groups_*` | Nested partitions using principal components or random assignment. Certified pairs and fully certified targets have different denominators. The 256-group timing is a follow-up comparison after seeing the partition results. `trials` includes a 200-target warm-up. Use the full 5,000-target runs for speed comparisons. `paired_times` distinguishes resident and setup-inclusive timings. |

## Decision replay on the KV260

`kv260_physical.json` and `kv260_physical_groups.csv` describe the acquired responses. The 46,929 transactions include repeated recordings and a smoke group. The 2,264-record center, free-count and fixed-count groups share the same SHD recordings. `kv260_five_acht.csv` contains all twenty signed integer scores for test index 5. Class 5 is “five” and class 18 is “acht”. The two layer totals are device outputs. Individual neuron counts and event displacements in `kv260_fixed_examples.csv` were reconstructed in software. `kv260_controls.json` and related enclosure files are offline checks.

`kv260_physical_changes.csv` lists the decisions that changed from the centered reference in each replay group. The `recording` column links the same input across groups. With unrestricted spike counts, the predicted class changed for 194 of the 2,264 recordings. These included all 118 recordings whose predictions changed with fixed counts.

The folder includes aggregate and selected per-case outputs. It contains no recordings, image pixels, names of participants, raw sensor streams or model weights. The SHA-256 inventory applies to the distributed files, including any normalized line endings.

## Reset location, timing and energy on the KV260

[Matched policy measurements](kv260_reset_policies.csv) contain one row per policy and recording group. The 28 groups hold the same 1,840 SHD recordings for each policy. The first 20 groups have 66 recordings each and the last eight have 65. The first recording in each group starts with both layers centered at 128. Codes 0, 2, 4 and 3 reset both layers, the first layer, the last layer and neither layer, respectively. Codes 2 and 4 each reset 256 of 512 counters. The four policies rotate through the four positions in the measurement order.

Read `correct` and `changed_vs_reset` from the single validation pass. The four columns from `first_last_disagreements` through `both_wrong_different` compare the two selective policies directly. Only the `reset_first` row of each group carries these counts. Summing them once gives 12 disagreements, with three correct only for the first-layer reset, three correct only for the last-layer reset and six wrong for both.

For timing and energy the board executed a separate 48-pass warm-up and a 256-pass active command for each policy. Each command starts from the center once. The policy also applies when the last recording of one pass is followed by the first recording of the next. Divide `cycles` by `clock_hz` to obtain the active time of the programmable logic in seconds. The host interval `active_ns` bounds the power integral. The input supply of the system-on-module is the measurement boundary. The values exclude input loading. Each active row represents many repeated presentations of its original recordings.

The average powers of the neighboring idle windows are interpolated at the midpoint of the active interval. `before_to_active_ns` and `active_to_after_ns` give gaps between adjacent interval edges. For gross energy, multiply `active_w` by `active_ns` and divide by 1,000 times `active_items` to obtain µJ per presentation. For net energy, subtract `idle_interpolated_w` from `active_w` first. A sensitivity check substitutes the arithmetic mean of `idle_before_w` and `idle_after_w`.

For the primary contrast subtract the value for code 4 from that for code 2 within each group. Weight group differences by `n_recordings`. For each of 10,000 bootstrap draws, sample 28 group indices with replacement using NumPy PCG64 seeded at 51003. Retain all four policies for each sampled index. Use the 2.5th and 97.5th percentiles of the weighted means. The sampling units are matched groups within one board session.

## Further checks

- trigger_summary.csv gives counts and intervals on automatically chosen windows. Accuracy uses only the 359 windows with a single activity throughout. The 592 windows used for changes include every complete trigger, whether it matched an onset or not.
- training_* tables give paired comparisons for centered or random starts after four additional epochs. The *_within.csv files compare each carried policy to its own reset reference. Two window rules use the same nine participants.
- holdout_* files cover the second half of an existing speech panel. Actual changes and admissible changes are separate outcomes. The exact table averages over subsets of a fixed set of speakers. See D42_holdout in the research archive for all decisions, code and the finite counting lemma.

## Histories and cumulative counts

The files starting with ssc_sequences_ report outcomes for archived orders (archive), new orders of three earlier commands (triples), and paired differences between reset policies in percentage points (contrasts). Each target is a recording paired with one network. Differences use the policy in the first column minus the second. The files starting with hapt_counts_ give unweighted session count summaries (summary), window decisions (classification) and participant intervals (cluster). The D48_sequences and D48_count folders of the analysis package contain the corresponding checks, protocols and inputs.

## Reset comparisons and connected speech

The prefix hapt_reset identifies D49_phone tables. At a given budget, early and late refer to which layer is cleared first. Earlier tables sometimes name the layer retained. Read the policy in its original convention. Rates of decision change use all 592 detected windows and all ten networks. Accuracy uses only the 359 windows with one activity. Count error uses 6,080 combinations of session, neuron and network. The sensitivity ranking used only four validation participants. The partial certificates and the comparison across unequal budgets were selected after inspection of the first analysis.

The prefix ssc_reset identifies the budget analysis on 498 command targets in three networks following three other commands. The command clips were separate recordings. The networks use the same histories as in ssc_sequences_triples.csv. The table averages matched permutations before combining counts. The fifth rule uses a validation phase and weight score here, whereas the phone test uses changes in class scores.

The prefix connected identifies D50_audio outputs from naturally spoken digit strings. In connected_summary.csv, D50 uses all ten frozen networks, D50_matched uses the first three, and D50b adapts those three to detected buffers using training speakers. Both digit experiments share recordings and detection times. A row for the detector scores its own predictions. A mean of several masks can yield a fractional numerator. No decision denominator counts a fractional input as a new observation. Each original utterance has one reference transcript and contributes to each network. Detection counts are separate from rates per decision and edits per reference symbol.

The phone and speech analyses in this section resample whole participants or speakers with paired predictions. Differences of rates are in percentage points. Reported values round after subtraction. This accounts for one unit in the last decimal in some contrasts calculated from rounded endpoints.
