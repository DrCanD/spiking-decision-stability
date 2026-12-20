# D40 | Sensor-triggered classification

A forest fitted on 17 training participants set window boundaries in 19 HAPT sessions from 9 other participants. The detector sampled the continuous signal every 0.32 s. Each accepted change started a nonoverlapping 2.56 s window after the detection. All 592 complete windows were retained, including mistimed detections. Timing precision was 36.49% and recall was 84.05% against annotated activity starts. These are timing scores, independent of category agreement. A single incomplete tail was excluded.

The comparison pairs each carried decision with the same model and input after reset. Both layers carried changed 959 of 5,920 decisions (16.20%). The final layer alone changed 204 (3.45%). The final-layer certificate covered 2,748 decisions, including zero changes under final-only carry. For both layers carried, 58 of the same decisions changed. Changing the earlier layer can change the currents at the final layer and falls outside that certificate. The networks restart their filters at each window. The detector reads the continuous signal, while the networks see only accepted windows.

## Offline check

Run `python -B check.py` with NumPy installed. It validates the participant records and reconstructs all 27 estimates and intervals in `summary.csv`. No model or dataset is needed. The resampling unit is a participant with all sessions and model runs retained. Timing delay averages matched detections only. Stable windows contain a single activity over the entire window. Category sample purity counts samples whose annotated activity agrees with the triggering category. Classification accuracy is conditional on stable windows.

- `protocol.md` records the pre-outcome specification. The local timestamp is not an external registration.
- `detector.csv` has nine participant totals. Suppressed events fell within the refractory period. Initialized windows are the first accepted windows in each session.
- `policies.csv` has 90 participant-by-seed totals. Gains and losses are changes to and from a correct classification on stable windows. Values marked certified concern the fixed-current, final-layer family only.
- `summary.csv` gives pooled estimates, counts and 95% participant bootstrap intervals. The delay denominator converts samples to seconds at 50 Hz. Accuracy differences are in percentage points.

## Reproduction from source data

Use Python 3.12, NumPy 2.4.4, SciPy 1.16.0, scikit-learn 1.7.2 and PyTorch 2.7.1 on CPU. All scripts here work without the original native certificate libraries. For raw reproduction supply the UCI HAPT dataset (UCI identifier 341) as `inputs/HAPT_UCI341.zip` with the original RawData directory and the ten previously trained classifier checkpoints as `inputs/crisp_{seed}.pt`. The scripts check the archive and weight hashes. The original UCI HAR training normalization constants are included. The data and checkpoints are separate inputs.

```
python -B detect.py inputs work
python -B evaluate.py inputs work
```

Compare the resulting detector.csv and policies.csv with the supplied aggregate files. Keep work/detected_private.npz local. It contains derived input windows and is unnecessary for the offline check. Each input is presented in chronological order within its session. Labels are used to score the detector only after all test trigger times are fixed. A truncated-stream test checks causality. Independent repeated subtraction verifies every emitted counter bit.

The portable certificate enumerates each unit's binary trains using exact dyadic prefix sums and combines their worst pairwise margins with an integer rounding enclosure. All margins were resolved. The portable rerun produced the same aggregate counts as the original two-direction solver. All 17,760 reset, final-only and both-layer decisions matched the separate frozen-model evaluation in D41. A zero empirical violation count is a check on the implementation. The universal claim applies to the specified state family only.
