# D49 phone | Where to reset counters

A budget of 32 counters can restart either of two complete layers. On the 592 triggered HAPT windows in ten frozen networks, restarting the first layer changed 204 of 5,920 decisions relative to full reset. Restarting the last layer changed 952. Stable-window accuracy was 81.48% and 76.71%, respectively. These whole-layer results were already known from D48. They serve as checks on the new comparison across budgets.

## Matched comparisons

The primary contrast averages each policy's rates at 16, 32 and 48 resets. On triggered windows, first-layer priority reduced disagreement by 5.61 percentage points compared with random placement across the network (95% participant interval 4.83 to 6.50). Accuracy rose by 1.85 points (1.40 to 2.32) on the 359 stable windows in ten networks. The average absolute first-layer count error increased by 0.452 events (0.400 to 0.512). All nine participants showed each direction. The count target is the probability sum for one neuron in one network over a recorded session. No energy or device measurement enters these comparisons.

The sensitivity order uses 1,212 unlabeled windows in eight sessions from four validation participants. They were disjoint from the nine test and 17 training participants. Carrying a single counter at a time ranks neurons by how much it changes centered output scores on the validation stream. All ten orders ranked the 32 first-layer counters ahead of the 32 last-layer counters. At 16 resets, sensitivity reduced disagreement by 5.64 points versus a random set of 16 first-layer counters (4.48 to 6.92). At 32 the two masks coincide. Only the test labels on stable windows are used to score accuracy.

| Triggered windows | Resets | Changes | Stable accuracy | Mean absolute count error |
| --- | ---: | ---: | ---: | ---: |
| Carry all | 0 | 16.20% | 76.43% | 0.251 |
| Sensitivity | 16 | 6.35% | 80.89% | 0.904 |
| First layer | 32 | 3.45% | 81.48% | 1.580 |
| Last layer | 32 | 16.08% | 76.71% | 0.251 |
| Random | 48 | 8.52% | 80.06% | 1.241 |
| Sensitivity | 48 | 2.06% | 81.81% | 1.580 |
| Reset all | 64 | 0.00% | 82.09% | 1.580 |

These streams reuse the same nine participants and 19 sessions. Fixed nonoverlapping windows are a second view of the same recordings. The estimates pool the actual denominators over participants after averaging the 12 matched masks within each participant and network. Endpoints and the deterministic sensitivity order need only one mask per network. Standard errors are not calculated over individual masks, networks or windows. The paired 95% percentile intervals resample nine entire people 20,000 times. They condition on the detector, trained networks, calibration and sampled masks.

## Secondary analyses selected after results

The 16 sensitivity versus 48 global random comparison was chosen after seeing the table. On triggered windows all nine participants had fewer changes and smaller count error under the 16 selected resets. The pooled differences were −2.17 percentage points (−2.96 to −1.39) and −0.337 events (−0.395 to −0.290). The accuracy difference was +0.84 points (0.21 to 1.46), with six people higher, one tied and two lower. The relative reduction at 32 first-layer versus 32 last-layer resets was 78.57% (76.08 to 80.96).

A separate follow-up holds first-layer input to the last layer fixed by resetting the entire first layer. For each last-layer neuron the certificate uses either its fixed contribution at 0.5 or the minimum pairwise contribution over all possible counter values. Free counters vary independently. The exact dyadic train enumeration and the integer enclosure follow D40. No margin was unresolved. With all 32 last-layer counters free, 2,748 of 5,920 decisions were certified. At 48 resets, fixing 16 additional last-layer counters raised coverage to 70.48% for random placement within that layer and 74.34% for sensitivity. The paired difference was +3.86 points (3.21 to 4.50). With every counter fixed there is just one admissible state. Every observed change was outside the respective certified set. A free first-layer counter would invalidate this analysis by altering the incoming signals. In particular the certificate gives no guarantee for the 16 sensitivity or 48 global random comparison.

## Rebuild from included aggregate data

Run from this folder with Python 3.12 and NumPy. No sensors, weights or training records are bundled. Keep Python assertions enabled.

    python -B check.py
    python -B check_secondary.py
    python -B plotdata.py fig4.csv

The first two commands verify all aggregate inputs and reproduce the tables and intervals. The third writes the 23 source rows for the current figure, including descriptive participant intervals. The earlier D40 and D41 figure input is preserved separately in previous_figure4_D40_D41.csv. The current MATLAB figure reads only fig4.csv.

- protocol.md gives the locally frozen design and known D48 results. followup.md and secondary_protocol.md identify later comparisons. None of these analyses had an external registration.
- calibration.csv gives the 64 scores and ranks per network. Counter indices start at zero. design.py reconstructs the matched nested masks and common endpoints.
- The two *_paired.csv files have one coded participant, seed, policy, reset count and replicate per row. No raw data, source participant identifiers or per-window predictions are present. The reset column counts all reset counters and first_reset counts those in the first layer. In the earlier D48 names, first and last indicate **carry**. Here early and late specify **reset priority**. The uniform policy allocates half the resets to each layer. Shared means the common endpoint.
- subjects.csv averages masks and pools ten networks for each participant and policy. summary.csv pools the participants. first_reset is a mean mask size for the first layer. Other counts can be fractional after mask averaging. Sessions are network-session pairs, and tuples are 32 times that total. Gains and losses count stable transitions to and from correct relative to full reset. Count error sums retain all neurons.
- contrasts.csv reports left minus right. The mean row averages the three interior budgets. relative.csv instead uses the reduction in changes divided by changes with late priority. Direction counts refer to participants, with negative, tied and positive defined by the sign of the reported statistic.
- certificates.csv and certificate_subjects.csv hold aggregate certification records. coverage.csv and secondary_contrasts.csv report the supplemental results. The shared 32-reset certificate refers only to the common first-layer-reset mask of early and sensitivity. Coverage is a percentage of all presentations.
- *_checks.csv records all 12,160 D48 count comparisons, all participant-by-network reference conditions and 93,690 per-window D41 frozen predictions. The second implementation also compared 31,979,520 spike bits at the first random 32-counter mask per network across both views.

## Full CPU reproduction with local inputs

Tested with Python 3.12, NumPy 2.4.4, SciPy 1.16.0 and PyTorch 2.7.1. Substitute local paths for uppercase arguments. Use a fresh output folder called work. No fitting is performed.

    python -B calibrate.py WEIGHTS SPLIT_JSON HAPT_ZIP work
    python -B replay.py WEIGHTS SPLIT_JSON DETECTED_NPZ FIXED_NPZ D48_FOLDER work --calibration work/calibration.csv --d41 D41_PRIVATE --jobs 2
    python -B certificate.py WEIGHTS SPLIT_JSON DETECTED_NPZ D40_POLICIES_CSV work
    python -B check.py --folder work
    python -B check_secondary.py --folder work

WEIGHTS contains the ten original crisp_SEED.pt files. SPLIT_JSON is the original har_data.json. HAPT_ZIP is the archived UCI 341 file with RawData. Only validation sessions are loaded for calibration. DETECTED_NPZ is D40 detected_private.npz and FIXED_NPZ is the original lane-zero source stream.npz. The scripts check the archived input hashes. The D48 folder supplies the two *_counts.csv files with exact first-layer errors and the two *_decisions.csv files. D41_PRIVATE adds the two frozen prediction archives and may be omitted together with the --d41 flag. D40_POLICIES_CSV is the D40 policies.csv file.

Replay verifies the recomputed validation ranks before opening test data. The supplemental certificate uses those same frozen ranks from the release. For each distinct first-layer mask, replay recomputes the second layer from those spikes. A neuron's reset and carry trajectories may be shared across masks only while its inputs are identical. The first-layer counts and probability masses are checked against D48 before taking the corresponding exact dyadic errors from its tables.
