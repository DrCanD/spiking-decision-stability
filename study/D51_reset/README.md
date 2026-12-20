# Reset policies on the KV260

The [source table](../source_data/kv260_reset_policies.csv) contains 112 rows. Each row links a group of SHD recordings and a reset policy across two separate measurements. A single pass provides the decision counts. A longer command provides the power and timing data.

## Reproduce the analysis

From the study directory, with Python 3.11 or later and NumPy, run

```
python -I -B D51_reset/check.py
python -I -B D51_reset/check.py --json
```

The first command prints decision totals and the primary paired comparison. The second prints all policy estimates, contrasts, intervals and sensitivity checks. A copy of the script also accepts the source CSV as a positional argument. These calculations require only the single CSV. The script verifies its SHA-256 digest, schedule and counts, checks the shared idle windows and reconstructs the reported timing and energy quantities. The means in the CSV summarize the original power integrals. Auditing individual sensor readings or rerunning model inference would require additional records.

## Design and decision counts

A two-layer fixed-point SHD classifier processes 100 time steps per item. Each layer has 256 eight-bit counters. Every command starts with all counters at 128. The policy determines which counters return to 128 at each subsequent recording boundary. The neuron filters and output accumulators reset for every recording. The labels below name the layer **reset**.

The study used 1,840 separate recordings from two speakers held out from training, with 900 and 940 recordings respectively. A fixed permutation (seed 51001) produced 20 groups of 66 recordings and eight of 65. The four policies in each group received the same inputs in the same order. First recordings contribute to the denominators. A change of speaker within a group does not introduce an extra reset.

| Code | Policy | Counters reset | Correct of 1,840 | Changed from reset of both layers | Gross µJ/item | Net µJ/item | Cycles/item |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | Reset both | 512 | 1,531 | 0 | 6,955.17 | 357.03 | 207,823.55 |
| 2 | Reset first | 256 | 1,531 | 7 | 6,962.68 | 356.24 | 208,079.41 |
| 4 | Reset last | 256 | 1,531 | 13 | 6,963.18 | 357.53 | 208,076.01 |
| 3 | Retain both | 0 | 1,533 | 13 | 6,962.75 | 356.87 | 208,075.81 |

The two selective policies disagreed directly on 12 of 1,840 recordings (0.652%). Only the first-layer reset was correct in three cases. Only the last-layer reset was correct in three others. The other six pairs differed while both were wrong. These four counts appear once per group, on the code 2 row. Subtracting the two change counts against code 0 instead gives the difference between their rates of departure from a common reference. The rate difference and the direct disagreement answer separate questions.

## Power and timing

The four measurement orders by group number modulo four are (0, 2, 3, 4), (2, 4, 0, 3), (4, 3, 2, 0) and (3, 0, 4, 2). Each order occurs seven times. A 48-pass warm-up and a separate 256-pass active command each start at the centre. Within each command, the policy carries across pass boundaries. The active command repeats a group 256 times. This gives 471,040 timed presentations per policy and 1,884,160 overall. Repetitions supply measurement time. Decision counts use the original 7,360 single-pass outcomes.

The U14 INA260 measures the module input supply. The acquisition targeted 10 Hz. Power at each command endpoint was interpolated from adjacent readings. Trapezoidal integration over the host monotonic interval gives the active mean in watts after division by elapsed time. Neighbouring policies share one idle window, giving five idle windows of at least 15 s in each group. The gap before the active window includes warm-up. The gap afterwards includes a wait of at least 1 s.

To interpolate the idle baseline, place the preceding idle end at time zero. Define the three midpoints in nanoseconds as follows.

```
pre   = -idle_before_ns / 2
mid   = before_to_active_ns + active_ns / 2
post  = before_to_active_ns + active_ns + active_to_after_ns + idle_after_ns / 2
f     = (mid - pre) / (post - pre)
idle  = (1 - f) * idle_before_w + f * idle_after_w
gross = active_w * active_ns / (1000 * active_items)
net   = (active_w - idle) * active_ns / (1000 * active_items)
```

Gross and net energy are in microjoules per timed presentation. The sensitivity analysis sets f to one half. The programmable logic duration is cycles divided by clock frequency. The wall time uses the host interval instead. Both are normalized by the number of presentations for per-item times. Throughput summaries average group rates with recording-count weights. The measurement covers the whole active inference command, including any change in sparse activity. It excludes input loading and host computer power. It cannot isolate the electrical cost of a reset or estimate single-request latency.

## Matched uncertainty

The primary contrast subtracts code 4 from code 2 within each group and weights the differences by original recording count. The script draws 28 matched groups with replacement 10,000 times using NumPy PCG64 seeded with 51003. It recalculates the weighted mean for each draw and reports the 2.5th and 97.5th percentiles using linear interpolation. The same draws serve every policy and metric. The JSON names each subtraction by its codes. Validation fractions are on the 0 to 1 scale. Multiply a difference of fractions by 100 to obtain percentage points.

| First-layer reset minus last-layer reset | Estimate | 95% interval |
|---|---:|---:|
| Net µJ/item | −1.296 | [−3.069, 0.289] |
| Gross µJ/item | −0.502 | [−1.385, 0.316] |
| Net µJ/item using the simple idle mean | −1.230 | [−2.983, 0.329] |
| Cycles/item | 3.398 | [2.189, 4.602] |

Net differences were negative in 17 of 28 groups. The means were −1.178 and −1.414 µJ/item according to which policy ran earlier, and −0.033 and −2.570 µJ/item in the first and second halves of the session. The net interval includes zero. It establishes neither a directional energy saving nor equivalence. The intervals describe group variation within one session on one board and model. They cannot establish population effects across speakers, devices or architectures.
