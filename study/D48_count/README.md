# D48c | Session counts and individual decisions

A filter can restart at each observation window while a separate counter retains the fractional part of its event count. This preserves the cumulative activity represented by the first layer across the windows that were actually processed. It does not imply stable classification of each window.

Each view uses the same nine participants and 19 HAPT sessions, ten frozen networks and 32 first-layer neurons. The unit of count analysis is one neuron in one model over one session. The two views therefore contain 6,080 observations each and are not independent replications. No session or neuron was excluded. All emitted at least one event under both policies over the session.

| Windows | Counter | Mean absolute error in events | Median | Maximum | Above half an event |
| --- | --- | ---: | ---: | ---: | ---: |
| Fixed | Reset | 5.276 | 4.327 | 28.529 | 5,689 / 6,080 (93.57%) |
| Fixed | Carry | 0.248 | 0.247 | 0.499916 | 0 / 6,080 |
| Triggered | Reset | 1.580 | 1.309 | 8.935 | 4,838 / 6,080 (79.57%) |
| Triggered | Carry | 0.251 | 0.251 | 0.499996 | 0 / 6,080 |

Carrying the first layer alone changed 3,615 of 25,310 decisions (14.28%) on fixed windows and 952 of 5,920 (16.08%) on triggered windows. On stable windows the corresponding accuracies fell from 87.71% to 83.75% and from 82.09% to 76.71%. The averages include all ten models. Fine-tuned models are outside this analysis. The count comparison is common to first-only and both-layer carry because later layers do not feed back into the first one.

## Why the count bound holds

Let M_w be the sum of a given neuron's emission probabilities across the 16 steps of window w. All filters restart at each window, so both policies see the same first-layer probabilities. With an initial counter of 0.5 the carried count equals floor(0.5 + sum_w M_w). Reset gives sum_w floor(0.5 + M_w). Summing the residual update makes the distinction explicit. Under carry, only the initial and final residuals remain. The count differs from the integrated probability by at most half an event, regardless of the number of windows. Under reset, the rounding errors of multiple windows can accumulate. The count target is an integrated probability, not an observed ground-truth activity label. This analysis provides no energy measurement, and gaps between triggered windows contribute no probabilities.

## What was recomputed

The D40 detector times and the fixed lane-zero windows were held fixed. All first-layer probabilities were recomputed from the original ten checkpoints on each view. Cumulative rounding and an independent time-step loop gave the same first-layer bits. For each neuron the script also decodes each nonnegative binary64 probability exactly as an integer multiple of 2^-1074. Summing these integers and applying the two rounding policies confirmed every observed count. The CSV records store decimal values for display and the comparison to half an event made with exact integers.

The second-layer and readout calculations were also repeated for reset, first-only, last-only and both-layer carry. All 93,690 reset, last-only and both-layer decisions agreed individually with the frozen D41 files. The original four fixed-window policies matched on 101,240 comparisons, overlapping with that D41 check. All 90 participant-by-seed records for triggered windows agreed with D40 on classification counts. No external per-window archive was needed for the first-only triggered results. Two direct runs returned byte-identical count files.

## Reproduction

Run `python -B check.py` with NumPy from this directory to verify session-level counts, policy arithmetic, participant summaries and bootstrap intervals without private inputs. The files named *_counts.csv contain neuron totals. The files named *_decisions.csv contain classification counts by coded participant and seed. summary.csv gives the pooled and participant statistics. The shared active subset is diagnostic only. cluster.csv gives 95% percentile intervals over 20,000 paired participant draws with seed 4803. All sessions, neurons, seeds and policies from a participant are kept together. Participants with more sessions contribute more count observations. classification.csv separates the denominator for changes from that for accuracy. The cluster intervals describe participant variation conditional on the networks.

For full CPU replay use Python 3.12, NumPy 2.4.4, SciPy 1.16.0 and PyTorch 2.7.1. Prepare the ten original crisp_SEED.pt checkpoints, the original HAPT stream.npz and the D40 detected_private.npz. Data and model weights remain separate. The scripts check their hashes. Run from this directory with the appropriate local paths.

    python -B replay.py WEIGHTS FIXED_NPZ DETECTED_NPZ work
    python -B check.py --folder work

For the independent prediction checks, append three paths to the replay command in order. They are the D41 private prediction directory, D40 policies.csv and the archived fixed-window runs directory. The latter contains one stream_SEED.npz per network. The replay writes aggregate count tables only.
