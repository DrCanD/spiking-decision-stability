# D49 phone | Which counters should restart?

Local specification recorded 2026-12-20 12:02:09 UTC before generating D49 masks, calibration scores or new test outcomes. This is an exploratory extension on existing models and recordings. The time records the sequence of work locally. No external registration was made.

## Known information

D40 and D48 already establish the following anchor decisions. The rows give changes on all windows and correct predictions on stable windows. Names refer to **reset** location. D48 uses the opposite convention of naming the layers that carry.

| Reset location | Triggered changes / 5,920 | Triggered correct / 3,590 | Fixed changes / 25,310 | Fixed correct / 14,400 |
| --- | ---: | ---: | ---: | ---: |
| Neither | 959 | 2,744 | 3,661 | 12,056 |
| First layer | 204 | 2,925 | 800 | 12,603 |
| Last layer | 952 | 2,754 | 3,615 | 12,060 |
| Both | 0 | 2,947 | 0 | 12,630 |

Prior count results are also known. D48 mean first-layer absolute count errors are about 0.251 carried versus 1.580 reset on triggered windows and 0.248 versus 5.276 on fixed windows. The 50% whole-layer comparison is a positive control. Intermediate budgets, alternative masks and comparisons on these same subjects are exploratory.

## Inputs and state

Use all ten original frozen CRISP networks and all nine HAPT test participants across 19 sessions. The primary stream retains all 592 complete causal detector windows from D40, with 359 stable labels. The secondary view uses all 2,531 lane-zero fixed windows, with 1,440 stable labels, from the same recordings. Use original session order for each view. Start all counters at 0.5 on the first window in each session and include that window in the denominators. Clear filters and readout on every window. On every subsequent window reset selected counters to 0.5 and preserve the previous fractional residual of every other counter, calculated on **that policy's own** spike history. Integrate no gaps. All complete windows, including unstable windows, contribute to state and disagreement.

## Mask construction

Reset exactly 0, 16, 32, 48 or 64 of the two layers' 32 + 32 counters. Budgets are prefixes of a single ordering for each network, policy and replicate. Each mask stays fixed over all windows, sessions, participants and both views. At the shared endpoints evaluate one common mask. For each network and replicate 1 through 12, use NumPy default_rng([4901, network_seed, replicate]).permutation(64) to generate a single matched random ordering. Numbers 0 to 31 index the first layer, 32 to 63 the last. Preserve the relative order within each layer in all four policies.

- random uses the original permutation.
- early puts all first-layer counters first.
- late puts all last-layer counters first.
- uniform alternates first and last to split every budget equally.
- sensitivity uses one deterministic order per network, calibrated as follows.

For calibration alone, use all complete fixed nonoverlapping 128-sample windows starting at sample zero in each session of the four original validation participants, disjoint from training and test. Use D40 causal preprocessing and its fixed training normalization. Read no activity labels. For each network, carry just one counter at a time, starting all others at 0.5 on every window. Compare the six output scores to the all-reset scores. Subtract the mean across classes from the difference vector in each window and average its absolute values over all windows and classes. Rank the 64 counters by descending mean, breaking exact ties by lower index. Freeze ranks before evaluating test windows. No network or detector training, weight selection, score threshold or test adaptation.

## Outcomes and inference

Primary outcome is disagreement with all-reset predictions as a percentage of all window-network pairs. Secondary outcomes are accuracy on stable labels and the mean absolute difference in events between first-layer counts and the same neuron's summed emission probabilities over a session. Include all 6,080 neuron-network-session tuples in each view. Record the proportion above half an event as well. First-layer dynamics are independent across neurons for a fixed input. Selecting each neuron's reset or carry trajectory thus also selects its corresponding D48 count error. Verify the archived counts, probability masses and participant anchors for both views. Check that every session's initial decisions match reset. Count error has no ground-truth label interpretation.

For each participant, average the 12 matched masks (or use the single deterministic mask) before pooling the ten networks and that person's sessions. Estimate window-weighted or neuron-session-weighted pooled rates using total numerators divided by total denominators. Average the three interior budget rates with equal weights for the primary comparison of early minus random on detected windows. Also report early minus late, sensitivity minus random, sensitivity minus early and uniform minus random, by budget and across the three interior budgets. Report signs by participant and show 50% separately. Use paired 95% percentile intervals based on 20,000 draws with replacement of nine whole participants (NumPy default_rng(4902).integers(0,9,(20000,9))). Reuse each draw across every paired policy, budget, session, seed, mask and view. Differences in rates are percentage points. Smaller disagreement and count error are better, higher accuracy is better. These descriptive intervals are conditional on the frozen models, sampled masks, calibration, detector and cohort. No independent replication, multiplicity correction, energy measurement or device claim.
