# D49 SSC selective counter reset

Local plan fixed before D49 inference on 20 December 2026, 12.02 UTC. This is an exploratory extension on the exact D48b histories, speakers and frozen networks. The 85 carry, 40 early-half, 89 late-half and 0 full-reset differences out of 1,494 are known and must replicate pair by pair. These results informed the question. No independent confirmation or natural speech chronology is claimed.

## Setup

Use SSC networks 42, 123 and 999 from D32 on its 498 test recordings, one per speaker. Reconstruct D48b by NumPy default_rng(480033), check the ordered triples against SHA-256 4e3f9c583b8721e4168520a90b99a9914bdff838ba6110b402e8266e84eaa598. Triple positions draw distinct speakers from 192 eligible validation speakers, with reuse across targets. Each network processes the same three prior recordings in sequence from all phases set to 0.5. At each boundary clear all filters. At target entry replace the selected counter phases by 0.5 and keep every other phase at its actual value after the triple. All policies branch from the identical state. Use CPU binary64 as in D48b, exact dyadic fallback for prefixes closer than 1e-11 to a threshold, and check all full-reset class scores to absolute tolerance 1e-9.

## Selection before target inference

Budgets 0, 1536, 3072, 4608 and 6144 of 6144 counters. For each seed 49001 through 49005 draw one global NumPy default_rng permutation of all counters in layer-major indexing. Share it across networks, targets, budgets and the four randomized rules. Within each layer preserve the induced random order. Use prefixes for nested budgets. Five seeds limit CPU cost. Average equally and retain each seed for inspection.

* Early first fills layers 1 through 6 in that order.
* Late first fills layers 6 through 1 in that order.
* Equal per layer resets exactly one sixth of the budget in each layer.
* Global random uses the permutation without constraints.
* Validation score uses one deterministic ranking per network. From the saved D32 terminal phases for 64 isolated validation recordings (one per speaker, disjoint from history and test speakers), compute each counter's mean absolute deviation from 0.5. Multiply by its outgoing weight column's Euclidean norm divided by the mean such norm in that layer, using next-layer weights or final readout weights. Rank all counters by descending product with layer-major index breaking ties. This is a heuristic, without a calibrated measure of downstream influence. No labels, target scores, target phases or D48b history phases enter the ranking.

## Outcomes

Primary endpoint is disagreement with each network's frozen full-reset decision. Secondary endpoints are label accuracy, counts of corrected and lost label matches relative to full reset, first-layer mean absolute cumulative count error versus the same cumulative probabilities (averaged over 100 prefixes and 1,024 counters), corresponding terminal error and fraction of prefixes exceeding absolute error 0.5. First-layer inputs are fixed across all policies. Do not interpret disagreement as misclassification. Counter count is the resource constraint, without inference on time, power or energy.

Report all budgets by policy, model and mask seed. Compare early first against late first, global random, equal per layer and validation score at 50% and by equally averaging the 25%, 50% and 75% budgets within each speaker. Report paired differences, early minus comparator, with 2.5th and 97.5th percentiles over 20,000 speaker bootstrap draws using NumPy default_rng(490049). Resample 498 target speakers jointly across networks, rules, masks and budgets. Intervals are descriptive and conditional on these histories, networks and mask draws. No multiplicity correction or population superiority claim.
