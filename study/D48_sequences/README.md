# SSC decisions after more than one earlier command

## Interpretation

A **target** pairs one of the 498 test recordings with a network (seeds 42, 123, 999). A **presentation** is one evaluation of this target in an order. All screens select 547 of 1,494 targets for follow-up. The family screen flags any possible reversal when the first five layers start in one of 33 configurations (reset and 32 validation predecessors) and the final phases can vary independently. Each comparator flags the 294 targets that changed after a matched predecessor. It then adds the 253 remaining targets with the closest leading scores under reset or under mean field. The list sizes alone are matched. Screening costs differ.

Every target is compared with its own reset class, irrespective of accuracy. A miss means a change outside the flagged list. A target outside the list retains its guarantee only for the 33 previously tested configurations. Counters from a longer sequence may produce different currents. Filters reset at each boundary in every condition. The original recordings are isolated utterances. Both studies construct histories, without asserting natural chronology.

## Archived orders

The three mixed orders changed 261 of 4,482 presentations (5.82%), affecting 159 targets (10.64%). All three lists captured every observed change. The panel contained no sequence starts in these orders. The three within-speaker orders changed 232 of 4,482 presentations (5.18%), affecting 147 targets (9.84%). Their 390 sequence starts had no changes. The family screen and the matched plus reset gap list captured 231 of 232 changes, affecting 146 of the 147 targets. Matched plus mean-field gap captured all 232 changes. These results offer no observed recall advantage for the family screen in the archived orders.

A separate exploratory CPU replay reproduced the single family miss in the within-speaker orders. The network saw six preceding commands from the same speaker. In the earlier independent check, this target had passed at reset and after each of 64 individual predecessors for all final counter settings. The six-command history lay outside those checked states. See `miss_audit.json` for numerical checks. This case was selected after examining the intersections.

## Three-command replay

Each target was paired with a new ordered triple from three different validation speakers. The 64 earlier D32 validation speakers were excluded. Across 498 triples, 192 speakers supplied 1,236 distinct recordings. Each triple was shared across the three networks. Inputs had been used before, and the order was newly sampled.

Carrying all counters changed 85 of 1,494 decisions (5.69%). Resetting 3,072 counters in layers 1–3 reduced changes to 40 (2.68%). Resetting the same number in layers 4–6 gave 89 (5.96%). The paired difference, first minus last, was −3.28 percentage points (95% target-speaker percentile interval −4.62 to −2.01). Both partial resets changed 17 of the same targets. The remaining counts were 23 for the early reset only and 72 for the late reset only. All three lists captured all observed changes under each policy. The full reset recovered the reference in every case. The largest absolute reset score difference was below 1.8 × 10⁻¹⁴.

## Evidence and reproducibility

Run `python -B check.py` with Python 3.11 or later and NumPy. The original calculations used Python 3.12 and NumPy 2.4.4. The command reproduces five tables without speaker IDs, raw inputs, models, network access or inference. The check uses frozen summary masks and score gaps. No class labels, utterances, weights or personal identifiers are included. `--archive-only` restricts verification to archived orders. `--write` explicitly regenerates the tables. The additional descriptive table `by_model.csv` lists the policy counts for each network.

* `protocol.md` records the archived analysis plan. `protocol_b.md` records the new three-command experiment separately, after the archived results were known. Both are local plans.
* `panel.npz` contains change indicators indexed by order type, order, model and target row. Depth counts preceding commands since reset and is shared by the networks. Selection arrays follow model then target row. The source alignment check links test IDs and confirms identical binary64 reset and mean-field scores. Full-corpus totals appear in `alignment.json`.
* `archive.csv` reports the all, later and sequence-start subsets. A target can appear in both restricted subsets across orders. `depths.csv` gives per-order summaries. Blank rates indicate a zero denominator.
* `triples.npz` contains the change indicators for four reset policies in the order listed in `audit_b.json`, then model and target row. `triples.csv` gives policy results. `contrasts.csv` gives paired differences in change rate. Negative signs mean fewer changes under the first policy.
* Bootstrap intervals use 20,000 draws with replacement of 498 target speakers, retaining all three networks and all their orders. The lists stay fixed. Intervals condition on the realized histories and networks. A zero-width empirical interval when no event is missed does not imply zero risk under a fresh draw. Differences use percentage points.

## Rebuilding from private inputs

These steps require the private project layout, the D32, D42, D25 and D11B archives, the original stream predictions, and PyTorch for CPU inference. Use a working copy to preserve the release. Pass the original v9_experiments directory as BASE. VALID is the D32-compatible ssc100_valid.npy file and PRIVATE is a separate private output directory.

```
python -B extract.py BASE
python -B inspect_miss.py BASE
python -B run_three.py BASE VALID PRIVATE
```

The last command freezes the randomized triple digest before inference. Each validation predecessor passes all six actual terminal phases to the next command. At the target all four policies branch from the same state. The reset options act on layers 1–3, layers 4–6 or all layers. Each layer has 1,024 counters. The script compares the reset class and all 35 reset scores with the frozen values, and records numerical margins and phase checks. Share only the aggregate audit and the binary change panel from this command. The per-model prediction arrays stay in PRIVATE. Elapsed times are provenance for this run.
