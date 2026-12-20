# D49 SSC selective reset after three commands

Resetting the earliest layers yielded the fewest disagreements with a full reset at each interior budget. Averaged equally over 25%, 50% and 75%, the disagreement rates were **2.63% for early first and 5.41% for random**. The paired difference was −2.78 percentage points (95% speaker interval −3.57 to −2.06). The corresponding accuracy difference was +0.45 points (−0.04 to +0.94). This interval includes zero. All three networks showed lower disagreement for early first than random at each interior budget after averaging the five mask draws.

At the half budget, each mask resets 3,072 of 6,144 counters. The early and late results were known from D48b. The paired differences in disagreement were −2.57 percentage points versus random (−3.65 to −1.53) and −3.28 versus late first (−4.62 to −2.01).

| Half-budget selection | Changes per 1,494 | Disagreement | Accuracy | Four-command count error | Target-only terminal error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Early first | 40 | 2.68% | 83.27% | 0.3218 | 0.2248 |
| Late first | 89 | 5.96% | 82.06% | 0.2486 | 0.3016 |
| Equal per layer | 74.8 | 5.01% | 82.18% | 0.2852 | 0.2633 |
| Global random | 78.4 | 5.25% | 82.57% | 0.2851 | 0.2633 |
| Validation score | 69 | 4.62% | 82.33% | 0.3071 | 0.2414 |

**The count comparison depends on where counting begins.** At the half budget, early reset reduced the target-only terminal error, while increasing four-command absolute error by 0.03664 events against random (0.03638 to 0.03688). Carrying the first layer throughout kept all 1,529,856 four-command totals within half an event of their probability sums. Resetting that layer before the target raised the share exceeding half an event to 22.35%.

The replay reproduced all 5,976 D48b indicators, including 85 disagreements under carry and zero under full reset. The maximum absolute reset score difference was below 1.8 × 10⁻¹⁴. All 342 uncached target decisions matched. All 7,649,280 first-layer integer checks passed.

## Interpretation

A pair consists of one SSC target speaker and one of the three networks. Each speaker contributes a single held-out utterance. All 1,494 pairs keep the same synthetic three-command history as D48b. All counters start at 0.5 before the first command. All filters restart on every command. Each network carries every residual until the target boundary and then resets only the counters selected by its mask. No history is changed in response to an outcome.

The early and late policies fill successive layers in opposite orders. Equal spreads the budget evenly across six layers. Random draws from the full network. All four use the same global permutation within each replicate and preserve its within-layer order. Validation ranks counters by their mean absolute terminal phase deviation from 0.5 on 64 separate validation speakers, weighted by the outgoing column norm relative to its layer mean. This proxy uses no test data and differs from direct output perturbation measures. The 192 predecessor speakers, the 64 validation speakers used for ranking and the 498 test speakers are disjoint.

A change counts disagreement with the same network's full-reset decision. Accuracy uses the held-out class. Gains are initially wrong answers corrected by the policy. Losses are initially correct answers made wrong. A different wrong answer counts as a change but as neither a gain nor a loss.

For the first layer, all masks encounter the same probabilities. The column `mean_abs_events` compares total emitted events with their total probability mass across all four recordings. It averages over all 1,529,856 network–speaker–counter tuples. The column `above_half_pct` reports the percentage of these tuples with absolute error above 0.5. Subsequent layers may receive different spikes, so this comparison stops at the first layer. The columns prefixed `target_` restart only the accounting window, without modifying the policy. They measure error on the target alone, averaged across 100 cumulative prefixes or at the last prefix. The two accounting windows answer different questions.

D48b had already measured the endpoints and both whole-layer half-budget policies. Comparisons on the same networks and histories are exploratory. Percentile intervals use the same 20,000 paired speaker draws across budgets and policies, averaging masks and networks within each speaker. The three interior budgets receive equal weight in `mean_25_50_75`. Intervals condition on the observed histories, five mask seeds and three networks. Repeated predecessor recordings and network uncertainty are outside this resampling design. Resource comparisons concern counter counts. No power, energy or latency measurements enter the analysis.

## Public checks

Run `python -B check.py` in this directory with Python 3.11 or later and NumPy. This verifies mask budgets and nesting, mask and script digests recorded in the audit, D48b change indicators bit for bit, numerical checks and all six tables. The command needs no recordings, neural weights, internet connection or inference. Use `--write` only in a working copy to regenerate the CSV files. The original run used Python 3.12.3 and NumPy 2.4.4, with PyTorch 2.7.1 on CPU for private inference.

* `protocol.md` records the initial design. `supplement.md` adds the four-recording count and further contrasts before examining D49 outcome tables. Both are local dated plans.
* `summary.csv` reports every policy and budget, sharing identical endpoints. The columns `changes`, `correct`, `gains` and `losses` average over masks and can be fractional. `first_reset` counts selected first-layer counters per mask and network.
* `by_model.csv`, `by_mask.csv` and `by_model_mask.csv` give the corresponding breakdowns. A fixed order need only appear once. At 50%, both layer-priority rules select three complete layers. The detailed table includes how many counters each layer contributes.
* `contrasts.csv` gives left-minus-right differences in percentage points for rates and events for absolute errors. The last three columns count speakers by sign, treating magnitudes at most 1e-12 as ties. `discordance.csv` separates changes unique to either policy, common to both and absent under both, averaging the same matched mask and budget pairs.
* `panel.npz` contains no class labels, predicted labels, speaker identifiers, recordings or network coefficients. Each model's validation order contains only ordinal indices. Using the global seed permutations with this order gives 57 distinct masks per model. Their lexicographic Boolean ordering indexes the change and correct indicators along the second axis, between model and anonymous speaker. The same construction restricted to the first layer gives 34 distinct masks. The error array follows model, first-layer mask, speaker and metric, where its five metrics are four-command absolute error and exceedance fraction, then target prefix absolute error, terminal absolute error and prefix exceedance fraction.
* `audit.json` records model, mask, input and script hashes, replay checks and timing. `SHA256SUMS` lists the release contents. The uncached replay of the last two panel rows is a numerical check selected by batch position.

## Rebuilding from private inputs

Work on a separate copy of the release. BASE is the project experiment directory, VALID is the frozen SSC validation array and OUT is a fresh private directory. Keep OUT separate from this directory. The original directory hierarchy supplies the D32 network packs, panel, frozen reference manifest, validation starting phases, speaker metadata and D48b binary indicators.

```
python -B replay.py BASE VALID OUT
python -B four.py BASE VALID OUT
python -B direct.py BASE VALID OUT
python -B build.py BASE OUT
python -B check.py --write
python -B check.py
```

The main replay computes identical mask prefixes once. At the first layer, independently computed reset and carry spikes can be selected counter by counter because the driving inputs are shared. Later layers share computations only until their masks branch. Near a threshold the replay sums the corresponding binary64 inputs as exact fractions. The uncached check evaluates full masks without sharing any layers across policies.

The four-recording check encloses each binary64 probability by consecutive multiples of 2⁻⁴⁸ and sums the integer endpoints. The combined upper and lower sums establish the nearest count whenever they lie strictly inside a rounding cell. An ambiguous cell triggers exact rational summation. Four carried totals and the centered target-only total are checked for each counter. Absolute errors use binary64 probability sums. Reproduction times and file hashes of regenerated archives may depend on the local environment.
