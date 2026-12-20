# Can checking earlier contexts guide tests on other histories?

This retrospective analysis uses D32 recordings from the Spiking Speech Commands (SSC) dataset. Each of three trained networks sees one target utterance from each of 498 test speakers. The same 64 predecessor recordings, one per distinct validation speaker, supply the earlier states for all 1,494 network and target pairs. The split holds out predecessor speakers only. There is no new training. No label enters a ranking or a test.

## Reproduce

Run from this directory with Python and NumPy. The verified versions were 3.12.3 and 2.4.4.

```
python -B d42.py
python -B audit.py
```

The first command recomputes and compares all nine CSV files byte by byte. The second independently checks both pooled rankings, the 32 primary rows and the exact probabilities with a successive-draw calculation. Use `python -B d42.py --write` to regenerate tables. Check arithmetic with assertions enabled. No network or accelerators are needed. The panel is sufficient for both checks.

For the optional source reconstruction in the original project tree, run `python -B extract.py ../../D32/ssc` before the two checks. This overwrites the compact panel and source hash list. It requires the original D32 archive and D11B speaker mapping. The extraction verifies frozen hashes, speaker separation, both sampling seeds, the recorded row order, score maxima, strict winners, nested failure events, validation records and published D32 aggregate counts. It reuses the archived verdicts. It never recomputes the network or its breakpoint sweep. Source fingerprints are in `sources.json`.

## What was checked

Each predecessor starts at half phase. Its terminal state supplies the joint states of the first five layers. A matched replay carries the final layer from that predecessor too. A family check instead allows any of the 1,024 final counter phases to vary independently in [0,1). The reset check uses half phase for the earlier layers. Each target is compared with its own six-layer reset decision. Filters and readout accumulators reset at every boundary. A changed matched decision itself witnesses failure of the family test. Every verdict against this reference was resolved.

A family pass requires the reset check and all sampled prefixes to pass. A matched pass requires no observed change under the sampled predecessors. Passing records are retained. The complementary list is flagged for further tests. All guarantees hold only for the checked earlier states. An admissible adversarial final state may never arise from the corresponding real predecessor.

The prespecified main comparison uses the first 32 predecessors for selection and holds out the final 32. The reverse check swaps the sets. The gap rules use the top two reset scores or the top two mean-field (MF) scores. The latter come from a separate forward calculation. A combined rule prioritizes observed changes, then fills the list with the smallest remaining gap. Ties follow network seed then row order. Equal list length constrains how many targets undergo additional tests. It leaves the cost of constructing a list unconstrained. See `protocol.md` and `protocol_extension.md`.

## Results

The family check retained 947 of 1,494 targets (63.39%). Across the 32 remaining predecessors, none of the 30,304 matched replays on these targets changed the decision. There were 33 possible reversals on 26 retained targets when the final state could vary. That is 0.109% of retained pairs or 0.069% of all 47,808 pairs. Each held-out predecessor allowed zero to two such reversals. Reversing the split retained 942 targets, with 30 possible changes across 21 targets and zero matched changes in 30,144 pairs.

Matched checks alone retained 1,200 targets. They missed 40 observed changes across 31 of those targets. At a fixed budget of 547 flagged targets, the family check and matched plus MF rule both captured all 289 affected targets and all 2,837 observed changes. The latter rule added 253 targets to the 294 flagged by matched checks. The reverse budget was 552 (289 plus 263). Both captured all 294 affected targets and 2,921 observed changes. Across 100 further splits, the family check had higher matched target recall 13 times, tied 86 times and had lower recall once.

For possible reversals, 33 of 12,180 events escaped the family list and 79 escaped matched plus MF. The difference in event recall was 0.378 percentage points (paired target-speaker percentile interval 0.062 to 0.779). Target-level recall differed by 0.725 points (−1.117 to 2.632). These supplementary comparisons condition on this panel and its fixed lists. A zero count does not imply zero risk for new histories. The two split directions and 100 resplits reuse the same data.

## Exact uniform sampling within the stored panel

For each target let g indicate reset protection, b count adverse family prefixes and m count changed matched replays. Then m ≤ b. Draw a uniform subset of k contexts and one other distinct context. The family pass probability is g C(64−b,k)/C(64,k). Multiply this by b/(64−k) or m/(64−k) to get the joint chance of a pass and one possible or matched change, respectively. The matched-only calculation uses m in place of b and omits g. The tables average these joint probabilities uniformly over all network and target pairs. Dividing by the average pass probability gives a conditional rate.

For k = 32, the family pass rate is 63.136%. The joint rates are 0.06125% for a possible change and 0.00001224% for a matched change. Matched checks alone pass 80.454% with a joint matched rate of 0.10219%. This is an exact calculation for the stored collection. It excludes a blanket guarantee for an unseen earlier state.

## Files

* `panel.npz` contains boolean family failures (reset row then 64 contexts), boolean matched failures (64 contexts) and two gap vectors. Columns are the 498 aligned targets repeated in order for seeds 42, 123 and 999. No utterances, speaker identifiers, target labels or weights are included.
* `tables/primary_histories.csv` gives the 32 primary rows. `ordered_histories.csv` and `ordered.csv` cover the additional k values and reverse check.
* `exact_pct.csv` and `exact_fractions.csv` give percentages and rational probabilities. The finite maximum is over the number b of adverse prefixes. The symmetry bound is 1/(k+1) on joint risk.
* `comparisons.csv` and `paired_intervals.csv` report results by budget allocation, endpoint and unit. Targets count any event once. Pairs count each affected context. Intervals use 20,000 paired resamples of 498 target speakers (seed 420032) with all three models and histories kept together. The lists stay fixed. Intervals cover target variation conditional on these histories and lists. Percentage differences use percentage points.
* `splits.csv` gives one-based development indices. `sensitivity.csv` summarizes 100 more permutations (seed 420064).
* `LeaveOneOut.lean` proves a finite count for every k. At most one of k+1 omitted positions can have an adverse event while all retained checks pass. It also proves the corresponding matched count is bounded by the possible count when matched failure implies family failure. Run `lake env lean /path/to/LeaveOneOut.lean` in a built mathlib project for Lean 4.19.0. The local verification output and build fingerprints are in `../proofs/LeaveOneOut.txt`. The formal scope is the deterministic count. The sampling interpretation and empirical calculations are separate.
