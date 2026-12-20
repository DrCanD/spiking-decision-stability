# D42. Testing sensitivity to new predecessor speakers

Fixed 20 December 2026 at 13.42 Turkey time (10.42 UTC), before computing the new held-out comparisons. This is a retrospective analysis of the D32 archive. Aggregate outcomes across the 64 predecessors are already known. No acquisition, training, hyperparameter selection, or inference is planned.

## Population and endpoints

Use all 1,494 network and target combinations (three fixed seeds 42, 123, 999; the same 498 test speakers; one fixed target each). Use the centered prediction as reference. D32 drew 64 distinct validation speakers without replacement (seed 32032026) and one recording from each. Fix the ordered first 32 as development contexts and the last 32 as evaluation contexts. The reverse direction will be a separate check. Hold out *predecessor speakers*, not new target speakers or new networks. The matched outcome is whether **at least one of the 32 held-out predecessors** changes the reset decision when its own six layers are carried together. Tabulate individual held-out replay counts as a secondary measure. All filters reset. Ground truth labels play no role.

## Selection rules

* Test the family of every final counter value with each development prefix of five layers and the reset prefix. Select a target if any of those checks admits a reversal. Require zero unresolved outcomes. The unselected targets have protection only at the checked prefixes.
* Select an alternative list of the same size using the smallest gap between the two highest scores at reset. If no reset scores are available, use the two highest mean-field scores instead. Where available, also show the mean-field rule separately.
* Prioritize any observed change in the 32 matched development contexts. Report these targets both alone at their natural list size and extended to the family list size with the smallest reset gaps among the remaining targets. This extended list is the primary comparator. If available, use mean-field gaps in an additional extended list.
* Rank across all network–target pairs, breaking ties by ascending numeric network seed then original panel row. As a sensitivity check, repeat with equal list sizes within each seed to avoid cross-seed calibration effects, retaining the same tie rule. Neither held-out outcomes nor accuracy enters any rule. The budget counts candidate targets, not elapsed time. Audit that development matched changes are included in the family list.

## Analysis

For each rule tabulate selected targets, recall among affected held-out targets, false negatives, frequency of held-out reversals among those unselected, and precision. Reproduce the same measures at the replay level. Report affected targets and absolute numbers as well as percentages. Show the overlap of missed events and recall differences (family minus comparator). Use 20,000 paired draws of 498 target speakers with replacement using NumPy default_rng(420032), keeping the three networks and their full histories paired. Hold the original selection rules and thresholds fixed for these draws. Percentile intervals are conditional on the selected lists and context split.

Use 100 further random permutations of the 64 predecessor indices (NumPy default_rng(420064), first 32 for development, remainder for evaluation). Report descriptive medians, quartiles, ranges, and sign counts, without treating splits as independent replications. These permutations describe the sensitivity of the fixed comparison to the partition of this panel. No claims of a guarantee on genuinely new contexts or of performance on unseen speakers follow. No changes to any paper or original experiment.
