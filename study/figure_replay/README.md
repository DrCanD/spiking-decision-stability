# Input histories and spike timing for Figures 1 and 3c to e

## Reproduce the four plot tables

Run `python -B replay.py output` from this directory with NumPy installed. Place the four output tables with the MATLAB functions and the image table `fig3.csv`. Run `make_fig1` and `make_reversals`. The earlier `make_fig5` reproduces the separate digit plot. MATLAB R2025b with Times New Roman produced the figures. No training, device connection or access to the original recordings is needed.

## Speech commands

The illustrative case was selected after the experiment. It is the first decision to differ from reset in the first shuffled order for the network trained with seed 42. The second row follows the same recording in the next order. Each counter retains its fractional remainder throughout its sequence. Filters reset at every word. Each history shown ends with the three words immediately before the target. Earlier words can also affect the counters.

| Order seed | Target position (first is 1) | Three preceding words | Same recording | Reset | Carried decision |
| --- | ---: | --- | --- | --- | --- |
| 93532 | 6 | no, three, off | two | two | six |
| 93533 | 14936 | cat, zero, down | two | two | two |

The public test record index is 1966, starting from zero. Each plotted height sums input events over 700 channels in one of 100 bins per word. All traces have the same vertical scale. SSC class names follow the dataset field `/extra/keys`. The small extract contains derived bin counts and labels with no speaker identifiers. It does not allow the separate effect of the immediately preceding word to be inferred.

The two rows in `ssc_summary.csv` come from `stream_calibration/summary_SSC_42_123_999/pooled.csv`, scope all. We recomputed the counts across seeds 42, 123 and 999 and order seeds 93532, 93533 and 93534. The limits for the speaker bootstrap are the stored values from that summary. Each rate in b and c has the same denominator of 183,438 presentations. The difference in d uses the unrounded accuracy values.

## Spoken digits

The selected example uses SHD test record 5, starting from zero. The final counters begin at 128 or at the selected integer values. Both runs have identical first layer settings. The compact NPZ contains the 100 by 256 array of final probability bytes, the 256 selected counter starts and two 20-class integer score vectors read from the recorded board outputs. It contains no network weights.

For each neuron, add its starting value to the cumulative sum of its probability bytes and take the integer quotient by 256. First differences give the reconstructed binary spike train. The plot shows neurons 1 through 10 in their existing order over all 100 steps. A grey stroke marks a spike for the same neuron in both runs at the same time. Upper blue strokes are specific to reset and lower vermilion strokes to the selected start. The number on the right is the shared count for that neuron. The full set of 256 neurons produced 12,277 spikes in each run. A displacement counts a spike at reset absent in the selected run for the same neuron and time. The 2,062 displacements are counted once. The figure does not assume a particular matching of the displaced spikes.

The board reported the class scores and layer totals. Individual spike times were reconstructed in software. The extraction script checks all 40 integer class scores by applying the integer readout to the reconstructed spike trains. The measured difference between class 5 and class 18 changed from +133,387 to −206,213. Fixed counts give a subset of the unrestricted reversals. The carry panel uses six orderings of the held-out set of 1,840 recordings, giving 11,040 presentations per policy.

## Provenance for the local study archive

The optional extraction step is `python -B prepare.py STUDY_ROOT SSC_TEST_H5`. It requires the archived study directory with its original input tables, the source SSC HDF5 and the HDF5 tool h5dump. It regenerates the compact extracts separately from the portable replay. The test representation and labels are checked against the frozen SSC fingerprint. The SHD phase vector comes from `kv260_pc/replay/data/fixed_count.npz`, the probability bytes from `kv260_pc/results/probability_bytes.npy` and the observed scores and totals from `kv260_physical/verified/evidence/full`. The same analysis checks the recorded reversals against the predicted ones. No hardware access is requested.
