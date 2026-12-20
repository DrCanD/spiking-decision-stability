# D50 | Identical detected speech buffers under different counter resets

The detector processed 6,211 connected spoken-digit recordings from 113 test speakers in a local N-TIDIGITS18 archive. It received the original chronological cochlear events of each utterance. Every recording had a known recording boundary and a transcript of two, three, four, five or seven symbols. No digit timestamps were available. The experiment measures stability of decisions on detected buffers. It cannot establish word boundary accuracy or performance on continuous open-vocabulary speech.

## Findings

Across ten isolated-symbol networks, 36,065 of 249,340 decisions (14.46%) changed relative to resetting both layers when neither layer reset. Resetting only the first layer reduced this to 13,230 (5.31%). Under an equal budget of 32 resets the first-layer policy changed 5.42 percentage points fewer decisions than random selection (paired speaker 95% interval −5.59 to −5.26 points for first minus random). Its first-layer mean absolute count error was 0.458 events per utterance and neuron. Carrying the first layer achieved 0.250.

The isolated-symbol classifiers recognized the detected buffers poorly. In the three matched networks adaptation changed full-reset character error rate (CER) from 56.62% to 36.69%, a difference of −19.93 percentage points (−21.12 to −18.73). All tables retain the original ten models separately. The adapted networks use the same detector, test cases and speakers.

| Counters reset | D50 changes (%) | D50 CER (%) | D50 exact strings (%) | D50b changes (%) | D50b CER (%) | D50b exact strings (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Both layers | 0.00 | 56.36 | 9.69 | 0.00 | 36.69 | 25.57 |
| Neither layer | 14.46 | 57.19 | 9.19 | 19.88 | 40.93 | 20.48 |
| First only | 5.31 | 56.48 | 9.66 | 6.77 | 37.18 | 24.84 |
| Last only | 13.83 | 57.11 | 9.18 | 19.28 | 40.59 | 20.92 |
| Random half | 10.73 | 56.83 | 9.43 | 15.11 | 39.02 | 22.64 |
| Half per layer | 10.86 | 56.85 | 9.39 | 14.99 | 38.95 | 22.75 |

For the adapted networks, first-only reset changed 5,061 of 74,802 decisions and no reset changed 14,868. Their paired CER difference was −3.75 points (−4.16 to −3.36). Switching from both resets to first-only increased CER by 0.48 points (0.33 to 0.63) while reducing exact-string recognition by 0.74 points (0.42 to 1.06). This remaining cost is measurable.

### Detector-only results

The separately trained causal connectionist temporal classification (CTC) detector was the strongest recognizer in this comparison. Its own most likely nonblank class at accepted triggers had CER 16.82% with 3,390 exact strings. Greedy CTC decoding had CER 19.90% with 3,062 exact strings. The CRISP networks received buffered cochlear events and no decoded symbols or class probabilities. Trigger timing itself can depend on learned class information. These results provide no accuracy rationale for adding CRISP after this detector.

The detector returned 24,934 triggers for 26,087 reference symbols. Counts matched on 4,853 recordings (78.14%). Three recordings contained no trigger. All contribute transcript errors. All 24,934 buffers contained events, including six buffers shorter than five frames. At the recording boundary, 481 pending buffers closed early. The selected threshold was 0.2, minimum trigger spacing 140 ms, nominal buffer duration 320 ms, and maximum extra collection after a trigger 80 ms. Clipping at earlier accepted ends, time zero or recording end affected 8,645 buffers. The 79.08 ms mean added delay uses nominal frame ends, including a final partial frame. No delay to a ground-truth word boundary can be inferred.

### Data reuse and limitations

The raw file MD5 is `360a2d11e5429555c9197381cf6b58e0`. Its SHA-256 and the counts by transcript length are in [independent_check.json](independent_check.json). Counts describe this file. Training comprises 8,621 recordings from 112 speaker codes, with 2,463 isolated digits, 4,618 connected training utterances and 1,540 connected calibration utterances. Test comprises 8,697 recordings from 113 other codes, with 2,486 isolated digits and 6,211 connected utterances. Speaker keys combine the first two hyphen-delimited fields. The source study is [Anumula et al. (2018)](https://doi.org/10.3389/fnins.2018.00023). The archive contained no identical time-and-address arrays across the 17,318 records.

The archives previously used single digits for training and site-selection and readout analyses. D50 reuses all ten CRISP fits, 84 fitting speakers, 28 calibration speakers and 113 test speakers. The connected utterances differ from the isolated tokens. D50b adapts the first three fits using 17,711 chronological buffers from 4,297 count-matched training utterances. Count matching is weak supervision and can misalign words. D50b was specified after inspecting detector results, before connected-test CRISP inference. These are exploratory analyses on related inputs and fixed networks. Timing records document the local sequence and confer no external registration.

### Checks and conventions

Run `python -B check.py` here with NumPy. It recomputes all 343 estimates and intervals in [summary.csv](summary.csv) from anonymous speaker data and checks transcript identities and masks. No raw audio, credentials or network connection are needed. The output fields use the following conventions.

- [protocol.md](protocol.md) and [protocol_b.md](protocol_b.md) describe the two analyses. The reset column names the counters that restart. The first trigger of every utterance initializes all counters. The filters restart at every emitted window.
- [detector.csv](detector.csv) holds 113 speaker totals. [policy_cells.csv](policy_cells.csv) and [adapted_cells.csv](adapted_cells.csv) hold each speaker, network and mask. The random and equal policies average four fixed paired masks, so their totals can be fractional. The other policies use one deterministic mask. [masks.csv](masks.csv) lists the shared masks with early counters in positions 0–31.
- In [summary.csv](summary.csv), D50 covers all ten networks. D50_matched covers the first three before adaptation. D50b contains those three after adaptation. Adapted-original compares the matched panels. Intervals resample all 113 test speakers with replacement 20,000 times, keeping their networks, utterances and masks together. They condition on detector fit and mask choices.
- Percentages end in `_pct`, and differences in percentage points end in `_pp`. The denominator for changes includes 6,208 initial buffers per network. Later changes omit those initial buffers. Exact strings include all 6,211 utterances per network. CER divides the total insertion, deletion and substitution cost by 26,087 reference symbols per network. Matches and individual edit types are reported per 100 reference symbols.
- The detector timing count MAE compares trigger count with transcript length. The networks' count MAE compares first-layer spike totals with sums of probabilities per neuron and recording. These are different quantities. Every carried first-layer tuple satisfied the half-event bound. Counts do not measure energy.
- [model_check.csv](model_check.csv) records comparisons with the archived single-symbol predictions. [stream_check.json](stream_check.json) records truncated-input and class-permutation checks. [adaptation_check.csv](adaptation_check.csv) contains the calibration comparisons. [independent_check.json](independent_check.json) verifies a second filter and counter implementation on the first connected utterance for each test speaker. All 69,108 paired decisions agreed.
- A first detector reporting pass gave two accuracy fields the same column name. The repeated pass separated exact trigger count from exact trigger-class strings. The two input arrays and transcript files retained identical hashes. The corrected table precedes all connected-test CRISP inference. No detector or calibration choice changed.

## Raw reproduction

The public analysis directory contains aggregate results, code and checksums. It excludes recordings, speaker keys, transcripts, buffered inputs and weights. Raw replay requires separately authorized data and access to the original single-symbol checkpoint archive. The source citation and checksums identify those materials without conveying redistribution rights.

Use Python 3.12.3, NumPy 2.4.4, SciPy 1.16.0, h5py 3.14.0 and PyTorch 2.7.1 on CPU. Set `D50_ARCHIVE` to the root of the archived experiment and `D50_WORK` to a separate empty local output directory. Use a fresh directory to preserve previous results. The archive must contain the following inputs.

- `work/decision/n-tidigits.hdf5` and `work/decision/audio_{train,valid,test}.npz`.
- Under `outputs/decision/audio`, the archived `data.json`, `freeze.json`, and for i from 0 to 9 the files `crisp_i.pt`, `pred_crisp_i.json`, `val_crisp_i.npz`, `test_crisp_i.json` and `test_crisp_i.npz`.

The archived single-symbol fit used the code in `outputs/decision/audio_protocol.txt`, `audio_data.py`, `audio.py`, `readout.py`, `outputs/extension/run_extension.py` and `outputs/reproduction/study.py`. It trained each 6,273-parameter CRISP for 24 epochs. The detector has 67,340 trainable parameters. The saved CRISP input normalization is reconstructed from 1,848 isolated training recordings. Every isolated input is checked against its archived float32 array.

Run the following sequence from this directory. Use the path to D50_WORK as the final argument. Repeated fitting relies on deterministic CPU operations and matching numerical libraries. A byte-level mismatch stops the locked replay and requires a separate investigation.

```
python -B trigger.py
python -B segment.py
python -B streams.py
python -B policies.py
python -B adapt.py fit
python -B adapt.py replay
python -B independent.py
python -B check.py PATH_TO_D50_WORK
```

The first two scripts fit and calibrate the trigger on the official training split. The third fixes the test windows and evaluates the timing and CTC reference. The remaining scripts reproduce the two network studies, the independent audit and paired speaker analysis.
