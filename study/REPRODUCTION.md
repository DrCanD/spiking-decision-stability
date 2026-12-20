# Reproducing the study

Use the [repository verifier](../scripts/verify.py) for offline checks. To inspect the decision and energy calculations directly, run the following commands from the study directory.

```sh
python -B check_tables.py .
python -I -B D51_reset/check.py --json
```

The [detection](D40_detection/README.md), [training](D41_training/README.md) and [holdout](D42_holdout/README.md) folders describe their experiments. The [paired comparisons](paired_evidence/README.md) link predictions for the same target and network across conditions. To reproduce the main paper plots in MATLAB, run `make_fig1`, `make_fig2`, `make_reversals` and `make_fig4` in a copy of [figures](figures/). The separate `make_fig3` and `make_fig5` programs reproduce the two plot sets combined by `make_reversals`. These commands write new figure files.

## Optional experiments with additional inputs

The analysis modules preserve the original relative working layout below analysis_sources. They require study-specific arrays with the original names and schemas. Their input manifests, trained parameters and full intermediate archives are separate dependencies. Use a disposable working copy for any rerun. Many scripts write results next to their inputs or require a fresh output directory. Historical input and library digest checks are intentional. A newly compiled binary has a platform-specific digest.

| Directory | Purpose and required inputs |
|---|---|
| 03_Deneyler/D25 | Frozen probability curves, affine readouts and class decisions. The model adapter requires binned counts, a checkpoint and row indices. The search uses p_last.npy, readout.npz and the associated forward receipt. Build the native phase and reverse helpers with build.py and a C11 compiler. |
| 03_Deneyler/D28 and D29 | Shared offsets, minimum changed counters and randomized search. Supply the D25 SHD_71001 arrays and phase results. The randomized sampler also needs a local shared build of trials.c. |
| v9_experiments/timing | Fixed-count reversals on the same frozen arrays. The timing C helper includes the D25 prefix arithmetic and needs a local shared-library build. The pure Python reference enumerates selected checks independently. |
| v9_experiments/stream_calibration | Full SSC and SHD replay summaries, mixed and speaker orders and equal-budget risk comparisons. Restore the D11B model files, D25 folder and the last_* and allcarry_* caches. The optional validation root is inputs/validation. |
| v9_experiments/application | HAPT filtering, windowing, paired summaries and subject contrasts. Supply the UCI HAR and HAPT archives, source experiment model records and normalization statistics under inputs/har following probe.py and prepare.py. Scientific Python dependencies include NumPy, scipy and PyTorch. |
| 03_Deneyler/D27, v9_experiments/external and D32/mnist | Study adapters and integer checks for the two MNIST conversions. The pinned input hashes are in the D27 adapter. Supply the separate SpikingJelly distribution and weights, MNIST, conversion outputs and saved current and state arrays. The portable GPU path takes a separately frozen input cache. |
| v9_experiments/D32/ssc | Nested 64-predecessor audit and resident timing comparison. Requires the frozen panel, three per-model packs, input digest manifest and original protocol. The CUDA forward pass uses binary64. The analysis uses the D25 C routines and a separately built native library. The portable solver can compile on Linux using GCC. |
| v9_experiments/D33 | Signed LIF arithmetic, roundoff enclosures, the independent four-step network implementation, pair-grid enumeration and timing. The original capture pipeline is excluded. Supply the frozen cur, v, spikes, reset and other run-specific inputs. For the separate implementation use the pinned CIFAR-10 parquet file and DeepEISNN VGG8 checkpoint. Dependencies include PyTorch, NumPy, safetensors, PyArrow and Pillow. |
| v9_experiments/D34 | Full raw box, independent CPU check, partitions and timing. Supply D33 state and threshold arrays with the original digest record and the saved grid witnesses. The independent audit also expects D33/lean/SignedLIF.lean, lean.log and lean.json. Their companion proof files are SignedLIF.lean, SignedLIF.txt and SignedLIF.json. |
| v9_experiments/kv260_physical/audit | Offline reconstruction and response checks. Supply the frozen replay coefficients, event payload, protocol vectors and local receipt folder. The historic firmware and device-control tools are excluded. |

On systems expecting the original native library names, build the C sources as shared libraries with optimization and floating contraction disabled. The project used Python, NumPy and PyTorch, including PyTorch 2.7.1 with CUDA 11.8 on the local RTX 4070 Laptop GPU. A CPU-only check of the released summary tables requires no accelerator. These are selected analysis programs. The offline checks require no training, cloud service or board configuration.

## Provenance and rights

See RIGHTS.md and inventory.csv. The inventory records source hashes, release hashes and packaging edits below analysis_sources. The two Lean receipts also used by the analysis are kept once, in proofs/Layers.txt and proofs/LeaveOneOut.txt. The distributed consistency checker operates directly on the tables. Running every original experiment additionally requires the excluded inputs and original execution conditions.

## Replaying longer histories and checking session counts

D48_sequences contains frozen protocols, script sources, compact numerical inputs, the six-command example and tables of paired comparisons. It distinguishes archived presentation orders from freshly drawn orders of previously available commands. D48_count contains the session-level observations, classification checks and participant intervals for both ways of choosing phone windows. The count reference is the sum of firing probabilities over the windows actually processed. The two window choices share participants.

Run `python -B check.py` once from each of D48_sequences and D48_count with NumPy installed. These programs verify the released measurements and summaries. Full new model inference also requires the original recordings and model files. The tables do not give a guarantee on unseen histories.

## Reset location and connected speech

The additional directories contain their own protocols, check programs and measurement tables. Use a temporary copy of the study directory for replay. D49_phone covers the 64 counters in the movement classifier, with 12 matched orders per model for the randomized rules. D49_speech covers 6,144 counters in the command classifiers and five shared orders. Only the movement study uses the score sensitivity order. D50_audio contains the separate connected digit study, the isolated models and the adaptation control, sharing one detector and all detected windows. Local design records document which findings were known at the time. These are exploratory studies.

Run `python -B check.py` in each of these three directories. In D49_phone also run `python -B check_secondary.py` and `python -B plotdata.py reproduced.csv`. The last file should agree with figures/fig4.csv. For D50_audio the calculations cover all 343 estimates and intervals. D50_audio/independent_check.json records the independent recomputation on the first connected utterance of each speaker. Running inference again requires separate model parameters and access to the datasets. The release contains no raw audio, detector weights or original data archives.
