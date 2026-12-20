# Training with variable counter values reduces the effect of carryover

This exploratory control asks what additional protection comes from varying the initial counter values during a short adaptation of a pretrained classifier. The primary comparison pairs two copies of each of ten CRISP checkpoints. Both copies see identical UCI HAR training examples in the same order, use discrete spikes, and take 184 updates. One starts every counter at 0.5. The other draws an independent uniform value in [0,1) for each presentation, layer and neuron. Both approaches use the probability derivative as a straight through approximation. The frozen models provide a separate reference.

The local specification in [protocol.md](protocol.md) predates fitting. Previously measured outcomes for the frozen models on fixed windows were known. The time stamp documents the sequence of work and does not constitute external preregistration.

## Results

All ten networks processed each HAPT window. A change means that the network predicted a different label with both layers' counters carried from the previous window than it predicted after resetting those counters. All filters restarted at each window. Both counter policies started from 0.5 at the first window in each session. Accuracy uses only windows covered throughout by one of six activities. Every other complete window still affected the counter state and counted toward disagreement.

| Window source | Training | Changed decisions | Reset accuracy | Carry accuracy |
|---|---|---:|---:|---:|
| Fixed | Frozen | 3,661 / 25,310 (14.46%) | 87.71% | 83.72% |
| Fixed | Centered | 2,750 / 25,310 (10.87%) | 90.50% | 88.10% |
| Fixed | Random | 2,458 / 25,310 (9.71%) | 90.31% | 88.62% |
| Triggered | Frozen | 959 / 5,920 (16.20%) | 82.09% | 76.43% |
| Triggered | Centered | 745 / 5,920 (12.58%) | 85.82% | 82.09% |
| Triggered | Random | 669 / 5,920 (11.30%) | 85.71% | 82.67% |

The fixed analysis has 2,531 windows, including 1,440 stable windows (14,400 accuracy judgments). The D40 detector produced 592 windows, including 359 stable windows (3,590 accuracy judgments). It used only prior sensor readings to choose windows. Both analyses reuse the same nine test participants and 19 sessions. They probe two ways of selecting inputs from these recordings. The detector has false alarms and can leave gaps between windows. In those gaps the counters retain their values.

Varying counter values reduced disagreement by 1.15 percentage points on fixed windows (paired participant 95% interval 0.70 to 1.68) and 1.28 points on triggered windows (0.51 to 1.99). Nine of ten paired networks improved in each case. One tied on fixed windows and one went in the other direction on triggered windows. This benefit depends on the policy. When only the last layer carried, disagreement increased by 0.18 and 0.37 points, respectively.

All models predicted all six classes under every policy. After random adaptation, balanced accuracy on stable windows was 90.39% after reset and 88.58% with carry for fixed windows, and 85.79% and 83.13% for triggered windows. Across all ten randomly adapted models in each stream, carrying both layers still reduced accuracy relative to resetting. The pooled losses were 1.69 points (0.87 to 2.67) and 3.04 points (2.40 to 4.01). The extra training tested independent initializations. It gives no estimate of what would happen with longer optimization or training directly on sequential histories.

## Recreate tables from the included counts

Run in this directory with Python 3 and NumPy. No model or sensor data are needed.

```
python analyze.py
python check.py
```

For each stream, the files carry a fixed or detected prefix.

- `*_counts.csv` holds one aggregate row per checkpoint, training arm, evaluation policy and coded participant cluster. It contains no sensor samples, source participant identifiers or per-window labels. The columns class, hit and pred count true stable labels, correct stable predictions and all predicted labels by class, respectively. Lost and gained are correct-to-incorrect and incorrect-to-correct changes relative to resetting the same checkpoint. The remaining changed stable decisions switch between two wrong labels.
- `*_summary.csv` pools counts. `*_seeds.csv` separates networks. Balanced accuracy averages stable-class recall across classes. Largest class percentage uses all predicted labels.
- `*_within.csv` records estimates, descriptive seed ranges and 95% participant intervals. `*_contrast.csv` compares the first training arm with the arm in the minus column. Differences are percentage points. Accuracy difference versus reset compares each policy to its own reset accuracy. The contrast for that metric compares two such differences.
- `*_checks.csv` records input file hashes and numerical comparisons. In both streams all 30 models were evaluated with two separate implementations at reset on the first 32 windows. The largest score discrepancy was below 8 × 10⁻¹⁵. The archived fixed-window predictions and scores matched across all 75,930 frozen comparisons (10 networks × 3 policies × 2,531 windows). A separate D40 replay also matched all 17,760 frozen predictions for detected windows.
- `models.csv` records checkpoint and analysis-specification hashes. `optimization.csv` records losses, update counts and hashes of the paired example order.

The cluster bootstrap draws nine participants with replacement 20,000 times. Each draw keeps all paired networks, training arms, sessions and policies together and divides pooled event counts by pooled denominators. Intervals are the 2.5th and 97.5th percentiles conditional on these ten models. The checkpoint range is reported separately. The D40 analysis of frozen models used a different bootstrap seed. Small differences between the two sets of interval endpoints reflect that Monte Carlo choice.

## Refit and evaluate with local inputs

The full run used CPU, Python 3.12.3, NumPy 2.4.4, SciPy 1.16.0 and PyTorch 2.7.1. The archived inputs and weights are separate from this release. Run the following commands on a working copy. The output tables will be regenerated. Substitute local paths for the uppercase path arguments.

```
python train.py --archive ARCHIVE --private PRIVATE
python evaluate.py --archive ARCHIVE --private PRIVATE --fixed FIXED_NPZ --baseline ARCHIVED_RUNS --detected DETECTED_NPZ
python analyze.py
python check.py
```

The archive must contain the original split metadata at `outputs/extension/har_data.json`, training arrays x, y, u at `work/extension/har_train.npz`, and the ten `crisp_SEED.pt` checkpoints with corresponding `pred_crisp_SEED.json` hashes in `outputs/extension/har`. The fixed input is the original HAPT stream file, with lane zero selected. The directory of archived runs contains `stream_SEED.npz` files. Each input has chronological arrays x (windows × 8 × 128), user, session, start and label. Stable labels run from 0 to 5. A value of −1 excludes the window from accuracy alone. The detected input comes from D40. Either input can be evaluated separately. The private output directory stores adapted weights and per-window predictions and should be kept separate from these aggregate files.

Original networks used the 17 training participants. Four validation and nine test participants were disjoint from those 17. Fine tuning used only the 5,867 training records. The script checks data and model hashes, the participant split, batch order, starting states, class arithmetic and frozen reference scores. The two adapted arms share all optimizer settings and the same fixed normalization statistics. Their gradients differ as a consequence of the different spike sequences.
