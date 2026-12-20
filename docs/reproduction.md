# Reproducing the decision tests

## Choose a starting point

| Goal | Command from the repository root | Inputs |
| --- | --- | --- |
| Understand equation (1) | `python -B examples/counter_stability.py` | Standard library |
| Check headline numbers and file hashes | `python -B scripts/verify.py` | [NumPy](../requirements.txt) |
| Check the archived analyses and regenerate five plot tables | `python -B scripts/verify.py --full` | Same environment |
| Inspect all paired hardware contrasts | `python -B study/D51_reset/check.py --json` | [KV260 table](../study/source_data/kv260_reset_policies.csv) and NumPy |
| Rebuild the proofs | Follow the [Lean instructions](../study/proofs/README.md) in a separate working copy | Lean 4.19.0 and pinned packages |

Use a fresh checkout for the checks. The verifier compares exact file bytes, including line endings. It copies the checked records to a temporary directory. A mismatch after editing a study file is expected.

## Read the evidence

1. **Observed decisions.** Compare each presentation with the same network's label after reset. [The speech summaries](../study/paired_evidence/README.md) distinguish a lost correct answer from a change between two wrong labels.
2. **Permitted decisions.** The [proof map](../study/proof_map.md) explains what stays fixed as the final state varies. For the wider search, [921 sets of counter values](../study/paired_evidence/grid_support/README.md) demonstrate possible reversals. A recorded history need never produce a constructed state.
3. **Physical decisions.** The board reported class scores and layer totals. The [spike raster](../study/figure_replay/README.md) uses integer reconstruction. The [energy comparison](../study/D51_reset/README.md) uses separate power measurements. The four policies share the same 28 groups.

## Rebuild the figures

Copy the [figures directory](../study/figures/) to a working directory outside the verified tree. Open that copy in MATLAB with Times New Roman installed. The scripts read the CSV files beside them and write outputs in the same directory.

```matlab
make_fig1
make_fig2
make_reversals
make_fig4
```

The third command generates the composite Figure 3. Its inputs are `fig3.csv`, `fig5.csv` and `fig5_raster.csv`. The single-panel source files are retained for provenance. The article uses four figures. The original MATLAB plots use the Okabe–Ito palette.

## Obtain the original inputs

The data providers set access and reuse conditions. Original input data and third-party weights are excluded. Use the identifiers and checkpoints specified in the [experiment notes](../study/REPRODUCTION.md) to distinguish model versions.

| Material | Provider or upstream project |
| --- | --- |
| Spiking Heidelberg Digits and Spiking Speech Commands | [Zenke Lab](https://zenkelab.org/resources/spiking-heidelberg-datasets-shd/) |
| Connected digits | [Institute of Neuroinformatics, N-TIDIGITS18](https://sensors.ini.ch/datasets) |
| Motion | [UCI HAPT](https://doi.org/10.24432/C54G7M) and [UCI HAR](https://doi.org/10.24432/C54S4K) |
| Image inputs | [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and [MNIST](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) |
| Image models | [DeepEISNN](https://github.com/vwOvOwv/DeepEISNN), [VGG8 model files](https://huggingface.co/vwOvOwv/DeepEISNN) and [SpikingJelly revision](https://github.com/fangwei123456/spikingjelly/tree/83b836be696cf87f556ab086d6a5897099f9a437) |

## Limits of this release

The CPU checks recompute quantities from the supplied records. They do not retrain models or replace inference, Lean compilation or the board measurements. Some deeper analyses require the authors' model checkpoints, frozen intermediate arrays, or the corresponding hardware configuration. These inputs and individual power samples are outside this release. The [earlier software archive](https://doi.org/10.5281/zenodo.23239552) documents the CRISP and CLEAR framework. It predates the decision stability experiments.
