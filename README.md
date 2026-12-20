# Decision stability in spiking networks

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25461991.svg)](https://doi.org/10.5281/zenodo.25461991) · [![Verify study](https://github.com/DrCanD/spiking-decision-stability/actions/workflows/verify.yml/badge.svg?branch=main)](https://github.com/DrCanD/spiking-decision-stability/actions/workflows/verify.yml) · [Release 1.0.1](https://github.com/DrCanD/spiking-decision-stability/tree/v1.0.1) · [Cite the software](CITATION.cff) · [Data guide](study/source_data/README.md)

**Can the same recording get two different labels from the same network?** A speech classifier heard the word *two* after two different sequences. It answered *two* after one sequence and *six* after the other. Only the state retained from the earlier words changed.

Across 183,438 presentations of spoken commands, **5.87% of decisions changed** while accuracy fell by **0.007 percentage points**. The figure below shows how gains and losses nearly cancelled.

![A classifier labels the same recording two or six depending on its history. Across 183,438 presentations, 3,389 correct answers were lost, 3,376 gained and 4,000 switched between wrong labels.](study/figures/fig1.png)

Research companion to *Decision stability in spiking networks depends on which neurons retain state* by İsmail Can Dikmen, İstinye University.

## Try the decision test

Clone this repository or [download the tagged source](https://github.com/DrCanD/spiking-decision-stability/archive/refs/tags/v1.0.1.zip) and open its root directory. The first example uses just the Python standard library.

```sh
python -B examples/counter_stability.py
```

Two neurons can fire the same number of spikes at different times. The [eight-step example](examples/README.md) computes the worst margin for each starting state using exact fractions. It returns a counterexample for one decision and certifies another. With fixed currents into the final hidden layer, independent starting states and an affine readout, a separate minimum for each neuron suffices. A certificate preserves a label even if that label is wrong.

## Check the numerical results

Use a fresh Python 3.12 environment. The CPU checks need NumPy and run offline after installation.

```sh
python -m pip install -r requirements.txt
python -B scripts/verify.py
python -B scripts/verify.py --full
```

The quick check verifies file integrity and reports key results. The full check runs 16 programs in a temporary directory and compares five regenerated plot tables byte for byte. No GPU, board or dataset download is needed. The [verification script](scripts/verify.py) checks the archived proof records. Compiling the formal proofs separately requires [Lean 4.19.0 and the pinned dependencies](study/proofs/README.md).

| Question | Main observation | Evidence |
| --- | --- | --- |
| How often does earlier speech change a label? | 10,765 of 183,438 presentations (5.87%) | [Figure 1](study/figures/fig1.pdf) · [Order summaries](study/source_data/ssc_carry_orders.csv) |
| Which decisions survive every permitted final state? | 921 of 1,494 targets (61.65%) with reset and 64 recorded earlier states | [Table 1 guide](study/source_data/README.md) · [Equations and proofs](study/proof_map.md) |
| Did the proposed reversals work? | All 424 image reversals and all 194 digit reversals were reproduced | [Figure 3](study/figures/reversals.pdf) · [Integer replay](study/figure_replay/README.md) |
| Which 16 counters should be reset? | On phone motion data, 6.35% disagreement with full reset after selection by influence, versus 11.99% for random selection in the same layer | [Figure 4](study/figures/fig4.pdf) · [Phone results](study/D49_phone/README.md) |
| Do two equally accurate reset policies agree? | Both got 1,531 of 1,840 digits right (83.21%). Their decisions differed on 12 (0.65%) | [KV260 analysis](study/D51_reset/README.md) · [112 measurement rows](study/source_data/kv260_reset_policies.csv) |

In the KV260 comparison, the paired net energy difference for resetting the first layer minus resetting the last was −1.296 µJ per recording (95% interval −3.069 to +0.289). The measurement leaves open a small advantage for either policy. The uncertainty calculation uses 28 matched groups. Repeating the recordings to measure power does not increase the number of distinct speech examples.

## Reproduce and extend

- [Study map](study/README.md) links the speech, image, motion and hardware experiments to the analysis scripts.
- [Figure and input guide](docs/reproduction.md) lists the MATLAB commands and links to the dataset providers.
- [Detailed dependencies](study/REPRODUCTION.md) describe how to work with saved model outputs and the original analysis modules. Running inference from scratch requires separately obtained datasets, checkpoints and intermediate arrays. A physical rerun also requires the programmed circuit and board setup.
- [Earlier CRISP and CLEAR software](https://github.com/DrCanD/crisp-clear-training-and-deployment) documents the training and deployment framework. The state retention analyses are maintained here.

## Citation and reuse

For the archived software and source tables, cite Dikmen, İ. C. (2026). *Decision stability in spiking networks depends on which neurons retain state* (Version 1.0.1). Zenodo. [10.5281/zenodo.25461991](https://doi.org/10.5281/zenodo.25461991).

Use [CITATION.cff](CITATION.cff) and record the release or commit used. The author's software is available under the [MIT license](LICENSE). The author's generated numerical tables are available under [CC BY 4.0](DATA_LICENSE.md). [Third-party terms and exclusions](study/RIGHTS.md) apply to external material.
