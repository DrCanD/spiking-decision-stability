# Study materials

These files accompany *Decision stability in spiking networks depends on which neurons retain state*. Run the offline checks from the repository root using Python 3.11 or later and the NumPy version in [requirements.txt](../requirements.txt).

```sh
python -B scripts/verify.py
python -B scripts/verify.py --full
```

The quick check verifies file hashes, checks the source tables and archived proof records, and repeats the KV260 reset analysis. The full check runs 16 programs in a temporary copy and compares five regenerated plot tables byte for byte. Neither command calls a board or downloads data.

## Find a result

| Question | Starting point |
|---|---|
| What does each column measure? | [Source tables](source_data/README.md) |
| Which claims have formal proofs? | [Equation map](proof_map.md), [Lean sources and recorded checks](proofs/README.md) |
| Do decisions change with presentation order? | [Matched predictions](paired_evidence/README.md), [held-out histories](D42_holdout/README.md) |
| How were the figures made? | [Plot data and MATLAB scripts](figures/), [replay instructions](figure_replay/README.md) |
| Which reset rules were compared? | [Phone activity](D49_phone/README.md), [speech commands](D49_speech/README.md), [connected digits](D50_audio/README.md) |
| How did reset location affect the board measurements? | [Paired KV260 analysis](D51_reset/README.md), [112 group summaries](source_data/kv260_reset_policies.csv) |

[Reproduction notes](REPRODUCTION.md) cover optional experiments and external dependencies. The [file inventory](checksums.sha256) covers every other file under this directory. [Rights and exclusions](RIGHTS.md) describe the scope of the release.
