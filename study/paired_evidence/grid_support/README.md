# Independent initial states for the 921 matched certificates

The compressed NumPy file `grid_states.npz` contains three arrays. Each row is keyed by training seed (`seed`) and zero-based panel position (`row`) in the parent table `ssc_panel_witnesses.csv`. The uint8 array `u8` has dimensions 921 × 6 × 1,024 in case, hidden-layer and neuron order. Divide each numerator by 256 to recover the starting value. Keep the filter states at reset. Each example has its own initial state.

These are the original selected settings for cases certified under the 65 earlier-layer contexts. The archive uses 919 settings from the first search and the two independently replayed follow-up settings at panel row 264 for seeds 123 and 999. These settings deliberately allow all six layers to vary independently. They need not arise from any recorded predecessor.

Run `python -B check_states.py` with NumPy installed and leave the parent CSV in place. The script verifies each setting against its recorded SHA256 digest in layer-major, neuron-minor order. It checks the stored vectors without replaying the classifier. The parent documentation describes the earlier score checks. No recordings, labels, speaker identities or network weights are included in this file.
