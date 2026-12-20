# Rights and scope

The [MIT license](../LICENSE) applies to the authors’ original code. The authors’ generated research tables are available under [CC BY 4.0](../DATA_LICENSE.md). See the repository data license for scope and attribution. Other materials retain their original terms. This includes external software, fonts embedded in exported figures and third-party datasets. A reference, digest or adapter does not grant rights to those resources.

This release contains study-authored analyses, derived measurements, figure assets and proof records. It excludes raw audio, sensor streams, original images, input archives, model weights, checkpoints, vendor tools, native executables, device drivers and third-party code repositories.

The released tables use numerical indices to pair outcomes and to resample participants or speakers. They contain no names or contact information. In the public version of `source_data/selective_paired.csv`, the speaker column uses the same ranks as `source_data/speech_cases.csv`. This replaces the speech corpus tokens while preserving every grouping, label and prediction. No token-to-rank lookup is distributed.

Raw reproduction requires separately authorized access to the relevant datasets and models. These include SHD, SSC, UCI HAR, HAPT, MNIST, CIFAR-10, N-TIDIGITS18 and TIDIGITS. The SpikingJelly and DeepEISNN analyses require independent copies of the upstream software and model parameters. External Lean packages are governed by their respective licenses. See the [reproduction notes](REPRODUCTION.md) and [proof guide](proofs/README.md) for dependencies.
