# Temporal FL Defence

A server-side defence that detects slow, persistent poisoning in cross-silo federated learning. It accumulates evidence across rounds and protects each client's baseline from contamination by that client's own updates.

**Status:** early development. The files in this repository are placeholders, so nothing runs yet and there are no results.

## Project layout

```text
configs/          Experiment settings (YAML); every run is defined here
  datasets/       One file per dataset
  experiments/    One file per experiment, e0 to e9
src/temporal_fl/  The Python package
  data/           Dataset loading and client partitioning
  models/         Model architectures
  federation/     Client training and the server loop
  attacks/        One file per attack
  detector/       The proposed detector, one file per stage
  defences/       The proposed defence and comparison baselines
  metrics/        Utility, detection, stealth and cost metrics
  analysis/       Results to tables and figures
  theory/         Analytical results and numerical checks
scripts/          Command-line entry points
slurm/            Cluster job scripts
tests/            Automated tests
docs/             Setup, cluster, experiment and security notes
data/             Datasets (not committed)
results/          Run outputs (not committed)
logs/             Job logs (not committed)
```

## Documentation

- [Setup](docs/SETUP.md)
- [Running on a cluster](docs/CLUSTER.md)
- [Experiments](docs/EXPERIMENTS.md)
- [Reproducibility](docs/REPRODUCIBILITY.md)
- [Security and pre-publication checklist](docs/SECURITY.md)
