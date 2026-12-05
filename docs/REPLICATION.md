# Replicating the experiments

Start with the [two-case synthetic smoke test](../README.md#run-a-local-smoke-test). Its audit should print `e0_smoke_randomized: 2 expected, 2 finished`. Then choose a study below. The YAML files work with the standard Python runner and Slurm scripts in this checkout. Run commands from the repository root. If you already have the saved runs, go straight to the [paper report guide](PAPER_RESULTS.md).

## Prepare the data and record the environment

Follow the [setup guide](SETUP.md) for a local environment or the [cluster runbook](CLUSTER.md) to configure your own account, modules, GPU and storage paths. Use a clean Git checkout. Record its commit with `git rev-parse HEAD`. Point `RESULTS_DIR` at a fresh directory for your replication. Prepare the datasets once on a machine with download access.

```bash
python scripts/download_data.py fashion_mnist cifar10
python scripts/verify_environment.py --dataset fashion_mnist
python scripts/verify_environment.py --dataset cifar10
```

The archived Fashion-MNIST calibration ran on an NVIDIA A100 40 GB with Python 3.11.3, PyTorch 2.1.2, torchvision 0.16.2, CUDA 12.1, NumPy 1.25.1, SciPy 1.11.1, pandas 2.0.3, PyYAML 6.0 and Matplotlib 3.7.2. The extended baseline grid used scikit-learn 1.3.1 for HDBSCAN. Run `python scripts/verify_environment.py --require-gpu --require-flame` on the allocated node before that grid. The version ranges in [requirements.txt](../requirements.txt) support multiple environments. Compare the actual versions, GPU and [dataset fingerprints](REPRODUCIBILITY.md#reference-dataset-fingerprints) in each run's `provenance.json` when interpreting differences.

## First real-data comparison

Run the clean Fashion-MNIST pair on a GPU. Both methods use the same 20 clients, seed, local training and 100 rounds. Variant 0 averages the updates. Variant 12 uses the protected temporal detector. The settings hashes let you verify which comparison you ran even if your hardware produces slightly different accuracy.

```bash
python scripts/run_experiment.py --require-gpu --config configs/experiments/e3_heterogeneity.yaml --seed 62581 --variant 0
python scripts/run_experiment.py --require-gpu --config configs/experiments/e3_heterogeneity.yaml --seed 62581 --variant 12
```

| Method | Expected run ID | Recorded final accuracy |
| --- | --- | ---: |
| FedAvg | `5e7c18b456eb` | 89.70% |
| Protected temporal | `c9eddfa89bb5` | 89.73% |

Open `summary.json` under `<RESULTS_DIR>/e3_heterogeneity_randomized/seed62581-<run ID>/`. The temporal run first flagged an honest client at round 6. Accuracy alone hides the 239 honest updates that received zero weight during rounds 6–100.

## Fashion-MNIST threshold study

**Calibration.** The 75 cases combine 25 detector settings with seeds 1201–1203. All clients are honest. Score rounds 6–100, then select the threshold for each detector whose mean honest flag rate is closest to 5%. Preview the grid before submitting. Run the audit and selector **after the array finishes**, in the same environment and results directory.

```bash
source slurm/env.sh
cfg=configs/replication/fashion_mnist/calibration.yaml
python scripts/generate_grid.py --config "$cfg"
bash slurm/submit_grid.sh "$cfg" 2
```

```bash
python scripts/analysis/audit_results.py --config "$cfg"
python scripts/analysis/calibrate_thresholds.py --config "$cfg" --target 0.05 --from-round 6
```

Expect 75 finished runs and a `calibration.json` in the experiment's output directory. The original temporal choice was 256 with 286 flags among 5,700 honest updates. At threshold 12 there were 767 flags. The denominator is 20 clients × 95 scored rounds × 3 seeds. Count a client separately if asking whether it was *ever* flagged.

**Matched norm baseline.** The norm-based CUSUM has its own 21-case clean sweep (seven thresholds, three seeds). Its selection target was the observed temporal-256 calibration rate, 286/5,700. Submit this grid and wait for its terminal summaries.

```bash
bash slurm/submit_grid.sh configs/replication/fashion_mnist/calibration_norm.yaml 2
```

Then audit the sweep and reproduce the original threshold selection.

```bash
cfg=configs/replication/fashion_mnist/calibration_norm.yaml
python scripts/analysis/audit_results.py --config "$cfg"
python scripts/analysis/calibrate_thresholds.py --config "$cfg" --target 0.05017543859649123 --from-round 6
```

In `calibration.json`, check that the tested rates bracket the target and that the closest rate is within one percentage point. The original selection was 40. For an independent recalibration, use the clean temporal rate from your own run and record the choice before examining held-out outcomes.

**Held-out comparison.** Three grids reproduce the 40-case study using seeds 36101–36105. Each method sees both an all-honest run and the recorded six-client sign-flip condition from round 12.

```bash
bash slurm/submit_grid.sh configs/replication/fashion_mnist/heldout_primary.yaml 1
bash slurm/submit_grid.sh configs/replication/fashion_mnist/heldout_threshold12.yaml 1
bash slurm/submit_grid.sh configs/replication/fashion_mnist/heldout_norm.yaml 1
```

The primary file contains 20 FedAvg and temporal-256 cases. The other files add ten temporal-12 and ten norm-40 cases. Pair methods within seed and condition. Count honest updates with zero weight in rounds 6–100 and distinct affected clients first flagged in rounds 12–31 and by round 100. Report final accuracy per seed. If a run diverges, retain its outcome and compare accuracy at the last shared finite evaluation.

The [broader confirmation procedure](CLUSTER.md#calibrate-thresholds-before-comparing-detectors) generates its configuration from your calibration results. With the original selections its primary grid includes the 20 cases in `heldout_primary.yaml`. Run overlapping grids sequentially. Use separate results roots for independent audits of a subset and a full grid, because the audit checks for unexpected cases as well as missing ones.

## Other comparisons

Each row gives the YAML stem and number of runs. Pass any file to the same preview, submission and audit commands shown above. For the full E0–E9 study, see the [experiment catalogue](EXPERIMENTS.md).

| Dataset | Files and number of runs | What changes |
| --- | --- | --- |
| [Fashion-MNIST](../configs/replication/fashion_mnist/) | `sign_flip_repeat` (24), `iid_control` (24) | FedAvg and protected temporal on fresh seeds, plus controls with randomly mixed client data |
| Fashion-MNIST | `core` (72), `extended` (120) | Six core and ten further baseline configurations on the matched reference cases |
| Fashion-MNIST | `counts` (48), `families` (24), `backbone` (24) | Number of affected clients, type of simulated disturbance, or classifier architecture |
| Fashion-MNIST | `timing_onset` (24), `timing_pause` (12), `timing_honest_shift` (12) | Early or late onset, a pause and restart, or a change in honest client data |
| [CIFAR-10](../configs/replication/cifar10/) | `reference` (4), `lr001` (12), `uneven` (6) | Clean training stability at learning rates 0.05 and 0.01, median and trimmed-mean baselines, and a more uneven client split |
| CIFAR-10 | `reference_pause_off` (6) | Clean reference-pause comparison against the six protected temporal runs from `lr001` and `uneven` |

For the original CIFAR-10 clean pilot, use the two commands under “First real-data comparison” with `configs/experiments/e3_heterogeneity_cifar10.yaml`. Seed 62581 at learning rate 0.05 yielded FedAvg run `4472a19cc021` (200 rounds, 73.00%) and protected temporal run `7cdd8304f5f9` (diverged at round 183). The `reference` grid adds the other two seeds at this rate. It shares its experiment name with the full E3 CIFAR-10 grid. Give the four-case subset its own results root for a standalone audit.

## Reference-pause comparisons

**Fashion-MNIST.** Use the three clean protected temporal cases in `iid_control.yaml` as controls. The [pause-off grid](../configs/replication/fashion_mnist/iid_reference_pause_off.yaml) adds one partner for each of seeds 70401–70403. Each arm uses the same randomly mixed partition and threshold 12. Count honest updates at zero weight in rounds 6–100 and the longest uninterrupted exclusion per client.

```bash
bash slurm/submit_grid.sh configs/replication/fashion_mnist/iid_control.yaml 2
bash slurm/submit_grid.sh configs/replication/fashion_mnist/iid_reference_pause_off.yaml 2
```

**CIFAR-10.** Use the six protected temporal controls in `lr001.yaml` and `uneven.yaml` at learning rate 0.01. If you already have both control grids from this checkout, submit only the third command. Keep all three experiment directories under the same results root.

```bash
bash slurm/submit_grid.sh configs/replication/cifar10/lr001.yaml 2
bash slurm/submit_grid.sh configs/replication/cifar10/uneven.yaml 2
bash slurm/submit_grid.sh configs/replication/cifar10/reference_pause_off.yaml 2
```

After the controls finish, check the partners with `status`. Once all partners have terminal summaries, `score` prints one CSV row for each seed and partition. Each pair differs in the reference-pause switch and output name. A completed pair has 3,900 honest updates per arm in rounds 6–200. If a partner stops early, the row reports both statuses and compares the common rounds.

```bash
python scripts/analysis/cifar_reference_pairs.py status --config configs/replication/cifar10/reference_pause_off.yaml
python scripts/analysis/cifar_reference_pairs.py score --config configs/replication/cifar10/reference_pause_off.yaml
```

## Check and report a finished grid

For example, after all 12 low-learning-rate CIFAR-10 cases have terminal summaries:

```bash
python scripts/analysis/audit_results.py --config configs/replication/cifar10/lr001.yaml
python scripts/analysis/make_tables.py cifar10_clean_lr001
python scripts/analysis/make_figures.py cifar10_clean_lr001
```

The audit uses the YAML path. The table and figure scripts use the experiment's `name` field. Preserve each run's config, provenance, round log and summary to allow independent checking. Slurm's `COMPLETED` state describes the job process. Use the summary's `status` and `rounds_completed` to determine whether training reached the planned final round. [Artifact guide](REPRODUCIBILITY.md)
