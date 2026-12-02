# Experiments

## Experiment catalogue

Files are in `configs/experiments/`. The counts describe the randomized configuration workload as of 23 November 2026. Each run uses one variant and one seed. The results folder for each configuration ends in `_randomized`, for example `results/e2_main_comparison_randomized/`.

| File stem | Dataset | Rounds | Runs | Question |
| --- | --- | ---: | ---: | --- |
| `e0_smoke` | Synthetic | 3 | 2 | Do the clean and attacked code paths run end to end? |
| `e1_stealth_audit` | Fashion-MNIST | 40 | 6 | How often do the drawn attacks pass the selected per-round checks? |
| `e2_main_comparison` | Fashion-MNIST | 100 | 108 | How do the 18 server configurations compare on the same draws? |
| `e3_heterogeneity` | Fashion-MNIST | 100 | 96 | What changes at two non-IID levels? |
| `e3_heterogeneity_cifar10` | CIFAR-10 | 200 | 96 | Does the heterogeneity comparison transfer to a harder task? |
| `e4_ablation` | Fashion-MNIST | 100 | 54 | What does each detector stage contribute? |
| `e5_protection_phase` | Fashion-MNIST | 100 | 144 | How do ramp rate, baseline rate and protection interact? |
| `e6_composition` | Fashion-MNIST | 100 | 42 | What changes when detection is combined with robust aggregation? |
| `e7_adaptive_frontier` | Fashion-MNIST | 100 | 81 | How much damage can the adaptive attacker cause at different score budgets? |
| `e8_sensitivity` | Fashion-MNIST | 100 | 96 | How sensitive is the detector to individual hyperparameters? |
| `e9_scale` | CIFAR-10 | 200 | 42 | What changes with 100 clients and ResNet-18? |
| `e9_scale_femnist` | FEMNIST | 200 | 42 | What changes with 100 writer-partitioned clients? |

Recompute a grid before submission rather than relying on this table:

```bash
python scripts/generate_grid.py --config configs/experiments/e3_heterogeneity.yaml
```

## Shared randomized scenarios

[The recorded scenario file](../configs/scenarios/recorded_attacks.yaml) reuses the three draws from the laptop benchmark. Each draw has its own seed, start round, attacker count and attack settings. Every server configuration crossed with a draw gets a zero-attacker twin at that seed and the same remaining settings.

| Seed | Attack | Start round | Attackers out of 20 | Attackers out of 100 |
| ---: | --- | ---: | ---: | ---: |
| 62581 | IPM (`epsilon=0.26`) | 7 | 2 | 10 |
| 49568 | Bounded drift (`epsilon=0.401`) | 6 | 4 | 20 |
| 47734 | Sign flip | 12 | 6 | 30 |

Experiment 5 applies the counts and start rounds to each ramp-rate setting. Experiment 7 applies them to each adaptive budget and direction. Both keep the controlled settings needed to answer their questions. The smoke test uses a separate synthetic pair that fits within three rounds. Where a baseline takes a configured Byzantine budget, the budget stays fixed across draws.

The bank preserves counts, attack types and settings together. Use within-draw comparisons to measure method differences. A count-only study would vary the count while holding the rest of the attack fixed. Use the `_randomized` experiment names when collecting the new results. The original configs are available at revision `31967da` for tracing earlier runs.

## Suggested execution order

1. **Environment:** `e0`, then one timed real-data run.
2. **Initial cluster evidence:** the two `e3` grids, with their clean controls. `e1` provides a separate attack diagnostic; its settings differ, so it does not establish stealth for every later experiment.
3. **Mechanism and comparison:** `e2`, `e4`, `e5` and `e6`, informed by the initial evidence.
4. **Stress and scale:** `e7`, `e8` and the two `e9` grids after runtime, calibration and initial behaviour have been reviewed.

Each phase can produce useful diagnostic evidence. Completing a grid alone does not validate the method or its reporting pipeline.

Settings marked "not calibrated" in a file's comments must be checked against its clean
runs before its results are used.

The expanded clean Fashion-MNIST sweep has 75 runs, including all 51 original cases. Its selector uses clean data to freeze three detector thresholds. The primary confirmation compares FedAvg, protected temporal, peer-seeded temporal, robust z and residual CUSUM on five fresh shared seeds. Each seed includes zero attackers, fixed IPM counts of one, two and six, and the two other recorded attack profiles. Two paired studies test an honest data exchange at round 12 and a pause during rounds 13–22 with activity resuming at round 23. Together these add 210 cases beyond calibration and the 809 main-grid jobs. [Calibration settings](../configs/replication/fashion_mnist/calibration.yaml) · [Submission commands](CLUSTER.md#calibrate-thresholds-before-comparing-detectors)

## Configuration rules

- Merge order is `base.yaml`, dataset includes, then experiment settings and grid overrides.
- `scenario_file` is relative to `configs/`. It supplies the seeds and attack schedules. When the experiment also has an attack grid, those entries provide the attack name and parameters to sweep. The loader pairs each non-attack setting with one clean control per draw.
- `attack_pause` specifies `start_round` and `end_round`. The scheduled clients train honestly from the first through the round before the second. The attack resumes at `end_round`. The round log records `attack_active`.
- `benign_shift` specifies a `round`, `clients` containing two distinct client IDs and a `fraction` of the smaller shard to exchange. This intervention requires a clean run. Both client sample counts and the federation's dataset stay fixed, and the log saves class counts before and after the exchange.
- A component's `params` block replaces the previous block; it is not recursively extended by the loader. YAML anchors may supply values within a file.
- Variant numbers follow the current grid order. Save the expanded listing with a batch and leave its YAML fixed while jobs are queued.
- A configuration change changes run identity. Preserve previous artifacts rather than renaming their folders to match new settings.

## Metrics

- Utility: final test accuracy and loss. A run whose aggregate stops being finite is
  marked diverged and has no final accuracy.
- Detection, per client: TPR over malicious clients from attack onset, FPR over honest
  clients (over all clients when there is no attack), delay from onset to first flag,
  first false alarm, and ROC-AUC of each client's peak score.
- Stealth: the share of attacker-rounds whose norm, cosine and Krum score lie inside
  the honest range in the same round, measured under FedAvg.
- Backdoor: the share of triggered test images, outside the target class, labelled as
  the target; currently saved in per-round records rather than the standard summary.
- Cost includes client training, aggregation, and peak GPU allocation through evaluation. New runs also report `mean_total_defence_seconds`, which includes trusted-root training and per-round defence setup.

Detection summaries also include attacker and honest flag rates over monitored client-rounds. Mean delay is conditional on detection; always inspect it together with TPR. Passing the norm, cosine and Krum range checks is an operational audit criterion, not proof of statistical indistinguishability.

For calibrated comparisons, use the fraction of honest submissions flagged from round 6. TPR by 20 active rounds requires 20 observed active rounds. A run stopping before onset has no attacker TPR or ROC-AUC. Pause flags and flags after restart have separate denominators. The recovery table counts clients who reach 90% trust at least once during the pause, among those flagged immediately before it.

## Seeds and statistics

Runs with the same seed share their data partition, model initialisation, malicious
clients and honest training randomness. Defences are therefore compared seed by seed:
`temporal_fl.analysis.statistics` gives Student-t intervals and paired t and Wilcoxon
tests.

The standard accuracy table reports mean and standard deviation. The matched table shows each attack's accuracy change from its own clean run and the clean honest flag rate. Review missing twins and the distinction between detection and aggregation before interpreting the results. The statistical helpers provide separate confidence intervals.

The FedAvg comparison reports the mean same-seed accuracy difference in percentage points and a 95% Student-t interval when at least two complete pairs are available. It lists missing FedAvg controls and divergent pairs separately. The detection table also shows how long an honest client can stay flagged, taking the longest consecutive streak per run from round 6 and then averaging across seeds.
