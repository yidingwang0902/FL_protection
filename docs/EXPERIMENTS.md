# Experiments

## Experiment catalogue

Files are in `configs/experiments/`. Counts below were checked against the current YAML on 16 November 2026; each run is one variant and seed. Counts are workload descriptions, not completion status.

| File stem | Dataset | Rounds | Runs | Question |
| --- | --- | ---: | ---: | --- |
| `e0_smoke` | Synthetic | 3 | 1 | Does the harness run end to end? |
| `e1_stealth_audit` | Fashion-MNIST | 40 | 11 | How often do attacks pass the selected per-round checks? |
| `e2_main_comparison` | Fashion-MNIST | 100 | 810 | How do attacks, aggregators and detection baselines compare? |
| `e3_heterogeneity` | Fashion-MNIST | 100 | 432 | What changes at two non-IID levels? |
| `e3_heterogeneity_cifar10` | CIFAR-10 | 200 | 432 | Does the heterogeneity comparison transfer to a harder task? |
| `e4_ablation` | Fashion-MNIST | 100 | 189 | What does each detector stage contribute? |
| `e5_protection_phase` | Fashion-MNIST | 100 | 144 | How do ramp rate, baseline rate and protection interact? |
| `e6_composition` | Fashion-MNIST | 100 | 189 | What changes when detection is combined with robust aggregation? |
| `e7_adaptive_frontier` | Fashion-MNIST | 100 | 81 | How much damage can the adaptive attacker cause at different score budgets? |
| `e8_sensitivity` | Fashion-MNIST | 100 | 192 | How sensitive is the detector to individual hyperparameters? |
| `e9_scale` | CIFAR-10 | 200 | 245 | What changes with 100 clients and ResNet-18? |
| `e9_scale_femnist` | FEMNIST | 200 | 245 | What changes with 100 writer-partitioned clients? |

Recompute a grid before submission rather than relying on this table:

```bash
python scripts/generate_grid.py --config configs/experiments/e3_heterogeneity.yaml
```

## Suggested execution order

1. **Environment:** `e0`, then one timed real-data run.
2. **Initial cluster evidence:** the two `e3` grids, with their clean controls. `e1` provides a separate attack diagnostic; its settings differ, so it does not establish stealth for every later experiment.
3. **Mechanism and comparison:** `e2`, `e4`, `e5` and `e6`, informed by the initial evidence.
4. **Stress and scale:** `e7`, `e8` and the two `e9` grids after runtime, calibration and initial behaviour have been reviewed.

Each phase can produce useful diagnostic evidence. Completing a grid alone does not validate the method or its reporting pipeline.

Settings marked "not calibrated" in a file's comments must be checked against its clean
runs before its results are used.

## Configuration rules

- Merge order is `base.yaml`, dataset includes, then experiment settings and grid overrides.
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
- Cost: mean seconds per round for client training and for aggregation, and peak GPU memory. The defence timer currently excludes server root-data training and `begin_round` work.

Detection summaries also include attacker and honest flag rates over monitored client-rounds. Mean delay is conditional on detection; always inspect it together with TPR. Passing the norm, cosine and Krum range checks is an operational audit criterion, not proof of statistical indistinguishability.

## Seeds and statistics

Runs with the same seed share their data partition, model initialisation, malicious
clients and honest training randomness. Defences are therefore compared seed by seed:
`temporal_fl.analysis.statistics` gives Student-t intervals and paired t and Wilcoxon
tests.

The current standard accuracy table reports mean and standard deviation, not confidence intervals; the statistical helpers are separate. Review parameter grouping, missing seeds and the distinction between detection and aggregation before interpreting generated outputs.
