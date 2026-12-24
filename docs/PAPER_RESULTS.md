# Rebuilding the paper comparisons

The reporting script reads saved experiment logs on a CPU. You can run it on your laptop after training on a cluster. Start with the [replication guide](REPLICATION.md) to install the project, download the data and train a study.

## Choose a comparison

Each name in the first column is an argument to `scripts/analysis/paper_results.py`. Counts refer to the cases used in that report. Some training grids also include other experiments.

| Report | Training inputs | Cases used | Question |
| --- | --- | ---: | --- |
| `pilot` | [E3 Fashion-MNIST](../configs/experiments/e3_heterogeneity.yaml), seed 62581, variants 0 and 12 | 2 | Does an honest client keep contributing even when final model accuracy is high? |
| `iid-pause` | Clean protected temporal cases in [IID control](../configs/replication/fashion_mnist/iid_control.yaml) and their [pause-off partners](../configs/replication/fashion_mnist/iid_reference_pause_off.yaml) | 6 | On randomly mixed Fashion-MNIST data, do clients regain weight when the reference keeps updating? |
| `uneven-pause` | Full temporal detector and its pause-off variant from the [Fashion-MNIST ablation](../configs/experiments/e4_ablation.yaml) | 12 | With uneven client data, what changes when only the reference-pause switch changes? Each seed has one clean and one disturbed case per arm. |
| `cifar-pause` | Protected temporal controls from [CIFAR-10 learning-rate study](../configs/replication/cifar10/lr001.yaml) and [uneven split](../configs/replication/cifar10/uneven.yaml), plus their [pause-off partners](../configs/replication/cifar10/reference_pause_off.yaml) | 12 | Does the clean pause comparison carry over to CIFAR-10 at learning rate 0.01, across two client splits? |
| `heldout` | [FedAvg and temporal 256](../configs/replication/fashion_mnist/heldout_primary.yaml), [temporal 12](../configs/replication/fashion_mnist/heldout_threshold12.yaml) and [norm CUSUM 40](../configs/replication/fashion_mnist/heldout_norm.yaml) | 40 | Across five fresh seeds, how do the threshold choices affect accuracy, honest participation and time to first detection? |
| `benchmark` | [Reference methods](../configs/replication/fashion_mnist/sign_flip_repeat.yaml), [core methods](../configs/replication/fashion_mnist/core.yaml) and [extended methods](../configs/replication/fashion_mnist/extended.yaml) | 216 | How do 18 server configurations compare across three seeds, two client splits and two conditions? |

To train an input grid locally, pass its YAML to the experiment runner. For example, the command below runs the full Fashion-MNIST ablation, including all 12 cases used by `uneven-pause`. The [Slurm runbook](CLUSTER.md) gives the array equivalent. The [replication guide](REPLICATION.md#first-real-data-comparison) gives the two commands for the smaller pilot.

```bash
python scripts/run_experiment.py --require-gpu --config configs/experiments/e4_ablation.yaml --all
```

## Generate a report

Keep the experiment directory names when copying runs. The expected layout is `<results root>/<experiment>/seed<seed>-<hash>/`, with `config.yaml`, `provenance.json`, `metrics.jsonl` and `summary.json` inside each run directory. All inputs for a comparison must be under the same results root.

```bash
python scripts/analysis/paper_results.py pilot
python scripts/analysis/paper_results.py heldout --results ./results --output ./results/paper_reports
```

The default input is the configured `RESULTS_DIR` (normally `results/`). Without `--output`, the script writes to `<results root>/paper_reports/<report>/`. Choose any other report from the table by changing the first argument. A missing or invalid case stops the report and identifies the problem. Use the [grid audit](REPLICATION.md#check-and-report-a-finished-grid) to investigate an incomplete grid.

## Read the outputs

| File | What one row represents | What to look for |
| --- | --- | --- |
| `runs.csv` | One planned method, seed and condition | Terminal status, rounds reached, final accuracy and accuracy at the last evaluation shared by all methods for that seed, split and condition. Accuracies are fractions from 0 to 1. |
| `summary.csv` | One method, partition and condition | Counts of completed and diverged runs. Mean final accuracy uses finishers. Mean shared accuracy uses all seeds when each has a common evaluation. Both columns are percentages. |
| `clients.csv` | One client in one run of a trust-weighted detector | First flag, first zero after warm-up, duration, return, relapse and final positive streak. The benchmark reports accuracy only. FedAvg has no detector history. |
| `client_weights.pdf` and `client_weights.png` | Pilot figure | Each row is a client whose weight reached zero at least once. Colour distinguishes full, partial and zero trust over time. Use the CSV to inspect clients outside the figure. |

**Honest participation.** Start at round 6. Count one opportunity for each honest client in each scored round. Divide the pooled number of zero-weight updates by those opportunities. A partly weighted update still contributes. For example, a completed clean 100-round run with 20 clients contributes 1,900 opportunities. `honest_ever_excluded` counts distinct client histories within runs, so client 0 in two different seeds counts twice.

**Return and relapse.** The following columns in `clients.csv` use the same post-warm-up window. They describe the observed rounds of a single client. A positive value can represent a small fraction of the model update. See the [worked example](METHOD.md#read-a-client-history).

| Column | Interpretation |
| --- | --- |
| `first_zero_after_warmup` | First scored round with zero trust. Blank if the client never reached zero in the window. |
| `first_return_round` | First strictly positive trust after that zero. Blank for no exclusion or no observed return. |
| `rounds_to_return` | Return round minus first zero. A client still excluded at the end has an unknown wait, not a wait of zero. |
| `first_relapse_round` | First zero following the return. Blank if there was no return or no subsequent zero. |
| `final_positive_streak` | Consecutive positive rounds ending at the last finite observation. Includes the full scored window for a never-excluded client. |

Use `run_id` to join to `runs.csv` and check the terminal status. An early stop shortens the observation window. To count ten consecutive positive rounds at the end **after an exclusion**, require a recorded first zero, a completed run and `final_positive_streak >= 10`. A return followed by a relapse can still satisfy that endpoint.

**First detection.** Client histories record the first flag from the start of training. In the held-out disturbed condition, `affected_first_early` counts affected histories whose first flag falls in rounds 12–31 inclusive. `affected_first_before_onset` records premature flags separately. `early_honest_flags` counts flagged honest updates during that same 20-round window. A client can contribute several honest flags but only one first detection.

**The two temporal benchmark entries.** `temporal_protected` uses detector parameter `alpha=0.3` with reference protection enabled. `temporal_alternate` uses `alpha=0.02` with protection disabled. Both settings change in this benchmark comparison. Use one of the three pause reports to isolate the effect of switching reference protection. The CSV column `alpha` describes how unevenly the data are split among clients and is separate from the detector parameter.

**Early termination.** A run with a saved divergence counts as a terminal outcome. Its final accuracy is blank. Check `completed` alongside the mean final accuracy and use the shared-round columns for a comparison that includes the diverged case. The script leaves group-level exclusion totals blank when a method has an incomplete training horizon. Per-run histories cover the observed rounds.

**Provenance.** The report checks resolved settings, recorded client identities, dataset fingerprints and source revisions across the comparison. The original two pilot exports have missing Git metadata. The pilot command issues a warning when both records have this limitation. Retain the generated report with the [underlying run artifacts](REPRODUCIBILITY.md#artifact-layout).
