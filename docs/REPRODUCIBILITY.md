# Reproducibility

## From configuration to run

A run is fixed by one experiment file, one variant and one seed. Its folder name is the
seed and a hash of every setting, so runs that differ in any setting never share a
folder. Each folder holds the full settings (`config.yaml`), the git commit, package
versions and hardware (`provenance.json`), one line per round (`metrics.jsonl`) and,
written last, `summary.json`. A folder without a summary is an unfinished run and is
restarted from round 1.

## Artifact layout

```text
<RESULTS_DIR>/<experiment>/
  seed<seed>-<settings-hash>/
    config.yaml        Complete resolved settings and seed
    provenance.json    Revision, environment and hardware
    metrics.jsonl      One record per completed round
    summary.json       Final summary; written last
  tables.md            Generated report
  runs.csv             Flattened settings and summaries
  figures/             Generated PNG and PDF figures
```

The hash identifies settings, not a code revision or environment. Use a different results root for each code revision and deliberate repeat. Never edit a saved configuration to make an old run appear to match a new one.

## Restart and reuse limits

The reuse check requires the same Git commit and a clean checkout both when the run was saved and when it is reused. Check package and hardware provenance separately before putting runs together in a final archive.

The audit and reuse check read all four run files and check the settings hash, round sequence, terminal status and final observations. A divergence has a recorded final round and missing final accuracy and loss. Generated figure directories can sit alongside the run folders. GPU job wrappers also check that the selected runtime resolves to CUDA.

New image runs record data fingerprints in `provenance.json`. Fashion-MNIST and CIFAR-10 use ordered raw pixels and labels for each split. FEMNIST records hashes of the original JSON files in sorted filename order, sample and writer counts, and its normalisation values. Keep the input filenames, LEAF preparation command and writer sampling policy with the batch. The full FEMNIST config fits the mean and population standard deviation on training pixels and applies those values to both splits. A new results root keeps a changed export separate from a previous run with identical YAML.

There is no per-run writer lock. Do not submit the same variant and seed twice concurrently to the same results location. A folder without a summary may be running, failed or interrupted; check its scheduler state before restarting it.

## From runs to tables and figures

Use `scripts/analysis/make_tables.py` and `scripts/analysis/make_figures.py` to summarise one experiment. The table report flags unknown, dirty or mixed Git provenance and conflicting recorded dataset fingerprints. For matched comparisons across experiments, follow the [paper report guide](PAPER_RESULTS.md). Audit each complete grid before reporting it. The audit lists missing, unfinished, damaged, divergent and inconsistent runs.

Keep raw run folders if a presentation script needs correction. `runs.csv` preserves full settings and summary fields, while `metrics.jsonl` also contains round-level fields absent from summaries. Inspect those records for attack-specific metrics and detection traces.

## Reference dataset fingerprints

Compare the `dataset.train` and `dataset.test` entries in your run's `provenance.json` with the archived study inputs below. The digest covers the ordered image and label data read by the project. A compressed download has a different checksum.

| Dataset | Split | Examples | SHA-256 |
| --- | --- | ---: | --- |
| Fashion-MNIST | Train | 60,000 | `1f243a60b4b748a44c48b9a6f6907be2a08bee3e4e226f0e86fbde8e147b745a` |
| Fashion-MNIST | Test | 10,000 | `9a494dc49efeb996f4076c469b31cd058152067b1594ba6ab85dd739fce3775e` |
| CIFAR-10 | Train | 50,000 | `67e12c2a5906880a4fe5595fe6d768185ad7ca587f35d3a7ece3c3b8b85035d2` |
| CIFAR-10 | Test | 10,000 | `e54a434ec35094516eacbaac0f2f9550358d985e9d1f71b47d41d333c15ba304` |

## Result archive

Exploratory batches should retain their exact revision, configuration, expanded grid, job IDs and logs. Record interpretation separately from the artifacts.

Record the checkout used to train each replication. The original held-out and CIFAR-10 pause runs recorded cluster revision `dfb0ea147dc8138ed1ad5b130318209b269b9b01` from a separate Git history. The original two Fashion-MNIST pilot exports have no recorded revision. Use a clean checkout of this repository for a new run and retain its own revision. Archive the complete run directories, grid listing and scheduler logs alongside the environment information.
