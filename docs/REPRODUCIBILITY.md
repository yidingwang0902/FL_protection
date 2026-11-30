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

Every reported number should come from saved runs, through
`scripts/analysis/make_tables.py` and `scripts/analysis/make_figures.py`. The table report flags unknown, dirty or mixed Git provenance and conflicting recorded dataset fingerprints. Audit the experiment before exporting figures. The audit lists missing, unfinished, damaged, divergent and inconsistent runs.

Keep raw run folders if a presentation script needs correction. `runs.csv` preserves full settings and summary fields, while `metrics.jsonl` also contains round-level fields absent from summaries. Inspect those records for attack-specific metrics and detection traces.

## Result archive

Exploratory batches should retain their exact revision, configuration, expanded grid, job IDs and logs. Record interpretation separately from the artifacts.

Final results are regenerated from one tagged commit on the cluster after method and analysis review. Archive each experiment's complete results folder, its code revision, environment information, grid listing and scheduler logs. Ignored files are not included in a Git backup; copy datasets, outputs and private research notes through a separate backup process.
