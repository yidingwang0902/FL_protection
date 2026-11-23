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

The current reuse check requires the saved commit to match the current commit and the current checkout to be clean. It does not verify that the saved checkout was clean, nor require identical package versions. Inspect saved provenance explicitly before reusing results. Final archives must contain only reviewed runs from the intended code and environment.

There is no per-run writer lock. Do not submit the same variant and seed twice concurrently to the same results location. A folder without a summary may be running, failed or interrupted; check its scheduler state before restarting it.

## From runs to tables and figures

Every reported number should come from saved runs, through
`scripts/make_tables.py` and `scripts/make_figures.py`. Both mark their output as not
final when its runs come from more than one commit or from uncommitted code. This provenance warning is not a correctness check for grouping, metrics or statistical interpretation.
`scripts/audit_results.py` lists missing, failed and inconsistent runs.

Keep raw run folders if a presentation script needs correction. `runs.csv` preserves full settings and summary fields, while `metrics.jsonl` also contains round-level fields absent from summaries. Inspect those records for attack-specific metrics and detection traces.

## Result archive

Exploratory batches should retain their exact revision, configuration, expanded grid, job IDs and logs. Record interpretation separately from the artifacts.

Final results are regenerated from one tagged commit on the cluster after method and analysis review. Archive each experiment's complete results folder, its code revision, environment information, grid listing and scheduler logs. Ignored files are not included in a Git backup; copy datasets, outputs and private research notes through a separate backup process.
