"""Wall-clock and memory cost per round.

The server times local training and the defence separately, because only the defence
is a cost the method adds. Peak GPU memory is read once per round and is 0 on CPU.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from statistics import mean
from typing import Any, Iterator

import torch

# Record fields that measure the machine, not the run: they differ between identical runs.
COST_KEYS = ("train_seconds", "defence_seconds", "defence_setup_seconds", "peak_memory_mb")


@contextmanager
def timed(record: dict[str, Any], key: str, device: torch.device) -> Iterator[None]:
    """Add the seconds spent in the block to `record[key]`, waiting for the GPU first."""
    _synchronise(device)
    started = time.perf_counter()
    yield
    _synchronise(device)
    record[key] = record.get(key, 0.0) + time.perf_counter() - started


def peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    peak = torch.cuda.max_memory_allocated(device) / 2**20
    torch.cuda.reset_peak_memory_stats(device)
    return peak


def cost_summary(records: list[dict[str, Any]]) -> dict[str, float] | None:
    timed_records = [record for record in records if "defence_seconds" in record]
    if not timed_records:
        return None
    summary = {
        "mean_train_seconds": mean(record["train_seconds"] for record in timed_records),
        "mean_defence_seconds": mean(record["defence_seconds"] for record in timed_records),
        "peak_memory_mb": max(record["peak_memory_mb"] for record in timed_records),
    }
    if all("defence_setup_seconds" in record for record in timed_records):
        summary["mean_total_defence_seconds"] = mean(
            record["defence_setup_seconds"] + record["defence_seconds"] for record in timed_records
        )
    return summary


def _synchronise(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
