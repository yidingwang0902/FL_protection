"""Confidence intervals and paired tests across seeds.

Runs with the same seed share their data partition, model initialisation, malicious
clients and honest training randomness, so two defences are compared seed by seed.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import mean, stdev

from scipy import stats


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float
    count: int


def mean_interval(values: list[float], confidence: float) -> Interval:
    """Student-t confidence interval for the mean. A single value has no interval."""
    if not values:
        raise ValueError("no values")
    centre = mean(values)
    if len(values) < 2:
        return Interval(centre, centre, centre, 1)
    half = stats.t.ppf((1 + confidence) / 2, len(values) - 1) * stdev(values) / len(values) ** 0.5
    return Interval(centre, centre - half, centre + half, len(values))


def paired_comparison(
    first: dict[int, float], second: dict[int, float]
) -> dict[str, float | int]:
    """Paired t-test and Wilcoxon signed-rank test on the seeds both have.

    Returns the mean difference (first minus second), both p-values and the number of
    pairs. With fewer than 2 pairs the p-values are NaN.
    """
    seeds = sorted(set(first) & set(second))
    differences = [first[seed] - second[seed] for seed in seeds]
    result: dict[str, float | int] = {
        "pairs": len(seeds),
        "mean_difference": mean(differences) if differences else float("nan"),
        "t_p_value": float("nan"),
        "wilcoxon_p_value": float("nan"),
    }
    if len(seeds) >= 2 and any(differences):
        result["t_p_value"] = float(stats.ttest_1samp(differences, 0.0).pvalue)
        result["wilcoxon_p_value"] = float(stats.wilcoxon(differences).pvalue)
    return result


def format_interval(interval: Interval, digits: int) -> str:
    if interval.count < 2:
        return f"{interval.mean:.{digits}f}"
    half = (interval.high - interval.low) / 2
    return f"{interval.mean:.{digits}f} ± {half:.{digits}f}"
