"""Defence registry, selected by name from the config."""

from temporal_fl.defences import (  # noqa: F401  (imports register the defences)
    centred_clipping,
    composed,
    custodian_fl,
    dnc,
    fedavg,
    flame,
    fldetector,
    fltrust,
    foolsgold,
    geometric_median,
    median,
    multi_krum,
    norm_test,
    per_client_cusum,
    per_round_robust_z,
    temporal,
    trimmed_mean,
)
