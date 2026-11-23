"""Attack registry, selected by name from the config."""

from temporal_fl.attacks import (  # noqa: F401  (imports register the attacks)
    alie,
    backdoor,
    base,
    bounded_drift,
    fang,
    hybrid_pruning,
    ipm,
    linear_ramp,
    min_max,
    min_sum,
    poisoned_fl,
    ramp_hold,
    sign_flip,
    white_box_adaptive,
)
