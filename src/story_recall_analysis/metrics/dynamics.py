from __future__ import annotations

import numpy as np

from .timepoints import TIMEPOINT_HOURS, TIMEPOINT_ORDER


def integral_degradation(f_values: list[float]) -> dict[str, float]:
    """Compute absolute and baseline-normalized loss integrals over log time."""
    if len(f_values) != len(TIMEPOINT_ORDER):
        raise ValueError("expected four fidelity values")

    values = np.asarray(f_values, dtype=float)
    f0 = float(values[0])
    x = np.log1p(
        np.asarray([TIMEPOINT_HOURS[timepoint] for timepoint in TIMEPOINT_ORDER])
    )
    loss_abs = 1.0 - values
    span = float(x[-1] - x[0])
    idi_abs = float(np.trapezoid(loss_abs, x) / span)
    if f0 <= 0:
        return {
            "idi_rel": float("nan"),
            "idi_abs": idi_abs,
            "final_loss_rel": float("nan"),
            "final_loss_abs": float(loss_abs[-1]),
            "final_retention_rel": float("nan"),
            "mean_f_abs": float(np.nanmean(values)),
        }

    loss_rel = 1.0 - values / f0
    idi_rel = float(np.trapezoid(loss_rel, x) / span)

    return {
        "idi_rel": idi_rel,
        "idi_abs": idi_abs,
        "final_loss_rel": float(loss_rel[-1]),
        "final_loss_abs": float(loss_abs[-1]),
        "final_retention_rel": float(values[-1] / f0),
        "mean_f_abs": float(np.nanmean(values)),
    }
