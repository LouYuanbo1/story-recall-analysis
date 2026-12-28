"""Spearman correlations between text metrics and clinical scales."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

from .registry import (
    DEFAULT_BOOTSTRAP_SEED,
    PRIMARY_SCALE,
    MetricSpec,
    core_metrics,
    metric_map,
)

SCALE_LABELS = {
    "knoks_total": "КНОКС, сумма",
    "knoks_subtest_1": "КНОКС, субтест 1",
    "knoks_subtest_2": "КНОКС, субтест 2",
}

SEMANTIC_RULE_PAIRS = (
    ("gsd_sim_immediate", "f0_abs"),
    ("gsd_sim_48h", "f3_abs"),
    ("gsd_idi_abs", "idi_abs"),
    ("gsd_idi_rel", "idi_rel"),
    ("gsd_slope", "idi_rel"),
    ("gsd_adjacent_mean", "f3_abs"),
)


def bootstrap_spearman_ci(
    x: np.ndarray,
    y: np.ndarray,
    n_boot: int = 2000,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(x)
    estimates: list[float] = []
    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        x_sample = x[indices]
        y_sample = y[indices]
        if np.unique(x_sample).size < 2 or np.unique(y_sample).size < 2:
            continue
        estimate, _ = spearmanr(x_sample, y_sample)
        if np.isfinite(estimate):
            estimates.append(float(estimate))
    if not estimates:
        return float("nan"), float("nan")
    return tuple(float(value) for value in np.percentile(estimates, [2.5, 97.5]))


def correlation_analysis(
    summary: pd.DataFrame,
    *,
    metrics: Sequence[MetricSpec] | None = None,
    n_boot: int = 2000,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pd.DataFrame:
    rows: list[dict] = []
    specs = tuple(metrics) if metrics is not None else core_metrics()
    for metric in specs:
        if metric.id not in summary.columns:
            continue
        for scale, scale_label in SCALE_LABELS.items():
            if scale not in summary.columns:
                continue
            sample = summary[[metric.id, scale]].dropna()
            if len(sample) < 4:
                continue
            x = sample[metric.id].to_numpy(dtype=float)
            y = sample[scale].to_numpy(dtype=float)
            rho, p_value = spearmanr(x, y)
            ci_low, ci_high = bootstrap_spearman_ci(x, y, n_boot=n_boot, seed=seed)
            rows.append(
                {
                    "metric": metric.id,
                    "metric_label": metric.label,
                    "scale": scale,
                    "scale_label": scale_label,
                    "n": len(sample),
                    "spearman_rho": float(rho),
                    "p_value": float(p_value),
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "is_primary": metric.primary and scale == PRIMARY_SCALE,
                    "expected_direction": metric.direction,
                }
            )

    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_fdr"] = multipletests(table["p_value"].to_numpy(), method="fdr_bh")[1]
    return table


def semantic_rule_concordance(summary: pd.DataFrame) -> pd.DataFrame:
    """Compare embedding-based and rule-based history metrics."""
    labels = metric_map(core_metrics())
    rows: list[dict] = []
    for semantic_metric, rule_metric in SEMANTIC_RULE_PAIRS:
        if semantic_metric not in summary.columns or rule_metric not in summary.columns:
            continue
        sample = summary[[semantic_metric, rule_metric]].dropna()
        if len(sample) < 4:
            continue
        rho, p_value = spearmanr(sample[semantic_metric], sample[rule_metric])
        rows.append(
            {
                "semantic_metric": semantic_metric,
                "semantic_label": labels[semantic_metric].label,
                "rule_metric": rule_metric,
                "rule_label": labels[rule_metric].label,
                "n": len(sample),
                "spearman_rho": float(rho),
                "p_value": float(p_value),
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_fdr"] = multipletests(
            table["p_value"].to_numpy(), method="fdr_bh"
        )[1]
    return table
