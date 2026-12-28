"""Correlation and repeated-measures analysis."""

from .correlations import (
    correlation_analysis,
    semantic_rule_concordance,
)
from .registry import (
    DEFAULT_BOOTSTRAP_SEED,
    PRIMARY_METRIC,
    PRIMARY_SCALE,
    MetricSpec,
    core_metrics,
    theme_metrics,
)
from .time_effects import time_effect_analysis, time_posthoc_analysis

__all__ = [
    "correlation_analysis",
    "DEFAULT_BOOTSTRAP_SEED",
    "MetricSpec",
    "PRIMARY_METRIC",
    "PRIMARY_SCALE",
    "semantic_rule_concordance",
    "core_metrics",
    "theme_metrics",
    "time_effect_analysis",
    "time_posthoc_analysis",
]
