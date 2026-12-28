"""Friedman and Wilcoxon repeated-measures analysis of recall metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon
from statsmodels.stats.multitest import multipletests

from ..metrics.timepoints import TIMEPOINT_LABELS_RU, TIMEPOINT_ORDER


def time_effect_analysis(recall: pd.DataFrame) -> pd.DataFrame:
    metric_labels = {
        "f_abs": "F, общая точность",
        "f_core": "F, ядро",
        "f_detail": "F, детали",
        "f_strict": "F, строгий",
        "f_lenient": "F, мягкий",
        "partial_share": "Доля частичных совпадений",
        "lexical_coverage": "Лексическое покрытие",
    }
    rows: list[dict] = []
    for metric, label in metric_labels.items():
        pivot = recall.pivot(
            index="participant_code", columns="timepoint", values=metric
        )
        pivot = pivot.reindex(columns=list(TIMEPOINT_ORDER)).dropna()
        if len(pivot) < 3:
            continue
        samples = [pivot[timepoint].to_numpy() for timepoint in TIMEPOINT_ORDER]
        statistic, p_value = friedmanchisquare(*samples)
        k = len(TIMEPOINT_ORDER)
        effect_size = statistic / (len(pivot) * (k - 1))
        rows.append(
            {
                "metric": metric,
                "metric_label": label,
                "n": len(pivot),
                "friedman_chi2": float(statistic),
                "p_value": float(p_value),
                "kendall_w": float(effect_size),
            }
        )

    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_fdr"] = multipletests(table["p_value"].to_numpy(), method="fdr_bh")[1]
    return table


def time_posthoc_analysis(recall: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    comparison_pairs = [
        (TIMEPOINT_ORDER[i], TIMEPOINT_ORDER[j])
        for i in range(len(TIMEPOINT_ORDER))
        for j in range(i + 1, len(TIMEPOINT_ORDER))
    ]
    for metric in ["f_abs", "f_core", "f_detail", "partial_share"]:
        pivot = recall.pivot(
            index="participant_code", columns="timepoint", values=metric
        )
        pivot = pivot.reindex(columns=list(TIMEPOINT_ORDER)).dropna()
        for first, second in comparison_pairs:
            differences = pivot[second] - pivot[first]
            if np.allclose(differences.to_numpy(), 0):
                statistic = 0.0
                p_value = 1.0
            else:
                statistic, p_value = wilcoxon(differences)
            rows.append(
                {
                    "metric": metric,
                    "first_timepoint": first,
                    "second_timepoint": second,
                    "first_label": TIMEPOINT_LABELS_RU[first],
                    "second_label": TIMEPOINT_LABELS_RU[second],
                    "n": len(pivot),
                    "wilcoxon_statistic": float(statistic),
                    "p_value": float(p_value),
                }
            )

    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_holm"] = table.groupby("metric")["p_value"].transform(
            lambda values: multipletests(values, method="holm")[1]
        )
    return table
