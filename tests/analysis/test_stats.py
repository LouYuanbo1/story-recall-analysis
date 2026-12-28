from __future__ import annotations

import pytest

from story_recall_analysis.analysis import (
    core_metrics,
    correlation_analysis,
    theme_metrics,
    time_effect_analysis,
    time_posthoc_analysis,
)
from story_recall_analysis.data.dataset import load_dataset
from story_recall_analysis.pipeline import build_tables
from story_recall_analysis.story.graph import load_story_graph


@pytest.fixture(scope="module")
def tables():
    return build_tables(load_dataset(), load_story_graph())


def test_primary_correlation_exists(tables):
    correlations = correlation_analysis(tables.summary, n_boot=50)
    primary = correlations[correlations["is_primary"]]
    assert len(primary) == 1
    assert primary.iloc[0]["n"] == 22
    assert -1 <= primary.iloc[0]["spearman_rho"] <= 1
    assert 0 <= primary.iloc[0]["p_fdr"] <= 1


def test_time_effect_and_posthoc_tables(tables):
    effects = time_effect_analysis(tables.recall)
    posthoc = time_posthoc_analysis(tables.recall)
    assert len(effects) == 7
    assert len(posthoc) == 4 * 6


def test_metric_registry():
    graph = load_story_graph()
    primary = [spec for spec in core_metrics() if spec.primary]
    assert len(primary) == 1
    assert primary[0].id == "idi_rel"

    theme_specs = theme_metrics(graph, include_semantic=True)
    assert len(theme_specs) == 4 * len(graph.themes)
    assert all(spec.id.startswith("theme_") for spec in theme_specs)
