from __future__ import annotations

import math

import pytest

from story_recall_analysis.metrics.dynamics import integral_degradation
from story_recall_analysis.metrics.retention import score_units
from story_recall_analysis.metrics.themes import theme_scores
from story_recall_analysis.nlp.matching import match_text
from story_recall_analysis.story.graph import load_story_graph


def test_integral_degradation_constant_retention():
    result = integral_degradation([1.0, 1.0, 1.0, 1.0])
    assert result["idi_rel"] == 0.0
    assert result["idi_abs"] == 0.0
    assert result["final_loss_rel"] == 0.0
    assert result["final_loss_abs"] == 0.0


def test_integral_degradation_full_loss():
    result = integral_degradation([1.0, 0.0, 0.0, 0.0])
    assert result["idi_rel"] > 0.9
    assert result["final_loss_rel"] == 1.0
    assert result["final_retention_rel"] == 0.0


def test_integral_degradation_handles_zero_baseline():
    result = integral_degradation([0.0, 0.5, 0.5, 0.5])
    assert math.isnan(result["idi_rel"])
    assert result["idi_abs"] > 0


def test_score_units_is_bounded():
    graph = load_story_graph()
    matches = match_text(
        "В африканском племени был обычай инициации. Отец завязал сыну глаза. "
        "Мальчик провел ночь в джунглях и слышал шорохи. Он сидел под деревом с копьем. "
        "Утром он снял повязку и увидел отца на поваленном дереве. Отец его охранял.",
        graph,
    )
    summary = score_units(matches, graph)
    assert 0 <= summary.weighted_quality <= 1
    assert 0 <= summary.core_quality <= 1
    assert 0 <= summary.detail_quality <= 1
    assert summary.full_count + summary.partial_count + summary.absent_count == len(matches)


def test_theme_scores_are_bounded():
    graph = load_story_graph()
    matches = match_text(
        "В африканском племени был обычай инициации. Отец завязал сыну глаза. "
        "Мальчик провел ночь в джунглях и слышал шорохи. Он сидел под деревом с копьем. "
        "Утром он снял повязку и увидел отца на поваленном дереве. Отец его охранял.",
        graph,
    )
    scores = theme_scores(matches, graph)
    assert len(scores) == len(graph.themes)
    assert all(0 <= score.quality <= 1 for score in scores)
    assert all(0 <= score.presence_share <= 1 for score in scores)
