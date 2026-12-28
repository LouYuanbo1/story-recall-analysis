from __future__ import annotations

import pytest

from story_recall_analysis.data.dataset import load_dataset
from story_recall_analysis.pipeline import build_tables
from story_recall_analysis.story.graph import load_story_graph


@pytest.fixture(scope="module")
def tables():
    return build_tables(load_dataset(), load_story_graph())


def test_table_shapes(tables):
    assert tables.recall.shape[0] == 88
    assert tables.units.shape[0] == 22 * 4 * 14
    assert tables.microplots.shape[0] == 22 * 4 * 5
    assert tables.tags.shape[0] > 0
    assert tables.themes.shape[0] == 22 * 4 * 6
    assert tables.summary.shape[0] == 22
    assert tables.theme_summary.shape[0] == 22
    assert tables.theme_summary_long.shape[0] == 22 * 6


def test_canonical_id_is_used(tables):
    assert "ЖНВ" in set(tables.summary["participant_code"])
    assert "ЯНН" not in set(tables.summary["participant_code"])


def test_scores_are_bounded(tables):
    for column in ["f_abs", "f_core", "f_detail", "f_strict", "f_lenient"]:
        assert tables.recall[column].between(0, 1).all()
    assert tables.units["status"].isin([0.0, 0.5, 1.0]).all()


def test_summary_contains_integral_columns(tables):
    for column in [
        "idi_rel",
        "idi_abs",
        "idi_core",
        "final_loss_rel",
        "knoks_total",
        "knoks_subtest_1",
        "knoks_subtest_2",
    ]:
        assert column in tables.summary.columns
    assert "theme_th_darkness_idi_rel" in tables.theme_summary.columns
    assert "theme_th_darkness_f3" in tables.theme_summary.columns
    assert "theme_idi_rel" in tables.theme_summary_long.columns
