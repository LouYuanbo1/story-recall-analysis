from __future__ import annotations

import numpy as np
import pytest

from story_recall_analysis.data.ingest import (
    ParsedDocument,
    Participant,
    Recall,
    ReferenceStory,
)
from story_recall_analysis.semantic.drift import build_semantic_tables
from story_recall_analysis.semantic.themes import build_theme_semantic_tables
from story_recall_analysis.story.graph import load_story_graph


class FakeEmbedder:
    def __init__(self, mapping):
        self.mapping = mapping

    def encode(self, texts):
        return np.asarray([self.mapping[text] for text in texts], dtype=float)


class ConstantEmbedder:
    def encode(self, texts):
        return np.asarray([[1.0, 0.0, 0.0] for _ in texts], dtype=float)


def test_semantic_drift_metrics():
    graph = load_story_graph()
    source_text = " ".join(graph.source_paragraphs)
    recalls = [
        Recall(timepoint="immediate", label="a", paragraphs=["recall-0"]),
        Recall(timepoint="40min", label="b", paragraphs=["recall-1"]),
        Recall(timepoint="4h", label="c", paragraphs=["recall-2"]),
        Recall(timepoint="48h", label="d", paragraphs=["recall-3"]),
    ]
    parsed = ParsedDocument(
        reference=ReferenceStory(title=graph.title, paragraphs=graph.source_paragraphs),
        participants=[
            Participant(
                code="P1",
                group=1,
                age_range="18-33",
                recalls=recalls,
            )
        ],
        clinical=[],
    )
    embedder = FakeEmbedder(
        {
            source_text: [1.0, 0.0, 0.0],
            "recall-0": [0.8, 0.6, 0.0],
            "recall-1": [0.8, 0.6, 0.0],
            "recall-2": [0.6, 0.8, 0.0],
            "recall-3": [0.6, 0.8, 0.0],
        }
    )

    tables = build_semantic_tables(parsed, graph, embedder)

    assert tables.recall.shape[0] == 4
    assert tables.summary.shape[0] == 1
    immediate = tables.recall.iloc[0]
    assert immediate["source_similarity"] == pytest.approx(0.8)
    assert immediate["relative_retention"] == pytest.approx(1.0)
    assert tables.recall.iloc[1]["adjacent_similarity"] == pytest.approx(1.0)
    assert tables.recall.iloc[2]["adjacent_similarity"] == pytest.approx(0.96)
    summary = tables.summary.iloc[0]
    assert summary["gsd_idi_rel"] > 0
    assert summary["gsd_slope"] < 0


def test_theme_semantic_tables():
    graph = load_story_graph()
    recalls = [
        Recall(timepoint="immediate", label="a", paragraphs=["recall-0"]),
        Recall(timepoint="40min", label="b", paragraphs=["recall-1"]),
        Recall(timepoint="4h", label="c", paragraphs=["recall-2"]),
        Recall(timepoint="48h", label="d", paragraphs=["recall-3"]),
    ]
    parsed = ParsedDocument(
        reference=ReferenceStory(title=graph.title, paragraphs=graph.source_paragraphs),
        participants=[
            Participant(
                code="P1",
                group=1,
                age_range="18-33",
                recalls=recalls,
            )
        ],
        clinical=[],
    )

    tables = build_theme_semantic_tables(parsed, graph, ConstantEmbedder())

    assert tables.recall.shape[0] == 4 * len(graph.themes)
    assert tables.summary.shape[0] == 1
    assert tables.recall["theme_semantic_similarity"].between(0, 1).all()
    assert "theme_th_darkness_semantic_immediate" in tables.summary.columns
