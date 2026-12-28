from __future__ import annotations


def test_public_package_imports():
    from story_recall_analysis.analysis import correlation_analysis
    from story_recall_analysis.data import load_dataset
    from story_recall_analysis.metrics import integral_degradation
    from story_recall_analysis.nlp import match_text
    from story_recall_analysis.reporting import write_outputs
    from story_recall_analysis.semantic import SentenceEmbedder
    from story_recall_analysis.story import load_story_graph

    assert callable(correlation_analysis)
    assert callable(load_dataset)
    assert callable(integral_degradation)
    assert callable(match_text)
    assert callable(write_outputs)
    assert SentenceEmbedder is not None
    assert callable(load_story_graph)
