from __future__ import annotations

from story_recall_analysis.story.graph import load_story_graph


def test_reference_graph_structure():
    graph = load_story_graph()
    assert graph.title == "Об одиночестве"
    assert len(graph.scenes) == 3
    assert len(graph.microplots) == 5
    assert len(graph.units) == 14
    assert len(graph.themes) == 6
    assert graph.total_weight == 31


def test_reference_units_have_valid_groups_and_weights():
    graph = load_story_graph()
    assert all(unit.required for unit in graph.units)
    assert all(unit.weight > 0 for unit in graph.units)
    assert all(unit.min_partial >= 1 for unit in graph.units)
    assert all(
        concept_id in graph.concepts
        for unit in graph.units
        for concept_id in unit.required + unit.optional + unit.gate
    )
    unit_ids = {unit.id for unit in graph.units}
    assert all(theme.unit_ids for theme in graph.themes)
    assert all(
        unit_id in unit_ids
        for theme in graph.themes
        for unit_id in theme.unit_ids
    )
