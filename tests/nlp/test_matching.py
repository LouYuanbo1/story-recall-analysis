from __future__ import annotations

from story_recall_analysis.nlp.matching import match_text
from story_recall_analysis.story.graph import load_story_graph


def _statuses(text: str) -> dict[str, float]:
    graph = load_story_graph()
    return {match.unit_id: match.status for match in match_text(text, graph)}


def test_full_match_and_black_detail():
    statuses = _statuses("Отец завязал сыну глаза черной тканью.")
    assert statuses["u05"] == 1.0
    assert statuses["u14"] == 1.0


def test_gate_prevents_false_positive_for_tie():
    statuses = _statuses("Мальчик снял повязку и увидел отца на поваленном дереве.")
    assert statuses["u11"] == 1.0
    assert statuses["u12"] == 1.0
    assert statuses["u05"] == 0.0


def test_negated_removal_is_not_counted():
    statuses = _statuses("Мальчик не снимал повязку.")
    assert statuses["u11"] == 0.0


def test_role_distortion_is_partial_not_full():
    statuses = _statuses("Мальчик сам завязал себе глаза, отец стоял рядом.")
    assert statuses["u05"] == 0.5


def test_father_sitting_is_not_boy_sitting_unit():
    statuses = _statuses("На поваленном дереве сидел его отец.")
    assert statuses["u08"] == 0.0


def test_partial_core_unit_when_detail_missing():
    statuses = _statuses("Мальчик сидел под деревом.")
    assert statuses["u08"] == 0.5


def test_sentence_window_can_join_adjacent_clauses():
    statuses = _statuses("Отец завязал сыну глаза. Тот провел ночь в джунглях.")
    assert statuses["u04"] == 1.0
