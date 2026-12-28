from __future__ import annotations

import re
from dataclasses import dataclass

"""Concept and reference-unit matching for recall transcripts."""

from ..story.graph import ConceptSpec, StoryGraph, UnitSpec
from .normalize import NormalizedSentence, normalize_sentences

_NEGATED_PATTERN = re.compile(
    r"(?:^|[^а-яa-z0-9])(?:не|ни)(?:\s+[а-яa-z0-9]+){0,1}\s*$"
)


@dataclass(frozen=True)
class UnitMatch:
    unit_id: str
    status: float
    status_label: str
    matched_required: tuple[str, ...]
    matched_optional: tuple[str, ...]
    missing_required: tuple[str, ...]
    sentence_index: int | None
    window_size: int | None
    matched_sentence: str | None


class ConceptMatcher:
    def __init__(self, graph: StoryGraph):
        self.graph = graph
        self._patterns: dict[str, list[re.Pattern[str]]] = {
            concept.id: [re.compile(pattern) for pattern in concept.patterns]
            for concept in graph.concepts.values()
        }
        self._lemmas: dict[str, set[str]] = {
            concept.id: {lemma.replace("ё", "е").lower() for lemma in concept.lemmas}
            for concept in graph.concepts.values()
        }

    def _is_negated_pattern(self, text: str, start: int) -> bool:
        prefix = text[max(0, start - 40) : start]
        return bool(_NEGATED_PATTERN.search(prefix))

    @staticmethod
    def _is_negated_token(sentence: NormalizedSentence, token_index: int) -> bool:
        tokens = sentence.tokens
        for index in range(token_index - 1, max(-1, token_index - 3), -1):
            token = tokens[index]
            if token.text not in {"не", "ни"}:
                continue
            between = sentence.normalized[token.end : tokens[token_index].start]
            if re.search(r"[,.;:!?]", between):
                continue
            return True
        return False

    def match_sentence(self, sentence: NormalizedSentence) -> dict[str, bool]:
        hits: dict[str, bool] = {}
        for concept_id, concept in self.graph.concepts.items():
            hits[concept_id] = self._concept_hit(concept, sentence)
        return hits

    def _concept_hit(self, concept: ConceptSpec, sentence: NormalizedSentence) -> bool:
        for pattern in self._patterns[concept.id]:
            for match in pattern.finditer(sentence.normalized):
                if concept.negation_sensitive and self._is_negated_pattern(
                    sentence.normalized, match.start()
                ):
                    continue
                return True

        lemmas = self._lemmas[concept.id]
        for index, token in enumerate(sentence.tokens):
            if token.lemma not in lemmas:
                continue
            if concept.negation_sensitive and self._is_negated_token(sentence, index):
                continue
            return True

        return False


def _status_label(status: float) -> str:
    if status >= 1:
        return "full"
    if status > 0:
        return "partial"
    return "absent"


def _evaluate_window(
    window: list[dict[str, bool]],
    unit: UnitSpec,
    excluded: bool = False,
) -> tuple[float, tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    hits = {
        concept_id: any(sentence_hits[concept_id] for sentence_hits in window)
        for concept_id in set(unit.required + unit.optional + unit.gate)
    }
    matched_required = tuple(
        concept_id for concept_id in unit.required if hits.get(concept_id, False)
    )
    matched_optional = tuple(
        concept_id for concept_id in unit.optional if hits.get(concept_id, False)
    )
    missing_required = tuple(
        concept_id for concept_id in unit.required if not hits.get(concept_id, False)
    )

    gate_passed = not unit.gate or any(
        hits.get(concept_id, False) for concept_id in unit.gate
    )
    if excluded:
        status = unit.exclude_status
    elif not gate_passed:
        status = 0.0
    elif len(matched_required) == len(unit.required):
        status = 1.0
    elif len(matched_required) >= unit.min_partial:
        status = 0.5
    else:
        status = 0.0
    return status, matched_required, matched_optional, missing_required


def match_units(
    sentences: list[NormalizedSentence],
    graph: StoryGraph,
    matcher: ConceptMatcher | None = None,
) -> list[UnitMatch]:
    matcher = matcher or ConceptMatcher(graph)
    analyses = [matcher.match_sentence(sentence) for sentence in sentences]
    exclude_patterns = {
        unit.id: [re.compile(pattern) for pattern in unit.exclude_patterns]
        for unit in graph.units
    }
    results: list[UnitMatch] = []

    for unit in sorted(graph.units, key=lambda item: item.order):
        best_status = 0.0
        best_required: tuple[str, ...] = ()
        best_optional: tuple[str, ...] = ()
        best_missing: tuple[str, ...] = tuple(unit.required)
        best_index: int | None = None
        best_window: int | None = None

        for index, analysis in enumerate(analyses):
            excluded = any(
                pattern.search(sentences[index].normalized)
                for pattern in exclude_patterns[unit.id]
            )
            status, required, optional, missing = _evaluate_window(
                [analysis], unit, excluded=excluded
            )
            if status > best_status:
                best_status = status
                best_required = required
                best_optional = optional
                best_missing = missing
                best_index = index
                best_window = 1
            if best_status >= 1:
                break

        if best_status < 1 and unit.allow_adjacent:
            for index in range(len(analyses) - 1):
                window_text = (
                    sentences[index].normalized + " " + sentences[index + 1].normalized
                )
                excluded = any(
                    pattern.search(window_text) for pattern in exclude_patterns[unit.id]
                )
                status, required, optional, missing = _evaluate_window(
                    [analyses[index], analyses[index + 1]],
                    unit,
                    excluded=excluded,
                )
                if status > best_status:
                    best_status = status
                    best_required = required
                    best_optional = optional
                    best_missing = missing
                    best_index = index
                    best_window = 2
                if best_status >= 1:
                    break

        matched_sentence = None
        if best_index is not None:
            matched_sentence = " ".join(
                sentence.text
                for sentence in sentences[best_index : best_index + (best_window or 1)]
            )

        results.append(
            UnitMatch(
                unit_id=unit.id,
                status=best_status,
                status_label=_status_label(best_status),
                matched_required=best_required,
                matched_optional=best_optional,
                missing_required=best_missing,
                sentence_index=best_index,
                window_size=best_window,
                matched_sentence=matched_sentence,
            )
        )

    return results


def match_text(text: str, graph: StoryGraph) -> list[UnitMatch]:
    return match_units(normalize_sentences(text), graph)
