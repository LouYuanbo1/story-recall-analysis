from __future__ import annotations

from dataclasses import dataclass

from ..nlp.matching import UnitMatch
from ..story.graph import StoryGraph


@dataclass(frozen=True)
class ScoreSummary:
    total_weight: float
    weighted_quality: float
    core_quality: float
    background_quality: float
    detail_quality: float
    strict_quality: float
    lenient_quality: float
    full_share: float
    partial_share: float
    absent_share: float
    full_count: int
    partial_count: int
    absent_count: int


@dataclass(frozen=True)
class MicroplotScore:
    microplot_id: str
    quality: float
    full_share: float
    partial_share: float
    absent_share: float


@dataclass(frozen=True)
class TagScore:
    tag: str
    quality: float
    weight: float


def _weighted_quality(matches: list[UnitMatch], units: list) -> float:
    total = sum(unit.weight for unit in units)
    if total == 0:
        return float("nan")
    by_id = {match.unit_id: match for match in matches}
    return sum(unit.weight * by_id[unit.id].status for unit in units) / total


def _share(matches: list[UnitMatch], units: list, predicate) -> float:
    total = sum(unit.weight for unit in units)
    if total == 0:
        return float("nan")
    by_id = {match.unit_id: match for match in matches}
    return (
        sum(unit.weight for unit in units if predicate(by_id[unit.id].status)) / total
    )


def score_units(matches: list[UnitMatch], graph: StoryGraph) -> ScoreSummary:
    matches = sorted(matches, key=lambda match: match.unit_id)
    units = graph.units
    by_id = {unit.id: unit for unit in units}

    core = [
        by_id[match.unit_id]
        for match in matches
        if by_id[match.unit_id].level == "core"
    ]
    background = [
        by_id[match.unit_id]
        for match in matches
        if by_id[match.unit_id].level == "background"
    ]
    detail = [
        by_id[match.unit_id] for match in matches if by_id[match.unit_id].level == "detail"
    ]

    statuses = {match.unit_id: match.status for match in matches}
    total_weight = sum(unit.weight for unit in units)
    weighted_quality = (
        sum(unit.weight * statuses[unit.id] for unit in units) / total_weight
    )

    return ScoreSummary(
        total_weight=total_weight,
        weighted_quality=weighted_quality,
        core_quality=_weighted_quality(matches, core),
        background_quality=_weighted_quality(matches, background),
        detail_quality=_weighted_quality(matches, detail),
        strict_quality=_share(matches, units, lambda status: status >= 1),
        lenient_quality=_share(matches, units, lambda status: status > 0),
        full_share=_share(matches, units, lambda status: status >= 1),
        partial_share=_share(matches, units, lambda status: 0 < status < 1),
        absent_share=_share(matches, units, lambda status: status == 0),
        full_count=sum(match.status >= 1 for match in matches),
        partial_count=sum(0 < match.status < 1 for match in matches),
        absent_count=sum(match.status == 0 for match in matches),
    )


def microplot_scores(
    matches: list[UnitMatch], graph: StoryGraph
) -> list[MicroplotScore]:
    by_id = {match.unit_id: match for match in matches}
    result: list[MicroplotScore] = []
    for microplot in sorted(graph.microplots, key=lambda item: item.order):
        units = [unit for unit in graph.units if unit.microplot == microplot.id]
        total = sum(unit.weight for unit in units)
        quality = sum(unit.weight * by_id[unit.id].status for unit in units) / total
        full = sum(unit.weight for unit in units if by_id[unit.id].status >= 1) / total
        partial = (
            sum(unit.weight for unit in units if 0 < by_id[unit.id].status < 1) / total
        )
        result.append(
            MicroplotScore(
                microplot_id=microplot.id,
                quality=quality,
                full_share=full,
                partial_share=partial,
                absent_share=sum(
                    unit.weight for unit in units if by_id[unit.id].status == 0
                )
                / total,
            )
        )
    return result


def tag_scores(matches: list[UnitMatch], graph: StoryGraph) -> list[TagScore]:
    by_id = {match.unit_id: match for match in matches}
    tags = sorted({tag for unit in graph.units for tag in unit.tags})
    result: list[TagScore] = []
    for tag in tags:
        units = [unit for unit in graph.units if tag in unit.tags]
        total = sum(unit.weight for unit in units)
        result.append(
            TagScore(
                tag=tag,
                quality=sum(unit.weight * by_id[unit.id].status for unit in units)
                / total,
                weight=total,
            )
        )
    return result
