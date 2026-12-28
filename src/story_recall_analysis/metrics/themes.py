from __future__ import annotations

from dataclasses import dataclass

from ..nlp.matching import UnitMatch
from ..story.graph import StoryGraph


@dataclass(frozen=True)
class ThemeScore:
    theme_id: str
    quality: float
    full_share: float
    partial_share: float
    absent_share: float
    presence_share: float
    present: bool


def theme_scores(matches: list[UnitMatch], graph: StoryGraph) -> list[ThemeScore]:
    """Aggregate unit-level evidence into cross-cutting semantic themes."""
    by_id = {match.unit_id: match for match in matches}
    result: list[ThemeScore] = []
    for theme in sorted(graph.themes, key=lambda item: item.order):
        units = [unit for unit in graph.units if unit.id in theme.unit_ids]
        total = sum(unit.weight for unit in units)
        if total == 0:
            result.append(
                ThemeScore(
                    theme_id=theme.id,
                    quality=float("nan"),
                    full_share=float("nan"),
                    partial_share=float("nan"),
                    absent_share=float("nan"),
                    presence_share=float("nan"),
                    present=False,
                )
            )
            continue
        statuses = [by_id[unit.id].status for unit in units]
        result.append(
            ThemeScore(
                theme_id=theme.id,
                quality=sum(
                    unit.weight * by_id[unit.id].status for unit in units
                )
                / total,
                full_share=sum(
                    unit.weight for unit in units if by_id[unit.id].status >= 1
                )
                / total,
                partial_share=sum(
                    unit.weight
                    for unit in units
                    if 0 < by_id[unit.id].status < 1
                )
                / total,
                absent_share=sum(
                    unit.weight for unit in units if by_id[unit.id].status == 0
                )
                / total,
                presence_share=sum(
                    unit.weight for unit in units if by_id[unit.id].status > 0
                )
                / total,
                present=any(status > 0 for status in statuses),
            )
        )
    return result
