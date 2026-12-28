from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from ..paths import DEFAULT_STORY_GRAPH

Level = Literal["core", "background", "detail"]


class SceneSpec(BaseModel):
    id: str
    order: int
    title: str
    microplots: list[str] = Field(default_factory=list)


class MicroplotSpec(BaseModel):
    id: str
    scene: str
    order: int
    title: str


class ConceptSpec(BaseModel):
    id: str
    lemmas: list[str] = Field(default_factory=list)
    patterns: list[str] = Field(default_factory=list)
    negation_sensitive: bool = True


class UnitSpec(BaseModel):
    id: str
    scene: str
    microplot: str
    order: int
    level: Level
    weight: float
    title: str
    tags: list[str] = Field(default_factory=list)
    source_quote: str
    required: list[str]
    optional: list[str] = Field(default_factory=list)
    gate: list[str] = Field(default_factory=list)
    exclude_patterns: list[str] = Field(default_factory=list)
    exclude_status: float = 0.0
    min_partial: int
    allow_adjacent: bool = True


class ThemeSpec(BaseModel):
    """A cross-cutting semantic theme assembled from reference units."""

    id: str
    order: int
    title: str
    description: str = ""
    unit_ids: list[str] = Field(default_factory=list)


class StoryGraph(BaseModel):
    schema_version: int = 1
    id: str
    language: str
    title: str
    source_paragraphs: list[str]
    scenes: list[SceneSpec]
    microplots: list[MicroplotSpec]
    concepts: dict[str, ConceptSpec]
    units: list[UnitSpec]
    themes: list[ThemeSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_references(self) -> StoryGraph:
        scene_ids = {scene.id for scene in self.scenes}
        microplot_ids = {microplot.id for microplot in self.microplots}
        unit_ids = {unit.id for unit in self.units}
        theme_ids = {theme.id for theme in self.themes}

        if len(scene_ids) != len(self.scenes):
            raise ValueError("scene ids must be unique")
        if len(microplot_ids) != len(self.microplots):
            raise ValueError("microplot ids must be unique")
        if len(unit_ids) != len(self.units):
            raise ValueError("unit ids must be unique")
        if len(theme_ids) != len(self.themes):
            raise ValueError("theme ids must be unique")

        for scene in self.scenes:
            for microplot_id in scene.microplots:
                if microplot_id not in microplot_ids:
                    raise ValueError(
                        f"scene {scene.id!r} references unknown microplot {microplot_id!r}"
                    )

        for microplot in self.microplots:
            if microplot.scene not in scene_ids:
                raise ValueError(
                    f"microplot {microplot.id!r} references unknown scene {microplot.scene!r}"
                )

        for unit in self.units:
            if unit.scene not in scene_ids:
                raise ValueError(
                    f"unit {unit.id!r} references unknown scene {unit.scene!r}"
                )
            if unit.microplot not in microplot_ids:
                raise ValueError(
                    f"unit {unit.id!r} references unknown microplot {unit.microplot!r}"
                )
            microplot = next(
                item for item in self.microplots if item.id == unit.microplot
            )
            if microplot.scene != unit.scene:
                raise ValueError(
                    f"unit {unit.id!r} scene {unit.scene!r} does not match "
                    f"microplot scene {microplot.scene!r}"
                )
            for concept_id in unit.required + unit.optional + unit.gate:
                if concept_id not in self.concepts:
                    raise ValueError(
                        f"unit {unit.id!r} references unknown concept {concept_id!r}"
                    )
            if not unit.required:
                raise ValueError(f"unit {unit.id!r} has no required concepts")
            if not 1 <= unit.min_partial <= len(unit.required):
                raise ValueError(
                    f"unit {unit.id!r} has min_partial outside 1..len(required)"
                )
            if unit.weight <= 0:
                raise ValueError(f"unit {unit.id!r} must have a positive weight")

        for theme in self.themes:
            if not theme.unit_ids:
                raise ValueError(f"theme {theme.id!r} has no units")
            for unit_id in theme.unit_ids:
                if unit_id not in unit_ids:
                    raise ValueError(
                        f"theme {theme.id!r} references unknown unit {unit_id!r}"
                    )

        return self

    @property
    def total_weight(self) -> float:
        return sum(unit.weight for unit in self.units)

    @property
    def units_by_id(self) -> dict[str, UnitSpec]:
        return {unit.id: unit for unit in self.units}

    @property
    def microplots_by_id(self) -> dict[str, MicroplotSpec]:
        return {microplot.id: microplot for microplot in self.microplots}

    @property
    def themes_by_id(self) -> dict[str, ThemeSpec]:
        return {theme.id: theme for theme in self.themes}


def load_story_graph(path: Path = DEFAULT_STORY_GRAPH) -> StoryGraph:
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not payload:
        raise ValueError(f"story graph is empty: {path}")
    concepts = {
        concept_id: ConceptSpec(id=concept_id, **concept)
        for concept_id, concept in payload.pop("concepts").items()
    }
    graph = StoryGraph(concepts=concepts, **payload)
    return graph
