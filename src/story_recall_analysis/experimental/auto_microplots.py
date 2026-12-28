from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import linear_sum_assignment

from ..data.ingest import ParsedDocument
from ..metrics.timepoints import TIMEPOINT_LABELS_RU, TIMEPOINT_ORDER
from ..semantic.embedder import SentenceEmbedder
from ..story.graph import StoryGraph

ExtractionKind = Literal["source", "recall"]


class AutoMicroplot(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str
    summary: str
    themes: list[str] = Field(default_factory=list)
    events: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)


class AutoExtraction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    microplots: list[AutoMicroplot] = Field(default_factory=list)


@dataclass
class OllamaClient:
    base_url: str = "http://127.0.0.1:11434"
    model: str = "qwen3.5:4b"
    timeout: int = 900
    num_ctx: int = 8192
    num_predict: int = 2500
    seed: int = 42

    def chat(self, *, system: str, user: str, schema: dict) -> dict:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "think": False,
            "format": schema,
            "options": {
                "temperature": 0,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
            },
        }
        request = urllib.request.Request(
            f"{self.base_url.rstrip('/')}/api/chat",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Ollama request failed: {exc}") from exc
        content = data.get("message", {}).get("content", "")
        if not content:
            raise RuntimeError("Ollama returned an empty response")
        return data


PROMPT_VERSION = "auto-microplot-v1"

SOURCE_SYSTEM = """Ты — исследовательский ассистент по анализу русского текста.
Разбей текст на 4–7 микросюжетов. Микросюжет — один законченный смысловой этап
из 2–5 связанных событий. Не объединяй разные этапы: подготовку, ночное
испытание, утро и встречу с отцом нужно разделять.
Верни ТОЛЬКО валидный JSON по заданной схеме. Не выдумывай факты.
В evidence давай точные цитаты из текста. Если фрагмент сомнительный, лучше
не включай его."""

RECALL_SYSTEM = """Ты — исследовательский ассистент по анализу русского текста.
Выдели из пересказа 1–8 микросюжетов. Микросюжет — небольшой законченный
смысловой этап из 2–5 связанных событий. Не добавляй того, чего нет в тексте.
Верни ТОЛЬКО валидный JSON по заданной схеме. В evidence давай точные цитаты
из текста. Если в пересказе только один смысловой этап, верни один микросюжет."""


def microplot_schema(min_items: int, max_items: int) -> dict:
    return {
        "type": "object",
        "properties": {
            "microplots": {
                "type": "array",
                "minItems": min_items,
                "maxItems": max_items,
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "summary": {"type": "string"},
                        "themes": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "events": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                        "evidence": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                    "required": [
                        "title",
                        "summary",
                        "themes",
                        "events",
                        "evidence",
                    ],
                },
            }
        },
        "required": ["microplots"],
    }


def parse_extraction(content: str) -> AutoExtraction:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise
        payload = json.loads(text[start : end + 1])
    return AutoExtraction.model_validate(payload)


def _cache_key(
    *,
    model: str,
    prompt_version: str,
    kind: ExtractionKind,
    text: str,
) -> str:
    payload = "\n".join([model, prompt_version, kind, text])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_one(
    *,
    text: str,
    kind: ExtractionKind,
    client: OllamaClient,
    raw_dir: Path,
    force: bool,
) -> tuple[AutoExtraction, dict]:
    system = SOURCE_SYSTEM if kind == "source" else RECALL_SYSTEM
    schema = (
        microplot_schema(4, 7) if kind == "source" else microplot_schema(1, 8)
    )
    key = _cache_key(
        model=client.model,
        prompt_version=PROMPT_VERSION,
        kind=kind,
        text=text,
    )
    cache_path = raw_dir / f"{key}.json"
    if cache_path.exists() and not force:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        raw = client.chat(
            system=system,
            user=f"Текст:\n{text}\n\nВыдели микросюжеты по схеме.",
            schema=schema,
        )
        raw_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(raw, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    content = raw["message"]["content"]
    return parse_extraction(content), raw


def _manual_episode_texts(graph: StoryGraph) -> dict[str, str]:
    rows: dict[str, str] = {}
    for microplot in sorted(graph.microplots, key=lambda item: item.order):
        units = sorted(
            (unit for unit in graph.units if unit.microplot == microplot.id),
            key=lambda item: item.order,
        )
        quotes = " ".join(unit.source_quote for unit in units)
        rows[microplot.id] = f"{microplot.title}. {quotes}"
    return rows


def _auto_text(microplot: AutoMicroplot) -> str:
    return " ".join(
        [microplot.title, microplot.summary, *microplot.events]
    )


def _evaluate_source(
    *,
    source: AutoExtraction,
    graph: StoryGraph,
) -> dict:
    manual = _manual_episode_texts(graph)
    manual_ids = list(manual)
    if not source.microplots:
        return {
            "manual_count": len(manual_ids),
            "auto_count": 0,
            "matched": [],
            "unmatched_manual": [
                {
                    "manual_id": microplot_id,
                    "manual_title": graph.microplots_by_id[microplot_id].title,
                }
                for microplot_id in manual_ids
            ],
            "mean_similarity": None,
        }

    auto_texts = [_auto_text(item) for item in source.microplots]
    embedder = SentenceEmbedder(local_files_only=True, device="cpu")
    vectors = embedder.encode(list(manual.values()) + auto_texts)
    manual_vectors = vectors[: len(manual_ids)]
    auto_vectors = vectors[len(manual_ids) :]
    similarities = np.clip(manual_vectors @ auto_vectors.T, -1.0, 1.0)

    row_indices, col_indices = linear_sum_assignment(-similarities)
    matched = []
    for row, col in zip(row_indices, col_indices, strict=True):
        matched.append(
            {
                "manual_id": manual_ids[row],
                "manual_title": graph.microplots_by_id[manual_ids[row]].title,
                "auto_title": source.microplots[col].title,
                "similarity": float(similarities[row, col]),
            }
        )
    matched_manual_ids = {item["manual_id"] for item in matched}
    unmatched_manual = [
        {
            "manual_id": microplot_id,
            "manual_title": graph.microplots_by_id[microplot_id].title,
        }
        for microplot_id in manual_ids
        if microplot_id not in matched_manual_ids
    ]
    return {
        "manual_count": len(manual_ids),
        "auto_count": len(source.microplots),
        "matched": matched,
        "unmatched_manual": unmatched_manual,
        "mean_similarity": float(np.mean([item["similarity"] for item in matched])),
    }


def _write_markdown_report(
    *,
    path: Path,
    model: str,
    participants: list[str],
    timepoints: list[str],
    source: AutoExtraction,
    recalls: list[dict],
    evaluation: dict,
) -> None:
    source_rows = "\n".join(
        f"| {index + 1} | {item.title} | {item.summary} | "
        f"{', '.join(item.themes)} |"
        for index, item in enumerate(source.microplots)
    )
    match_rows = "\n".join(
        f"| {item['manual_title']} | {item['auto_title']} | "
        f"{item['similarity']:.3f} |"
        for item in evaluation.get("matched", [])
    )
    unmatched_rows = "\n".join(
        f"| {item['manual_title']} | — | — |"
        for item in evaluation.get("unmatched_manual", [])
    )
    if unmatched_rows:
        match_rows = f"{match_rows}\n{unmatched_rows}" if match_rows else unmatched_rows
    count_rows = "\n".join(
        f"| {item['participant_code']} | {item['timepoint_label']} | "
        f"{len(item['microplots'])} |"
        for item in recalls
    )
    lines = [
        "# Автоматическое извлечение микросюжетов: исследовательский пилот",
        "",
        f"- Модель: `{model}`.",
        f"- Версия промпта: `{PROMPT_VERSION}`.",
        f"- Участники: {', '.join(participants)}.",
        f"- Временные точки: {', '.join(timepoints)}.",
        "- Модель не получала ручной граф эпизодов; она выделяла микросюжеты свободно.",
        "",
        "## Источник",
        "",
        f"Автоматически выделено микросюжетов: {len(source.microplots)}.",
        "",
        "| № | Автоматический заголовок | Краткое описание | Темы |",
        "|---:|---|---|---|",
        source_rows,
        "",
        "Сопоставление с ручным графом (семантическое сопоставление):",
        "",
        "| Ручной эпизод | Автоматический микросюжет | Сходство |",
        "|---|---|---:|",
        match_rows,
        "",
        "## Пересказы",
        "",
        "| Участник | Время | Число автоматических микросюжетов |",
        "|---|---|---:|",
        count_rows,
        "",
        "## Что показал пилот",
        "",
        "- Модель выделяет несколько микросюжетов без ручного списка.",
        "- Границы автоматических микросюжетов не всегда совпадают с ручным графом:",
        "  модель может объединять два близких эпизода или делить один на два.",
        "- Выход содержит заголовок, краткое описание, темы, события и цитаты-доказательства.",
        "- Это доказательство методики; автоматические микросюжеты пока не используются",
        "  для итоговых F/IDI.",
        "",
        "## Ограничения",
        "",
        "- Один рассказ и 10 пересказов; это пилот, а не валидация.",
        "- Нет экспертной проверки границ и тем.",
        "- Модель может пропускать или добавлять детали; evidence требует ручной проверки.",
        "- Для полноценной версии нужны автоматическое сопоставление и оценка на большей выборке.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def run_auto_microplot_pilot(
    *,
    parsed: ParsedDocument,
    graph: StoryGraph,
    output_dir: Path,
    participants: list[str],
    timepoints: list[str],
    model: str = "qwen3.5:4b",
    base_url: str = "http://127.0.0.1:11434",
    force: bool = False,
) -> Path:
    """Run a local-LLM pilot without touching the main analysis results."""
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    client = OllamaClient(model=model, base_url=base_url)

    participant_by_code = {item.code: item for item in parsed.participants}
    missing_codes = [code for code in participants if code not in participant_by_code]
    if missing_codes:
        raise ValueError(f"unknown participants: {missing_codes}")
    missing_timepoints = [
        timepoint for timepoint in timepoints if timepoint not in TIMEPOINT_ORDER
    ]
    if missing_timepoints:
        raise ValueError(f"unknown timepoints: {missing_timepoints}")

    source_text = " ".join(graph.source_paragraphs)
    source, _ = _extract_one(
        text=source_text,
        kind="source",
        client=client,
        raw_dir=raw_dir,
        force=force,
    )

    recalls: list[dict] = []
    for code in participants:
        participant = participant_by_code[code]
        recall_by_timepoint = {recall.timepoint: recall for recall in participant.recalls}
        for timepoint in timepoints:
            recall = recall_by_timepoint.get(timepoint)
            if recall is None:
                raise ValueError(f"{code} has no recall for {timepoint}")
            extraction, _ = _extract_one(
                text=recall.text,
                kind="recall",
                client=client,
                raw_dir=raw_dir,
                force=force,
            )
            recalls.append(
                {
                    "participant_code": code,
                    "group": participant.group,
                    "timepoint": timepoint,
                    "timepoint_label": TIMEPOINT_LABELS_RU[timepoint],
                    "microplots": [item.model_dump() for item in extraction.microplots],
                }
            )

    evaluation = _evaluate_source(source=source, graph=graph)
    (output_dir / "source.json").write_text(
        json.dumps(
            {
                "model": model,
                "prompt_version": PROMPT_VERSION,
                "microplots": [item.model_dump() for item in source.microplots],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (output_dir / "recalls.json").write_text(
        json.dumps(recalls, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (output_dir / "evaluation.json").write_text(
        json.dumps(evaluation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows: list[dict] = []
    for item in [
        {
            "participant_code": "SOURCE",
            "group": None,
            "timepoint": "source",
            "timepoint_label": "Источник",
            "microplots": [microplot.model_dump() for microplot in source.microplots],
        },
        *recalls,
    ]:
        for index, microplot in enumerate(item["microplots"], start=1):
            rows.append(
                {
                    "participant_code": item["participant_code"],
                    "group": item["group"],
                    "timepoint": item["timepoint"],
                    "timepoint_label": item["timepoint_label"],
                    "microplot_index": index,
                    "title": microplot["title"],
                    "summary": microplot["summary"],
                    "themes": "|".join(microplot["themes"]),
                    "events": "|".join(microplot["events"]),
                    "evidence": "|".join(microplot["evidence"]),
                }
            )
    pd.DataFrame(rows).to_csv(
        output_dir / "auto_microplots.csv",
        index=False,
    )

    (output_dir / "run_manifest.json").write_text(
        json.dumps(
            {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "model": model,
                "base_url": base_url,
                "prompt_version": PROMPT_VERSION,
                "participants": participants,
                "timepoints": timepoints,
                "recall_text_count": len(recalls),
                "source_microplot_count": len(source.microplots),
                "temperature": 0,
                "seed": 42,
                "num_ctx": 8192,
                "num_predict": 2500,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    report_path = output_dir / "pilot_report.md"
    _write_markdown_report(
        path=report_path,
        model=model,
        participants=participants,
        timepoints=timepoints,
        source=source,
        recalls=recalls,
        evaluation=evaluation,
    )
    return report_path
