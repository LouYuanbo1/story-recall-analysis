from __future__ import annotations

import json
from pathlib import Path

import typer

from .analysis import (
    DEFAULT_BOOTSTRAP_SEED,
    correlation_analysis,
    semantic_rule_concordance,
    theme_metrics,
    time_effect_analysis,
    time_posthoc_analysis,
)
from .data.audit import audit_document
from .data.dataset import load_dataset
from .paths import DEFAULT_DOCX, DEFAULT_OUTPUT_DIR, DEFAULT_STORY_GRAPH
from .pipeline import build_tables
from .reporting.export import write_outputs
from .reporting.manifest import build_run_manifest, write_run_manifest
from .story.graph import load_story_graph

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Quantitative analysis of repeated story retellings.",
)


@app.command()
def analyze(
    output_dir: Path = typer.Option(
        DEFAULT_OUTPUT_DIR,
        "--output-dir",
        "-o",
        help="Directory for generated tables, figures, and the report.",
    ),
    story_graph: Path = typer.Option(
        DEFAULT_STORY_GRAPH,
        "--story-graph",
        help="Reference story graph YAML.",
    ),
    n_boot: int = typer.Option(
        2000,
        "--n-boot",
        min=100,
        help="Bootstrap resamples for Spearman confidence intervals.",
    ),
    with_embeddings: bool = typer.Option(
        False,
        "--with-embeddings",
        "--embeddings",
        help="Add global semantic drift metrics from a Sentence-Transformers model.",
    ),
    embedding_model: str = typer.Option(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "--embedding-model",
        help="Sentence-Transformers model name or local model path.",
    ),
    embedding_device: str = typer.Option(
        "auto",
        "--embedding-device",
        help="Embedding device: auto, cpu, cuda.",
    ),
    download_embeddings: bool = typer.Option(
        False,
        "--download-embeddings",
        help="Allow the embedding model to be downloaded if it is not cached.",
    ),
) -> None:
    """Run the full analysis and write the results."""
    parsed = load_dataset()
    graph = load_story_graph(story_graph)
    embedder = None
    if with_embeddings:
        from .semantic import SentenceEmbedder

        typer.echo(f"Loading embedding model: {embedding_model}")
        embedder = SentenceEmbedder(
            model_name=embedding_model,
            device=embedding_device,
            local_files_only=not download_embeddings,
        )
    tables = build_tables(parsed, graph, embedder=embedder)
    correlations = correlation_analysis(tables.summary, n_boot=n_boot)
    semantic_rule_correlations = (
        semantic_rule_concordance(tables.summary)
        if tables.semantic_recall is not None
        else None
    )
    theme_specs = theme_metrics(
        graph,
        include_semantic=tables.theme_semantic_recall is not None,
    )
    theme_correlations = (
        correlation_analysis(
            tables.theme_summary,
            n_boot=n_boot,
            metrics=theme_specs,
        )
        if theme_specs
        else None
    )
    time_effects = time_effect_analysis(tables.recall)
    time_posthoc = time_posthoc_analysis(tables.recall)
    report_path = write_outputs(
        tables=tables,
        correlations=correlations,
        time_effects=time_effects,
        time_posthoc=time_posthoc,
        graph=graph,
        output_dir=output_dir,
        semantic_rule_correlations=semantic_rule_correlations,
        theme_correlations=theme_correlations,
    )
    command_parts = [
        "story-recall-analysis",
        "analyze",
        "--n-boot",
        str(n_boot),
    ]
    if with_embeddings:
        command_parts.extend(
            [
                "--with-embeddings",
                "--embedding-model",
                embedding_model,
                "--embedding-device",
                embedding_device,
            ]
        )
        if download_embeddings:
            command_parts.append("--download-embeddings")
    manifest = build_run_manifest(
        data_path=DEFAULT_DOCX,
        story_graph_path=story_graph,
        n_boot=n_boot,
        seed=DEFAULT_BOOTSTRAP_SEED,
        embedding_model=embedding_model if with_embeddings else None,
        local_files_only=(not download_embeddings) if with_embeddings else None,
        theme_count=len(graph.themes),
        command=" ".join(command_parts),
    )
    write_run_manifest(output_dir, manifest)
    typer.echo(f"Wrote {report_path}")


@app.command()
def audit() -> None:
    """Validate the source document and print the audit summary."""
    result = audit_document(load_dataset())
    typer.echo(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


@app.command("auto-microplots")
def auto_microplots(
    output_dir: Path = typer.Option(
        DEFAULT_OUTPUT_DIR / "auto_microplots",
        "--output-dir",
        "-o",
        help="Directory for the experimental automatic-extraction pilot.",
    ),
    model: str = typer.Option(
        "qwen3.5:4b",
        "--model",
        help="Ollama model name for the experimental extraction.",
    ),
    base_url: str = typer.Option(
        "http://127.0.0.1:11434",
        "--base-url",
        help="Ollama API base URL.",
    ),
    participants: str = typer.Option(
        "КПМ,ПАИ,МАМ,ЖНВ,ТДА",
        "--participants",
        help="Comma-separated participant codes for the pilot.",
    ),
    timepoints: str = typer.Option(
        "immediate,48h",
        "--timepoints",
        help="Comma-separated timepoints for the pilot.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Ignore the raw-response cache and call the model again.",
    ),
) -> None:
    """Run the experimental free microplot extraction with Ollama."""
    from .experimental.auto_microplots import run_auto_microplot_pilot

    participant_list = [item.strip() for item in participants.split(",") if item.strip()]
    timepoint_list = [item.strip() for item in timepoints.split(",") if item.strip()]
    report_path = run_auto_microplot_pilot(
        parsed=load_dataset(),
        graph=load_story_graph(),
        output_dir=output_dir,
        participants=participant_list,
        timepoints=timepoint_list,
        model=model,
        base_url=base_url,
        force=force,
    )
    typer.echo(f"Wrote {report_path}")
