# Story recall analysis

Quantitative analysis of four consecutive retellings of the Russian source story
"Об одиночестве". The project is set up for Python 3.12 and uses `uv` for all
dependencies.

## Data note

The source document has one transcript/clinical ID mismatch (`ЖНВ` / `ЯНН`).
The canonical ID is resolved from the first code occurrence in the Word
document. See the data-source notes:

- [Russian](docs/data_source_notes.md)
- [中文](docs/data_source_notes.zh.md)

## Data privacy

The source Word document with transcripts and the clinical table, and everything
under `outputs*/`, is intentionally ignored by git. These files contain
participant-level data and should not be included in a public source package.
Pseudonymous participant codes remain in the alias configuration, tests, and
source notes because they are needed to reproduce identifier resolution; no
individual clinical values are reproduced there.

## Current status

- Document ingestion and structure validation.
- Clinical/transcript data audit.
- Explicit alias resolution for the `ЖНВ` / `ЯНН` case.
- Reference story graph, normalization, unit matching, and microplot scoring.
- Retention, IDI, KNOKS correlation, and time-effect analysis.
- Cross-cutting thematic scores and theme-level semantic similarity.
- Optional Sentence-Transformers global semantic drift analysis.
- Generated tables, figures, and report under `outputs/`.

## Project layout

```text
src/story_recall_analysis/
  data/        # ingest.py, aliases.py, dataset.py, audit.py
  nlp/         # normalize.py, matching.py
  story/       # graph.py
  metrics/     # timepoints.py, retention.py, dynamics.py
  analysis/    # correlations.py, time_effects.py
  reporting/   # report.py, plots.py, export.py
  pipeline.py  # orchestration of the analysis stages
  cli.py       # command-line entry points
  paths.py     # project and input/output paths
scripts/
  make_document_figures.py  # publication-quality figure suite
```

Tests mirror these functional areas under `tests/data`, `tests/nlp`,
`tests/story`, `tests/metrics`, and `tests/analysis`.

## Run

```text
uv run story-recall-analysis analyze
```

Optional arguments:

```text
uv run story-recall-analysis analyze --output-dir outputs --n-boot 2000
```

The analysis writes CSV files, figures, and `outputs/report.md`.
The report is in Russian, matching the source dataset.
It also writes `outputs/run_manifest.json` with the data/config hashes,
package versions, bootstrap settings, and model settings.

## Semantic drift

The embedding layer is optional:

```text
uv run story-recall-analysis analyze --with-embeddings
```

The default model is `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.
By default the model is loaded from the local workspace cache. To allow a
first-time download, add `--download-embeddings`.
Alternative model:

```text
uv run story-recall-analysis analyze --with-embeddings \
  --embedding-model cointegrated/rubert-tiny2
```

Models are downloaded into the project-local cache `.cache/huggingface`; this
folder is ignored by git. The semantic layer is auxiliary and does not replace
the rule-based `F_t` / `IDI` metrics. PyTorch Inductor's runtime cache is also
kept inside `.cache/torchinductor`.

## Document figures

Generate the polished figure suite for the written report:

```text
uv run python scripts/make_document_figures.py
```

Outputs go to `outputs/document_figures/` as PNG (300 dpi) and SVG, with
bilingual Russian/Chinese captions in `captions.md`. Figure labels put the
short metric name first, followed by a plain-language explanation; the
captions include a short guide to reading the scales and abbreviations plus a
mapping to the code fields.

The Project 3 report is `ЛоуЮаньбо_523_ПМО_Проект3.docx`. Word-width variants of
the semantic and correlation figures are stored in
`outputs/document_figures/word/`.

## Theme layer

Themes are author-defined groups of reference units in
`configs/reference_story.yaml`. The pipeline computes:

- weighted theme completeness from the unit rules;
- theme-level `IDI` relative/absolute loss;
- optional theme-level semantic similarity to the source quotes;
- exploratory correlations of theme metrics with KNOKS and its subtests.

Theme outputs are `theme_scores.csv`, `theme_summary.csv` (wide, for
correlations), `theme_summary_long.csv` (one row per participant and theme),
`theme_correlations.csv`, and, with embeddings,
`theme_semantic_recall_metrics.csv`. These are exploratory; no expert
validation of the theme definitions has been performed.

## Manual and automatic parts

The reference story graph is authored manually: 3 scenes, 5 episodes, 14
semantic units, their required elements, weights 3/2/1, and themes are fixed
in `configs/reference_story.yaml`. The program then automatically evaluates
each of the 88 retellings against that graph. It does not assign 0/0.5/1
manually for each retelling. The graph is an author operationalization, not
an expert-validated annotation.

## Experimental automatic microplots

The automatic microplot route is deliberately kept outside the main scoring
pipeline. It uses a local Ollama model to extract free microplot candidates
from the source story and selected recalls:

```text
uv run story-recall-analysis auto-microplots --model qwen3.5:4b
```

The pilot writes to `outputs/auto_microplots/`: `source.json`, `recalls.json`,
`auto_microplots.csv`, `evaluation.json`, `run_manifest.json`, and
`pilot_report.md`. The model receives only the text, not the hand-built
episode list. These outputs are a methodological demonstration, not a
replacement for the manual reference graph.

## Tests

```text
uv run pytest
```
