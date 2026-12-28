from __future__ import annotations

import json

from story_recall_analysis.paths import DEFAULT_DOCX, DEFAULT_STORY_GRAPH
from story_recall_analysis.reporting.manifest import (
    build_run_manifest,
    write_run_manifest,
)


def test_manifest_records_data_and_model(tmp_path):
    manifest = build_run_manifest(
        data_path=DEFAULT_DOCX,
        story_graph_path=DEFAULT_STORY_GRAPH,
        n_boot=2000,
        seed=20261225,
        embedding_model="test-model",
        local_files_only=True,
        theme_count=6,
        command="test",
    )

    assert manifest["data"]["sha256"]
    assert manifest["story_graph"]["sha256"]
    assert manifest["n_boot"] == 2000
    assert manifest["theme_count"] == 6
    assert manifest["embedding_model"] == "test-model"

    path = write_run_manifest(tmp_path, manifest)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["seed"] == 20261225
