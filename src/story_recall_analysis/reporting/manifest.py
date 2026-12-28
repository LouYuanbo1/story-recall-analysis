from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from ..paths import PROJECT_ROOT


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _package_versions() -> dict[str, str | None]:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "statsmodels",
        "sentence-transformers",
        "pymorphy3",
        "pydantic",
        "torch",
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _git_commit() -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout.strip() or None


def build_run_manifest(
    *,
    data_path: Path,
    story_graph_path: Path,
    n_boot: int,
    seed: int,
    embedding_model: str | None,
    local_files_only: bool | None,
    theme_count: int,
    command: str,
) -> dict:
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "python_version": platform.python_version(),
        "packages": _package_versions(),
        "data": {
            "path": str(data_path),
            "sha256": file_sha256(data_path),
        },
        "story_graph": {
            "path": str(story_graph_path),
            "sha256": file_sha256(story_graph_path),
        },
        "n_boot": n_boot,
        "seed": seed,
        "embedding_model": embedding_model,
        "local_files_only": local_files_only,
        "theme_count": theme_count,
        "command": command,
    }


def write_run_manifest(output_dir: Path, manifest: dict) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "run_manifest.json"
    path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path
