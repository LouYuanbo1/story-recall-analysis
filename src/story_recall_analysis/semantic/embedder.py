from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..paths import PROJECT_ROOT

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_HF_CACHE = PROJECT_ROOT / ".cache" / "huggingface"


def configure_hf_cache(cache_dir: Path = DEFAULT_HF_CACHE) -> Path:
    """Keep Hugging Face downloads inside the project workspace."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    hub_dir = cache_dir / "hub"
    os.environ["HF_HOME"] = str(cache_dir)
    os.environ["HF_HUB_CACHE"] = str(hub_dir)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    return cache_dir


class SentenceEmbedder:
    """Thin, lazy wrapper around a Sentence-Transformers encoder."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str = "auto",
        cache_dir: Path = DEFAULT_HF_CACHE,
        batch_size: int = 32,
        max_seq_length: int | None = 512,
        local_files_only: bool = False,
    ) -> None:
        self.cache_dir = configure_hf_cache(cache_dir)
        self.model_name = model_name
        self.batch_size = batch_size
        torchinductor_cache = self.cache_dir.parent / "torchinductor"
        torchinductor_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(torchinductor_cache))

        import torch
        from sentence_transformers import SentenceTransformer

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        self.model = SentenceTransformer(
            model_name,
            device=device,
            cache_folder=str(self.cache_dir / "hub"),
            local_files_only=local_files_only,
        )
        if max_seq_length is not None:
            self.model.max_seq_length = max_seq_length

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)
