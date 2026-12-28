from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DOCX = PROJECT_ROOT / "20261019 Андреюк - Транскрипции пересказов.docx"
DEFAULT_ALIASES = PROJECT_ROOT / "configs" / "id_aliases.yaml"
DEFAULT_STORY_GRAPH = PROJECT_ROOT / "configs" / "reference_story.yaml"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"
