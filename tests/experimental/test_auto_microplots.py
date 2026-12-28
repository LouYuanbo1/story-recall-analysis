from __future__ import annotations

from story_recall_analysis.experimental.auto_microplots import (
    microplot_schema,
    parse_extraction,
)


def test_parse_extraction_accepts_json_fence_and_prose():
    content = """Вот результат:
```json
{
  "microplots": [
    {
      "title": "Ночное испытание",
      "summary": "Мальчик проводит ночь в лесу.",
      "themes": ["страх", "ночь"],
      "events": ["Отец завязывает глаза", "Мальчик сидит под деревом"],
      "evidence": ["он боялся"]
    }
  ]
}
```
"""
    result = parse_extraction(content)
    assert len(result.microplots) == 1
    assert result.microplots[0].title == "Ночное испытание"
    assert result.microplots[0].themes == ["страх", "ночь"]


def test_microplot_schema_has_required_fields():
    schema = microplot_schema(1, 8)
    item = schema["properties"]["microplots"]["items"]
    assert {"title", "summary", "themes", "events", "evidence"} <= set(
        item["required"]
    )
