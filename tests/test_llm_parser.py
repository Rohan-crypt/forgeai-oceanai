"""Unit tests for LLM JSON extraction/repair and versioned prompt loading."""

from forgeai.llm import extract_and_repair_json, load_prompt


def test_extract_json_from_fences_and_trailing_comma() -> None:
    noisy = """Here is the JSON you requested:
```json
{
  "questions": ["What is the tone?",],
}
```
Hope that helps!"""
    parsed = extract_and_repair_json(noisy)
    assert parsed == {"questions": ["What is the tone?"]}


def test_load_prompt_strips_header_comments() -> None:
    rendered = load_prompt("intake_questions_v1.txt", brief="HR bot", doc_inventory="- leave.md")
    assert "# Version:" not in rendered
    assert "HR bot" in rendered
    assert "- leave.md" in rendered
