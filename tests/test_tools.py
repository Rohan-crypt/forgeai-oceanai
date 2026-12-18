"""Unit tests for the tool registry, safe calculator, CSV lookup, and tool selection guard."""

from pathlib import Path
from forgeai.models import DocumentMetadata
from forgeai.tools.calculator import run_calculator
from forgeai.tools.csv_lookup import run_csv_lookup
from forgeai.tools.current_date import run_current_date
from forgeai.tools.registry import TOOL_REGISTRY, validate_tool_selection


def test_registry_has_exactly_four_tools() -> None:
    assert set(TOOL_REGISTRY.keys()) == {"csv_lookup", "calculator", "public_http_api", "current_date"}


def test_calculator_safe_arithmetic() -> None:
    assert run_calculator("120 * 0.9 + 450")["result"] == 558.0
    assert run_calculator("sqrt(16) + ceil(2.1)")["result"] == 7.0


def test_calculator_blocks_code_injection() -> None:
    res = run_calculator("__import__('os').system('echo pwned')")
    assert "error" in res
    res2 = run_calculator("2 ** 5000")
    assert "error" in res2


def test_csv_lookup(tmp_path: Path) -> None:
    csv_file = tmp_path / "parts.csv"
    csv_file.write_text(
        "part_id,part_name,unit_price_usd\nP-100,Fuel Injector,250\nP-200,Bilge Pump,600\n",
        encoding="utf-8",
    )
    res = run_csv_lookup(tmp_path, query="Injector")
    assert res["count"] == 1
    assert res["rows"][0]["part_id"] == "P-100"

    res_col = run_csv_lookup(tmp_path, query="P-200", column="part_id")
    assert res_col["count"] == 1
    assert res_col["rows"][0]["part_name"] == "Bilge Pump"


def test_current_date_iso() -> None:
    res = run_current_date()
    assert "date" in res and len(res["date"]) == 10
    assert "T" in res["utc_iso"]


def test_tool_selection_guard_blocks_weather_for_hr() -> None:
    hr_meta = [DocumentMetadata(filename="leave.md", file_type="md", size_bytes=100, preview="Leave policy")]
    valid, rejected = validate_tool_selection(
        ["public_http_api", "csv_lookup", "current_date", "unknown_tool"],
        "I need an assistant that answers HR policy questions for shore staff.",
        hr_meta,
    )
    assert valid == ["current_date"]
    assert len(rejected) == 3


def test_tool_selection_guard_allows_weather_when_requested() -> None:
    meta = [DocumentMetadata(filename="ports.md", file_type="md", size_bytes=100, preview="Port guide")]
    valid, rejected = validate_tool_selection(
        ["public_http_api", "current_date"],
        "Assistant for port weather forecast and departure planning.",
        meta,
    )
    assert valid == ["public_http_api", "current_date"]
    assert rejected == []
