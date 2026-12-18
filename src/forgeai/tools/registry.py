"""Central tool registry and strict tool-selection validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from forgeai.models import DocumentMetadata
from forgeai.tools.calculator import run_calculator
from forgeai.tools.csv_lookup import run_csv_lookup
from forgeai.tools.current_date import run_current_date
from forgeai.tools.public_http_api import run_public_http_api


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, str]
    fn: Callable[..., dict[str, Any]]


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Query and filter rows from CSV files in the document folder.",
        parameters_schema={"query": "search substring", "column": "optional column name", "filename": "optional csv filename"},
        fn=run_csv_lookup,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate arithmetic/math expressions safely (totals, discounts, lead-time math).",
        parameters_schema={"expression": "arithmetic expression, e.g. '120 * 0.9 + 450'"},
        fn=run_calculator,
    ),
    "public_http_api": ToolSpec(
        name="public_http_api",
        description="Keyless Open-Meteo API lookup for live weather conditions at a location.",
        parameters_schema={"location": "city or port name"},
        fn=run_public_http_api,
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return current date and time in ISO-8601 format.",
        parameters_schema={},
        fn=run_current_date,
    ),
}


def format_tool_catalog() -> str:
    """Format the 4 registry tools for LLM prompts."""
    lines: list[str] = []
    for spec in TOOL_REGISTRY.values():
        lines.append(f"- {spec.name}: {spec.description} | args={spec.parameters_schema}")
    return "\n".join(lines)


def validate_tool_selection(
    selected_tools: list[str],
    brief: str,
    doc_metadata: list[DocumentMetadata],
) -> tuple[list[str], list[str]]:
    """Enforce strict tool selection: reject unknown or domain-mismatched tools.

    Returns (valid_tools, rejected_reasons).
    """
    has_csv = any(m.file_type == "csv" for m in doc_metadata)
    brief_lower = brief.lower()
    weather_keywords = ("weather", "forecast", "temperature", "wind", "storm", "climate", "port conditions", "open-meteo")
    needs_weather = any(kw in brief_lower for kw in weather_keywords)

    valid: list[str] = []
    rejected: list[str] = []
    seen: set[str] = set()

    for name in selected_tools:
        if name in seen:
            continue
        seen.add(name)
        if name not in TOOL_REGISTRY:
            rejected.append(f"Rejected unknown tool '{name}'.")
            continue
        if name == "csv_lookup" and not has_csv:
            rejected.append("Rejected 'csv_lookup': no CSV files present in document folder.")
            continue
        if name == "public_http_api" and not needs_weather:
            rejected.append("Rejected 'public_http_api': brief does not request weather or external location data.")
            continue
        valid.append(name)

    return valid, rejected


def execute_tool(name: str, args: dict[str, Any], docs_dir: str | Path) -> dict[str, Any]:
    """Execute a registered tool safely."""
    if name not in TOOL_REGISTRY:
        return {"error": f"Unknown tool: {name}"}
    spec = TOOL_REGISTRY[name]
    if name == "csv_lookup":
        return spec.fn(docs_dir=docs_dir, **args)
    return spec.fn(**args)
