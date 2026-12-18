"""CSV lookup tool for querying/filtering CSV files in the document folder."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def run_csv_lookup(
    docs_dir: str | Path,
    filename: str = "",
    query: str = "",
    column: str = "",
    limit: int = 10,
    **_: Any,
) -> dict[str, Any]:
    """Query rows from CSV files inside docs_dir."""
    root = Path(docs_dir)
    csv_files = sorted(root.rglob("*.csv"))
    if not csv_files:
        return {"error": "No CSV files found in document folder."}

    target_files = [f for f in csv_files if not filename or filename.lower() in f.name.lower()]
    if not target_files:
        return {"error": f"CSV file matching '{filename}' not found. Available: {[f.name for f in csv_files]}"}

    matches: list[dict[str, Any]] = []
    q = query.strip().lower()
    col = column.strip().lower()

    for csv_path in target_files:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if not q:
                    matches.append({"_file": csv_path.name, **row})
                else:
                    if col:
                        # Match specific column (case-insensitive column name)
                        matched_col = next((k for k in row if k and k.lower() == col), None)
                        val = str(row.get(matched_col, "")).lower() if matched_col else ""
                        if q in val:
                            matches.append({"_file": csv_path.name, **row})
                    else:
                        if any(q in str(v).lower() for v in row.values() if v is not None):
                            matches.append({"_file": csv_path.name, **row})
                if len(matches) >= limit:
                    break
        if len(matches) >= limit:
            break

    return {
        "files_searched": [f.name for f in target_files],
        "query": query,
        "count": len(matches),
        "rows": matches,
    }
