"""Document ingestion (PDF, CSV, Markdown, TXT) and configurable chunking."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

from forgeai.models import DocumentMetadata

SUPPORTED_EXTENSIONS = {".pdf", ".csv", ".md", ".txt"}


@dataclass
class DocumentChunk:
    chunk_id: str
    source: str
    text: str
    metadata: dict[str, object] = field(default_factory=dict)


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(f"[Page {idx}]\n{txt}")
    return "\n\n".join(pages)


def _read_csv(path: Path) -> tuple[str, list[str], int]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    lines = [f"CSV Columns: {', '.join(columns)} (Total rows: {len(rows)})"]
    for idx, row in enumerate(rows, start=1):
        row_str = " | ".join(f"{k}: {v}" for k, v in row.items() if k is not None)
        lines.append(f"Row {idx}: {row_str}")
    return "\n".join(lines), columns, len(rows)


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def chunk_text(text: str, source: str, chunk_size: int = 500, chunk_overlap: int = 80) -> list[DocumentChunk]:
    """Split text into overlapping character-bounded chunks, preferring line/sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [DocumentChunk(chunk_id=f"{source}::0", source=source, text=cleaned)]

    chunks: list[DocumentChunk] = []
    start = 0
    idx = 0
    step_floor = max(chunk_size // 4, 50)
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            # Prefer breaking on newline or period near the end
            nl = cleaned.rfind("\n", start + step_floor, end)
            dot = cleaned.rfind(". ", start + step_floor, end)
            break_at = max(nl, dot + 1 if dot != -1 else -1)
            if break_at > start + step_floor:
                end = break_at
        snippet = cleaned[start:end].strip()
        if snippet:
            chunks.append(DocumentChunk(chunk_id=f"{source}::{idx}", source=source, text=snippet))
            idx += 1
        if end >= len(cleaned):
            break
        start = max(end - chunk_overlap, start + step_floor)
    return chunks


def load_documents(
    docs_dir: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> tuple[list[DocumentMetadata], list[DocumentChunk]]:
    """Load all supported documents from a directory and return metadata + chunks."""
    root = Path(docs_dir)
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Document folder does not exist: {root}")

    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)
    if not files:
        raise ValueError(f"No supported documents ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in {root}")

    all_meta: list[DocumentMetadata] = []
    all_chunks: list[DocumentChunk] = []

    for path in files:
        ext = path.suffix.lower()
        rel_name = path.relative_to(root).as_posix()
        columns: list[str] = []
        row_count: int | None = None

        if ext == ".pdf":
            raw_text = _read_pdf(path)
        elif ext == ".csv":
            raw_text, columns, row_count = _read_csv(path)
        else:
            raw_text = _read_text(path)

        chunks = chunk_text(raw_text, source=rel_name, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        preview = raw_text[:400].replace("\n", " ").strip()
        all_meta.append(
            DocumentMetadata(
                filename=rel_name,
                file_type=ext.lstrip("."),
                size_bytes=path.stat().st_size,
                preview=preview,
                num_chunks=len(chunks),
                columns=columns,
                row_count=row_count,
            )
        )
        all_chunks.extend(chunks)

    return all_meta, all_chunks


def format_doc_inventory(metadata: list[DocumentMetadata]) -> str:
    """Format document metadata as a compact inventory string for prompts."""
    lines: list[str] = []
    for m in metadata:
        extra = f", columns={m.columns}, rows={m.row_count}" if m.columns else ""
        lines.append(f"- {m.filename} ({m.file_type}, {m.num_chunks} chunks{extra}): {m.preview[:220]}")
    return "\n".join(lines)
