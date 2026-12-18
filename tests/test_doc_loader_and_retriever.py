"""Unit tests for document loader and configurable local retriever."""

from pathlib import Path
from forgeai.doc_loader import load_documents
from forgeai.models import RetrievalConfig
from forgeai.retriever import LocalRetriever


def test_load_documents_and_retrieve(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text(
        "# Leave Policy\nShore staff receive 22 days of annual leave per year and up to 5 days carry-over.\n",
        encoding="utf-8",
    )
    (tmp_path / "travel.txt").write_text(
        "Travel Policy: Domestic hotel cap is $220 per night. Expense reports are due within 14 days.\n",
        encoding="utf-8",
    )
    (tmp_path / "parts.csv").write_text(
        "part_id,part_name,moq\nSP-01,Impeller Kit,2\n",
        encoding="utf-8",
    )

    meta, chunks = load_documents(tmp_path, chunk_size=300, chunk_overlap=40)
    assert len(meta) == 3
    assert len(chunks) >= 3

    for mode in ("hybrid", "keyword", "semantic"):
        retriever = LocalRetriever(chunks, RetrievalConfig(top_k=2, retriever_type=mode))  # type: ignore[arg-type]
        hits = retriever.retrieve("How many days of annual leave do shore staff get?")
        assert hits
        assert hits[0].chunk.source == "leave.md"
