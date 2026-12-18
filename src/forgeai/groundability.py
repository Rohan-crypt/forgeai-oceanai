"""Requirement 2: Groundability Guard."""

from __future__ import annotations

from pathlib import Path

from forgeai.doc_loader import DocumentChunk
from forgeai.llm import LLMClient, load_prompt
from forgeai.models import GroundabilityReport, RequirementsDoc, RetrievalConfig, TopicGroundability
from forgeai.retriever import LocalRetriever


def run_groundability_check(
    requirements: RequirementsDoc,
    chunks: list[DocumentChunk],
    llm: LLMClient,
    *,
    out_dir: Path | None = None,
) -> GroundabilityReport:
    """Verify whether each must_answer_topic is supported by the document chunks."""
    retriever = LocalRetriever(chunks, RetrievalConfig(chunk_size=500, chunk_overlap=80, top_k=4, retriever_type="hybrid"))
    topic_results: list[TopicGroundability] = []
    warnings: list[str] = []

    for topic in requirements.must_answer_topics:
        hits = retriever.retrieve(topic, top_k=4)
        if not hits:
            tg = TopicGroundability(
                topic=topic,
                status="unsupported",
                citations=[],
                evidence_summary="No document chunks matched this topic.",
                missing_gaps=[f"No supporting documents found for '{topic}'."],
            )
        else:
            evidence_str = "\n\n".join(
                f"[Source: {h.chunk.source} | score={h.score:.3f}]\n{h.chunk.text}" for h in hits
            )
            prompt = load_prompt("groundability_v1.txt", topic=topic, evidence_chunks=evidence_str)
            tg = llm.generate_structured(prompt, TopicGroundability)
            # Ensure cited sources actually come from retrieved hits
            valid_sources = {h.chunk.source for h in hits}
            tg.citations = [c for c in tg.citations if c in valid_sources] or sorted(valid_sources)[:2]

        topic_results.append(tg)
        if tg.status != "supported":
            gap_desc = "; ".join(tg.missing_gaps) if tg.missing_gaps else tg.evidence_summary
            warnings.append(f"[{tg.status.upper()}] {tg.topic}: {gap_desc}")

    statuses = {t.status for t in topic_results}
    if statuses == {"supported"}:
        overall = "fully_grounded"
    elif "supported" in statuses or "partial" in statuses:
        overall = "partially_grounded"
    else:
        overall = "ungrounded"

    report = GroundabilityReport(
        overall_status=overall,
        topics=topic_results,
        warnings=warnings,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "groundability_report.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")

    return report
