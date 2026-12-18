"""Requirement 5: Automated Evaluation Set Generator (>= 20 test cases from documents)."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field

from forgeai.doc_loader import DocumentChunk
from forgeai.llm import LLMClient, load_prompt
from forgeai.models import EvalCase, EvalSet, RequirementsDoc


class _GeneratedCase(BaseModel):
    question: str
    category: str = "answerable"
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    rationale: str = ""


class _BatchOut(BaseModel):
    cases: list[_GeneratedCase] = Field(default_factory=list)


def _sample_diverse_excerpts(chunks: list[DocumentChunk], max_chars: int = 7500) -> str:
    """Sample chunks evenly across all source documents so every doc is represented."""
    by_source: dict[str, list[DocumentChunk]] = {}
    for c in chunks:
        by_source.setdefault(c.source, []).append(c)

    selected: list[str] = []
    total = 0
    idx = 0
    sources = sorted(by_source.keys())
    while total < max_chars:
        added_any = False
        for src in sources:
            doc_chunks = by_source[src]
            if idx < len(doc_chunks):
                ch = doc_chunks[idx]
                block = f"[Source: {ch.source}]\n{ch.text}"
                if total + len(block) <= max_chars:
                    selected.append(block)
                    total += len(block)
                added_any = True
        if not added_any:
            break
        idx += 1
    return "\n\n".join(selected)


def run_eval_generation(
    requirements: RequirementsDoc,
    chunks: list[DocumentChunk],
    llm: LLMClient,
    *,
    min_cases: int = 20,
    out_dir: Path | None = None,
) -> EvalSet:
    """Auto-generate >= 20 test cases spanning answerable, out_of_scope, and edge_case."""
    excerpts = _sample_diverse_excerpts(chunks)
    req_summary = (
        f"Scope: {requirements.scope}\n"
        f"Audience: {requirements.audience}\n"
        f"Must Answer: {requirements.must_answer_topics}\n"
        f"Must Refuse: {requirements.must_refuse_topics}"
    )

    plan = [
        ("answerable", 10),
        ("out_of_scope", 5),
        ("edge_case", 5),
    ]

    collected: list[_GeneratedCase] = []
    seen_questions: set[str] = set()

    for category, count in plan:
        prompt = load_prompt(
            "eval_generator_v1.txt",
            num_cases=count,
            requirements_summary=req_summary,
            document_excerpts=excerpts,
            category=category,
        )
        batch = llm.generate_structured(prompt, _BatchOut)
        for item in batch.cases:
            q_norm = item.question.strip().lower()
            if not q_norm or q_norm in seen_questions:
                continue
            seen_questions.add(q_norm)
            item.category = category
            if category == "out_of_scope":
                item.should_refuse = True
                item.expected_sources = []
                item.expected_facts = []
            collected.append(item)

    # Top up if deduplication left fewer than min_cases
    top_up_attempts = 0
    while len(collected) < min_cases and top_up_attempts < 3:
        needed = min_cases - len(collected)
        prompt = load_prompt(
            "eval_generator_v1.txt",
            num_cases=max(needed, 4),
            requirements_summary=req_summary,
            document_excerpts=excerpts,
            category="answerable",
        )
        batch = llm.generate_structured(prompt, _BatchOut)
        for item in batch.cases:
            q_norm = item.question.strip().lower()
            if q_norm and q_norm not in seen_questions:
                seen_questions.add(q_norm)
                item.category = "answerable"
                item.should_refuse = False
                collected.append(item)
        top_up_attempts += 1

    eval_cases = [
        EvalCase(
            id=f"eval_{i:03d}",
            question=c.question.strip(),
            category=c.category,  # type: ignore[arg-type]
            expected_sources=c.expected_sources,
            expected_facts=c.expected_facts,
            should_refuse=c.should_refuse,
            rationale=c.rationale,
        )
        for i, c in enumerate(collected, start=1)
    ]

    eval_set = EvalSet(agent_name=requirements.agent_name, cases=eval_cases)
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_set.json").write_text(eval_set.model_dump_json(indent=2), encoding="utf-8")

    return eval_set
