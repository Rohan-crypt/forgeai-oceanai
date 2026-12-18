"""Requirement 1: Intake Interviewer."""

from __future__ import annotations

from pathlib import Path
from pydantic import BaseModel, Field

from forgeai.doc_loader import format_doc_inventory
from forgeai.llm import LLMClient, load_prompt
from forgeai.models import DocumentMetadata, RequirementsDoc
from forgeai.tools.registry import format_tool_catalog, validate_tool_selection


class _QuestionsOut(BaseModel):
    questions: list[str] = Field(default_factory=list, max_length=5)


class _RequirementsOut(BaseModel):
    agent_name: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    candidate_tools: list[str] = Field(default_factory=list)


def run_intake(
    brief: str,
    doc_metadata: list[DocumentMetadata],
    llm: LLMClient,
    *,
    unattended: bool = False,
    out_dir: Path | None = None,
) -> RequirementsDoc:
    """Run the intake interview (interactive or unattended) and produce RequirementsDoc."""
    doc_inventory = format_doc_inventory(doc_metadata)

    q_prompt = load_prompt("intake_questions_v1.txt", brief=brief, doc_inventory=doc_inventory)
    q_out = llm.generate_structured(q_prompt, _QuestionsOut)
    questions = q_out.questions[:5]

    qa_pairs: list[dict[str, str]] = []
    if unattended:
        for q in questions:
            qa_pairs.append({"question": q, "answer": "Use defaults inferred from the brief and provided documents."})
    else:
        print("\n=== ForgeAI Intake Interview (press Enter to accept brief/doc default) ===")
        for idx, q in enumerate(questions, start=1):
            ans = input(f"Q{idx}: {q}\n> ").strip()
            qa_pairs.append({"question": q, "answer": ans or "Use defaults inferred from the brief and provided documents."})

    qa_transcript = "\n".join(f"- Q: {item['question']}\n  A: {item['answer']}" for item in qa_pairs) or "None"
    req_prompt = load_prompt(
        "intake_requirements_v1.txt",
        brief=brief,
        doc_inventory=doc_inventory,
        qa_transcript=qa_transcript,
        tool_catalog=format_tool_catalog(),
    )
    req_out = llm.generate_structured(req_prompt, _RequirementsOut)
    valid_tools, _ = validate_tool_selection(req_out.candidate_tools, brief, doc_metadata)

    req_doc = RequirementsDoc(
        agent_name=req_out.agent_name,
        brief=brief,
        scope=req_out.scope,
        audience=req_out.audience,
        tone=req_out.tone,
        must_answer_topics=req_out.must_answer_topics,
        must_refuse_topics=req_out.must_refuse_topics,
        candidate_tools=valid_tools,
        clarifying_qa=qa_pairs,
        unattended=unattended,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "requirements.json").write_text(req_doc.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "requirements.md").write_text(_render_requirements_md(req_doc), encoding="utf-8")

    return req_doc


def _render_requirements_md(req: RequirementsDoc) -> str:
    lines = [
        f"# Requirements: `{req.agent_name}`",
        "",
        f"- **Brief**: {req.brief}",
        f"- **Scope**: {req.scope}",
        f"- **Audience**: {req.audience}",
        f"- **Tone**: {req.tone}",
        f"- **Unattended Mode**: {req.unattended}",
        f"- **Candidate Tools**: {', '.join(req.candidate_tools) if req.candidate_tools else 'None'}",
        "",
        "## Must-Answer Topics",
        *[f"- {t}" for t in req.must_answer_topics],
        "",
        "## Must-Refuse Topics",
        *[f"- {t}" for t in req.must_refuse_topics],
        "",
        "## Clarifying Q&A",
    ]
    for item in req.clarifying_qa:
        lines.append(f"- **Q:** {item['question']}")
        lines.append(f"  - **A:** {item['answer']}")
    return "\n".join(lines) + "\n"
