"""Requirement 3: Declarative Agent Generator."""

from __future__ import annotations

from pathlib import Path

from forgeai.doc_loader import format_doc_inventory
from forgeai.llm import LLMClient, load_prompt
from forgeai.models import AgentDefinition, DocumentMetadata, GroundabilityReport, RequirementsDoc
from forgeai.tools.registry import format_tool_catalog, validate_tool_selection


def run_generator(
    requirements: RequirementsDoc,
    groundability: GroundabilityReport,
    doc_metadata: list[DocumentMetadata],
    llm: LLMClient,
    *,
    out_dir: Path | None = None,
) -> AgentDefinition:
    """Generate a declarative AgentDefinition with validated minimal tools and groundability guards."""
    prompt = load_prompt(
        "generator_v1.txt",
        requirements_json=requirements.model_dump_json(indent=2),
        groundability_json=groundability.model_dump_json(indent=2),
        doc_inventory=format_doc_inventory(doc_metadata),
        tool_catalog=format_tool_catalog(),
    )
    agent_def = llm.generate_structured(prompt, AgentDefinition)

    # Enforce strict tool selection guard
    combined_tools = list(dict.fromkeys(agent_def.tools or requirements.candidate_tools))
    valid_tools, rejected = validate_tool_selection(combined_tools, requirements.brief, doc_metadata)
    agent_def.tools = valid_tools
    agent_def.groundability_warnings = list(groundability.warnings)

    # Ensure refusal and citation discipline are always present in system_prompt
    guard_notes: list[str] = []
    if groundability.warnings:
        guard_notes.append(
            "GROUNDABILITY GAPS (DO NOT HALLUCINATE—REFUSE IF ASKED ABOUT MISSING DETAILS):\n"
            + "\n".join(f"- {w}" for w in groundability.warnings)
        )
    if agent_def.output_contract.citation_format not in agent_def.system_prompt:
        guard_notes.append(f"Always cite sources using {agent_def.output_contract.citation_format}.")
    if agent_def.output_contract.refusal_phrase not in agent_def.system_prompt:
        guard_notes.append(
            f'If a question is out of scope or unsupported by the documents, reply with: "{agent_def.output_contract.refusal_phrase}"'
        )
    if rejected:
        guard_notes.append("Tool policy: Only use attached tools (" + (", ".join(valid_tools) or "none") + ").")

    if guard_notes:
        agent_def.system_prompt = agent_def.system_prompt.rstrip() + "\n\n" + "\n\n".join(guard_notes)

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "agent_definition.json").write_text(agent_def.model_dump_json(indent=2), encoding="utf-8")

    return agent_def
