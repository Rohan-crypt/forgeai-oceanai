"""Shared runtime for executing a declarative AgentDefinition against a document folder."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, Field

from forgeai.doc_loader import DocumentChunk, load_documents
from forgeai.llm import LLMClient
from forgeai.models import AgentDefinition
from forgeai.retriever import LocalRetriever
from forgeai.tools.registry import TOOL_REGISTRY, execute_tool


class _ToolCallPlan(BaseModel):
    calls: list[dict[str, object]] = Field(default_factory=list, max_length=2)


@dataclass
class AgentTurnResult:
    response: str
    retrieved_sources: list[str] = field(default_factory=list)
    context_text: str = ""
    tools_called: list[str] = field(default_factory=list)


class AgentRuntime:
    """Executes an AgentDefinition with dynamic retrieval and attached tools."""

    def __init__(self, agent_def: AgentDefinition, docs_dir: str | Path, llm: LLMClient) -> None:
        self.agent_def = agent_def
        self.docs_dir = Path(docs_dir)
        self.llm = llm
        self.metadata, self.chunks = load_documents(
            self.docs_dir,
            chunk_size=agent_def.retrieval_config.chunk_size,
            chunk_overlap=agent_def.retrieval_config.chunk_overlap,
        )
        self.retriever = LocalRetriever(self.chunks, agent_def.retrieval_config)

    def _maybe_run_tools(self, question: str, retrieved_context: str) -> tuple[list[str], str]:
        if not self.agent_def.tools:
            return [], ""

        attached = [TOOL_REGISTRY[t] for t in self.agent_def.tools if t in TOOL_REGISTRY]
        if not attached:
            return [], ""

        tool_desc = "\n".join(
            f"- {t.name}: {t.description} | args={t.parameters_schema}" for t in attached
        )
        plan_prompt = (
            "You have access to these tools ONLY:\n"
            f"{tool_desc}\n\n"
            f"User Question: {question}\n\n"
            f"Retrieved Context Preview:\n{retrieved_context[:1200]}\n\n"
            "If you need to call 1 or 2 tools to answer accurately (e.g. csv_lookup for CSV rows, "
            "calculator for arithmetic, current_date for today's date), return JSON:\n"
            '{"calls": [{"name": "tool_name", "args": {"arg1": "val1"}}]}\n'
            'Otherwise return {"calls": []}.'
        )
        try:
            plan = self.llm.generate_structured(plan_prompt, _ToolCallPlan, temperature=0.0)
        except Exception:
            return [], ""

        tools_called: list[str] = []
        outputs: list[str] = []
        for call in plan.calls[:2]:
            name = str(call.get("name", "")).strip()
            if name not in self.agent_def.tools:
                continue
            args = call.get("args")
            if not isinstance(args, dict):
                args = {}
            res = execute_tool(name, args, self.docs_dir)
            tools_called.append(name)
            outputs.append(f"[Tool: {name} | args={json.dumps(args)}]\n{json.dumps(res, indent=2)}")

        return tools_called, "\n\n".join(outputs)

    def answer(self, question: str, history: list[dict[str, str]] | None = None) -> AgentTurnResult:
        hits = self.retriever.retrieve(question, top_k=self.agent_def.retrieval_config.top_k)
        retrieved_sources = list(dict.fromkeys(h.chunk.source for h in hits))
        context_blocks = [
            f"[Source: {h.chunk.source} | score={h.score:.3f}]\n{h.chunk.text}" for h in hits
        ]
        retrieved_context = "\n\n".join(context_blocks) if context_blocks else "No relevant documents retrieved."

        tools_called, tool_output = self._maybe_run_tools(question, retrieved_context)
        full_context = retrieved_context
        if tool_output:
            full_context += "\n\n--- TOOL OUTPUTS ---\n" + tool_output

        messages: list[dict[str, str]] = [{"role": "system", "content": self.agent_def.system_prompt}]
        if history:
            messages.extend(history[-6:])

        user_msg = (
            f"Retrieved Context:\n{full_context}\n\n"
            f"Output Contract: format={self.agent_def.output_contract.format}, "
            f"cite sources as {self.agent_def.output_contract.citation_format}, "
            f"max ~{self.agent_def.output_contract.max_response_words} words.\n\n"
            f"Question: {question}"
        )
        messages.append({"role": "user", "content": user_msg})
        response = self.llm.chat(messages)

        return AgentTurnResult(
            response=response.strip(),
            retrieved_sources=retrieved_sources,
            context_text=full_context,
            tools_called=tools_called,
        )
