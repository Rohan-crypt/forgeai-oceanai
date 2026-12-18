"""Pydantic data models for all ForgeAI pipeline artifacts."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    filename: str
    file_type: str
    size_bytes: int
    preview: str
    num_chunks: int = 0
    columns: list[str] = Field(default_factory=list)
    row_count: int | None = None


class RequirementsDoc(BaseModel):
    agent_name: str
    brief: str
    scope: str
    audience: str
    tone: str
    must_answer_topics: list[str]
    must_refuse_topics: list[str]
    candidate_tools: list[str] = Field(default_factory=list)
    clarifying_qa: list[dict[str, str]] = Field(default_factory=list)
    unattended: bool = False


class TopicGroundability(BaseModel):
    topic: str
    status: Literal["supported", "partial", "unsupported"]
    citations: list[str] = Field(default_factory=list)
    evidence_summary: str = ""
    missing_gaps: list[str] = Field(default_factory=list)


class GroundabilityReport(BaseModel):
    overall_status: Literal["fully_grounded", "partially_grounded", "ungrounded"]
    topics: list[TopicGroundability]
    warnings: list[str] = Field(default_factory=list)


class RetrievalConfig(BaseModel):
    chunk_size: int = Field(default=500, ge=200, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=400)
    top_k: int = Field(default=5, ge=1, le=15)
    retriever_type: Literal["hybrid", "semantic", "keyword"] = "hybrid"


class OutputContract(BaseModel):
    format: Literal["markdown", "json"] = "markdown"
    citation_format: str = "[source: <filename>]"
    refusal_phrase: str = "I cannot answer that based on the available documents."
    max_response_words: int = 250


class AgentDefinition(BaseModel):
    agent_name: str
    description: str
    system_prompt: str
    retrieval_config: RetrievalConfig
    tools: list[str] = Field(default_factory=list)
    output_contract: OutputContract
    groundability_warnings: list[str] = Field(default_factory=list)


class EvalCase(BaseModel):
    id: str
    question: str
    category: Literal["answerable", "out_of_scope", "edge_case"]
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    should_refuse: bool = False
    rationale: str = ""


class EvalSet(BaseModel):
    agent_name: str
    cases: list[EvalCase]


class CaseJudgeResult(BaseModel):
    case_id: str
    question: str
    category: str
    should_refuse: bool
    agent_response: str
    retrieved_sources: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    grounded: bool
    correct: bool
    refusal_appropriate: bool
    deterministic_citation_ok: bool
    deterministic_fact_recall: float = 0.0
    deterministic_refusal_detected: bool = False
    passed: bool
    missing_facts: list[str] = Field(default_factory=list)
    hallucinated_claims: list[str] = Field(default_factory=list)
    reasoning: str = ""


class EvalRunSummary(BaseModel):
    iteration: int
    total_cases: int
    passed_cases: int
    overall_score: float
    grounded_rate: float
    correct_rate: float
    refusal_accuracy: float
    results: list[CaseJudgeResult]


class FailureClassification(BaseModel):
    case_id: str
    category: Literal["retrieval_miss", "prompt_defect", "hallucination", "wrong_refusal"]
    reason: str


class IterationRecord(BaseModel):
    iteration: int
    score_before: float
    score_after: float
    failures_before: int
    failures_after: int
    failure_breakdown: dict[str, int] = Field(default_factory=dict)
    target_failure_ids: list[str] = Field(default_factory=list)
    patch_summary: str
    changes_applied: dict[str, object] = Field(default_factory=dict)


class IterationLog(BaseModel):
    max_iterations: int
    iterations: list[IterationRecord]
    stopped_reason: str = "completed"
    tokens_used: int = 0
    elapsed_seconds: float = 0.0
    max_tokens: int | None = None
    max_seconds: float | None = None


class Scorecard(BaseModel):
    agent_name: str
    initial_score: float
    final_score: float
    total_iterations: int
    per_iteration: list[dict[str, object]]
    failure_breakdown_final: dict[str, int]
    remaining_failures: list[dict[str, object]]
    groundability_gaps: list[str]
    budget_summary: dict[str, object] = Field(default_factory=dict)
