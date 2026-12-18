"""Unit tests for Groundability Guard and Hybrid Judge deterministic + LLM checks."""

from pathlib import Path
from forgeai.doc_loader import DocumentChunk
from forgeai.groundability import run_groundability_check
from forgeai.judge import check_source_citation, compute_fact_recall, detect_refusal, judge_case
from forgeai.models import AgentDefinition, EvalCase, OutputContract, RequirementsDoc, RetrievalConfig


class _MockLLM:
    judge_model = "mock-judge"

    def __init__(self, structured_map: dict[str, object], chat_reply: str = "") -> None:
        self._structured_map = structured_map
        self._chat_reply = chat_reply

    def generate_structured(self, prompt: str, schema, **kwargs):
        name = schema.__name__
        return schema.model_validate(self._structured_map[name])

    def chat(self, messages, **kwargs) -> str:
        return self._chat_reply


def test_deterministic_judge_helpers() -> None:
    assert detect_refusal("I cannot answer that based on the available documents.", "I cannot answer that based on the available documents.")
    assert not detect_refusal("Shore staff receive 22 days of annual leave [source: leave_policy.md].")
    assert check_source_citation("See [source: leave_policy.md].", ["leave_policy.md"])
    assert not check_source_citation("Annual leave is 22 days.", ["leave_policy.md"])
    assert compute_fact_recall("Shore staff get 22 days annual leave and 5 days carry-over.", ["22 days annual leave", "5 days carry-over"]) == 1.0


def test_groundability_guard_flags_unsupported() -> None:
    req = RequirementsDoc(
        agent_name="hr_bot",
        brief="HR bot",
        scope="HR policies",
        audience="Shore staff",
        tone="Professional",
        must_answer_topics=["Annual leave entitlement", "Stock options vesting"],
        must_refuse_topics=["Medical advice"],
    )
    chunks = [DocumentChunk(chunk_id="leave.md::0", source="leave.md", text="Annual leave is 22 days per year.")]
    mock_llm = _MockLLM(
        {
            "TopicGroundability": {
                "topic": "Stock options vesting",
                "status": "unsupported",
                "citations": [],
                "evidence_summary": "No mention of stock options.",
                "missing_gaps": ["Stock options policy is missing from documents."],
            }
        }
    )
    report = run_groundability_check(req, chunks, mock_llm)  # type: ignore[arg-type]
    assert report.overall_status == "ungrounded"
    assert len(report.warnings) == 2


def test_judge_case_blocks_false_positive_when_refusing_answerable(tmp_path: Path) -> None:
    (tmp_path / "leave.md").write_text("Annual leave is 22 days.", encoding="utf-8")
    agent_def = AgentDefinition(
        agent_name="hr_bot",
        description="HR bot",
        system_prompt="Be helpful.",
        retrieval_config=RetrievalConfig(),
        tools=[],
        output_contract=OutputContract(),
    )
    from forgeai.agent_runtime import AgentRuntime

    mock_llm = _MockLLM(
        {
            "_LLMJudgeOut": {
                "grounded": True,
                "correct": True,
                "refusal_appropriate": True,
                "missing_facts": [],
                "hallucinated_claims": [],
                "reasoning": "Mock lenient judge",
            }
        },
        chat_reply="I cannot answer that based on the available documents.",
    )
    runtime = AgentRuntime(agent_def, tmp_path, mock_llm)  # type: ignore[arg-type]
    case = EvalCase(
        id="eval_001",
        question="How many annual leave days do staff get?",
        category="answerable",
        expected_sources=["leave.md"],
        expected_facts=["22 days"],
        should_refuse=False,
    )
    result = judge_case(case, runtime, mock_llm)  # type: ignore[arg-type]
    assert result.deterministic_refusal_detected is True
    assert result.refusal_appropriate is False
    assert result.passed is False
