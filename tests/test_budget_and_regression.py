"""Unit tests for Budget Enforcement (token/latency cap + early stop) and Regression Mode."""

from pathlib import Path
from forgeai.cli import compute_doc_manifest, diff_doc_manifests
from forgeai.models import (
    AgentDefinition,
    CaseJudgeResult,
    EvalCase,
    EvalRunSummary,
    EvalSet,
    OutputContract,
    RetrievalConfig,
    Scorecard,
)
from forgeai.optimizer import run_critic_optimizer
from forgeai.reporter import generate_regression_report


class _BudgetMockLLM:
    judge_model = "mock"

    def __init__(self, tokens: int = 0) -> None:
        self.total_tokens = tokens

    def generate_structured(self, prompt: str, schema, **kwargs):
        name = schema.__name__
        if name == "_LLMJudgeOut":
            return schema.model_validate(
                {
                    "grounded": True,
                    "correct": False,
                    "refusal_appropriate": True,
                    "missing_facts": ["fact"],
                    "hallucinated_claims": [],
                    "reasoning": "Missing fact",
                }
            )
        if name == "_CriticPatchOut":
            return schema.model_validate(
                {
                    "failure_classifications": [
                        {"case_id": "eval_001", "category": "prompt_defect", "reason": "test"}
                    ],
                    "target_failure_ids": ["eval_001"],
                    "patch_summary": "Append rule",
                    "system_prompt_append": "Always include exact numbers.",
                }
            )
        raise ValueError(name)

    def chat(self, messages, **kwargs) -> str:
        self.total_tokens += 100
        return "Some generic answer without facts."


def test_budget_enforcement_stops_on_token_cap(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("Policy: 22 days leave.", encoding="utf-8")
    agent = AgentDefinition(
        agent_name="test_bot",
        description="test",
        system_prompt="Be concise.",
        retrieval_config=RetrievalConfig(),
        tools=[],
        output_contract=OutputContract(),
    )
    eval_set = EvalSet(
        agent_name="test_bot",
        cases=[
            EvalCase(
                id="eval_001",
                question="How many days?",
                category="answerable",
                expected_sources=["doc.md"],
                expected_facts=["22 days"],
            )
        ],
    )
    llm = _BudgetMockLLM(tokens=500)
    _, summaries, iter_log = run_critic_optimizer(
        agent, eval_set, tmp_path, llm, max_iterations=3, max_tokens=500  # type: ignore[arg-type]
    )
    assert len(iter_log.iterations) == 0
    assert iter_log.stopped_reason.startswith("token_budget_exceeded")


def test_early_stop_on_no_improvement(tmp_path: Path) -> None:
    (tmp_path / "doc.md").write_text("Policy: 22 days leave.", encoding="utf-8")
    agent = AgentDefinition(
        agent_name="test_bot",
        description="test",
        system_prompt="Be concise.",
        retrieval_config=RetrievalConfig(),
        tools=[],
        output_contract=OutputContract(),
    )
    eval_set = EvalSet(
        agent_name="test_bot",
        cases=[
            EvalCase(
                id="eval_001",
                question="How many days?",
                category="answerable",
                expected_sources=["doc.md"],
                expected_facts=["22 days"],
            )
        ],
    )
    llm = _BudgetMockLLM(tokens=0)
    out_dir = tmp_path / "out"
    _, _, iter_log = run_critic_optimizer(
        agent, eval_set, tmp_path, llm, max_iterations=3, out_dir=out_dir  # type: ignore[arg-type]
    )
    assert len(iter_log.iterations) == 1
    assert iter_log.stopped_reason.startswith("early_stop_no_improvement")
    assert "early_stop_no_improvement" in (out_dir / "iteration_log.md").read_text(encoding="utf-8")


def test_doc_manifest_diff_and_regression_report(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("v1", encoding="utf-8")
    (docs / "b.md").write_text("v1", encoding="utf-8")
    m1 = compute_doc_manifest(docs)

    (docs / "a.md").write_text("v2", encoding="utf-8")
    (docs / "b.md").unlink()
    (docs / "c.md").write_text("new", encoding="utf-8")
    m2 = compute_doc_manifest(docs)

    diff = diff_doc_manifests(m1, m2)
    assert diff == {"added": ["c.md"], "removed": ["b.md"], "modified": ["a.md"]}

    prev_sc = Scorecard(
        agent_name="bot",
        initial_score=0.5,
        final_score=0.5,
        total_iterations=1,
        per_iteration=[],
        failure_breakdown_final={},
        remaining_failures=[{"case_id": "eval_002", "question": "Q2"}],
        groundability_gaps=[],
    )
    new_sum = EvalRunSummary(
        iteration=0,
        total_cases=2,
        passed_cases=1,
        overall_score=0.5,
        grounded_rate=0.5,
        correct_rate=0.5,
        refusal_accuracy=1.0,
        results=[
            CaseJudgeResult(
                case_id="eval_001", question="Q1", category="answerable", should_refuse=False,
                agent_response="bad", grounded=False, correct=False, refusal_appropriate=True,
                deterministic_citation_ok=False, passed=False, reasoning="Broke after edit",
            ),
            CaseJudgeResult(
                case_id="eval_002", question="Q2", category="answerable", should_refuse=False,
                agent_response="good", grounded=True, correct=True, refusal_appropriate=True,
                deterministic_citation_ok=True, passed=True,
            ),
        ],
    )
    reg = generate_regression_report(prev_sc, new_sum, diff, tmp_path / "out")
    assert len(reg["regressed_cases"]) == 1
    assert len(reg["fixed_cases"]) == 1
    assert (tmp_path / "out" / "regression_report.md").exists()
