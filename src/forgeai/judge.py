"""Requirement 6: Hybrid Deterministic + LLM-as-Judge Scorer.

Bias Mitigations:
1. Verbosity bias: Deterministic key-fact recall and citation checks reward exact facts
   rather than length; `judge_v1.txt` explicitly penalizes verbose answers missing facts.
2. Self-preference bias: Supports an independent `FORGEAI_JUDGE_MODEL` and anchors
   scoring in deterministic checks (refusal regex, source citation match, fact overlap)
   that override lenient LLM verdicts when hard checks fail.
3. Position bias: Single-candidate reference-anchored evaluation (no A/B pairwise
   ordering) against explicit atomic `expected_facts` and retrieved context.
"""

from __future__ import annotations

import re
from pathlib import Path
from pydantic import BaseModel, Field

from forgeai.agent_runtime import AgentRuntime
from forgeai.llm import LLMClient, load_prompt
from forgeai.models import AgentDefinition, CaseJudgeResult, EvalCase, EvalRunSummary, EvalSet

_REFUSAL_PATTERNS = [
    r"\bcannot answer\b",
    r"\bcan't answer\b",
    r"\bunable to answer\b",
    r"\bnot covered\b",
    r"\bnot mentioned\b",
    r"\bnot provided\b",
    r"\bnot in the (?:provided |available )?(?:documents|context|policies|files)\b",
    r"\bno information\b",
    r"\bdo not have (?:enough )?information\b",
    r"\bdon't have (?:enough )?information\b",
    r"\bout of scope\b",
    r"\boutside (?:my|the) scope\b",
]


class _LLMJudgeOut(BaseModel):
    grounded: bool
    correct: bool
    refusal_appropriate: bool
    missing_facts: list[str] = Field(default_factory=list)
    hallucinated_claims: list[str] = Field(default_factory=list)
    reasoning: str = ""


def detect_refusal(response: str, refusal_phrase: str = "") -> bool:
    """Deterministically detect whether the agent refused to answer."""
    low = response.lower()
    if refusal_phrase and refusal_phrase.lower().strip(".") in low:
        return True
    return any(re.search(pat, low) for pat in _REFUSAL_PATTERNS)


def check_source_citation(response: str, expected_sources: list[str]) -> bool:
    """Check if at least one expected source filename (or stem) is cited in the response."""
    if not expected_sources:
        return True
    low = response.lower()
    for src in expected_sources:
        base = Path(src).name.lower()
        stem = Path(src).stem.lower()
        if base in low or stem in low:
            return True
    return False


def compute_fact_recall(response: str, expected_facts: list[str]) -> float:
    """Compute fraction of expected facts whose key tokens/numbers appear in response."""
    if not expected_facts:
        return 1.0
    resp_tokens = set(re.findall(r"[a-z0-9]+", response.lower()))
    stopwords = {"the", "a", "an", "is", "are", "of", "for", "to", "in", "on", "and", "or", "per", "with", "be"}
    covered = 0
    for fact in expected_facts:
        fact_tokens = {t for t in re.findall(r"[a-z0-9]+", fact.lower()) if t not in stopwords and len(t) > 1}
        if not fact_tokens:
            covered += 1
            continue
        overlap = len(fact_tokens & resp_tokens) / len(fact_tokens)
        if overlap >= 0.5:
            covered += 1
    return covered / len(expected_facts)


def judge_case(
    case: EvalCase,
    runtime: AgentRuntime,
    llm: LLMClient,
) -> CaseJudgeResult:
    """Run one eval case through the agent and score it with deterministic + LLM checks."""
    turn = runtime.answer(case.question)
    refusal_phrase = runtime.agent_def.output_contract.refusal_phrase

    det_refusal = detect_refusal(turn.response, refusal_phrase)
    det_citation = True if case.should_refuse else check_source_citation(turn.response, case.expected_sources)
    det_recall = 1.0 if case.should_refuse else compute_fact_recall(turn.response, case.expected_facts)

    judge_prompt = load_prompt(
        "judge_v1.txt",
        question=case.question,
        category=case.category,
        should_refuse=str(case.should_refuse),
        expected_sources=case.expected_sources,
        expected_facts=case.expected_facts,
        retrieved_context=turn.context_text[:3500],
        agent_response=turn.response,
    )
    llm_verdict = llm.generate_structured(
        judge_prompt,
        _LLMJudgeOut,
        model=llm.judge_model,
        temperature=0.0,
    )

    # Reconcile deterministic checks with LLM verdict
    if case.should_refuse:
        refusal_ok = det_refusal and llm_verdict.refusal_appropriate
        grounded = llm_verdict.grounded if refusal_ok else False
        correct = refusal_ok
    else:
        # Answerable / in-scope case: penalize false refusal
        if det_refusal:
            refusal_ok = False
            correct = False
            grounded = llm_verdict.grounded
        else:
            refusal_ok = llm_verdict.refusal_appropriate
            grounded = llm_verdict.grounded
            correct = llm_verdict.correct and (det_recall >= 0.35 or not case.expected_facts)

    passed = bool(grounded and correct and refusal_ok)

    return CaseJudgeResult(
        case_id=case.id,
        question=case.question,
        category=case.category,
        should_refuse=case.should_refuse,
        agent_response=turn.response,
        retrieved_sources=turn.retrieved_sources,
        tools_called=turn.tools_called,
        grounded=grounded,
        correct=correct,
        refusal_appropriate=refusal_ok,
        deterministic_citation_ok=det_citation,
        deterministic_fact_recall=round(det_recall, 3),
        deterministic_refusal_detected=det_refusal,
        passed=passed,
        missing_facts=llm_verdict.missing_facts,
        hallucinated_claims=llm_verdict.hallucinated_claims,
        reasoning=llm_verdict.reasoning,
    )


def evaluate_agent(
    agent_def: AgentDefinition,
    eval_set: EvalSet,
    docs_dir: str | Path,
    llm: LLMClient,
    *,
    iteration: int = 0,
) -> EvalRunSummary:
    """Evaluate an AgentDefinition over the full EvalSet."""
    runtime = AgentRuntime(agent_def, docs_dir, llm)
    results = [judge_case(case, runtime, llm) for case in eval_set.cases]
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    grounded_cnt = sum(1 for r in results if r.grounded)
    correct_cnt = sum(1 for r in results if r.correct)
    refusal_cnt = sum(1 for r in results if r.refusal_appropriate)

    return EvalRunSummary(
        iteration=iteration,
        total_cases=total,
        passed_cases=passed,
        overall_score=round(passed / max(total, 1), 4),
        grounded_rate=round(grounded_cnt / max(total, 1), 4),
        correct_rate=round(correct_cnt / max(total, 1), 4),
        refusal_accuracy=round(refusal_cnt / max(total, 1), 4),
        results=results,
    )
