"""Requirement 7: Critic-Optimizer Loop (max 3 iterations, targeted patches)."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from pydantic import BaseModel, Field

from forgeai.llm import LLMClient, load_prompt
from forgeai.models import (
    AgentDefinition,
    EvalRunSummary,
    EvalSet,
    FailureClassification,
    IterationLog,
    IterationRecord,
)
from forgeai.judge import evaluate_agent


class _RetrievalPatch(BaseModel):
    top_k: int | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    retriever_type: str | None = None


class _CriticPatchOut(BaseModel):
    failure_classifications: list[FailureClassification] = Field(default_factory=list)
    target_failure_ids: list[str] = Field(default_factory=list)
    patch_summary: str = ""
    retrieval_config_patch: _RetrievalPatch = Field(default_factory=_RetrievalPatch)
    system_prompt_append: str = ""
    refusal_phrase_patch: str = ""


def _apply_targeted_patch(agent_def: AgentDefinition, patch: _CriticPatchOut) -> tuple[AgentDefinition, dict[str, object]]:
    """Apply a targeted patch to a copy of AgentDefinition without full regeneration."""
    updated = copy.deepcopy(agent_def)
    changes: dict[str, object] = {}

    rc = patch.retrieval_config_patch
    if rc.top_k is not None and 1 <= rc.top_k <= 15 and rc.top_k != updated.retrieval_config.top_k:
        changes["retrieval_config.top_k"] = f"{updated.retrieval_config.top_k} -> {rc.top_k}"
        updated.retrieval_config.top_k = rc.top_k
    if rc.chunk_size is not None and 200 <= rc.chunk_size <= 2000 and rc.chunk_size != updated.retrieval_config.chunk_size:
        changes["retrieval_config.chunk_size"] = f"{updated.retrieval_config.chunk_size} -> {rc.chunk_size}"
        updated.retrieval_config.chunk_size = rc.chunk_size
    if rc.chunk_overlap is not None and 0 <= rc.chunk_overlap <= 400 and rc.chunk_overlap != updated.retrieval_config.chunk_overlap:
        changes["retrieval_config.chunk_overlap"] = f"{updated.retrieval_config.chunk_overlap} -> {rc.chunk_overlap}"
        updated.retrieval_config.chunk_overlap = rc.chunk_overlap
    if rc.retriever_type in ("hybrid", "semantic", "keyword") and rc.retriever_type != updated.retrieval_config.retriever_type:
        changes["retrieval_config.retriever_type"] = f"{updated.retrieval_config.retriever_type} -> {rc.retriever_type}"
        updated.retrieval_config.retriever_type = rc.retriever_type  # type: ignore[assignment]

    append_rule = patch.system_prompt_append.strip()
    if append_rule and append_rule not in updated.system_prompt:
        updated.system_prompt = updated.system_prompt.rstrip() + "\n\n" + append_rule
        changes["system_prompt_append"] = append_rule

    refusal_patch = patch.refusal_phrase_patch.strip()
    if refusal_patch and refusal_patch != updated.output_contract.refusal_phrase:
        changes["output_contract.refusal_phrase"] = f"{updated.output_contract.refusal_phrase} -> {refusal_patch}"
        updated.output_contract.refusal_phrase = refusal_patch

    return updated, changes


def run_critic_optimizer(
    initial_agent: AgentDefinition,
    eval_set: EvalSet,
    docs_dir: str | Path,
    llm: LLMClient,
    *,
    max_iterations: int = 3,
    max_tokens: int | None = None,
    max_seconds: float | None = None,
    stop_on_no_improvement: bool = True,
    out_dir: Path | None = None,
) -> tuple[AgentDefinition, list[EvalRunSummary], IterationLog]:
    """Run evals -> classify failures -> apply targeted patches with budget enforcement."""
    t_start = time.perf_counter()
    current_agent = copy.deepcopy(initial_agent)
    summaries: list[EvalRunSummary] = []
    iterations: list[IterationRecord] = []
    stopped_reason = "max_iterations_reached"

    # Baseline evaluation (iteration 0)
    baseline = evaluate_agent(current_agent, eval_set, docs_dir, llm, iteration=0)
    summaries.append(baseline)

    case_map = {c.id: c for c in eval_set.cases}

    for it in range(1, max_iterations + 1):
        prev = summaries[-1]
        failed = [r for r in prev.results if not r.passed]
        if not failed:
            stopped_reason = "all_cases_passed"
            break

        tokens_so_far = getattr(llm, "total_tokens", 0)
        elapsed_so_far = time.perf_counter() - t_start
        if max_tokens is not None and tokens_so_far >= max_tokens:
            stopped_reason = f"token_budget_exceeded ({tokens_so_far} >= {max_tokens})"
            break
        if max_seconds is not None and elapsed_so_far >= max_seconds:
            stopped_reason = f"latency_budget_exceeded ({elapsed_so_far:.1f}s >= {max_seconds:.1f}s)"
            break

        failed_payload = [
            {
                "case_id": r.case_id,
                "question": r.question,
                "category": r.category,
                "should_refuse": r.should_refuse,
                "expected_sources": case_map[r.case_id].expected_sources,
                "retrieved_sources": r.retrieved_sources,
                "grounded": r.grounded,
                "correct": r.correct,
                "refusal_appropriate": r.refusal_appropriate,
                "missing_facts": r.missing_facts,
                "hallucinated_claims": r.hallucinated_claims,
                "reasoning": r.reasoning,
            }
            for r in failed
        ]

        critic_prompt = load_prompt(
            "critic_v1.txt",
            agent_definition_json=current_agent.model_dump_json(indent=2),
            failed_cases_json=json.dumps(failed_payload, indent=2),
        )
        patch = llm.generate_structured(critic_prompt, _CriticPatchOut)

        breakdown: dict[str, int] = {
            "retrieval_miss": 0,
            "prompt_defect": 0,
            "hallucination": 0,
            "wrong_refusal": 0,
        }
        for fc in patch.failure_classifications:
            breakdown[fc.category] = breakdown.get(fc.category, 0) + 1

        next_agent, changes = _apply_targeted_patch(current_agent, patch)
        # If critic proposed no concrete delta, nudge top_k or add citation/grounding reminder
        if not changes:
            if breakdown["retrieval_miss"] > 0 and next_agent.retrieval_config.top_k < 8:
                old_k = next_agent.retrieval_config.top_k
                next_agent.retrieval_config.top_k = min(old_k + 2, 8)
                changes["retrieval_config.top_k"] = f"{old_k} -> {next_agent.retrieval_config.top_k}"
            else:
                fallback_rule = (
                    "STRICT GROUNDING REMINDER: Only state facts explicitly present in Retrieved Context or Tool Outputs; "
                    f"otherwise reply with: \"{next_agent.output_contract.refusal_phrase}\""
                )
                if fallback_rule not in next_agent.system_prompt:
                    next_agent.system_prompt += "\n\n" + fallback_rule
                    changes["system_prompt_append"] = fallback_rule

        after_summary = evaluate_agent(next_agent, eval_set, docs_dir, llm, iteration=it)
        summaries.append(after_summary)

        rec = IterationRecord(
            iteration=it,
            score_before=prev.overall_score,
            score_after=after_summary.overall_score,
            failures_before=len(failed),
            failures_after=after_summary.total_cases - after_summary.passed_cases,
            failure_breakdown=breakdown,
            target_failure_ids=patch.target_failure_ids or [r.case_id for r in failed],
            patch_summary=patch.patch_summary or "Applied targeted optimization patch.",
            changes_applied=changes,
        )
        iterations.append(rec)

        # Keep improved agent; revert if score regressed
        if after_summary.overall_score >= prev.overall_score:
            current_agent = next_agent
        else:
            rec.patch_summary += " (Reverted: score regressed)"

        if stop_on_no_improvement and after_summary.overall_score <= prev.overall_score:
            stopped_reason = (
                f"early_stop_no_improvement (iter {it}: {prev.overall_score:.1%} -> {after_summary.overall_score:.1%})"
            )
            break

    elapsed_total = round(time.perf_counter() - t_start, 2)
    tokens_total = int(getattr(llm, "total_tokens", 0))
    iter_log = IterationLog(
        max_iterations=max_iterations,
        iterations=iterations,
        stopped_reason=stopped_reason,
        tokens_used=tokens_total,
        elapsed_seconds=elapsed_total,
        max_tokens=max_tokens,
        max_seconds=max_seconds,
    )

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "agent_definition.json").write_text(current_agent.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "iteration_log.json").write_text(iter_log.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / "iteration_log.md").write_text(_render_iteration_log_md(iter_log), encoding="utf-8")

    return current_agent, summaries, iter_log


def _render_iteration_log_md(log: IterationLog) -> str:
    lines = [
        "# Critic-Optimizer Iteration Log",
        "",
        f"- **Stop Reason**: `{log.stopped_reason}`",
        f"- **Budget Usage**: tokens={log.tokens_used}"
        + (f" / {log.max_tokens}" if log.max_tokens is not None else "")
        + f", elapsed={log.elapsed_seconds:.2f}s"
        + (f" / {log.max_seconds:.1f}s" if log.max_seconds is not None else ""),
        "",
    ]
    if not log.iterations:
        lines.append("No optimization iterations executed.")
        return "\n".join(lines) + "\n"
    for rec in log.iterations:
        lines.extend(
            [
                f"## Iteration {rec.iteration}",
                f"- **Score**: {rec.score_before:.1%} -> {rec.score_after:.1%} "
                f"(failures: {rec.failures_before} -> {rec.failures_after})",
                f"- **Failure Breakdown**: {rec.failure_breakdown}",
                f"- **Targeted Case IDs**: {', '.join(rec.target_failure_ids)}",
                f"- **Patch Summary**: {rec.patch_summary}",
                f"- **Changes Applied**: `{json.dumps(rec.changes_applied)}`",
                "",
            ]
        )
    return "\n".join(lines) + "\n"
