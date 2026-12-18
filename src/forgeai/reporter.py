"""Requirement 8: Honest Reporting (scorecard.json, scorecard.md, final_report.md)."""

from __future__ import annotations

from pathlib import Path

from forgeai.models import (
    AgentDefinition,
    EvalRunSummary,
    GroundabilityReport,
    IterationLog,
    Scorecard,
)


def _classify_failure_heuristic(res_item: dict[str, object]) -> str:
    if not res_item.get("refusal_appropriate", True):
        return "wrong_refusal"
    if not res_item.get("grounded", True):
        return "hallucination"
    if not res_item.get("deterministic_citation_ok", True):
        return "prompt_defect"
    return "retrieval_miss"


def generate_reports(
    agent_def: AgentDefinition,
    groundability: GroundabilityReport,
    summaries: list[EvalRunSummary],
    iter_log: IterationLog,
    out_dir: Path,
) -> Scorecard:
    """Write scorecard.json, scorecard.md, and honest final_report.md."""
    out_dir.mkdir(parents=True, exist_ok=True)
    initial = summaries[0]
    best = max(summaries, key=lambda s: s.overall_score)

    per_iter = [
        {
            "iteration": s.iteration,
            "passed": s.passed_cases,
            "total": s.total_cases,
            "overall_score": s.overall_score,
            "grounded_rate": s.grounded_rate,
            "correct_rate": s.correct_rate,
            "refusal_accuracy": s.refusal_accuracy,
        }
        for s in summaries
    ]

    remaining: list[dict[str, object]] = []
    final_breakdown: dict[str, int] = {
        "retrieval_miss": 0,
        "prompt_defect": 0,
        "hallucination": 0,
        "wrong_refusal": 0,
    }

    for r in best.results:
        if not r.passed:
            item = {
                "case_id": r.case_id,
                "category": r.category,
                "question": r.question,
                "grounded": r.grounded,
                "correct": r.correct,
                "refusal_appropriate": r.refusal_appropriate,
                "deterministic_citation_ok": r.deterministic_citation_ok,
                "deterministic_fact_recall": r.deterministic_fact_recall,
                "missing_facts": r.missing_facts,
                "hallucinated_claims": r.hallucinated_claims,
                "reasoning": r.reasoning,
            }
            cat = _classify_failure_heuristic(item)
            item["failure_category"] = cat
            final_breakdown[cat] = final_breakdown.get(cat, 0) + 1
            remaining.append(item)

    budget_summary = {
        "stopped_reason": iter_log.stopped_reason,
        "tokens_used": iter_log.tokens_used,
        "max_tokens": iter_log.max_tokens,
        "elapsed_seconds": iter_log.elapsed_seconds,
        "max_seconds": iter_log.max_seconds,
    }

    scorecard = Scorecard(
        agent_name=agent_def.agent_name,
        initial_score=initial.overall_score,
        final_score=best.overall_score,
        total_iterations=len(iter_log.iterations),
        per_iteration=per_iter,
        failure_breakdown_final=final_breakdown,
        remaining_failures=remaining,
        groundability_gaps=groundability.warnings,
        budget_summary=budget_summary,
    )

    (out_dir / "scorecard.json").write_text(scorecard.model_dump_json(indent=2), encoding="utf-8")
    (out_dir / "scorecard.md").write_text(_render_scorecard_md(scorecard), encoding="utf-8")
    (out_dir / "final_report.md").write_text(
        _render_final_report_md(agent_def, groundability, scorecard, iter_log),
        encoding="utf-8",
    )
    return scorecard


def _render_scorecard_md(sc: Scorecard) -> str:
    lines = [
        f"# Evaluation Scorecard: `{sc.agent_name}`",
        "",
        f"- **Initial Score**: {sc.initial_score:.1%}",
        f"- **Final Score**: {sc.final_score:.1%}",
        f"- **Optimization Iterations**: {sc.total_iterations}",
        "",
        "## Per-Iteration Metrics",
        "| Iteration | Passed | Overall | Grounded | Correct | Refusal Acc |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sc.per_iteration:
        lines.append(
            f"| {row['iteration']} | {row['passed']}/{row['total']} | "
            f"{row['overall_score']:.1%} | {row['grounded_rate']:.1%} | "
            f"{row['correct_rate']:.1%} | {row['refusal_accuracy']:.1%} |"
        )
    lines.extend(["", "## Final Failure Breakdown by Category"])
    for k, v in sc.failure_breakdown_final.items():
        lines.append(f"- **{k}**: {v}")
    return "\n".join(lines) + "\n"


def generate_regression_report(
    prev_scorecard: Scorecard,
    new_summary: EvalRunSummary,
    doc_diff: dict[str, list[str]],
    out_dir: Path,
) -> dict[str, object]:
    """Compare a regenerated agent on the old eval_set.json and write regression_report.{json,md}."""
    import json

    prev_failed_ids = {str(item["case_id"]) for item in prev_scorecard.remaining_failures}
    regressed: list[dict[str, object]] = []
    fixed: list[dict[str, object]] = []
    still_failing: list[dict[str, object]] = []

    for r in new_summary.results:
        was_failed = r.case_id in prev_failed_ids
        if not was_failed and not r.passed:
            regressed.append({"case_id": r.case_id, "question": r.question, "reasoning": r.reasoning})
        elif was_failed and r.passed:
            fixed.append({"case_id": r.case_id, "question": r.question})
        elif was_failed and not r.passed:
            still_failing.append({"case_id": r.case_id, "question": r.question, "reasoning": r.reasoning})

    report: dict[str, object] = {
        "previous_score": prev_scorecard.final_score,
        "new_score": new_summary.overall_score,
        "score_delta": round(new_summary.overall_score - prev_scorecard.final_score, 4),
        "doc_changes": doc_diff,
        "regressed_cases": regressed,
        "fixed_cases": fixed,
        "still_failing_cases": still_failing,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "regression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# Regression Report: `{prev_scorecard.agent_name}`",
        "",
        f"- **Previous Score**: {prev_scorecard.final_score:.1%}",
        f"- **New Score (on existing `eval_set.json`)**: {new_summary.overall_score:.1%} "
        f"({report['score_delta']:+.1%})",
        "",
        "## Document Changes Detected",
        f"- **Added**: {doc_diff.get('added', [])}",
        f"- **Modified**: {doc_diff.get('modified', [])}",
        f"- **Removed**: {doc_diff.get('removed', [])}",
        "",
        f"## Regressed Cases ({len(regressed)})",
        *([f"- `{c['case_id']}`: {c['question']} — {c['reasoning']}" for c in regressed] or ["- None"]),
        "",
        f"## Fixed Cases ({len(fixed)})",
        *([f"- `{c['case_id']}`: {c['question']}" for c in fixed] or ["- None"]),
        "",
        f"## Still Failing ({len(still_failing)})",
        *([f"- `{c['case_id']}`: {c['question']}" for c in still_failing] or ["- None"]),
        "",
    ]
    (out_dir / "regression_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report


def _render_final_report_md(
    agent_def: AgentDefinition,
    groundability: GroundabilityReport,
    sc: Scorecard,
    iter_log: IterationLog,
) -> str:
    lines = [
        f"# ForgeAI Final Quality Report: `{agent_def.agent_name}`",
        "",
        "## 1. Executive Summary",
        f"- **Description**: {agent_def.description}",
        f"- **Tools Attached**: {', '.join(agent_def.tools) if agent_def.tools else 'None'}",
        f"- **Retrieval Config**: `type={agent_def.retrieval_config.retriever_type}`, "
        f"`chunk_size={agent_def.retrieval_config.chunk_size}`, "
        f"`overlap={agent_def.retrieval_config.chunk_overlap}`, `top_k={agent_def.retrieval_config.top_k}`",
        f"- **Groundability Status**: `{groundability.overall_status}`",
        f"- **Score Progression**: {sc.initial_score:.1%} -> **{sc.final_score:.1%}** over {sc.total_iterations} iteration(s)",
        f"- **Stop Reason**: `{iter_log.stopped_reason}`",
        f"- **Budget Usage**: tokens={iter_log.tokens_used}"
        + (f" / {iter_log.max_tokens}" if iter_log.max_tokens is not None else "")
        + f", elapsed={iter_log.elapsed_seconds:.2f}s"
        + (f" / {iter_log.max_seconds:.1f}s" if iter_log.max_seconds is not None else ""),
        "",
        "## 2. Groundability Gaps",
    ]
    if groundability.warnings:
        for w in groundability.warnings:
            lines.append(f"- {w}")
    else:
        lines.append("- None detected: all `must_answer_topics` were supported by the document folder.")

    lines.extend(["", "## 3. Optimization History"])
    if iter_log.iterations:
        for rec in iter_log.iterations:
            lines.append(
                f"- **Iter {rec.iteration}**: {rec.score_before:.1%} -> {rec.score_after:.1%} | {rec.patch_summary}"
            )
    else:
        lines.append("- No optimization iterations needed.")

    lines.extend(["", "## 4. Honest Failure Analysis (What Still Fails & Why)"])
    if not sc.remaining_failures:
        lines.append("- All generated evaluation cases passed on the final iteration.")
    else:
        lines.append(
            f"{len(sc.remaining_failures)} case(s) still failed on the best iteration. "
            "Failure breakdown:"
        )
        for k, v in sc.failure_breakdown_final.items():
            if v > 0:
                lines.append(f"  - `{k}`: {v}")
        lines.append("")
        for f_item in sc.remaining_failures:
            lines.append(f"### `{f_item['case_id']}` ({f_item['category']} — {f_item['failure_category']})")
            lines.append(f"- **Question**: {f_item['question']}")
            lines.append(
                f"- **Checks**: grounded={f_item['grounded']}, correct={f_item['correct']}, "
                f"refusal_ok={f_item['refusal_appropriate']}, citation_ok={f_item['deterministic_citation_ok']}, "
                f"fact_recall={f_item['deterministic_fact_recall']}"
            )
            if f_item["missing_facts"]:
                lines.append(f"- **Missing Facts**: {f_item['missing_facts']}")
            if f_item["hallucinated_claims"]:
                lines.append(f"- **Hallucinated Claims**: {f_item['hallucinated_claims']}")
            lines.append(f"- **Judge Reasoning**: {f_item['reasoning']}")
            lines.append("")

    return "\n".join(lines) + "\n"


def generate_regression_report(
    prev_scorecard: Scorecard,
    new_summary: EvalRunSummary,
    doc_diff: dict[str, list[str]],
    out_dir: Path,
) -> dict[str, object]:
    """Compare a regenerated agent on the old eval_set.json and write regression_report.{json,md}."""
    import json

    prev_failed_ids = {str(item["case_id"]) for item in prev_scorecard.remaining_failures}
    regressed: list[dict[str, object]] = []
    fixed: list[dict[str, object]] = []
    still_failing: list[dict[str, object]] = []

    for r in new_summary.results:
        was_failed = r.case_id in prev_failed_ids
        if not was_failed and not r.passed:
            regressed.append({"case_id": r.case_id, "question": r.question, "reasoning": r.reasoning})
        elif was_failed and r.passed:
            fixed.append({"case_id": r.case_id, "question": r.question})
        elif was_failed and not r.passed:
            still_failing.append({"case_id": r.case_id, "question": r.question, "reasoning": r.reasoning})

    report: dict[str, object] = {
        "previous_score": prev_scorecard.final_score,
        "new_score": new_summary.overall_score,
        "score_delta": round(new_summary.overall_score - prev_scorecard.final_score, 4),
        "doc_changes": doc_diff,
        "regressed_cases": regressed,
        "fixed_cases": fixed,
        "still_failing_cases": still_failing,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "regression_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        f"# Regression Report: `{prev_scorecard.agent_name}`",
        "",
        f"- **Previous Score**: {prev_scorecard.final_score:.1%}",
        f"- **New Score (on existing `eval_set.json`)**: {new_summary.overall_score:.1%} "
        f"({report['score_delta']:+.1%})",
        "",
        "## Document Changes Detected",
        f"- **Added**: {doc_diff.get('added', [])}",
        f"- **Modified**: {doc_diff.get('modified', [])}",
        f"- **Removed**: {doc_diff.get('removed', [])}",
        "",
        f"## Regressed Cases ({len(regressed)})",
        *([f"- `{c['case_id']}`: {c['question']} — {c['reasoning']}" for c in regressed] or ["- None"]),
        "",
        f"## Fixed Cases ({len(fixed)})",
        *([f"- `{c['case_id']}`: {c['question']}" for c in fixed] or ["- None"]),
        "",
        f"## Still Failing ({len(still_failing)})",
        *([f"- `{c['case_id']}`: {c['question']}" for c in still_failing] or ["- None"]),
        "",
    ]
    (out_dir / "regression_report.md").write_text("\n".join(md_lines), encoding="utf-8")
    return report
