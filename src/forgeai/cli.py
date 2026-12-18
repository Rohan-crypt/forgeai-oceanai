"""ForgeAI Factory CLI Orchestrator."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

from rich.console import Console

from forgeai.doc_loader import SUPPORTED_EXTENSIONS, load_documents
from forgeai.eval_generator import run_eval_generation
from forgeai.generator import run_generator
from forgeai.groundability import run_groundability_check
from forgeai.intake import run_intake
from forgeai.judge import evaluate_agent
from forgeai.llm import LLMClient
from forgeai.models import EvalSet, Scorecard
from forgeai.optimizer import run_critic_optimizer
from forgeai.reporter import generate_regression_report, generate_reports

console = Console()


def compute_doc_manifest(docs_dir: Path) -> dict[str, str]:
    """Compute SHA-256 hashes for all supported documents in docs_dir."""
    manifest: dict[str, str] = {}
    for p in sorted(docs_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS:
            rel = p.relative_to(docs_dir).as_posix()
            manifest[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return manifest


def diff_doc_manifests(old: dict[str, str], new: dict[str, str]) -> dict[str, list[str]]:
    """Return added, modified, and removed filenames between two manifests."""
    old_keys, new_keys = set(old.keys()), set(new.keys())
    return {
        "added": sorted(new_keys - old_keys),
        "removed": sorted(old_keys - new_keys),
        "modified": sorted(k for k in (old_keys & new_keys) if old[k] != new[k]),
    }


def run_factory(
    brief: str,
    docs_dir: Path,
    out_dir: Path,
    *,
    unattended: bool = False,
    max_iterations: int = 3,
    min_eval_cases: int = 20,
    max_tokens: int | None = None,
    max_seconds: float | None = None,
    regression: bool = False,
) -> None:
    """Execute the full 9-stage ForgeAI factory pipeline (or regression mode)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    llm = LLMClient()
    current_manifest = compute_doc_manifest(docs_dir)

    if regression:
        eval_path = out_dir / "eval_set.json"
        sc_path = out_dir / "scorecard.json"
        if not eval_path.exists() or not sc_path.exists():
            raise FileNotFoundError(
                f"Regression mode requires existing eval_set.json and scorecard.json in {out_dir}"
            )
        manifest_path = out_dir / "doc_manifest.json"
        old_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
        doc_diff = diff_doc_manifests(old_manifest, current_manifest)
        console.print(f"[bold]Regression Mode[/bold] Doc diff: {doc_diff}")

        doc_meta, chunks = load_documents(docs_dir, chunk_size=500, chunk_overlap=80)
        requirements = run_intake(brief, doc_meta, llm, unattended=True, out_dir=out_dir)
        groundability = run_groundability_check(requirements, chunks, llm, out_dir=out_dir)
        agent_def = run_generator(requirements, groundability, doc_meta, llm, out_dir=out_dir)

        old_eval_set = EvalSet.model_validate_json(eval_path.read_text(encoding="utf-8"))
        prev_scorecard = Scorecard.model_validate_json(sc_path.read_text(encoding="utf-8"))
        new_summary = evaluate_agent(agent_def, old_eval_set, docs_dir, llm, iteration=0)
        reg = generate_regression_report(prev_scorecard, new_summary, doc_diff, out_dir)
        manifest_path.write_text(json.dumps(current_manifest, indent=2), encoding="utf-8")
        console.print(
            f"[bold green]Regression complete![/bold green] Score: {reg['previous_score']:.1%} -> "
            f"{reg['new_score']:.1%} ({reg['score_delta']:+.1%}) | "
            f"Regressed: {len(reg['regressed_cases'])}, Fixed: {len(reg['fixed_cases'])}"
        )
        return

    console.print(f"[bold]1/7[/bold] Loading documents from [cyan]{docs_dir}[/cyan]...")
    doc_meta, chunks = load_documents(docs_dir, chunk_size=500, chunk_overlap=80)
    console.print(f"    Loaded {len(doc_meta)} document(s), {len(chunks)} chunk(s).")

    console.print("[bold]2/7[/bold] Running Intake Interviewer...")
    requirements = run_intake(brief, doc_meta, llm, unattended=unattended, out_dir=out_dir)
    console.print(f"    Agent: [green]{requirements.agent_name}[/green] | Candidate tools: {requirements.candidate_tools}")

    console.print("[bold]3/7[/bold] Running Groundability Guard...")
    groundability = run_groundability_check(requirements, chunks, llm, out_dir=out_dir)
    console.print(f"    Status: [yellow]{groundability.overall_status}[/yellow] ({len(groundability.warnings)} warning(s))")

    console.print("[bold]4/7[/bold] Generating Declarative Agent Definition...")
    agent_def = run_generator(requirements, groundability, doc_meta, llm, out_dir=out_dir)
    console.print(f"    Tools attached: {agent_def.tools} | Retriever: {agent_def.retrieval_config.retriever_type}")

    console.print(f"[bold]5/7[/bold] Auto-generating >= {min_eval_cases} Evaluation Cases...")
    eval_set = run_eval_generation(requirements, chunks, llm, min_cases=min_eval_cases, out_dir=out_dir)
    console.print(f"    Generated {len(eval_set.cases)} evaluation cases.")

    console.print(f"[bold]6/7[/bold] Running Critic-Optimizer Loop (max {max_iterations} iterations)...")
    final_agent, summaries, iter_log = run_critic_optimizer(
        agent_def,
        eval_set,
        docs_dir,
        llm,
        max_iterations=max_iterations,
        max_tokens=max_tokens,
        max_seconds=max_seconds,
        out_dir=out_dir,
    )
    console.print(
        f"    Score: {summaries[0].overall_score:.1%} -> {max(s.overall_score for s in summaries):.1%} "
        f"({iter_log.stopped_reason})"
    )

    console.print("[bold]7/7[/bold] Writing Honest Scorecard & Final Report...")
    scorecard = generate_reports(final_agent, groundability, summaries, iter_log, out_dir)
    (out_dir / "doc_manifest.json").write_text(json.dumps(current_manifest, indent=2), encoding="utf-8")
    console.print(
        f"[bold green]Done![/bold green] Artifacts saved to [cyan]{out_dir}[/cyan] "
        f"(Final Score: {scorecard.final_score:.1%})."
    )


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="ForgeAI: Autonomous Agent-Building Factory")
    parser.add_argument("--brief", required=True, help="One-paragraph natural-language agent brief")
    parser.add_argument("--docs", required=True, type=Path, help="Folder containing source documents")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for generated artifacts")
    parser.add_argument("--unattended", action="store_true", help="Run non-interactively using brief/doc defaults")
    parser.add_argument("--max-iterations", type=int, default=3, help="Max critic-optimizer iterations (default: 3)")
    parser.add_argument("--min-eval-cases", type=int, default=20, help="Minimum eval cases to generate (default: 20)")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional token budget cap for optimizer")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional latency budget cap (seconds) for optimizer")
    parser.add_argument("--regression", action="store_true", help="Re-run existing eval_set.json against regenerated agent")
    args = parser.parse_args()

    run_factory(
        brief=args.brief,
        docs_dir=args.docs,
        out_dir=args.out,
        unattended=args.unattended,
        max_iterations=args.max_iterations,
        min_eval_cases=args.min_eval_cases,
        max_tokens=args.max_tokens,
        max_seconds=args.max_seconds,
        regression=args.regression,
    )


if __name__ == "__main__":
    main()
