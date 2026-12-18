"""Requirement 9: Generic CLI chat runner for any produced agent_definition.json."""

from __future__ import annotations

import argparse
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from forgeai.agent_runtime import AgentRuntime
from forgeai.llm import LLMClient
from forgeai.models import AgentDefinition

console = Console()


def run_chat(agent_path: Path, docs_dir: Path) -> None:
    """Launch an interactive CLI chat session for the given agent_definition.json."""
    agent_def = AgentDefinition.model_validate_json(agent_path.read_text(encoding="utf-8"))
    llm = LLMClient()
    runtime = AgentRuntime(agent_def, docs_dir, llm)

    console.print(
        Panel.fit(
            f"[bold cyan]{agent_def.agent_name}[/bold cyan]\n"
            f"{agent_def.description}\n"
            f"[dim]Tools: {', '.join(agent_def.tools) or 'None'} | "
            f"Retriever: {agent_def.retrieval_config.retriever_type} (top_k={agent_def.retrieval_config.top_k})[/dim]\n"
            "[dim]Type 'exit' or 'quit' to end.[/dim]",
            title="ForgeAI Agent Runner",
        )
    )

    history: list[dict[str, str]] = []
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            print("Goodbye.")
            break

        turn = runtime.answer(user_input, history=history)
        print(f"\nAgent: {turn.response}")
        if turn.retrieved_sources or turn.tools_called:
            print(
                f"[sources: {', '.join(turn.retrieved_sources) or 'none'} | "
                f"tools: {', '.join(turn.tools_called) or 'none'}]"
            )
        history.append({"role": "user", "content": user_input})
        history.append({"role": "assistant", "content": turn.response})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run any ForgeAI-generated agent interactively.")
    parser.add_argument("--agent", required=True, type=Path, help="Path to agent_definition.json")
    parser.add_argument("--docs", required=True, type=Path, help="Path to document folder")
    args = parser.parse_args()
    run_chat(args.agent, args.docs)


if __name__ == "__main__":
    main()
