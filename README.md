# ForgeAI — Autonomous Agent-Building Factory

ForgeAI ("the agent that builds agents") is a modular, unattended Python 3.11+ pipeline that takes a one-paragraph natural-language brief and a folder of documents (`.pdf`, `.csv`, `.md`, `.txt`) and autonomously produces a working, tested agent—complete with system prompt, dynamic retrieval configuration, minimal validated tool selection, output contract, auto-generated evaluation set, critic-optimizer iteration logs, and an honest quality report.

---

## Architecture

```mermaid
flowchart LR
    A[Brief + Docs Folder] --> B[1. Intake Interviewer<br/>intake.py]
    B --> C[2. Groundability Guard<br/>groundability.py]
    C --> D[3. Agent Generator<br/>generator.py]
    T[4. Tool Registry<br/>tools/registry.py] --> D
    D --> E[5. Eval Generator<br/>eval_generator.py]
    E --> F[6. Hybrid Judge<br/>judge.py]
    F --> G[7. Critic-Optimizer<br/>optimizer.py <=3 iters]
    G -->|Targeted Patch| F
    G --> H[8. Honest Reporter<br/>reporter.py]
    D --> I[9. Generic CLI Runner<br/>runner.py]
```

### Repository Layout
```text
forgeai/
├── pyproject.toml
├── .env.example
├── README.md
├── prompts/                 # Versioned factory & doc-synthesis prompts
├── src/forgeai/
│   ├── models.py            # Pydantic v2 schemas for all artifacts
│   ├── llm.py               # Model-agnostic client (Ollama / OpenAI-compatible) + JSON repair
│   ├── doc_loader.py        # PDF, CSV, MD, TXT ingestion & chunking
│   ├── retriever.py         # Configurable hybrid / semantic (LSA) / keyword retriever
│   ├── agent_runtime.py     # Shared execution runtime (retrieval + tool calls)
│   ├── tools/               # csv_lookup, calculator (AST), public_http_api, current_date, registry
│   ├── intake.py            # Req 1: Intake Interviewer (interactive & --unattended)
│   ├── groundability.py     # Req 2: Groundability Guard
│   ├── generator.py         # Req 3: Declarative Agent Generator
│   ├── eval_generator.py    # Req 5: >=20 auto-generated eval cases
│   ├── judge.py             # Req 6: Hybrid Deterministic + LLM-as-Judge
│   ├── optimizer.py         # Req 7: Critic-Optimizer Loop (max 3 iterations)
│   ├── reporter.py          # Req 8: Honest Scorecard & Final Report
│   ├── runner.py            # Req 9: Generic CLI chat runner
│   └── cli.py               # Factory CLI orchestrator
├── demos/
│   ├── hr_policy/           # Demo 1: Shore Staff HR Policy brief + 3 Markdown docs
│   └── ship_spares/         # Demo 2: Ship-Spares Procurement brief + CSV + 2 Markdown docs
├── runs/
│   ├── demo_hr/             # Committed full artifacts for Demo 1
│   └── demo_spares/         # Committed full artifacts for Demo 2
└── tests/                   # Unit tests (tools, guard, loader, retriever, parser, judge)
```

---

## Setup

### 1. Create Environment & Install
Using `uv` (Python 3.11+):
```powershell
uv venv --python 3.14 .venv
uv pip install --python .venv/Scripts/python.exe -e ".[dev]"
```

### 2. Configure LLM Endpoint (`.env`)
Copy `.env.example` to `.env` and set your model endpoint:
```env
FORGEAI_PROVIDER=openai_compatible
FORGEAI_BASE_URL=http://localhost:11434/v1
FORGEAI_API_KEY=ollama
FORGEAI_MODEL=qwen2.5:7b
```
ForgeAI works with local **Ollama** (`http://localhost:11434/v1` or `FORGEAI_PROVIDER=ollama`) as well as any OpenAI-compatible API. Optionally set `FORGEAI_JUDGE_MODEL` to use a separate judge model.

### 3. Run Unit Tests
```powershell
.venv/Scripts/python.exe -m pytest -v
```

---

## Running ForgeAI on an Unseen Brief

### Unattended Mode (recommended for automated evaluation)
```powershell
.venv/Scripts/python.exe -m forgeai.cli `
  --brief "Your one-paragraph agent brief here." `
  --docs path/to/documents `
  --out runs/unseen_run `
  --unattended
```

### Budget Enforcement & Regression Mode
- **Budget Enforcement**: Cap optimizer tokens/latency and stop early when an iteration stops improving (logged in `iteration_log.md` and `final_report.md`):
  ```powershell
  .venv/Scripts/python.exe -m forgeai.cli `
    --brief "Your brief" --docs path/to/docs --out runs/run_dir `
    --unattended --max-tokens 120000 --max-seconds 300
  ```
- **Regression Mode**: When documents change, detect added/modified/removed files via `doc_manifest.json`, re-run the existing `eval_set.json` against the regenerated agent, and write `regression_report.json` / `regression_report.md`:
  ```powershell
  .venv/Scripts/python.exe -m forgeai.cli `
    --brief "Your brief" --docs path/to/updated_docs --out runs/existing_run_dir `
    --regression
  ```

### Interactive Intake Mode (up to 5 clarifying questions)
```powershell
.venv/Scripts/python.exe -m forgeai.cli `
  --brief "Your one-paragraph agent brief here." `
  --docs path/to/documents `
  --out runs/interactive_run
```

---

## Running Any Generated Agent (Generic Chat Runner)

```powershell
.venv/Scripts/python.exe -m forgeai.runner `
  --agent runs/demo_spares/agent_definition.json `
  --docs demos/ship_spares/docs
```

---

## Judge Bias-Mitigation Design (`src/forgeai/judge.py`)

Small open models used as LLM-as-judge exhibit three well-known biases. ForgeAI defends against all three:
1. **Verbosity Bias**: Deterministic key-fact token/number recall (`compute_fact_recall`) and source-citation checks (`check_source_citation`) score exact factual coverage regardless of length, and `prompts/judge_v1.txt` explicitly penalizes verbose responses that omit expected facts.
2. **Self-Preference Bias**: Supports an independent `FORGEAI_JUDGE_MODEL`, and anchors scoring in deterministic checks (`detect_refusal`, fact recall, citation match) that override lenient LLM verdicts whenever hard checks fail (e.g., if the agent refuses an answerable question or answers an `out_of_scope` question).
3. **Position Bias**: Uses single-candidate, reference-anchored evaluation against atomic `expected_facts` and retrieved context rather than A/B pairwise ordering.

---

## Committed End-to-End Demo Results (`qwen2.5:7b`)

| Demo | Brief Domain | Tools Attached | Groundability | Score Progression | Artifacts |
|---|---|---|---|---|---|
| **Demo 1 (`demo_hr`)** | Shore Staff HR Policy (3 MD docs) | `[]` (strictly blocked weather & CSV tools) | `fully_grounded` | `75.0% -> 75.0%` | [runs/demo_hr/](file:///c:/D/Ocean-AI_Assignment/runs/demo_hr/final_report.md) |
| **Demo 2 (`demo_spares`)** | Ship-Spares Procurement (1 CSV + 2 MD docs) | `['csv_lookup', 'calculator']` | `partially_grounded` (3 gaps flagged) | `70.0% -> 75.0%` | [runs/demo_spares/](file:///c:/D/Ocean-AI_Assignment/runs/demo_spares/final_report.md) |
