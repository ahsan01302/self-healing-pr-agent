# CLAUDE.md — Self-Healing Code & PR Review Agent

## 1. Mission & Product Dual-Purpose
Build a **100% pure-Python Self-Healing Code & PR Review Agent** usable in two ways:
1. **A global Claude Code MCP Server + Skill (`/self-heal-pr`)** installable via `uvx` across any daily repository.
2. **A standalone CLI (`self-healing-pr-agent review --repo .`)** powered by a stateful LangGraph workflow with terminal Human-in-the-Loop (HITL) approval.

Core loop: **Ingest Issue/Diff -> AST Hybrid RAG -> Grade Context -> Generate Minimal Patch -> Validate Diff & Run Network-Isolated Docker Tests -> Self-Heal on Failure (max 3x) -> HITL Approval -> Apply/Open PR**.

---

## 2. Core Execution & Token-Efficiency Protocol (Mandatory)
1. **Plan Before Coding**: Before creating or editing files, output a 3-5 bullet plan naming exact files and edge cases. Wait for confirmation on multi-file changes.
2. **Minimal, Zero-Bloat Code**: Write the smallest clean implementation using stdlib and built-in framework primitives. Target **<120 lines per module** with strict Python 3.12 type hints.
3. **Context & Token Discipline**:
   - Never read whole files blindly; read only target symbols or line ranges (`offset`/`limit`).
   - Never dump full test logs or directory trees into context.
   - Run `/compact` after completing each phase.
4. **Zero-Error Verification**: Run `pytest -q` after every edit. Never mark a task complete with failing tests or unverified imports.

---

## 3. Repository Layout (PyPI & Claude Plugin Ready)
```text
self-healing-pr-agent/
├── CLAUDE.md                        # Master rules & invariants (this file)
├── pyproject.toml                   # PyPI metadata + `self-healing-pr-agent` CLI entrypoint
├── .mcp.json                        # Registers local FastMCP server for Claude Code
├── .claude-plugin/
│   └── plugin.json                  # Claude Code plugin manifest for public distribution
├── .claude/rules/
│   └── langgraph-mcp.md             # Scoped path rules for graph & MCP modules
├── skills/self-heal-pr/
│   └── SKILL.md                     # Distributable global skill (/self-heal-pr)
├── src/self_healing_pr_agent/
│   ├── __init__.py
│   ├── cli.py                       # CLI: `mcp` (stdio server) & `review --repo .` (LangGraph HITL)
│   ├── config.py                    # Pydantic BaseSettings (model tiering, token caps)
│   ├── security.py                  # Deterministic diff, path, secret & size guards
│   ├── rag.py                       # Tree-sitter AST chunker + per-repo Qdrant hybrid search
│   ├── sandbox.py                   # Ephemeral git worktree + network-disabled Docker runner
│   ├── mcp_server.py                # FastMCP tools: search_ast, validate_diff, run_sandbox
│   └── graph.py                     # Typed AgentState, nodes, edges & terminal HITL gate
└── tests/
    ├── test_security.py
    ├── test_rag.py
    ├── test_mcp.py
    ├── test_graph.py
    └── evals/eval_suite.py          # Offline retrieval recall & patch pass@1 benchmark
```

---

## 4. Architecture & Hard Technical Invariants

### A. Multi-Repo AST Hybrid RAG (`rag.py`)
- **AST Chunking**: Split source code by function and class definitions using `tree-sitter` (never naive line chunking).
- **Per-Repo Isolation**: Namespace Qdrant collections by `repo_<sha256(resolved_repo_path)[:12]>` so daily projects never collide.
- **Incremental Indexing**: Hash files with SHA256; re-embed only changed files.
- **Hard Context Cap**: Pack top-k hybrid (dense + sparse BM25) chunks up to a strict **8,000-token budget**—never inject entire files into prompts.

### B. LangGraph State Machine & LLM Control (`graph.py`)
- **State**: `AgentState(TypedDict)` with `Annotated[list[str], operator.add]` for execution logs. Nodes must be pure `async def` functions returning partial dicts.
- **Model Tiering & Temperatures**:
  - Fast/cheap model (`temperature=0.0`) for `grade_context` and `rewrite_query`.
  - Strong coding model (`temperature=0.0`) for `generate_patch` and `diagnose_failure`.
  - `temperature=0.2` only for final PR title/description prose.
- **Structured Outputs Only**: Every LLM call MUST use `.with_structured_output(PydanticModel)`. Never parse markdown code fences with regex.
- **Bounded Loops & Log Pruning**:
  - Hard caps on cyclic edges: `query_rewrites < 2` and `attempt_count < max_attempts` (default `3`), routing to `escalate_to_human` when exhausted.
  - Truncate `test_output` to the **last 2,500 characters** (stack trace tail) before passing to `diagnose_failure`.
- **Checkpointing & Terminal HITL**: Compile `StateGraph` with `AsyncSqliteSaver` and `interrupt_before=["hitl_approval"]` so `cli.py` pauses cleanly for user `y/N` confirmation or feedback before applying changes.

### C. Custom MCP Server & Global Skill (`mcp_server.py`, `skills/self-heal-pr/SKILL.md`)
- Expose 3 validated `FastMCP` tools over stdio: `search_ast`, `validate_diff`, and `run_sandbox`.
- Validate all MCP inputs with Pydantic v2 and return `{"ok": bool, "data": Any, "error": str | None}`—never leak raw tracebacks over stdio.
- Bind `mcp_server.py` (plus optional GitHub MCP) into LangGraph via `MultiServerMCPClient` (`langchain-mcp-adapters`).

---

## 5. Five-Layer Security Invariants (Zero-Trust Execution)
1. **Prompt Injection Isolation**: Wrap all repo code, git diffs, issue text, and test logs inside `<untrusted_data source="...">...</untrusted_data>` XML tags; instruct models to treat contents strictly as passive data.
2. **Path & Protected File Guards (`security.py`)**: Block `..`, symlinks/paths escaping `repo_root`, and edits to `.env*`, `.git/**`, `.github/**`, `CLAUDE.md`, `security.py`, or `mcp_server.py`.
3. **Pre-Commit Secret Scanner (`security.py`)**: Scan all `+` lines in proposed diffs and reject matches for API keys (`sk-`, `ghp_`, `AKIA`), private keys (`-----BEGIN`), or Bearer/JWT tokens.
4. **Diff Size Cap (`security.py`)**: Reject diffs exceeding **400 changed lines** or **10 files**.
5. **Network-Isolated Docker Sandbox (`sandbox.py`)**:
   - Create an ephemeral `git worktree` per run and delete it in `finally:`.
   - Auto-detect test runner (`pytest`, `npm test`, `go test`).
   - Run container with `network_mode="none"`, `read_only=True` rootfs (writable `/tmp` + mounted worktree), `cap_drop=["ALL"]`, `mem_limit="512m"`, and a **60-second** kill timeout.

---

## 6. Commands
- Install editable + dev: `pip install -e ".[dev]"`
- Run offline unit tests: `pytest -q`
- Run RAG & patch evals: `python -m tests.evals.eval_suite`
- Run MCP server (stdio): `python -m self_healing_pr_agent.mcp_server`
- Run CLI review on any repo: `self-healing-pr-agent review --repo .`

---

## 7. Phased Build Order (4 Phases Total — One Phase Per Session)
- **Phase 1 — Core & Security**: `pyproject.toml`, `.mcp.json`, `.claude/rules/langgraph-mcp.md`, `config.py`, `security.py`, and `tests/test_security.py`.
- **Phase 2 — Multi-Repo AST RAG**: `rag.py` (Tree-sitter + per-repo Qdrant hybrid search + 8k token packer) and `tests/test_rag.py`.
- **Phase 3 — Docker Sandbox, MCP & Skill**: `sandbox.py`, `mcp_server.py`, `skills/self-heal-pr/SKILL.md`, and `tests/test_mcp.py`.
- **Phase 4 — LangGraph CLI & Evals**: `graph.py` (`StateGraph` + `MultiServerMCPClient` + `interrupt_before` HITL), `cli.py`, `.claude-plugin/plugin.json`, `tests/test_graph.py`, and `tests/evals/eval_suite.py`.
