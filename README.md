# self-healing-pr-agent

A pure-Python agent that takes an issue or failing test, finds the relevant code, proposes a minimal patch,
proves it in a network-isolated Docker sandbox, retries on failure, and applies it only after you approve.

It ships in two forms:

- **Claude Code skill + MCP server**: `/self-heal-pr` plus 3 tools (`search_ast`, `validate_diff`, `run_sandbox`),
  usable from any repository.
- **Standalone CLI**: `self-healing-pr-agent review --repo .`, a cyclic LangGraph workflow with a terminal
  `[y/N/feedback]` approval gate.

## Quickstart

Requires Python ≥ 3.12, git and Docker.

```bash
# 1. Install (editable, with test deps)
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"       # Windows; use .venv/bin/python elsewhere

#    …or run without installing
uvx --from /path/to/self-healing-pr-agent self-healing-pr-agent --help

# 2. Build the sandbox image (the container has no network, so pytest must be baked in)
printf 'FROM python:3.12-slim\nRUN pip install --no-cache-dir pytest\n' | docker build -t shpa-python:3.12 -

# 3. Install the /self-heal-pr skill globally (~/.claude/skills/self-heal-pr/)
.venv/Scripts/python -m self_healing_pr_agent.cli install-skill      # --force to overwrite an edited copy

# 4. Register the MCP server for every project
claude mcp add --scope user pr-agent-tools -- /abs/path/.venv/Scripts/python -m self_healing_pr_agent.mcp_server
```

PowerShell equivalent of step 2:

```powershell
"FROM python:3.12-slim`nRUN pip install --no-cache-dir pytest" | docker build -t shpa-python:3.12 -
```

If the repo under test needs its own dependencies, extend that image with them: nothing is installed at run time.

### Run a review

```bash
export ANTHROPIC_API_KEY=...        # or ANTHROPIC_AUTH_TOKEN
python -m self_healing_pr_agent.cli review --repo . --issue "test_parse fails on empty input"
```

The diff is shown before anything is written. Answer `y` to apply it, `n` (or Enter) to discard it,
or type feedback to get a new patch. Exit codes: `0` applied or declined, `3` escalated to a human
after 3 failed attempts, `2` not a git repo, `1` error.

### Configuration

All settings live in `config.py` and can be overridden with `SHPA_*` environment variables or a `.env` file,
for example `SHPA_STRONG_MODEL`, `SHPA_MAX_ATTEMPTS`, `SHPA_SANDBOX_TIMEOUT_S`, `SHPA_RAG_BACKEND=qdrant`.
Defaults: `claude-haiku-5-5` for grading and query rewrites, `claude-opus-5-5` for patches and diagnosis.

## Architecture

```text
ingest_issue → retrieve_ast_context → grade_context ─┬─(weak, < 2 rewrites)→ rewrite_query ↺
                                                     └→ generate_patch → validate_and_test
validate_and_test ─┬─ pass ──────────────→ [pause] hitl_approval ─┬─ y ────────→ apply_patch
                   ├─ fail, < 3 attempts → diagnose_failure → generate_patch ↺
                   └─ fail, 3 attempts ──→ escalate_to_human  └─ feedback → generate_patch ↺
```

| Module | Role |
|---|---|
| `rag.py` | Tree-sitter chunks by function/class, hybrid dense + BM25 search, per-repo index (`repo_<sha256[:12]>`), incremental re-indexing, 8,000-token context cap |
| `security.py` | Path, protected-file, secret and diff-size guards; `wrap_untrusted` |
| `sandbox.py` | Ephemeral git worktree + locked-down Docker run; auto-detects pytest / `npm test` / `go test` |
| `mcp_server.py` | FastMCP stdio server; every tool returns `{"ok", "data", "error"}`, never a traceback |
| `graph.py` | `StateGraph` with 10 async nodes, bounded loops, `interrupt_before=["hitl_approval"]` |
| `graph_tools.py` | Binds the MCP tools via `MultiServerMCPClient`, falls back to in-process calls |
| `llm.py` | Minimal Anthropic Messages API adapter (`httpx`) with JSON-schema structured output |
| `cli.py` | `mcp`, `review`, `install-skill` |

Every LLM call uses `.with_structured_output(PydanticModel)`; no regex over code fences.
Test logs are cut to their last 2,500 characters before diagnosis.

## Security invariants

1. **Prompt-injection isolation**: repo code, diffs, issue text, test logs and reviewer feedback are wrapped in
   `<untrusted_data source="…">` tags (closing tags inside are escaped) and treated as passive data.
2. **Path guards**: `..`, absolute paths, symlinks and anything resolving outside the repo are rejected;
   `.env*`, `.git/**`, `.github/**`, `CLAUDE.md`, `security.py` and `mcp_server.py` cannot be edited.
3. **Secret scanner**: added lines are checked for `sk-`, `ghp_`, `AKIA…`, `-----BEGIN … PRIVATE KEY`,
   Bearer and JWT tokens.
4. **Size cap**: at most 400 changed lines across at most 10 files.
5. **Sandbox**: fresh worktree deleted in `finally:`, `network_mode="none"`, read-only rootfs (writable `/tmp`
   and worktree only), `cap_drop=["ALL"]`, 512 MB memory, PID limit, 60-second kill.

A patch is validated before it reaches the sandbox, and validated again before `git apply` touches your repo.

## Development

```bash
pytest -q                          # offline: no network, no Docker, no API key
python -m tests.evals.eval_suite   # retrieval recall@3 + end-to-end graph scenarios
claude plugin validate .           # .claude-plugin/plugin.json
```

### Known limitations

- Checkpoints use LangGraph's in-memory `MemorySaver`, so a paused review does not survive the process exiting.
- On Windows with Smart App Control, some compiled wheels (`ormsgpack`, `jiter`, …) and pip's `.exe` launchers
  are blocked. `_compat.py` supplies pure-Python stand-ins only when the real import fails; run the CLI as
  `python -m self_healing_pr_agent.cli`.
- The 0.2-temperature PR title/description step is not implemented yet.

## License

MIT
