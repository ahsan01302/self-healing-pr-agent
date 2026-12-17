---
paths:
  - "src/self_healing_pr_agent/graph.py"
  - "src/self_healing_pr_agent/mcp_server.py"
  - "src/self_healing_pr_agent/cli.py"
  - "tests/test_graph.py"
  - "tests/test_mcp.py"
---

# LangGraph & MCP rules

## graph.py
- `AgentState(TypedDict)`; execution logs are `Annotated[list[str], operator.add]`.
- Nodes are pure `async def` functions returning partial dicts; no in-place state mutation.
- Every LLM call uses `.with_structured_output(PydanticModel)`; never regex-parse code fences.
- Models and temperatures come from `config.get_settings()`: fast model `0.0` for `grade_context`/`rewrite_query`, strong model `0.0` for `generate_patch`/`diagnose_failure`, `0.2` only for PR prose.
- Bounded cycles: `query_rewrites < max_query_rewrites`, `attempt_count < max_attempts`; when exhausted, route to `escalate_to_human`.
- Truncate `test_output` to the last `test_output_tail_chars` (2,500) before `diagnose_failure`.
- Compile with `AsyncSqliteSaver` and `interrupt_before=["hitl_approval"]`.
- Wrap repo code, diffs, issue text and logs with `security.wrap_untrusted(...)` before prompting.
- Every proposed patch passes `security.validate_diff(...)` before the sandbox or apply step.

## mcp_server.py
- Exactly 3 `FastMCP` tools over stdio: `search_ast`, `validate_diff`, `run_sandbox`.
- Validate inputs with Pydantic v2 models; return `{"ok": bool, "data": Any, "error": str | None}`.
- Catch all exceptions at the tool boundary; never send tracebacks over stdio. Log to stderr only.

## cli.py
- Subcommands: `mcp` (stdio server) and `review --repo .` (LangGraph run with terminal `y/N` HITL).
- Bind MCP tools into the graph via `MultiServerMCPClient` (`langchain-mcp-adapters`).
