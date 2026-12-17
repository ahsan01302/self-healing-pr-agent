"""The graph's 3 tools: over MCP stdio (MultiServerMCPClient) or in-process for offline runs.

Every call returns the MCP envelope `{"ok": bool, "data": Any, "error": str | None}`.
"""

import json
import logging
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from self_healing_pr_agent import _compat

log = logging.getLogger(__name__)
Envelope = dict[str, Any]
Call = Callable[[str, dict[str, Any]], Awaitable[Envelope]]
SERVER = "self-healing-pr-agent"
TOOL_NAMES = ("search_ast", "validate_diff", "run_sandbox")


def _envelope(raw: Any) -> Envelope:
    """Normalise an MCP tool result (dict, JSON string or content blocks) into the envelope."""
    if isinstance(raw, tuple):  # (content, artifact) tools
        raw = raw[0]
    if isinstance(raw, list):
        raw = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in raw)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return {"ok": False, "data": None, "error": f"non-JSON tool result: {raw[:200]}"}
    if isinstance(raw, dict) and "ok" in raw:
        return {"ok": bool(raw["ok"]), "data": raw.get("data"), "error": raw.get("error")}
    return {"ok": False, "data": None, "error": f"unexpected tool result: {type(raw).__name__}"}


class Toolset:
    """Typed facade over a `call(name, args)` transport."""

    def __init__(self, call: Call, transport: str) -> None:
        self._call, self.transport = call, transport

    async def _safe(self, name: str, args: dict[str, Any]) -> Envelope:
        try:
            return _envelope(await self._call(name, args))
        except Exception as exc:  # noqa: BLE001 - tool failures become envelopes, never crashes
            log.warning("tool %s failed: %s", name, exc)
            return {"ok": False, "data": None, "error": f"{type(exc).__name__}: {exc}"}

    async def search_ast(self, repo_path: str, query: str) -> Envelope:
        return await self._safe("search_ast", {"repo_path": repo_path, "query": query})

    async def validate_diff(self, repo_path: str, diff: str) -> Envelope:
        return await self._safe("validate_diff", {"repo_path": repo_path, "diff": diff})

    async def run_sandbox(self, repo_path: str, diff: str) -> Envelope:
        return await self._safe("run_sandbox", {"repo_path": repo_path, "diff": diff})


def in_process_tools() -> Toolset:
    """Call the MCP tool functions directly: no subprocess, same envelopes."""
    from self_healing_pr_agent import mcp_server

    async def call(name: str, args: dict[str, Any]) -> Envelope:
        if name not in TOOL_NAMES:
            raise ValueError(f"unknown tool: {name}")
        return await getattr(mcp_server, name)(**args)

    return Toolset(call, "in-process")


async def mcp_tools() -> Toolset:
    """Load the tools from the stdio MCP server via langchain-mcp-adapters."""
    _compat.install()
    from langchain_mcp_adapters.client import MultiServerMCPClient

    client = MultiServerMCPClient({SERVER: {
        "transport": "stdio", "command": sys.executable,
        "args": ["-m", "self_healing_pr_agent.mcp_server"],
    }})
    tools = {t.name: t for t in await client.get_tools(server_name=SERVER)}
    if missing := set(TOOL_NAMES) - tools.keys():
        raise RuntimeError(f"MCP server is missing tools: {sorted(missing)}")

    async def call(name: str, args: dict[str, Any]) -> Any:
        return await tools[name].ainvoke(args)

    return Toolset(call, "mcp-stdio")


def apply_to_repo(repo_path: str, diff: str) -> str:
    """Re-validate, then `git apply` a human-approved diff to the real working tree."""
    from self_healing_pr_agent.sandbox import _git
    from self_healing_pr_agent.security import validate_diff

    root = Path(repo_path).resolve()
    if problems := validate_diff(diff, root):  # never trust state blindly
        return "refused: " + "; ".join(problems)
    for args in (("apply", "--check", "-"), ("apply", "-")):
        if (proc := _git(root, *args, stdin=diff)).returncode:
            return "git apply failed: " + proc.stderr.decode(errors="replace")[-500:]
    return "patch applied"


async def load_tools(prefer_mcp: bool = True) -> Toolset:
    """MCP stdio tools, falling back to in-process calls if the server cannot start."""
    if prefer_mcp:
        try:
            return await mcp_tools()
        except Exception as exc:  # noqa: BLE001
            log.warning("MCP server unavailable (%s); using in-process tools", exc)
    return in_process_tools()
