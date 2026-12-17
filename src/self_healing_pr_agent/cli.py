"""`self-healing-pr-agent` CLI: `mcp` stdio server, `review` with terminal HITL, `install-skill`."""

import argparse
import asyncio
import shutil
import sys
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

SKILL_SRC = Path(__file__).resolve().parents[2] / "skills" / "self-heal-pr" / "SKILL.md"
RULE = "-" * 72


def _show(values: dict[str, Any]) -> None:
    print(f"\n{RULE}\nVerified patch (attempt {values.get('attempt_count')}, tests passed in sandbox)")
    print(f"Rationale: {values.get('rationale', '')}\n{RULE}")
    print(values.get("diff", "").rstrip())  # model output: shown verbatim, never executed
    print(RULE)


async def review(repo: str, issue: str, offline: bool, ask: Callable[[str], str] = input) -> int:
    """Run the graph; at the hitl_approval pause show the diff and resume with the human's answer."""
    from self_healing_pr_agent import _compat  # noqa: F401 - stand-ins before langgraph loads
    from langgraph.types import Command

    from self_healing_pr_agent.graph import build_graph
    from self_healing_pr_agent.graph_tools import load_tools
    from self_healing_pr_agent.llm import default_models

    root = Path(repo).resolve()
    if not (root / ".git").exists():
        print(f"error: {root} is not a git repository", file=sys.stderr)
        return 2
    fast, strong = default_models()
    app = build_graph(fast, strong, await load_tools(prefer_mcp=not offline))
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    state = await app.ainvoke({"repo_path": str(root), "issue": issue}, config)
    while (snap := await app.aget_state(config)).next == ("hitl_approval",):
        _show(snap.values)
        try:
            answer = ask("Apply this patch? [y/N/feedback]: ").strip()
        except EOFError:
            answer = "n"
        state = await app.ainvoke(Command(resume=answer), config)
    for line in state.get("logs", []):
        print(f"  . {line}", file=sys.stderr)
    print(f"\n{state.get('decision', 'done')}: {state.get('result', '')}")
    if state.get("decision") == "escalated":
        return 3
    return 0 if state.get("result") in ("patch applied", "patch rejected") else 1


def install_skill(force: bool) -> int:
    dest = Path.home() / ".claude" / "skills" / "self-heal-pr" / "SKILL.md"
    if not SKILL_SRC.is_file():
        print(f"error: skill source not found at {SKILL_SRC}", file=sys.stderr)
        return 2
    if dest.exists() and dest.read_bytes() != SKILL_SRC.read_bytes() and not force:
        print(f"error: {dest} exists and differs; re-run with --force to overwrite", file=sys.stderr)
        return 1
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SKILL_SRC, dest)
    print(f"installed {dest}")
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="self-healing-pr-agent", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mcp", help="run the MCP server over stdio")
    r = sub.add_parser("review", help="propose, test and (on 'y') apply a fix")
    r.add_argument("--repo", default=".", help="git repository to repair (default: .)")
    r.add_argument("--issue", default="", help="issue text; default: make failing tests pass")
    r.add_argument("--offline", action="store_true", help="call tools in-process instead of over MCP")
    i = sub.add_parser("install-skill", help="copy /self-heal-pr to ~/.claude/skills")
    i.add_argument("--force", action="store_true", help="overwrite a modified installed copy")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.cmd == "mcp":
        from self_healing_pr_agent.mcp_server import main as serve

        serve()
        return 0
    if args.cmd == "install-skill":
        return install_skill(args.force)
    try:
        return asyncio.run(review(args.repo, args.issue, args.offline))
    except KeyboardInterrupt:
        print("\naborted: nothing was applied", file=sys.stderr)
        return 130
    except RuntimeError as exc:  # e.g. missing API key, API errors
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
