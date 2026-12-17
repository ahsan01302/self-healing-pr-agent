"""Offline tests for the Docker sandbox and the MCP server (Docker is faked; git is real)."""

import asyncio
import shutil
import subprocess
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from docker.errors import DockerException
from mcp.server.fastmcp.exceptions import ToolError
from requests.exceptions import ReadTimeout

from self_healing_pr_agent import mcp_server, sandbox
from self_healing_pr_agent.config import Settings
from self_healing_pr_agent.rag import RepoIndex

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
DIFF = ("--- a/app.py\n+++ b/app.py\n@@ -1,4 +1,4 @@\n-x = 1\n+x = 2\n \n"
        " def add(a, b):\n     return a + b\n")
S = Settings(sandbox_timeout_s=5)


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (root := tmp_path / "repo").mkdir()
    _git(root, "init", "-q")
    _git(root, "config", "core.autocrlf", "false")
    (root / "app.py").write_bytes(b"x = 1\n\ndef add(a, b):\n    return a + b\n")
    (root / "pyproject.toml").write_bytes(b"")
    _git(root, "add", ".")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return root


def fake_docker(monkeypatch: pytest.MonkeyPatch, wait: Any, logs: bytes = b"ok") -> SimpleNamespace:
    box = SimpleNamespace(calls=[], seen=b"", killed=False, removed=False)
    container = SimpleNamespace(
        wait=lambda timeout: wait(), logs=lambda **_: logs,
        kill=lambda: setattr(box, "killed", True), remove=lambda force: setattr(box, "removed", force))

    def run(image: str, cmd: list[str], **kw: Any) -> SimpleNamespace:
        box.calls.append((image, cmd, kw))
        box.seen = (Path(next(iter(kw["volumes"]))) / "app.py").read_bytes()
        return container

    monkeypatch.setattr(sandbox.docker, "from_env", lambda: SimpleNamespace(containers=SimpleNamespace(run=run)))
    return box


def worktrees(repo: Path) -> int:
    return _git(repo, "worktree", "list", "--porcelain").count("worktree ")


def test_detect_test_command(tmp_path: Path) -> None:
    assert sandbox.detect_test_command(tmp_path) is None
    for i, (name, lang) in enumerate([("pyproject.toml", "python"), ("pytest.ini", "python"), ("tests", "python"),
                                      ("package.json", "node"), ("go.mod", "go")]):
        (d := tmp_path / str(i)).mkdir()
        (d / name).mkdir() if name == "tests" else (d / name).write_text("{}")
        assert sandbox.detect_test_command(d)[0] == lang  # type: ignore[index]


def test_sandbox_applies_patch_in_locked_container(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = fake_docker(monkeypatch, lambda: {"StatusCode": 0}, b"x" * 5000 + b"END")
    res = sandbox.run_sandbox(repo, DIFF, S)
    assert (res.passed, res.exit_code, len(res.output_tail)) == (True, 0, 2500)
    assert res.output_tail.endswith("END") and box.seen.startswith(b"x = 2\n") and box.removed
    image, cmd, kw = box.calls[0]
    assert image == "shpa-python:3.12" and cmd[:3] == ["python", "-m", "pytest"]
    assert kw["network_mode"] == "none" and kw["read_only"] is True and kw["tmpfs"] == {"/tmp": ""}
    assert kw["cap_drop"] == ["ALL"] and kw["mem_limit"] == "512m" and kw["pids_limit"] == 256
    assert (repo / "app.py").read_bytes().startswith(b"x = 1") and worktrees(repo) == 1


def test_sandbox_failure_paths_clean_up(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    box = fake_docker(monkeypatch, Mock(side_effect=ReadTimeout("slow")), b"partial")
    res = sandbox.run_sandbox(repo, DIFF, S)
    assert (res.passed, res.exit_code, box.killed, box.removed) == (False, 124, True, True)
    assert res.output_tail.startswith("partial") and "killed after 5s" in res.output_tail
    monkeypatch.setattr(sandbox.docker, "from_env", Mock(side_effect=DockerException("pipe not found")))
    res = sandbox.run_sandbox(repo, DIFF, S)
    assert (res.exit_code, res.output_tail) == (-1, "docker unavailable: pipe not found")
    box = fake_docker(monkeypatch, lambda: {"StatusCode": 0})
    run = sandbox.subprocess.run
    monkeypatch.setattr(sandbox.subprocess, "run", Mock(side_effect=AssertionError("git must not run")))
    res = sandbox.run_sandbox(repo, DIFF.replace("app.py", ".env"), S)
    assert res.exit_code == -1 and "diff rejected" in res.output_tail
    monkeypatch.setattr(sandbox.subprocess, "run", run)
    res = sandbox.run_sandbox(repo, DIFF.replace("-x = 1", "-x = 9"), S)
    assert res.exit_code == -1 and "git apply failed" in res.output_tail
    assert box.calls == [] and worktrees(repo) == 1


def test_mcp_tools_envelopes_and_validation(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "RepoIndex", partial(RepoIndex, index_dir=tmp_path / "idx"))
    out = asyncio.run(mcp_server.search_ast(str(repo), "add numbers", 3))
    assert out["ok"] and out["data"]["chunks"][0]["symbol"] == "add"
    assert "<untrusted_data" in out["data"]["context"] and (tmp_path / "idx").is_dir()
    out = asyncio.run(mcp_server.validate_diff(str(repo), DIFF.replace("app.py", "CLAUDE.md")))
    assert out["ok"] and out["data"]["valid"] is False and out["data"]["violations"]
    monkeypatch.setattr(sandbox, "run_sandbox", Mock(side_effect=RuntimeError("boom")))
    out = asyncio.run(mcp_server.run_sandbox(str(repo), DIFF))
    assert out == {"ok": False, "data": None, "error": "RuntimeError: boom"}
    out = asyncio.run(mcp_server.validate_diff(str(tmp_path), DIFF))
    assert not out["ok"] and out["error"].startswith("ValueError: not a git repository")
    tools = asyncio.run(mcp_server.mcp.list_tools())
    assert sorted(t.name for t in tools) == ["run_sandbox", "search_ast", "validate_diff"]
    with pytest.raises(ToolError) as err:
        asyncio.run(mcp_server.mcp.call_tool("search_ast", {"repo_path": ".", "query": "", "top_k": 0}))
    assert "validation error" in str(err.value) and "Traceback" not in str(err.value)
