"""Offline fakes shared by tests/test_graph.py and tests/evals: scripted LLM, fake sandbox, git repo."""

import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

from self_healing_pr_agent import _compat  # noqa: F401 - stand-ins before langgraph imports
from langchain_core.language_models import BaseChatModel
from langchain_core.outputs import ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.types import Command
from pydantic import Field

from self_healing_pr_agent import graph_schemas as gs
from self_healing_pr_agent import mcp_server
from self_healing_pr_agent.graph import build_graph
from self_healing_pr_agent.rag import RepoIndex
from self_healing_pr_agent.sandbox import SandboxResult

APP = b"x = 1\n\ndef add(a, b):\n    return a + b\n"
FAIL_LOG = "E" * 3000 + "\nFAILED test_app.py::test_x - assert 5 == 2"


def diff(new_x: str, path: str = "app.py") -> str:
    return (f"--- a/{path}\n+++ b/{path}\n@@ -1,4 +1,4 @@\n-x = 1\n+x = {new_x}\n \n"
            " def add(a, b):\n     return a + b\n")


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout


def make_repo(root: Path) -> Path:
    root.mkdir(parents=True)
    git(root, "init", "-q")
    git(root, "config", "core.autocrlf", "false")
    (root / "app.py").write_bytes(APP)
    (root / "pyproject.toml").write_bytes(b"")
    git(root, "add", ".")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return root


def script(grades: list[bool], patches: list[str], rewrites: int = 0, diagnoses: int = 0) -> dict[str, list[Any]]:
    return {"ContextGrade": [gs.ContextGrade(relevant=g, reason="scripted") for g in grades],
            "RewrittenQuery": [gs.RewrittenQuery(query=f"def add {i}") for i in range(rewrites)],
            "PatchProposal": [gs.PatchProposal(diff=d, rationale="scripted") for d in patches],
            "Diagnosis": [gs.Diagnosis(root_cause="wrong value", fix_hint="use 2") for _ in range(diagnoses)]}


class ScriptedChat(BaseChatModel):
    """Fake chat model: answers each structured-output schema from a FIFO script; records prompts."""

    temperature: float = 0.7  # deliberately not 0.0: the graph must pin it
    script: dict[str, list[Any]] = Field(default_factory=dict)
    calls: list[tuple[str, float, str]] = Field(default_factory=list)  # (schema, temperature, prompt)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(self, *args: Any, **kwargs: Any) -> ChatResult:
        raise NotImplementedError("the graph must only use structured output")

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable[Any, Any]:  # type: ignore[override]
        def run(value: Any) -> Any:
            prompt = "\n".join(str(m.content) for m in self._convert_input(value).to_messages())
            self.calls.append((schema.__name__, self.temperature, prompt))
            if not (queue := self.script.get(schema.__name__)):
                raise AssertionError(f"unscripted {schema.__name__} call")
            return queue.pop(0)

        return RunnableLambda(run)

    def prompts(self, schema: str) -> list[str]:
        return [p for name, _, p in self.calls if name == schema]


@dataclass
class Harness:
    repo: Path
    model: ScriptedChat
    app: Any
    sandboxed: list[str] = field(default_factory=list)
    config: dict[str, Any] = field(default_factory=lambda: {"configurable": {"thread_id": "t1"}})

    async def start(self, issue: str = "add: x must be 2") -> dict[str, Any]:
        return await self.app.ainvoke({"repo_path": str(self.repo), "issue": issue}, self.config)

    async def resume(self, answer: str) -> dict[str, Any]:
        return await self.app.ainvoke(Command(resume=answer), self.config)

    async def paused(self) -> bool:
        return (await self.app.aget_state(self.config)).next == ("hitl_approval",)

    def app_source(self) -> bytes:
        return (self.repo / "app.py").read_bytes()


@contextmanager
def harness(tmp: Path, plan: dict[str, list[Any]], test_results: list[bool]) -> Iterator[Harness]:
    results, model = list(test_results), ScriptedChat(script=plan)
    h = Harness(make_repo(tmp / "repo"), model, build_graph(model))

    def fake_run(repo_root: Any, patch_text: str, settings: Any = None) -> SandboxResult:
        h.sandboxed.append(patch_text)
        ok = results.pop(0)
        return SandboxResult(passed=ok, exit_code=0 if ok else 1,
                             output_tail="1 passed" if ok else FAIL_LOG, duration_s=0.1)

    with patch("self_healing_pr_agent.sandbox.run_sandbox", fake_run), \
            patch.object(mcp_server, "RepoIndex", partial(RepoIndex, index_dir=tmp / "idx")):
        yield h
