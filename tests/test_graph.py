"""Offline LangGraph tests: scripted LLM, in-process MCP tools, fake sandbox, real temp git repo."""

import shutil
from pathlib import Path

import pytest

from tests.fakes import APP, FAIL_LOG, ScriptedChat, diff, harness, make_repo, script

from langchain_core.language_models.fake_chat_models import FakeListChatModel

from self_healing_pr_agent import cli, llm
from self_healing_pr_agent.graph import build_graph, pin_temperature
from self_healing_pr_agent.graph_tools import _envelope, mcp_tools

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")


async def test_query_rewrite_loop_is_bounded(tmp_path: Path) -> None:
    plan = script(grades=[False, False, False], rewrites=2, patches=[diff("2")])
    with harness(tmp_path, plan, [True]) as h:
        state = await h.start()
        assert await h.paused()
        assert state["query_rewrites"] == 2  # exactly max_query_rewrites, then patch anyway
        assert len(h.model.prompts("ContextGrade")) == 3 and len(h.model.prompts("RewrittenQuery")) == 2
        assert {temp for _, temp, _ in h.model.calls} == {0.0}  # 0.7 fake pinned to 0.0
        assert all('<untrusted_data source="issue">' in p for p in h.model.prompts("ContextGrade"))


async def test_failed_tests_self_heal_with_capped_log_tail(tmp_path: Path) -> None:
    plan = script(grades=[True], patches=[diff("5"), diff("2")], diagnoses=1)
    with harness(tmp_path, plan, [False, True]) as h:
        state = await h.start()
        assert await h.paused() and state["attempt_count"] == 2 and state["test_passed"]
        assert h.sandboxed == [diff("5"), diff("2")]
        (diagnose,) = h.model.prompts("Diagnosis")
        assert FAIL_LOG[-2500:] in diagnose and FAIL_LOG[-2501:] not in diagnose
        retry = h.model.prompts("PatchProposal")[1]
        assert "previous patch failed" in retry and "wrong value" in retry


async def test_escalates_after_max_attempts(tmp_path: Path) -> None:
    plan = script(grades=[True], patches=[diff("5"), diff("6"), diff("7")], diagnoses=2)
    with harness(tmp_path, plan, [False, False, False]) as h:
        state = await h.start()
        assert not await h.paused()
        assert state["decision"] == "escalated" and state["attempt_count"] == 3
        assert len(h.sandboxed) == 3 and h.app_source() == APP


async def test_protected_file_patch_never_reaches_sandbox(tmp_path: Path) -> None:
    plan = script(grades=[True], patches=[diff("2", ".env"), diff("2")], diagnoses=1)
    with harness(tmp_path, plan, [True]) as h:
        state = await h.start()
        assert await h.paused() and h.sandboxed == [diff("2")]
        assert any("diff rejected" in line for line in state["logs"])


async def test_hitl_pauses_then_approve_applies(tmp_path: Path) -> None:
    with harness(tmp_path, script(grades=[True], patches=[diff("2")]), [True]) as h:
        await h.start()
        snap = await h.app.aget_state(h.config)
        assert snap.next == ("hitl_approval",) and snap.values["diff"] == diff("2")
        assert h.app_source() == APP  # nothing touches the repo before approval
        state = await h.resume("y")
        assert state["decision"] == "approved" and state["result"] == "patch applied"
        assert h.app_source().startswith(b"x = 2\n") and not await h.paused()


async def test_hitl_feedback_regenerates_then_reject_keeps_repo(tmp_path: Path) -> None:
    plan = script(grades=[True], patches=[diff("2"), diff("3")])
    with harness(tmp_path, plan, [True, True]) as h:
        await h.start()
        state = await h.resume("use 3 instead")
        assert await h.paused() and state["diff"] == diff("3") and state["attempt_count"] == 1
        regen = h.model.prompts("PatchProposal")[1]
        assert '<untrusted_data source="reviewer_feedback">\nuse 3 instead' in regen
        state = await h.resume("n")
        assert state["decision"] == "rejected" and h.app_source() == APP


async def test_cli_review_shows_diff_and_applies_on_y(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                      capsys: pytest.CaptureFixture[str]) -> None:
    with harness(tmp_path, script(grades=[True], patches=[diff("2")]), [True]) as h:
        monkeypatch.setattr(llm, "default_models", lambda: (h.model, h.model))
        code = await cli.review(str(h.repo), "add: x must be 2", offline=True, ask=lambda _: "y")
    assert code == 0 and h.app_source().startswith(b"x = 2\n")
    assert "+x = 2" in capsys.readouterr().out


def test_install_skill_refuses_to_clobber_edits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    dest = tmp_path / ".claude" / "skills" / "self-heal-pr" / "SKILL.md"
    assert cli.main(["install-skill"]) == 0 and dest.read_bytes() == cli.SKILL_SRC.read_bytes()
    dest.write_text("local edits")
    assert cli.main(["install-skill"]) == 1 and dest.read_text() == "local edits"
    assert cli.main(["install-skill", "--force"]) == 0


def test_models_without_temperature_are_refused() -> None:
    assert pin_temperature(ScriptedChat()).temperature == 0.0
    with pytest.raises(TypeError, match="temperature"):
        build_graph(FakeListChatModel(responses=["x"]))


def test_envelope_normalises_mcp_results() -> None:
    ok = {"ok": True, "data": {"valid": True}, "error": None}
    assert _envelope('{"ok": true, "data": {"valid": true}, "error": null}') == ok
    assert _envelope([{"type": "text", "text": '{"ok": true, "data": {"valid": true}}'}]) == ok
    assert _envelope("Traceback ...")["ok"] is False


async def test_mcp_stdio_transport_round_trip(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "repo")
    tools = await mcp_tools()  # real MultiServerMCPClient -> `python -m ...mcp_server` subprocess
    assert tools.transport == "mcp-stdio"
    good, bad = await tools.validate_diff(str(repo), diff("2")), await tools.validate_diff(str(repo), diff("2", ".env"))
    assert good == {"ok": True, "data": {"valid": True, "violations": []}, "error": None}
    assert bad["ok"] and not bad["data"]["valid"]
