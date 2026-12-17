"""LangGraph self-healing loop: retrieve -> grade -> patch -> validate/test -> heal -> HITL -> apply."""

from typing import Any

from self_healing_pr_agent import _compat  # first: installs stand-ins before langgraph loads
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from self_healing_pr_agent import graph_schemas as gs
from self_healing_pr_agent.config import Settings, get_settings
from self_healing_pr_agent.graph_tools import Toolset, apply_to_repo, in_process_tools

S = gs.AgentState
NODES = ("ingest_issue", "retrieve_ast_context", "grade_context", "rewrite_query", "generate_patch",
         "validate_and_test", "diagnose_failure", "escalate_to_human", "hitl_approval", "apply_patch")


def pin_temperature(model: BaseChatModel, temperature: float = 0.0) -> BaseChatModel:
    """Copy of `model` at the given temperature; refuse models we cannot pin."""
    if "temperature" not in type(model).model_fields:
        raise TypeError(f"{type(model).__name__} has no temperature field to pin to {temperature}")
    return model.model_copy(update={"temperature": temperature})


class Nodes:
    def __init__(self, fast: BaseChatModel, strong: BaseChatModel, tools: Toolset, s: Settings) -> None:
        self.fast = pin_temperature(fast, s.temperature_fast)
        self.strong = pin_temperature(strong, s.temperature_strong)
        self.tools, self.s = tools, s

    def _failed(self, out: str) -> dict[str, Any]:
        return {"test_passed": False, "exit_code": -1, "output_tail": out[-self.s.test_output_tail_chars:],
                "logs": [out[:200]]}

    async def ingest_issue(self, st: S) -> dict[str, Any]:
        issue = (st.get("issue") or "").strip()
        return {"issue": issue, "query": issue[:500] or "failing test", "query_rewrites": 0,
                "attempt_count": 0, "feedback": "", "diagnosis": "",
                "logs": [f"ingest: repo={st['repo_path']} tools={self.tools.transport}"]}

    async def retrieve_ast_context(self, st: S) -> dict[str, Any]:
        env = await self.tools.search_ast(st["repo_path"], st["query"])
        ctx = env["data"]["context"] if env["ok"] else ""
        note = f"{len(env['data']['chunks'])} chunks" if env["ok"] else f"error: {env['error']}"
        return {"context": ctx, "logs": [f"retrieve[{st['query'][:60]!r}]: {note}"]}

    async def grade_context(self, st: S) -> dict[str, Any]:
        if not st.get("context"):
            return {"context_ok": False, "logs": ["grade: no context"]}
        grade = await self.fast.with_structured_output(gs.ContextGrade).ainvoke(gs.grade_prompt(st))
        return {"context_ok": grade.relevant, "logs": [f"grade: relevant={grade.relevant}"]}

    async def rewrite_query(self, st: S) -> dict[str, Any]:
        new = await self.fast.with_structured_output(gs.RewrittenQuery).ainvoke(gs.rewrite_prompt(st))
        n = st.get("query_rewrites", 0) + 1
        return {"query": new.query, "query_rewrites": n, "logs": [f"rewrite #{n}: {new.query[:60]!r}"]}

    async def generate_patch(self, st: S) -> dict[str, Any]:
        patch = await self.strong.with_structured_output(gs.PatchProposal).ainvoke(gs.patch_prompt(st))
        n = st.get("attempt_count", 0) + 1
        return {"diff": patch.diff, "rationale": patch.rationale, "attempt_count": n,
                "logs": [f"generate: attempt {n}"]}

    async def validate_and_test(self, st: S) -> dict[str, Any]:
        env = await self.tools.validate_diff(st["repo_path"], st["diff"])
        if env["ok"] and not env["data"]["valid"]:
            return self._failed("diff rejected: " + "; ".join(env["data"]["violations"]))
        if env["ok"]:
            env = await self.tools.run_sandbox(st["repo_path"], st["diff"])
        if not env["ok"]:
            return self._failed(f"tool error: {env['error']}")
        r = env["data"]
        return {"test_passed": bool(r["passed"]), "exit_code": r["exit_code"],
                "output_tail": str(r["output_tail"])[-self.s.test_output_tail_chars:],
                "logs": [f"test: passed={r['passed']} exit={r['exit_code']}"]}

    async def diagnose_failure(self, st: S) -> dict[str, Any]:
        d = await self.strong.with_structured_output(gs.Diagnosis).ainvoke(gs.diagnose_prompt(st))
        return {"diagnosis": f"{d.root_cause}\nNext: {d.fix_hint}", "logs": ["diagnose: done"]}

    async def escalate_to_human(self, st: S) -> dict[str, Any]:
        msg = f"escalated after {st.get('attempt_count', 0)} failed attempts"
        return {"decision": "escalated", "result": msg, "logs": [msg]}

    async def hitl_approval(self, st: S) -> dict[str, Any]:
        answer = str(interrupt(gs.hitl_payload(st)) or "").strip()
        if answer.lower() in ("y", "yes"):
            return {"decision": "approved", "logs": ["hitl: approved"]}
        if answer.lower() in ("", "n", "no"):
            return {"decision": "rejected", "result": "patch rejected", "logs": ["hitl: rejected"]}
        return {"decision": "feedback", "feedback": answer, "attempt_count": 0, "diagnosis": "",
                "logs": ["hitl: feedback received"]}

    async def apply_patch(self, st: S) -> dict[str, Any]:
        return {"result": (r := apply_to_repo(st["repo_path"], st["diff"])), "logs": [f"apply: {r[:80]}"]}


def build_graph(fast: BaseChatModel, strong: BaseChatModel | None = None, tools: Toolset | None = None,
                settings: Settings | None = None, checkpointer: Any = None) -> Any:
    """Compile the workflow; it pauses before `hitl_approval` until resumed with Command(resume=...)."""
    s = settings or get_settings()
    n = Nodes(fast, strong or fast, tools or in_process_tools(), s)
    g = StateGraph(gs.AgentState)
    for name in NODES:
        g.add_node(name, getattr(n, name))
    for a, b in ((START, "ingest_issue"), ("ingest_issue", "retrieve_ast_context"), ("retrieve_ast_context", "grade_context"),
                 ("rewrite_query", "retrieve_ast_context"), ("generate_patch", "validate_and_test"),
                 ("diagnose_failure", "generate_patch"), ("escalate_to_human", END), ("apply_patch", END)):
        g.add_edge(a, b)
    g.add_conditional_edges("grade_context", lambda st: "generate_patch" if st.get("context_ok")
                            or st.get("query_rewrites", 0) >= s.max_query_rewrites else "rewrite_query")
    g.add_conditional_edges("validate_and_test", lambda st: "hitl_approval" if st.get("test_passed") else
                            "diagnose_failure" if st["attempt_count"] < s.max_attempts else "escalate_to_human")
    g.add_conditional_edges("hitl_approval", lambda st: {"approved": "apply_patch",
                            "feedback": "generate_patch"}.get(st.get("decision", ""), END))
    saver = checkpointer or MemorySaver(serde=_compat.PickleSerde())
    return g.compile(checkpointer=saver, interrupt_before=["hitl_approval"])
