"""Minimal Anthropic Messages API chat model over raw HTTP (httpx).

The official `anthropic` SDK pulls in `jiter`, a compiled module some OS policies block, so this
adapter talks to the REST API directly. Structured output uses `output_config.format` with a JSON
schema (forced tool choice is rejected by current models), then validates with Pydantic.
"""

import json
import os
from typing import Any

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from pydantic import BaseModel, ConfigDict

from self_healing_pr_agent.config import Settings, get_settings

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
_ROLES = {"human": "user", "ai": "assistant"}


class AnthropicChat(BaseChatModel):
    """Anthropic chat model. `temperature` is the requested sampling temperature.

    Current Claude models reject sampling parameters with HTTP 400 and sample deterministically
    enough for structured output, so `temperature` is sent only when `send_temperature` is True.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)
    model: str
    temperature: float = 0.0
    send_temperature: bool = False
    max_tokens: int = 16000
    effort: str | None = None
    timeout_s: float = 600.0

    @property
    def _fallbacks(self) -> bool:
        return "haiku" not in self.model

    @property
    def _llm_type(self) -> str:
        return "anthropic-http"

    def _payload(self, messages: list[BaseMessage], schema: dict[str, Any] | None) -> dict[str, Any]:
        system = "\n\n".join(str(m.content) for m in messages if m.type == "system")
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": _ROLES.get(m.type, "user"), "content": str(m.content)}
                for m in messages if m.type != "system"
            ],
        }
        if system:
            body["system"] = system
        if self._fallbacks:  # server-side refusal fallback (not offered on Haiku)
            body["fallbacks"] = "default"
        if self.send_temperature:
            body["temperature"] = self.temperature
        output_config: dict[str, Any] = {"effort": self.effort} if self.effort else {}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        if output_config:
            body["output_config"] = output_config
        return body

    def _headers(self) -> dict[str, str]:
        headers = {"anthropic-version": API_VERSION, "content-type": "application/json"}
        if self._fallbacks:
            headers["anthropic-beta"] = FALLBACK_BETA
        if key := os.environ.get("ANTHROPIC_API_KEY"):
            headers["x-api-key"] = key
        elif token := os.environ.get("ANTHROPIC_AUTH_TOKEN"):
            headers["authorization"] = f"Bearer {token}"
        else:
            raise RuntimeError("set ANTHROPIC_API_KEY (or ANTHROPIC_AUTH_TOKEN) to call Claude")
        return headers

    def _call(self, messages: list[BaseMessage], schema: dict[str, Any] | None = None) -> str:
        resp = httpx.post(API_URL, headers=self._headers(), json=self._payload(messages, schema),
                          timeout=self.timeout_s)
        if resp.status_code != 200:
            raise RuntimeError(f"Anthropic API {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        if data.get("stop_reason") in ("refusal", "max_tokens"):
            raise RuntimeError(f"model stopped early: {data.get('stop_reason')}")
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")

    def _generate(self, messages: list[BaseMessage], stop: list[str] | None = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        text = self._call(messages)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def with_structured_output(  # type: ignore[override]
        self, schema: type[BaseModel], **kwargs: Any
    ) -> Runnable[Any, BaseModel]:
        json_schema = schema.model_json_schema()

        def run(value: Any) -> BaseModel:
            messages = self._convert_input(value).to_messages()
            return schema.model_validate(json.loads(self._call(messages, json_schema)))

        return RunnableLambda(run)


def default_models(settings: Settings | None = None) -> tuple[AnthropicChat, AnthropicChat]:
    """(fast, strong) models from settings, both pinned to temperature 0.0."""
    s = settings or get_settings()
    fast = AnthropicChat(model=s.fast_model, temperature=s.temperature_fast, effort="low")
    strong = AnthropicChat(model=s.strong_model, temperature=s.temperature_strong, effort="high")
    return fast, strong
