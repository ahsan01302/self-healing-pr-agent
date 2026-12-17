"""Pure-Python stand-ins for compiled deps blocked by OS policy (e.g. Windows Smart App Control).

LangGraph imports `ormsgpack` (checkpoint serde) and `langgraph_sdk` imports `meteorjson` at module
level, even though this agent uses neither: checkpoints stay in memory through `PickleSerde`, and the
remote LangGraph SDK client is never called. `install()` registers a stand-in only when the real
module fails to import, so machines that can load the real binaries keep using them.
"""

import importlib
import json
import logging
import pickle
import sys
import types
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)
_OPTS = (
    "OPT_NON_STR_KEYS", "OPT_PASSTHROUGH_DATACLASS", "OPT_PASSTHROUGH_DATETIME",
    "OPT_PASSTHROUGH_ENUM", "OPT_PASSTHROUGH_SUBCLASS", "OPT_PASSTHROUGH_TUPLE",
    "OPT_PASSTHROUGH_UUID", "OPT_REPLACE_SURROGATES", "OPT_SERIALIZE_NUMPY",
    "OPT_SERIALIZE_PYDANTIC", "OPT_NAIVE_UTC", "OPT_UTC_Z", "OPT_INDENT_2", "OPT_SORT_KEYS",
)


def _blocked(*_: Any, **__: Any) -> Any:
    raise RuntimeError("msgpack serialization is unavailable here; use PickleSerde")


def _ormsgpack() -> types.ModuleType:
    mod = types.ModuleType("ormsgpack")

    class MsgpackEncodeError(TypeError):
        pass

    class Ext:
        def __init__(self, tag: int, data: bytes) -> None:
            self.tag, self.data = tag, data

    mod.MsgpackEncodeError, mod.MsgpackDecodeError = MsgpackEncodeError, ValueError
    mod.Ext, mod.packb, mod.unpackb = Ext, _blocked, _blocked
    return mod


def _meteorjson() -> types.ModuleType:
    mod = types.ModuleType("meteorjson")

    def dumps(obj: Any, default: Callable[[Any], Any] | None = None, option: int = 0) -> bytes:
        return json.dumps(obj, default=default).encode()

    mod.dumps, mod.loads, mod.JSONDecodeError = dumps, json.loads, json.JSONDecodeError
    return mod


_STANDINS: dict[str, Callable[[], types.ModuleType]] = {
    "ormsgpack": _ormsgpack,
    "meteorjson": _meteorjson,
}


def install() -> list[str]:
    """Register stand-ins for blocked modules; return the names that needed one. Idempotent."""
    installed: list[str] = []
    for name, factory in _STANDINS.items():
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
        except ImportError as exc:
            mod = factory()
            for opt in _OPTS:
                setattr(mod, opt, 0)
            mod.__dict__["__shpa_standin__"] = True
            sys.modules[name] = mod
            installed.append(name)
            log.info("using pure-Python stand-in for %s (%s)", name, exc)
    return installed


class PickleSerde:
    """Checkpoint serializer for the in-process MemorySaver only.

    Checkpoints never leave this process and are never read from disk or the network, so
    pickle never sees foreign bytes here. Do not pair it with a persistent checkpointer.
    """

    def dumps_typed(self, obj: Any) -> tuple[str, bytes]:
        return "pickle", pickle.dumps(obj)

    def loads_typed(self, data: tuple[str, bytes]) -> Any:
        kind, payload = data
        if kind != "pickle":
            raise ValueError(f"unsupported checkpoint encoding: {kind}")
        return pickle.loads(payload)  # noqa: S301 - in-process data only, see class docstring


install()  # importing this module is enough: it must run before any langgraph import
