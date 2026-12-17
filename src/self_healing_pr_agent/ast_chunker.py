"""Tree-sitter AST chunker: split Python source into function, class and method chunks."""

import os
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import tree_sitter_python
from tree_sitter import Language, Node, Parser

ChunkKind = Literal["function", "class", "method", "module"]
_DEF_TYPES = frozenset({"function_definition", "class_definition"})
SKIP_DIRS = frozenset({"node_modules", "__pycache__", "venv", "site-packages", "build", "dist"})
MAX_FILE_BYTES = 1_000_000


@dataclass(frozen=True, slots=True)
class Chunk:
    """One retrievable code unit with its location (1-based, inclusive lines)."""

    path: str
    symbol: str
    kind: ChunkKind
    start_line: int
    end_line: int
    code: str


@lru_cache(maxsize=1)
def _parser() -> Parser:
    return Parser(Language(tree_sitter_python.language()))


def _definition(node: Node) -> Node | None:
    """Return the function/class node behind `node`, unwrapping decorators."""
    target = node.child_by_field_name("definition") if node.type == "decorated_definition" else node
    return target if target is not None and target.type in _DEF_TYPES else None


def _text(src: bytes, start: int, end: int) -> str:
    return src[start:end].decode("utf-8", errors="replace").rstrip()


def _walk(node: Node, src: bytes, path: str, scope: list[str], in_class: bool, out: list[Chunk]) -> None:
    for child in node.children:
        target = _definition(child)
        name_node = target.child_by_field_name("name") if target is not None else None
        if target is None or name_node is None or name_node.text is None:
            continue
        symbol = ".".join([*scope, name_node.text.decode("utf-8", errors="replace")])
        start_line = child.start_point[0] + 1
        if target.type == "function_definition":
            kind: ChunkKind = "method" if in_class else "function"
            code = _text(src, child.start_byte, child.end_byte)
            out.append(Chunk(path, symbol, kind, start_line, child.end_point[0] + 1, code))
            continue  # nested functions stay inside their parent's chunk
        body = target.child_by_field_name("body")
        members = [c for c in body.children if _definition(c) is not None] if body else []
        end_byte = members[0].start_byte if members else child.end_byte
        code = _text(src, child.start_byte, end_byte)
        out.append(Chunk(path, symbol, "class", start_line, start_line + code.count("\n"), code))
        if body is not None:
            _walk(body, src, path, [*scope, symbol.rsplit(".", 1)[-1]], True, out)


def iter_python_files(root: Path) -> Iterator[tuple[str, bytes]]:
    """Yield (posix relative path, bytes) for indexable .py files; skips symlinks and vendored/hidden dirs."""
    for dirpath, dirnames, filenames in os.walk(root):  # never descends into symlinked dirs
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")]
        for name in filenames:
            path = Path(dirpath, name)
            if name.endswith(".py") and not path.is_symlink() and path.stat().st_size <= MAX_FILE_BYTES:
                yield path.relative_to(root).as_posix(), path.read_bytes()


def chunk_source(source: bytes | str, path: str) -> list[Chunk]:
    """Chunk Python source by AST definitions; definition-free files become one module chunk."""
    src = source.encode("utf-8") if isinstance(source, str) else source
    tree = _parser().parse(src)
    chunks: list[Chunk] = []
    _walk(tree.root_node, src, path, [], False, chunks)
    if not chunks and src.strip():
        code = _text(src, 0, len(src))
        chunks.append(Chunk(path, "<module>", "module", 1, code.count("\n") + 1, code))
    return chunks
