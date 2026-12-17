"""Per-repo AST hybrid RAG: incremental SQLite/FTS5 index with BM25 + dense rank fusion."""

import hashlib
import os
import sqlite3
from array import array
from collections import Counter
from pathlib import Path

from .ast_chunker import Chunk, chunk_source, iter_python_files
from .config import Settings, get_settings
from .context_pack import pack_context, rrf
from .embeddings import Embedder, HashingEmbedder, tokenize
from .rag_qdrant import QdrantDense, open_qdrant

__all__ = ["RepoIndex", "pack_context", "repo_namespace"]
_SCHEMA = """
CREATE TABLE IF NOT EXISTS files(path TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(id INTEGER PRIMARY KEY, path TEXT NOT NULL, symbol TEXT NOT NULL,
  kind TEXT NOT NULL, start_line INT NOT NULL, end_line INT NOT NULL, code TEXT NOT NULL, vec BLOB);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(terms);
"""
_INSERT = "INSERT INTO chunks(path,symbol,kind,start_line,end_line,code,vec) VALUES(?,?,?,?,?,?,?)"


def repo_namespace(repo_root: str | Path) -> str:
    """Stable per-repo namespace: `repo_<sha256(resolved path)[:12]>`."""
    resolved = os.path.normcase(str(Path(repo_root).resolve()))
    return "repo_" + hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:12]


class RepoIndex:
    """Incremental AST index for one repository, isolated in its own SQLite file."""

    def __init__(self, repo_root: str | Path, *, index_dir: str | Path | None = None,
                 embedder: Embedder | None = None, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.root = Path(repo_root).resolve(strict=True)
        self.namespace = repo_namespace(self.root)
        directory = Path(index_dir or self.settings.rag_index_dir).expanduser()
        directory.mkdir(parents=True, exist_ok=True)
        self.db_path = directory / f"{self.namespace}.sqlite"
        self.embedder = embedder or HashingEmbedder()
        self.db = sqlite3.connect(self.db_path)
        self.db.executescript(_SCHEMA)
        self.dense: QdrantDense | None = None
        if self.settings.rag_backend == "qdrant":
            self.dense = open_qdrant(self.namespace, self.embedder.dim, self.settings.qdrant_url)

    def _drop(self, rel: str) -> None:
        ids = [row[0] for row in self.db.execute("SELECT id FROM chunks WHERE path=?", (rel,))]
        self.db.executemany("DELETE FROM chunks_fts WHERE rowid=?", [(i,) for i in ids])
        self.db.execute("DELETE FROM chunks WHERE path=?", (rel,))
        self.db.execute("DELETE FROM files WHERE path=?", (rel,))
        if self.dense is not None:
            self.dense.delete(ids)

    def _add(self, rel: str, data: bytes, digest: str) -> None:
        chunks = chunk_source(data, rel)
        texts = [f"{c.symbol}\n{c.code}" for c in chunks]
        vectors = self.embedder.embed(texts) if chunks else []
        ids: list[int] = []
        for c, text, vec in zip(chunks, texts, vectors, strict=True):
            row = (c.path, c.symbol, c.kind, c.start_line, c.end_line, c.code, array("f", vec).tobytes())
            ids.append(int(self.db.execute(_INSERT, row).lastrowid or 0))
            self.db.execute("INSERT INTO chunks_fts(rowid,terms) VALUES(?,?)", (ids[-1], " ".join(tokenize(text))))
        self.db.execute("INSERT INTO files(path,sha256) VALUES(?,?)", (rel, digest))
        if self.dense is not None:
            self.dense.upsert(ids, vectors)

    def index(self) -> dict[str, int]:
        """Re-index only new/modified files and prune deleted ones; returns per-status counts."""
        old: dict[str, str] = dict(self.db.execute("SELECT path, sha256 FROM files").fetchall())
        stats = Counter({"added": 0, "updated": 0, "removed": 0, "unchanged": 0})
        with self.db:
            for rel, data in iter_python_files(self.root):
                digest, previous = hashlib.sha256(data).hexdigest(), old.pop(rel, None)
                if previous == digest:
                    stats["unchanged"] += 1
                    continue
                stats["added" if previous is None else "updated"] += 1
                self._drop(rel)
                self._add(rel, data, digest)
            for rel in old:
                self._drop(rel)
                stats["removed"] += 1
        return dict(stats)

    def _sparse(self, query: str, limit: int) -> list[int]:
        terms = sorted(set(tokenize(query)))  # identifiers only, so FTS5 syntax can't be injected
        if not terms:
            return []
        sql = "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?"
        return [row[0] for row in self.db.execute(sql, (" OR ".join(f'"{t}"' for t in terms), limit))]

    def _dense_ids(self, vector: list[float], limit: int) -> list[int]:
        if not any(vector):
            return []
        if self.dense is not None:
            return self.dense.search(vector, limit)
        rows = self.db.execute("SELECT id, vec FROM chunks").fetchall()
        scored = [(sum(a * b for a, b in zip(vector, array("f", blob))), cid) for cid, blob in rows]
        return [cid for score, cid in sorted(scored, key=lambda s: (-s[0], s[1]))[:limit] if score > 0]

    def search(self, query: str, top_k: int | None = None) -> list[Chunk]:
        """Hybrid retrieval: BM25 (FTS5) and cosine rankings fused with RRF."""
        k = top_k or self.settings.rag_top_k
        dense = self._dense_ids(self.embedder.embed([query])[0], k * 4)
        fused = rrf([self._sparse(query, k * 4), dense])[:k]
        sql = "SELECT path,symbol,kind,start_line,end_line,code FROM chunks WHERE id=?"
        return [Chunk(*self.db.execute(sql, (i,)).fetchone()) for i in fused]

    def close(self) -> None:
        self.db.close()
