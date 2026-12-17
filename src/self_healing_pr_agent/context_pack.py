"""Rank fusion and the strict token-budget context packer for retrieved chunks."""

from collections import Counter
from collections.abc import Sequence

from .ast_chunker import Chunk
from .config import get_settings
from .security import wrap_untrusted

RRF_K = 60


def estimate_tokens(text: str) -> int:
    """Conservative token estimate (~3 chars/token for code) so the budget is never exceeded."""
    return -(-len(text) // 3)


def rrf(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion of several ranked id lists (ties broken by id)."""
    scores: Counter[int] = Counter()
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] += 1.0 / (k + rank + 1)
    return [item for item, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def pack_context(chunks: Sequence[Chunk], budget: int | None = None) -> str:
    """Greedily pack ranked chunks as untrusted blocks; oversized chunks are skipped, never cut."""
    limit = budget if budget is not None else get_settings().context_token_budget
    blocks: list[str] = []
    used = 0
    for c in chunks:
        block = wrap_untrusted(c.code, source=f"{c.path}:{c.start_line}-{c.end_line} {c.symbol}")
        cost = estimate_tokens(block) + 1  # +1 covers the joining newline
        if used + cost <= limit:
            blocks.append(block)
            used += cost
    return "\n".join(blocks)
