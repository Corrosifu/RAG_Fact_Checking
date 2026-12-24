"""Score each recorded evidence window against its claim with a cross-encoder reranker.

The scores are stored on the window (``"rerank"``) so that ``selective.filter_record`` can keep
only the best-scored windows without calling any model again.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"


def add_rerank_scores(
    records: Sequence[dict[str, Any]],
    score: Callable[[list[tuple[str, str]]], Sequence[float]],
    batch_size: int = 64,
) -> list[dict[str, Any]]:
    """Copies of the records whose windows carry a ``rerank`` score (higher = more relevant).

    The same (claim, window text) pair is scored once, however many records share it.
    """
    pairs = sorted({(r["claim"], w["text"]) for r in records for w in r["windows"]})
    scores: dict[tuple[str, str], float] = {}
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i : i + batch_size]
        for pair, s in zip(chunk, score(chunk), strict=True):
            scores[pair] = round(float(s), 6)
    return [
        {
            **r,
            "windows": [{**w, "rerank": scores[(r["claim"], w["text"])]} for w in r["windows"]],
        }
        for r in records
    ]


def load_cross_encoder(name: str = DEFAULT_RERANKER) -> Callable[[list[tuple[str, str]]], Any]:
    """A scoring function backed by a sentence-transformers CrossEncoder (imported lazily)."""
    from sentence_transformers import CrossEncoder  # pragma: no cover - needs model

    model = CrossEncoder(name)  # pragma: no cover
    return lambda pairs: model.predict(pairs, show_progress_bar=False)  # pragma: no cover
