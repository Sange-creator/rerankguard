from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float
    rank: int


@dataclass(frozen=True)
class RankedList:
    query_id: str
    method: str
    hits: tuple[Hit, ...]


def validate_hits(hits: Sequence[Hit]) -> None:
    seen = set()
    previous = None
    for rank, hit in enumerate(hits, 1):
        if not isinstance(hit.doc_id, str) or not hit.doc_id.strip() or hit.doc_id in seen:
            raise ValueError(f"invalid or duplicate document ID: {hit.doc_id!r}")
        if type(hit.rank) is not int or hit.rank != rank or not isfinite(hit.score):
            raise ValueError("expected consecutive ranks and finite scores")
        if previous is not None and (-hit.score, hit.doc_id) < previous:
            raise ValueError("hits must be ordered by descending score and then document ID")
        previous = (-hit.score, hit.doc_id)
        seen.add(hit.doc_id)


def order(scores: dict[str, float]) -> tuple[Hit, ...]:
    pairs = sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
    hits = tuple(Hit(doc, float(score), rank) for rank, (doc, score) in enumerate(pairs, 1))
    validate_hits(hits)
    return hits
