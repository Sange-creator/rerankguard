from collections.abc import Sequence

from rerankguard.schema import Hit, order, validate_hits


def fuse(sparse: Sequence[Hit], dense: Sequence[Hit], k_rrf: int = 60) -> tuple[Hit, ...]:
    """Combine ranks over the full union; a missing document contributes zero."""
    if type(k_rrf) is not int or k_rrf < 1:
        raise ValueError("RRF constant must be a positive integer")
    scores: dict[str, float] = {}
    for ranking in (sparse, dense):
        validate_hits(ranking)
        for hit in ranking:
            scores[hit.doc_id] = scores.get(hit.doc_id, 0.0) + 1 / (k_rrf + hit.rank)
    return order(scores)
