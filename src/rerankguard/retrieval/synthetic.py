"""Tiny exact cosine scorer for hand-authored vectors only."""

import numpy as np

from rerankguard.schema import Hit, order


def unit(vector: list[float]) -> np.ndarray:
    values = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(values)
    if values.ndim != 1 or not np.isfinite(length) or length == 0:
        raise ValueError("expected a finite nonzero vector")
    return values / length


def search(query: list[float], documents: dict[str, list[float]], k: int) -> tuple[Hit, ...]:
    normalized = unit(query)
    return order({doc: float(normalized @ unit(vec)) for doc, vec in documents.items()})[:k]
