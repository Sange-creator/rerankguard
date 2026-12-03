"""Paired query bootstrap with equal weight per held-out domain."""

from collections.abc import Mapping

import numpy as np


def paired_interval(
    differences: Mapping[str, Mapping[str, float]],
    *,
    repeats: int = 5000,
    seed: int = 20261202,
) -> tuple[float, float, float]:
    """Resample already paired differences within each domain, holding actions fixed."""
    if not differences or repeats < 1:
        raise ValueError("need nonempty domains and positive replicate count")
    rng = np.random.default_rng(seed)
    samples = np.zeros(repeats)
    estimates = []
    for domain in sorted(differences):
        rows = differences[domain]
        values = np.asarray([rows[qid] for qid in sorted(rows)], dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("each domain needs finite paired query differences")
        estimates.append(values.mean())
        for start in range(0, repeats, 128):
            length = min(128, repeats - start)
            draw = rng.integers(len(values), size=(length, len(values)))
            samples[start : start + length] += values[draw].mean(axis=1)
    low, high = np.quantile(samples / len(differences), (0.025, 0.975))
    return float(np.mean(estimates)), float(low), float(high)
