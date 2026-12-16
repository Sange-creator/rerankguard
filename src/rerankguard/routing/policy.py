"""Train routers on development labels and score feature-only inputs."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING

import numpy as np

from rerankguard.routing.features import NAMES

if TYPE_CHECKING:
    from sklearn.pipeline import Pipeline

BETA, EPSILON, SEED = 0.10, 0.01, 42
BUDGETS = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
RANDOM_SEEDS = tuple(range(42, 52))


@dataclass(frozen=True)
class Label:
    baseline: float
    reranked: float
    delta: float

    @property
    def harm(self) -> bool:
        return self.delta < -EPSILON


def matrix(rows: dict[str, dict[str, float]]) -> np.ndarray:
    if not rows or any(row.keys() != set(NAMES) for row in rows.values()):
        raise ValueError("invalid feature schema")
    values = np.array([[row[name] for name in NAMES] for row in rows.values()], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("nonfinite feature")
    return values


@dataclass
class Router:
    gain: Pipeline
    harm: Pipeline | float

    def predict(self, features: dict[str, dict[str, float]]) -> tuple[dict, dict]:
        from sklearn.pipeline import Pipeline

        x = matrix(features)
        gain = self.gain.predict(x).clip(-1, 1)
        risk = (
            self.harm.predict_proba(x)[:, 1]
            if isinstance(self.harm, Pipeline)
            else np.full(len(x), self.harm)
        )
        return dict(zip(features, gain.tolist(), strict=True)), dict(
            zip(features, risk.tolist(), strict=True)
        )

    def weights(self) -> dict:
        from sklearn.pipeline import Pipeline

        def details(model):
            scale = model.named_steps["scale"]
            reg = model.named_steps["model"]
            return {
                "mean": dict(zip(NAMES, scale.mean_.tolist(), strict=True)),
                "scale": dict(zip(NAMES, scale.scale_.tolist(), strict=True)),
                "coefficient": dict(zip(NAMES, reg.coef_.ravel().tolist(), strict=True)),
                "intercept": float(np.asarray(reg.intercept_).item()),
            }

        return {
            "gain": details(self.gain),
            "harm": details(self.harm)
            if isinstance(self.harm, Pipeline)
            else {"smoothed_constant": self.harm},
        }


def fit(
    features: dict, labels: dict[str, Label], *, split: str, sample_weight: dict | None = None
) -> Router:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if split != "train" or features.keys() != labels.keys():
        raise ValueError("training requires exactly the development train feature and label IDs")
    x = matrix(features)
    y = [labels[qid].delta for qid in features]
    risks = [labels[qid].harm for qid in features]
    fit_params = {}
    if sample_weight is not None:
        if sample_weight.keys() != features.keys() or any(
            not isfinite(weight) or weight <= 0 for weight in sample_weight.values()
        ):
            raise ValueError("invalid training sample weights")
        weights = [sample_weight[qid] for qid in features]
        fit_params = {"scale__sample_weight": weights, "model__sample_weight": weights}
    gain = Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=1.0))]).fit(
        x, y, **fit_params
    )
    if all(risks) or not any(risks):
        harm = (sum(risks) + 1) / (len(risks) + 2)
    else:
        harm = Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)),
            ]
        ).fit(x, risks, **fit_params)
    return Router(gain, harm)


def policy_scores(
    features: dict, gain: dict, risk: dict, beta: float = BETA, *, dataset: str = "scifact"
) -> dict:
    if features.keys() != gain.keys() or gain.keys() != risk.keys():
        raise ValueError("policy score query ID mismatch")
    scores = {
        "gain_only": gain,
        "harm_aware": {qid: gain[qid] - beta * risk[qid] for qid in gain},
        "disagreement": {qid: 1 - row["top10_jaccard"] for qid, row in features.items()},
        "low_confidence": {qid: -row["dense_margin"] for qid, row in features.items()},
    }
    for seed in RANDOM_SEEDS:
        scores[f"random_{seed}"] = {
            qid: int.from_bytes(sha256(f"{seed}:{dataset}:{qid}".encode()).digest()[:8], "big")
            / 2**64
            for qid in features
        }
    return scores


def exact_selection(scores: dict[str, float], budget: float) -> set[str]:
    if not 0 <= budget <= 1 or any(not isfinite(score) for score in scores.values()):
        raise ValueError("invalid budget or scores")
    count = int(Decimal(str(budget)) * len(scores))
    return set(sorted(scores, key=lambda qid: (-scores[qid], qid))[:count])


def calibrate(scores: dict[str, float], budget: float, *, split: str) -> dict:
    if split != "validation":
        raise ValueError("streaming calibration requires source validation")
    selection = exact_selection(scores, budget)
    if budget == 1:
        return {"rule": "always"}
    if not selection:
        return {"rule": "never"}
    return {"rule": "gte", "threshold": min(scores[qid] for qid in selection)}


def streaming_selection(scores: dict[str, float], rule: dict) -> set[str]:
    if rule["rule"] == "always":
        return set(scores)
    if rule["rule"] == "never":
        return set()
    if rule["rule"] != "gte":
        raise ValueError("unknown streaming rule")
    return {qid for qid, score in scores.items() if score >= rule["threshold"]}
