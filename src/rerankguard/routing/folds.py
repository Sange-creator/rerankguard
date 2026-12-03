"""Equal-domain fitting and source-only threshold helpers for M5 folds."""

from math import fsum, isfinite

from rerankguard.routing.policy import fit

DOMAINS = ("fiqa", "nfcorpus", "scifact")
FOLDS = {target: tuple(domain for domain in DOMAINS if domain != target) for target in DOMAINS}


def source_inputs(target: str, inputs: dict, role: str) -> dict:
    if role not in ("train", "validation") or target not in FOLDS:
        raise ValueError("only source train and validation inputs are allowed")
    expected = set(FOLDS[target])
    if inputs.keys() != expected or any(
        row["dataset"] != dataset or row["split"] != role for dataset, row in inputs.items()
    ):
        raise ValueError("found target, missing source, or wrong split")
    return inputs


def fit_sources(target: str, source_rows: dict):
    """Fit only source train data. Namespaced IDs keep unrelated domains disjoint."""
    source_inputs(target, source_rows, "train")
    features, labels, weights = {}, {}, {}
    total = sum(len(row["features"]) for row in source_rows.values())
    for dataset in FOLDS[target]:
        row = source_rows[dataset]
        current = row["features"]
        if not current or current.keys() != row["labels"].keys():
            raise ValueError("incomplete source training rows")
        if set(current) & set(row["excluded_ids"]):
            raise ValueError("excluded query reached source fit")
        per_query = total / (len(source_rows) * len(current))
        for qid in sorted(current):
            key = (dataset, qid)
            features[key] = current[qid]
            labels[key] = row["labels"][qid]
            weights[key] = per_query
    return fit(features, labels, split="train", sample_weight=weights)


def calibrate_sources(target: str, source_scores: dict, budget: float) -> dict:
    """Each source validation domain contributes equal total threshold weight."""
    source_inputs(target, source_scores, "validation")
    if not 0 <= budget <= 1 or any(
        not row["scores"] or any(not isfinite(score) for score in row["scores"].values())
        for row in source_scores.values()
    ):
        raise ValueError("invalid source scores or budget")
    if budget == 0:
        return {"rule": "never"}
    if budget == 1:
        return {"rule": "always"}
    ranked = sorted(
        (score, 1 / (len(source_scores) * len(row["scores"])))
        for row in source_scores.values()
        for score in row["scores"].values()
    )
    weights = []
    for score, weight in reversed(ranked):
        weights.append(weight)
        if fsum(weights) >= budget:
            return {"rule": "gte", "threshold": score}
    raise ValueError("source calibration weights did not cover the requested budget")
