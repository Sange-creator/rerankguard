import json
from collections import Counter
from math import log

import numpy as np
import pytest

from rerankguard.m4 import evaluate, read_labels
from rerankguard.routing.features import NAMES, extract
from rerankguard.routing.policy import (
    BUDGETS,
    Label,
    calibrate,
    exact_selection,
    fit,
    policy_scores,
    streaming_selection,
)
from rerankguard.schema import Hit


def test_features_match_small_rankings_and_warn_on_short():
    a = (Hit("A", 4, 1), Hit("B", 2, 2))
    b = (Hit("B", 0.9, 1), Hit("C", 0.7, 2))
    fused = (Hit("B", 0.04, 1), Hit("A", 0.03, 2))
    row = extract("known unknown", a, b, fused, Counter(known=1), 3)
    assert row["query_oov_fraction"] == 0.5
    assert row["mean_query_idf"] == pytest.approx((log(2) + log(4)) / 2)
    assert row["top10_jaccard"] == pytest.approx(1 / 3)
    assert row["prefix_overlap"] == pytest.approx(sum(1 / k for k in range(2, 11)) / 10)
    assert row["dense_margin"] == pytest.approx(0.2)
    assert row["top10_dual_support"] == 0.5
    assert row["bm25_short"] == 1
    assert row["top1_agree"] == 0
    assert all(np.isfinite(list(extract("", (), (), (), Counter(), 3).values())))


def make_row(value):
    return dict.fromkeys(NAMES, value)


def test_fit_uses_train_scaler_and_predictions_require_only_features():
    train = {"a": make_row(0), "b": make_row(2)}
    labels = {"a": Label(0.5, 0.6, 0.1), "b": Label(0.5, 0.3, -0.2)}
    model = fit(train, labels, split="train")
    assert model.weights()["gain"]["mean"] == make_row(1)
    val = {"other": make_row(100)}
    gain, risk = model.predict(val)
    policies = policy_scores(val, gain, risk, beta=0)
    assert policies["harm_aware"] == policies["gain_only"]
    assert gain.keys() == risk.keys() == val.keys()
    assert model.weights()["gain"]["mean"] == make_row(1)
    with pytest.raises(ValueError, match="schema"):
        model.predict({"other": {**make_row(100), "reranked_ndcg": 0.5}})


def test_one_class_and_label_boundary():
    features = {"a": make_row(0), "b": make_row(2)}
    labels = {"a": Label(0.5, 0.49, -0.01), "b": Label(0.5, 0.51, 0.01)}
    model = fit(features, labels, split="train")
    assert not labels["a"].harm
    assert Label(0.5, 0.48, -0.02).harm
    assert model.predict(features)[1] == {"a": 0.25, "b": 0.25}


def test_exact_budget_and_streaming_ties():
    scores = {"c": 1, "b": 1, "a": 1}
    assert exact_selection(scores, 0) == set()
    assert exact_selection(scores, 0.5) == {"a"}
    assert exact_selection(scores, 1) == {"a", "b", "c"}
    rule = calibrate(scores, 0.5, split="validation")
    assert streaming_selection(scores, rule) == {"a", "b", "c"}
    features = {qid: make_row(0) for qid in scores}
    assert policy_scores(features, scores, scores) == policy_scores(features, scores, scores)


@pytest.mark.parametrize("split", ["validation", "test", "official_test"])
def test_fit_refuses_non_train(split):
    with pytest.raises(ValueError, match="development train"):
        fit({}, {}, split=split)


def test_source_official_test_artifact_is_rejected(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"dataset": "scifact", "split": "test"}))
    (tmp_path / "status.json").write_text(json.dumps({"status": "completed"}))
    with pytest.raises(ValueError, match="development"):
        read_labels(tmp_path, tmp_path, {"split": "test"}, set())
    with pytest.raises(ValueError, match="source validation"):
        calibrate({"id": 0.5}, 0.5, split="test")


def test_oracle_and_selector_endpoints():
    labels = {"a": Label(0.4, 0.8, 0.4), "b": Label(0.8, 0.6, -0.2)}
    selected = [
        {
            "mode": mode,
            "policy": f"random_{seed}",
            "budget": b,
            "selected_ids": exact_selection({"a": 0, "b": 1}, b),
        }
        for mode in ("exact", "streaming_calibration")
        for seed in range(42, 52)
        for b in BUDGETS
    ]
    results = evaluate(labels, {"a": 50, "b": 50}, selected)
    oracle, random = [
        next(
            row
            for row in results
            if row["mode"] == "exact" and row["policy"] == policy and row["budget"] == 0.5
        )
        for policy in ("oracle_quality", "random_mean")
    ]
    assert oracle["pairs"] == random["pairs"] == 50
    assert oracle["mean_ndcg"] >= random["mean_ndcg"]
    for budget, expected in [(0, 0.6), (1, 0.7)]:
        assert all(
            row["mean_ndcg"] == pytest.approx(expected)
            for row in results
            if row["budget"] == budget
        )
