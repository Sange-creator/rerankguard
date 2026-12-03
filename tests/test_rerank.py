import json
from dataclasses import asdict

import pytest

from rerankguard.evaluation.counterfactual import metric_row, outcome, validate_counterfactuals
from rerankguard.retrieval.rerank import reorder
from rerankguard.schema import Hit


def test_reorders_fixed_prefix_and_keeps_original_ties_and_tail():
    base = (Hit("C", 4, 1), Hit("B", 3, 2), Hit("A", 2, 3), Hit("D", 1, 4))
    result = reorder(base, [-10, 3, 3], depth=3)
    assert result == (Hit("B", 3, 1), Hit("A", 3, 2), Hit("C", -10, 3), base[3])
    assert {hit.doc_id for hit in result} == {hit.doc_id for hit in base}
    assert metric_row("q", "B5", result, {"B": 1})["RR@10"] == 1.0


@pytest.mark.parametrize("scores", [[], [1, 2], [float("nan")], [float("inf")]])
def test_requires_one_finite_score_per_candidate(scores):
    with pytest.raises(ValueError, match="one finite score"):
        reorder((Hit("A", 1, 1),), scores)


@pytest.mark.parametrize(
    "delta,expected",
    [
        (-0.02, "harmed"),
        (-0.01, "neutral"),
        (0.0, "neutral"),
        (0.01, "neutral"),
        (0.02, "improved"),
    ],
)
def test_gain_threshold(delta, expected):
    assert outcome(delta) == expected


def test_counterfactual_artifact_rejects_missing_rows_and_tail_changes():
    base = tuple(Hit(f"d{i:02}", -i, i) for i in range(1, 52))
    reranked = reorder(base, [0] * 50)
    row = {
        "query_id": "q",
        "system": "B5",
        "hits": [asdict(hit) for hit in reranked],
        "logits_in_original_order": [0] * 50,
        "reranked_depth": 50,
        "truncated_pairs": 0,
        "scoring_seconds": 0.2,
        "reordering_seconds": 0.001,
    }
    with pytest.raises(ValueError, match="missing"):
        validate_counterfactuals(json.dumps(row), {"B3": {"q": base}}, ["q"])
    row["hits"][-1]["doc_id"] = "new"
    with pytest.raises(ValueError, match="untouched tail"):
        validate_counterfactuals(json.dumps(row), {"B3": {"q": base}}, ["q"])
