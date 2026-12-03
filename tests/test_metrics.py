import json
from math import log2
from pathlib import Path

import pytest
from ir_measures import RR, P, Recall

from rerankguard.data import load_fixture
from rerankguard.evaluation.metrics import evaluate
from rerankguard.schema import Hit, RankedList

FIXTURE = Path("tests/fixtures/tiny_beir")


def ranked(*docs):
    return RankedList("001", "toy", tuple(Hit(doc, -i, i) for i, doc in enumerate(docs, 1)))


def test_binary_metrics_by_hand():
    measures = (Recall @ 2, RR @ 10, P @ 2)
    assert evaluate(ranked("A", "X", "B"), {"A": 1, "B": 1}, measures) == {
        "R@2": 0.5,
        "RR@10": 1.0,
        "P@2": 0.5,
    }


def test_linear_graded_ndcg_and_harmful_mock():
    fixture = load_fixture(FIXTURE)
    mock = json.loads((FIXTURE / "harmful_mock.json").read_text())
    judgments = fixture.qrels[mock["query_id"]]
    original = evaluate(ranked("01", "02", "04"), judgments)
    reordered = evaluate(ranked(*mock["ranking"]), judgments)
    expected = (1 + 3 / log2(4)) / (3 + 1 / log2(3))
    assert original["nDCG@10"] == pytest.approx(1)
    assert reordered["nDCG@10"] == pytest.approx(expected)
    assert reordered["nDCG@10"] - original["nDCG@10"] < -0.01


def test_metric_uses_rank_for_ties_and_includes_empty_results():
    tie = RankedList("001", "toy", (Hit("A", 1.0, 1), Hit("B", 1.0, 2)))
    assert evaluate(tie, {"A": 1})["RR@10"] == 1
    assert evaluate(ranked(), {"A": 1})["nDCG@10"] == 0.0
    assert evaluate(ranked("A"), {"A": 0}) is None
