import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from rerankguard.m6_evaluate import official_judgments
from rerankguard.m6_retrieve import COUNTS, target_queries
from rerankguard.m6_timing import time_query
from rerankguard.schema import Hit


def test_target_query_preparation_does_not_open_judgments(tmp_path, monkeypatch):
    monkeypatch.setitem(COUNTS, "scifact", 1)
    path = tmp_path / "source.zip"
    with ZipFile(path, "w") as zip_file:
        zip_file.writestr("scifact/qrels/test.tsv", "sentinel")
        rows = [{"_id": "01", "text": "train"}, {"_id": "02", "text": "test"}]
        zip_file.writestr("scifact/queries.jsonl", "\n".join(json.dumps(row) for row in rows))
    original = ZipFile.open

    def guard(self, name, *args, **kwargs):
        assert Path(name).name != "test.tsv"
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", guard)
    assert target_queries("scifact", {"split": {"train": {"query_ids": ["01"]}}}, path) == {
        "02": "test"
    }
    with pytest.raises(ValueError, match="--allow-test-evaluation"):
        official_judgments("scifact", {}, allow_test_evaluation=False)


def test_live_timing_counts_only_executed_pairs():
    hit = Hit("D", 1.0, 1)
    search = SimpleNamespace(search=lambda *_: (hit,))
    scorer_calls = []

    class Worker:
        def submit(self, function, *args):
            if function.__name__ == "score":
                scorer_calls.append(args)
                return SimpleNamespace(result=lambda: ([1.0], 0))
            return SimpleNamespace(result=lambda: [0])

    config = SimpleNamespace(top_k=100, constant=60)
    for method, expected in (("hybrid", 0), ("always_rerank", 1)):
        clock = iter(range(0, 60, 10)).__next__
        outcome = time_query(
            "q", {"D": "text"}, search, search, {}, config, method, {}, Worker(), clock
        )
        assert outcome["wall_ns"] == 50
        assert outcome["pairs"] == expected
    assert scorer_calls == [("q", ["text"])]
