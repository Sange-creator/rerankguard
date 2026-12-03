import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from rerankguard.beir_dev import DATASETS, load_retrieval_inputs, prepare, training_overlap
from rerankguard.routing.features import NAMES
from rerankguard.routing.folds import calibrate_sources, fit_sources, source_inputs
from rerankguard.routing.policy import Label


def test_preparation_never_opens_official_test(tmp_path, monkeypatch):
    archive = tmp_path / "example.zip"
    with ZipFile(archive, "w") as source:
        source.writestr("fiqa/corpus.jsonl", json.dumps({"_id": "d", "text": "Doc"}) + "\n")
        source.writestr(
            "fiqa/queries.jsonl",
            "".join(
                json.dumps({"_id": qid, "text": text}) + "\n"
                for qid, text in (("a", "x"), ("b", " X "), ("c", "test"))
            ),
        )
        for split, qid in (("train", "a"), ("dev", "b"), ("test", "c")):
            source.writestr(f"fiqa/qrels/{split}.tsv", f"query-id\tcorpus-id\tscore\n{qid}\td\t1\n")
    checksum = hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest()
    monkeypatch.setitem(DATASETS, "fiqa", (checksum, 1))
    original = ZipFile.open

    def guard(self, name, *args, **kwargs):
        path = name if isinstance(name, str) else name.filename
        assert Path(path).name != "test.tsv"
        return original(self, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", guard)
    target = tmp_path / "development"
    manifest = prepare("fiqa", archive, target)
    assert manifest["official_train_dev_normalized_text_overlap"] == 1
    _, queries, data = load_retrieval_inputs("fiqa", target)
    assert set(queries) == {"a", "b"}
    assert training_overlap(queries, data["split"]) == ["a"]
    assert not (target / "test.tsv").exists()


def test_source_guard_refuses_target_or_test():
    valid = {
        "fiqa": {"dataset": "fiqa", "split": "train"},
        "nfcorpus": {"dataset": "nfcorpus", "split": "train"},
    }
    assert source_inputs("scifact", valid, "train") == valid
    with pytest.raises(ValueError, match="wrong split"):
        source_inputs("scifact", valid | {"scifact": {"split": "train"}}, "train")
    with pytest.raises(ValueError, match="wrong split"):
        source_inputs("scifact", valid | {"fiqa": {"dataset": "fiqa", "split": "test"}}, "train")


def test_equal_domain_weights_and_no_duplicate_query_ids_across_domains():
    def row(dataset, n, value):
        return {
            "dataset": dataset,
            "split": "train",
            "excluded_ids": [],
            "features": {str(i): dict.fromkeys(NAMES, value) for i in range(n)},
            "labels": {str(i): Label(0.5, 0.5, 0) for i in range(n)},
        }

    sources = {"fiqa": row("fiqa", 3, 4), "nfcorpus": row("nfcorpus", 1, 0)}
    model = fit_sources("scifact", sources)
    assert model.weights()["gain"]["mean"] == dict.fromkeys(NAMES, 2.0)
    sources["fiqa"]["excluded_ids"] = ["0"]
    with pytest.raises(ValueError, match="excluded"):
        fit_sources("scifact", sources)


def test_calibrate_each_domain_equally():
    values = {
        "fiqa": {"dataset": "fiqa", "split": "validation", "scores": {"a": 8, "b": 7, "c": 6}},
        "nfcorpus": {"dataset": "nfcorpus", "split": "validation", "scores": {"a": 9}},
    }
    assert calibrate_sources("scifact", values, 0.5) == {"rule": "gte", "threshold": 9}
    assert calibrate_sources("scifact", values, 1) == {"rule": "always"}
