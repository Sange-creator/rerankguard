from dataclasses import asdict

import pytest

from rerankguard.artifacts import canonical, sha256
from rerankguard.m5_freeze import fold_fit, publish_frozen
from rerankguard.m5_source import chosen_ids, open_checkpoint
from rerankguard.retrieval.rerank import reorder
from rerankguard.routing.features import NAMES
from rerankguard.routing.policy import Label
from rerankguard.schema import Hit


def test_cap_never_selects_test_or_overlap(monkeypatch):
    monkeypatch.setattr("rerankguard.m5_source.CAP", 2)
    queries = {"a": "dup", "b": " Dup  ", "c": "one", "d": "two", "e": "three"}
    manifest = {
        "split": {
            "train": {"query_ids": ["a", "c", "d", "e"]},
            "validation": {"query_ids": ["b"]},
        }
    }
    chosen = chosen_ids("fiqa", "train", queries, manifest)
    assert len(chosen) == 2
    assert set(chosen) <= {"c", "d", "e"}
    assert chosen_ids("fiqa", "validation", queries, manifest) == ["b"]
    with pytest.raises(ValueError, match="development"):
        chosen_ids("fiqa", "test", queries, manifest)


def test_checkpoint_rejects_hash_mismatch_and_changed_tail(tmp_path):
    qid = "a"
    path = tmp_path / "row.json"
    base = tuple(Hit(str(i), -float(i), i) for i in range(1, 52))
    logits = list(range(50))
    row = {
        "query_id": qid,
        "fingerprint": "model-data",
        "hybrid": [asdict(x) for x in base],
        "logits": logits,
        "pairs": 50,
        "after": [asdict(x) for x in reorder(base, logits)],
    }
    corpus = {hit.doc_id: "" for hit in base}

    def write():
        path.write_text(canonical({"row": row, "sha256": sha256(canonical(row).encode())}))

    write()
    assert open_checkpoint(path, qid, "model-data", corpus) == row
    with pytest.raises(ValueError, match="fingerprint"):
        open_checkpoint(path, qid, "different", corpus)
    row["after"][-1]["doc_id"] = "changed"
    write()
    with pytest.raises(ValueError, match="shortlist"):
        open_checkpoint(path, qid, "model-data", corpus)


def test_fold_fits_train_and_calibrates_without_validation_labels():
    sources = ("fiqa", "nfcorpus")
    inputs = {"target": "scifact"} | {
        split: {ds: {"dataset": ds, "split": split} for ds in sources}
        for split in ("train", "validation")
    }
    seen = []

    def reader(entry, *, labels):
        assert entry["dataset"] in sources
        row = entry | {
            "features": {"0": dict.fromkeys(NAMES, 0.0), "1": dict.fromkeys(NAMES, 1.0)},
            "excluded_ids": [],
        }
        if labels:
            assert entry["split"] == "train"
            row["labels"] = {"0": Label(0.5, 0.6, 0.1), "1": Label(0.5, 0.3, -0.2)}
        seen.append((entry["dataset"], entry["split"], labels))
        return row

    _, _, _, _, thresholds = fold_fit("scifact", inputs, reader)
    assert thresholds["harm_aware"]["0.0"] == {"rule": "never"}
    assert thresholds["harm_aware"]["1.0"] == {"rule": "always"}
    assert [labels for _, _, labels in seen] == [True, True, False, False]
    inputs["train"]["scifact"] = {"dataset": "scifact", "split": "train"}
    with pytest.raises(ValueError, match="leaked"):
        fold_fit("scifact", inputs, reader)


def test_frozen_policy_cannot_be_replaced(tmp_path):
    path = tmp_path / "policy.json"
    publish_frozen({path: "first"})
    publish_frozen({path: "first"})
    with pytest.raises(ValueError, match="refusing"):
        publish_frozen({path: "changed", tmp_path / "other": "data"})
    assert path.read_text() == "first"
    assert not (tmp_path / "other").exists()
