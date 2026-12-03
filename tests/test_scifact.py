import hashlib
import json
from zipfile import ZipFile

import numpy as np
import pytest

from rerankguard.artifacts import sha256
from rerankguard.retrieval.dense import DIM, ExactIndex, load_cache, normalize, save_cache
from rerankguard.scifact import main
from rerankguard.splits import assignments, prepare


def test_split_is_stable_and_keeps_duplicates_together():
    queries = {str(i): f"claim {i}" for i in range(10)}
    queries["11"] = "  CLAIM    1 "
    parts = assignments(queries, 42)
    assert parts == assignments(dict(reversed(list(queries.items()))), 42)
    assert set(parts["train"]).isdisjoint(parts["validation"])
    assert set(parts["train"] + parts["validation"]) == set(queries)
    assert ("1" in parts["train"]) == ("11" in parts["train"])


def test_archive_extraction_uses_development_members_only(tmp_path, monkeypatch):
    archive = tmp_path / "s.zip"
    with ZipFile(archive, "w") as output:
        output.writestr(
            "scifact/corpus.jsonl",
            "".join(json.dumps({"_id": str(i), "text": "doc"}) + "\n" for i in range(5183)),
        )
        output.writestr(
            "scifact/queries.jsonl",
            "".join(json.dumps({"_id": str(i), "text": f"q{i}"}) + "\n" for i in range(6)),
        )
        output.writestr(
            "scifact/qrels/train.tsv",
            "query-id\tcorpus-id\tscore\n" + "".join(f"{i}\t0\t1\n" for i in range(5)),
        )
        output.writestr("scifact/qrels/test.tsv", "this member must remain unopened")
    output = tmp_path / "dev"
    with pytest.raises(ValueError, match="MD5"):
        prepare(archive, output, 42)
    monkeypatch.setattr(
        "rerankguard.splits.MD5",
        hashlib.md5(archive.read_bytes(), usedforsecurity=False).hexdigest(),
    )
    original = ZipFile.open

    def guard(archive_file, name, *args, **kwargs):
        assert name != "scifact/qrels/test.tsv"
        return original(archive_file, name, *args, **kwargs)

    monkeypatch.setattr(ZipFile, "open", guard)
    manifest = prepare(archive, output, 42)
    assert manifest["archive_sha256"] == sha256(archive.read_bytes())
    assert '"_id": "5"' not in (output / "queries.jsonl").read_text()
    assert not (output / "test.tsv").exists()


def test_split_argument_rejects_test(tmp_path):
    with pytest.raises(SystemExit) as error:
        main(["retrieve", "--split", "test", "--run-dir", str(tmp_path / "run")])
    assert error.value.code == 2


def test_cache_round_trip_and_corruption(tmp_path):
    values = normalize(np.ones((2, DIM), dtype=np.float32))
    root = tmp_path / "vectors"
    key = {"corpus": "sample"}
    save_cache(root, key, values, 1)
    loaded, truncation = load_cache(root, key, 2)
    assert np.array_equal(loaded, values)
    assert truncation == 1
    with pytest.raises(ValueError, match="fingerprint"):
        load_cache(root, {"corpus": "changed"}, 2)
    (root / "vectors.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="fingerprint"):
        load_cache(root, key, 2)


def test_exact_index_orders_boundary_ties_by_original_id():
    pytest.importorskip("faiss")
    vectors = normalize(np.array([[3, 0], [1, 0], [0, 6]], dtype=np.float32))
    index = ExactIndex(["02", "01", "03"], vectors)
    assert [(hit.doc_id, hit.score) for hit in index.search(vectors[0], 1)] == [("01", 1)]
    with pytest.raises(ValueError, match="nonzero"):
        normalize(np.zeros((1, 2)))
