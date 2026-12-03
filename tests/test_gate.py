import json
import shutil
from pathlib import Path

import pytest

from rerankguard.artifacts import rankings_jsonl
from rerankguard.cli import main
from rerankguard.config import load_config
from rerankguard.data import load_fixture
from rerankguard.schema import Hit, RankedList

CONFIG = Path("configs/smoke.yaml")
FIXTURE = Path("tests/fixtures/tiny_beir")


@pytest.mark.parametrize(
    "before,after",
    [
        ("top_k: 100", "top_k: true"),
        ("top_k: 100", "top_k: 101"),
        ("b: 0.75", "b: .nan"),
        ("test_locked: true", "test_locked: false"),
        ("constant: 60", "constant: 0"),
        ("seed: 42", "seed: 1\nseed: 42"),
        ("device: cpu", "device: cpu\n  typo: 5"),
    ],
)
def test_bad_config(tmp_path, before, after):
    path = tmp_path / "bad.yaml"
    path.write_text(CONFIG.read_text().replace(before, after))
    with pytest.raises(ValueError):
        load_config(path)


@pytest.mark.parametrize(
    "filename,content,message",
    [
        ("qrels/synthetic.tsv", "001\t99\t1\n", "unknown"),
        ("qrels/synthetic.tsv", "001\t01\t1\n", "conflicting"),
        ("qrels/synthetic.tsv", "002\t06\t-1\n", "negative"),
        ("queries.jsonl", '{"_id":"001","text":"again"}\n', "duplicate"),
        ("queries.jsonl", '{"_id":6,"text":"numeric ID"}\n', "invalid"),
    ],
)
def test_bad_fixture(tmp_path, filename, content, message):
    fixture = tmp_path / "fixture"
    shutil.copytree(FIXTURE, fixture)
    with (fixture / filename).open("a") as file:
        file.write(content)
    with pytest.raises(ValueError, match=message):
        load_fixture(fixture)


def test_fixture_ids_and_grades():
    fixture = load_fixture(FIXTURE)
    assert len(fixture.corpus) == 8
    assert list(fixture.queries) == ["001", "002", "003", "004", "005"]
    assert fixture.corpus["01"] == "Quasar\npulsar evidence"
    assert fixture.qrels["001"]["01"] == 3


@pytest.mark.parametrize(
    "hits,method,queries,message",
    [
        ((Hit("X", 3, 1),), "bm25", {"001"}, "unknown document"),
        ((Hit("A", float("nan"), 1),), "bm25", {"001"}, "finite"),
        ((Hit("B", 1, 1), Hit("A", 1, 2)), "bm25", {"001"}, "ordered"),
        ((), "other", {"001"}, "unexpected method"),
        ((), "bm25", {"001", "002"}, "missing expected"),
    ],
)
def test_artifact_validation(hits, method, queries, message):
    with pytest.raises(ValueError, match=message):
        rankings_jsonl([RankedList("001", method, hits)], "bm25", queries, {"A", "B"}, 100)


def test_cli_outputs_repeat_and_reject_overwrite(tmp_path, capsys):
    roots = [tmp_path / name for name in ("one", "two")]
    for root in roots:
        assert main(["smoke", "--run-dir", str(root)]) == 0
    assert "SYNTHETIC ONLY" in capsys.readouterr().out
    for first in roots[0].rglob("*"):
        if first.is_file():
            assert first.read_bytes() == (roots[1] / first.relative_to(roots[0])).read_bytes()
    manifest = json.loads((roots[0] / "manifest.json").read_text())
    assert manifest["bm25_all_zero_queries"] == ["003"]
    assert manifest["excluded_no_positive_queries"] == ["005"]
    assert manifest["model_revisions"] == {}
    assert main(["smoke", "--run-dir", str(roots[0])]) == 1
    assert main(["smoke", "--config", str(tmp_path / "missing.yaml")]) == 1


def test_synthetic_judgments_change_metrics_without_changing_ranks(tmp_path, monkeypatch):
    fixture = tmp_path / "fixture"
    shutil.copytree(FIXTURE, fixture)
    monkeypatch.setattr("rerankguard.cli.FIXTURE", fixture)
    first, second = tmp_path / "first", tmp_path / "second"
    assert main(["smoke", "--run-dir", str(first)]) == 0
    qrels = fixture / "qrels" / "synthetic.tsv"
    qrels.write_text(qrels.read_text().replace("001\t01\t3", "001\t01\t0"))
    assert main(["smoke", "--run-dir", str(second)]) == 0
    for ranking in (first / "rankings").iterdir():
        assert ranking.read_bytes() == (second / "rankings" / ranking.name).read_bytes()
    assert (first / "summary.csv").read_bytes() != (second / "summary.csv").read_bytes()
