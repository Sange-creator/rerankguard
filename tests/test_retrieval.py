from pathlib import Path

import pytest

from rerankguard.config import load_config
from rerankguard.data import load_fixture
from rerankguard.retrieval import synthetic
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.retrieval.tokenize import tokenize
from rerankguard.schema import Hit

FIXTURE = Path("tests/fixtures/tiny_beir")


def test_tokenization_and_bm25():
    fixture = load_fixture(FIXTURE)
    config, _ = load_config(Path("configs/base.yaml"))
    index = BM25(dict(reversed(list(fixture.corpus.items()))), config)
    assert tokenize("ÉVIDENCE_2026?!") == ["évidence", "2026"]
    shorter, longer = index.search("QUASAR", 2)
    assert (shorter.doc_id, longer.doc_id) == ("01", "02")
    assert shorter.score > longer.score > 0
    assert index.search("2026", 1)[0].doc_id == "06"
    assert [hit.doc_id for hit in index.search("ocean", 2)] == ["07", "08"]
    for query in ("unobtainium", "!!!"):
        assert index.search(query, 100) == tuple(
            Hit(doc_id, 0, rank) for rank, doc_id in enumerate(sorted(fixture.corpus), 1)
        )
    with pytest.raises(ValueError, match="nonblank"):
        index.search(" ", 2)


def test_rrf_manual_union_and_tie():
    sparse = (Hit("B", 800, 1), Hit("A", 12, 2), Hit("C", 1, 3))
    dense = (Hit("A", 0.99, 1), Hit("B", 0.8, 2), Hit("D", -0.1, 3))
    fused = fuse(sparse, dense)
    assert [hit.doc_id for hit in fused] == ["A", "B", "C", "D"]
    assert [hit.score for hit in fused] == pytest.approx(
        [1 / 61 + 1 / 62, 1 / 61 + 1 / 62, 1 / 63, 1 / 63]
    )
    assert fuse((), ()) == ()
    with pytest.raises(ValueError, match="duplicate"):
        fuse((Hit("B", 5, 1), Hit("B", 3, 2)), ())
    with pytest.raises(ValueError, match="consecutive"):
        fuse((Hit("A", 5, 0),), ())


def test_synthetic_cosine():
    hits = synthetic.search([3, 4], {"B": [1, 0], "A": [2, 0], "C": [6, 8]}, 2)
    assert [hit.doc_id for hit in hits] == ["C", "A"]
    assert [hit.score for hit in hits] == pytest.approx([1, 3 / 5])
    for invalid in ([0, 0], [float("nan"), 1], [float("inf"), 1]):
        with pytest.raises(ValueError, match="finite nonzero"):
            synthetic.unit(invalid)
