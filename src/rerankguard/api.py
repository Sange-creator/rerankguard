from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from rerankguard.cli import FIXTURE
from rerankguard.config import load_config
from rerankguard.data import load_fixture
from rerankguard.retrieval import dense, rerank
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse

app = FastAPI()

WEBPAGE = Path(__file__).resolve().parents[2] / "static" / "index.html"
BGE_PATH = Path("cache/models/bge-small-en-v1.5") / dense.REVISION
MINILM_PATH = Path("cache/models/ms-marco-MiniLM-L6-v2") / rerank.REVISION


@lru_cache
def load_search_pipeline():
    fixture = load_fixture(FIXTURE)
    config, _ = load_config(Path("configs/smoke.yaml"))

    document_ids = sorted(fixture.corpus)
    document_texts = [fixture.corpus[doc_id] for doc_id in document_ids]

    encoder = dense.Encoder(BGE_PATH, batch=16, threads=2)
    document_vectors, _ = encoder.encode(document_texts)

    return {
        "fixture": fixture,
        "config": config,
        "encoder": encoder,
        "document_ids": document_ids,
        "document_vectors": document_vectors,
        "bm25": BM25(fixture.corpus, config),
        "reranker": rerank.CrossEncoder(MINILM_PATH),
    }


@app.get("/")
def home():
    return FileResponse(WEBPAGE)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/search")
def search(query: str):
    if not query.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty")

    pipeline = load_search_pipeline()
    fixture = pipeline["fixture"]

    query_vectors, _ = pipeline["encoder"].encode([query], dense.PREFIX)
    dense_scores = pipeline["document_vectors"] @ query_vectors[0]
    dense_hits = dense.order(
        dict(zip(pipeline["document_ids"], dense_scores, strict=True))
    )

    lexical_hits = pipeline["bm25"].search(query, pipeline["config"].top_k)
    hybrid_hits = fuse(lexical_hits, dense_hits, pipeline["config"].constant)

    candidate_ids = [hit.doc_id for hit in hybrid_hits]
    candidate_texts = [fixture.corpus[doc_id] for doc_id in candidate_ids]
    reranker_scores, _ = pipeline["reranker"].score(query, candidate_texts)
    final_hits = rerank.reorder(
        hybrid_hits, reranker_scores, depth=len(reranker_scores)
    )

    return {
        "query": query,
        "results": [
            {
                "document_id": hit.doc_id,
                "rank": hit.rank,
                "score": hit.score,
                "text": fixture.corpus[hit.doc_id],
            }
            for hit in final_hits
        ],
    }
