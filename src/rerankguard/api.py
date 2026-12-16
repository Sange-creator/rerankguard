import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rerankguard.artifacts import sha256
from rerankguard.cli import FIXTURE
from rerankguard.config import load_config
from rerankguard.data import load_fixture
from rerankguard.retrieval import dense, rerank
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.routing.features import NAMES, document_frequencies, extract
from rerankguard.routing.policy import exact_selection

app = FastAPI()

WEBPAGE = Path(__file__).resolve().parents[2] / "static" / "index.html"
BGE_PATH = Path("cache/models/bge-small-en-v1.5") / dense.REVISION
MINILM_PATH = Path("cache/models/ms-marco-MiniLM-L6-v2") / rerank.REVISION
ROUTER_ROOT = Path("artifacts/frozen-router-v1")
ROUTER_MANIFEST_SHA256 = "327e7b8c84718b64ed811fe3ecd762cef1d470cb4e7b1d1f0ef7da22e0740f1b"
ROUTER_BETA = 0.10
ROUTER_BUDGET = 0.25


class BatchSearchRequest(BaseModel):
    queries: list[str] = Field(min_length=4, max_length=100)
    target_domain: Literal["scifact", "nfcorpus", "fiqa"]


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
        "document_frequencies": document_frequencies(fixture.corpus),
    }


@lru_cache
def load_router_policy(target_domain: str):
    manifest_path = ROUTER_ROOT / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    if sha256(manifest_bytes) != ROUTER_MANIFEST_SHA256:
        raise ValueError("frozen router manifest checksum mismatch")

    manifest = json.loads(manifest_bytes)
    if manifest["status"] != "frozen" or target_domain not in manifest["fold_policy_sha256"]:
        raise ValueError("unknown or unfrozen router domain")

    policy_path = ROUTER_ROOT / target_domain / "policy.json"
    policy_bytes = policy_path.read_bytes()
    if sha256(policy_bytes) != manifest["fold_policy_sha256"][target_domain]:
        raise ValueError("frozen router policy checksum mismatch")

    policy = json.loads(policy_bytes)
    if policy["status"] != "frozen" or policy["target"] != target_domain:
        raise ValueError("router policy target does not match request")
    return policy


def router_scores(weights: dict, rows: dict[str, dict[str, float]]) -> dict[str, float]:
    values = np.asarray([[row[name] for name in NAMES] for row in rows.values()])

    def raw(head: dict) -> np.ndarray:
        means = np.asarray([head["mean"][name] for name in NAMES])
        scales = np.asarray([head["scale"][name] for name in NAMES])
        coefficients = np.asarray([head["coefficient"][name] for name in NAMES])
        return ((values - means) / scales) @ coefficients + head["intercept"]

    gain = np.clip(raw(weights["gain"]), -1, 1)
    harm = weights["harm"]
    if "smoothed_constant" in harm:
        risk = np.full(len(rows), harm["smoothed_constant"])
    else:
        logits = np.clip(raw(harm), -60, 60)
        risk = 1 / (1 + np.exp(-logits))
    scores = gain - ROUTER_BETA * risk
    return dict(zip(rows, scores.tolist(), strict=True))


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
    dense_hits = dense.order(dict(zip(pipeline["document_ids"], dense_scores, strict=True)))

    lexical_hits = pipeline["bm25"].search(query, pipeline["config"].top_k)
    hybrid_hits = fuse(lexical_hits, dense_hits, pipeline["config"].constant)

    candidate_ids = [hit.doc_id for hit in hybrid_hits]
    candidate_texts = [fixture.corpus[doc_id] for doc_id in candidate_ids]
    reranker_scores, _ = pipeline["reranker"].score(query, candidate_texts)
    final_hits = rerank.reorder(hybrid_hits, reranker_scores, depth=len(reranker_scores))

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


@app.post("/batch-search")
def batch_search(request: BatchSearchRequest):
    if any(not query.strip() for query in request.queries):
        raise HTTPException(status_code=400, detail="Search queries cannot be empty")

    pipeline = load_search_pipeline()
    fixture = pipeline["fixture"]
    policy = load_router_policy(request.target_domain)
    query_vectors, _ = pipeline["encoder"].encode(request.queries, dense.PREFIX)

    baseline_rankings = []
    feature_rows = {}
    for index, (query, query_vector) in enumerate(zip(request.queries, query_vectors, strict=True)):
        query_id = f"{index:03d}"
        sparse = pipeline["bm25"].search(query, pipeline["config"].top_k)
        dense_scores = pipeline["document_vectors"] @ query_vector
        semantic = dense.order(dict(zip(pipeline["document_ids"], dense_scores, strict=True)))
        hybrid = fuse(sparse, semantic, pipeline["config"].constant)
        feature_rows[query_id] = extract(
            query,
            sparse,
            semantic,
            hybrid,
            pipeline["document_frequencies"],
            len(fixture.corpus),
        )
        baseline_rankings.append(hybrid)

    scores = router_scores(policy["weights"], feature_rows)
    selected = exact_selection(scores, ROUTER_BUDGET)
    results = []
    for index, (query, baseline) in enumerate(zip(request.queries, baseline_rankings, strict=True)):
        query_id = f"{index:03d}"
        selected_for_reranking = query_id in selected
        final = baseline
        if selected_for_reranking:
            candidate_ids = [hit.doc_id for hit in baseline[: rerank.DEPTH]]
            candidate_texts = [fixture.corpus[doc_id] for doc_id in candidate_ids]
            logits, _ = pipeline["reranker"].score(query, candidate_texts)
            final = rerank.reorder(baseline, logits)
        results.append(
            {
                "query": query,
                "router_score": scores[query_id],
                "reranked": selected_for_reranking,
                "results": [
                    {
                        "document_id": hit.doc_id,
                        "rank": hit.rank,
                        "score": hit.score,
                        "text": fixture.corpus[hit.doc_id],
                    }
                    for hit in final
                ],
            }
        )

    return {
        "target_domain_policy": request.target_domain,
        "budget": ROUTER_BUDGET,
        "queries_received": len(request.queries),
        "queries_reranked": len(selected),
        "results": results,
    }
