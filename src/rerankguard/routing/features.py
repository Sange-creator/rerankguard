"""Query and first-stage ranking signals. No relevance or reranker inputs."""

from collections import Counter
from math import log, log1p
from statistics import mean, pstdev

from rerankguard.retrieval.tokenize import tokenize
from rerankguard.schema import Hit, validate_hits

VERSION = "hybrid-v1"
NAMES = (
    "log_query_tokens",
    "query_oov_fraction",
    "mean_query_idf",
    "top10_jaccard",
    "top1_agree",
    "prefix_overlap",
    "bm25_margin_rel",
    "dense_margin",
    "bm25_score_std_rel",
    "dense_score_std",
    "rrf_margin_rel",
    "top10_dual_support",
    "bm25_all_zero",
    "bm25_short",
    "dense_short",
    "hybrid_short",
)
K = 10
TINY = 1e-6


def document_frequencies(corpus: dict[str, str]) -> Counter[str]:
    return Counter(token for text in corpus.values() for token in set(tokenize(text)))


def margin(scores: list[float]) -> float:
    return scores[0] - scores[1] if len(scores) >= 2 else 0.0


def extract(
    query: str,
    sparse: tuple[Hit, ...],
    dense: tuple[Hit, ...],
    hybrid: tuple[Hit, ...],
    df: Counter[str],
    documents: int,
) -> dict[str, float]:
    for hits in (sparse, dense, hybrid):
        validate_hits(hits)
    tokens = tokenize(query)
    lexical, semantic, fused = (
        [hit.doc_id for hit in hits[:K]] for hits in (sparse, dense, hybrid)
    )
    sparse_scores, dense_scores, rrf_scores = (
        [hit.score for hit in hits[:K]] for hits in (sparse, dense, hybrid)
    )
    intersection = set(lexical) & set(semantic)
    union = set(lexical) | set(semantic)
    both = {hit.doc_id for hit in sparse} & {hit.doc_id for hit in dense}
    return dict(
        zip(
            NAMES,
            (
                log1p(len(tokens)),
                mean(df[token] == 0 for token in tokens) if tokens else 0.0,
                mean(log((documents + 1) / (df[token] + 1)) for token in tokens) if tokens else 0.0,
                len(intersection) / len(union) if union else 0.0,
                float(bool(lexical and semantic and lexical[0] == semantic[0])),
                mean(len(set(lexical[:k]) & set(semantic[:k])) / k for k in range(1, K + 1)),
                margin(sparse_scores) / (abs(sparse_scores[0]) + TINY) if sparse_scores else 0.0,
                margin(dense_scores),
                pstdev(sparse_scores) / (mean(map(abs, sparse_scores)) + TINY)
                if sparse_scores
                else 0.0,
                pstdev(dense_scores) if dense_scores else 0.0,
                margin(rrf_scores) / (rrf_scores[0] + TINY) if rrf_scores else 0.0,
                mean(doc in both for doc in fused) if fused else 0.0,
                float(bool(sparse_scores) and all(score == 0 for score in sparse_scores)),
                float(len(sparse) < K),
                float(len(dense) < K),
                float(len(hybrid) < K),
            ),
            strict=True,
        )
    )
