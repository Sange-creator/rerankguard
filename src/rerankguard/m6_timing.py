"""Measure live single-query streaming latency on the frozen CPU subset."""

import argparse
import json
import multiprocessing
import random
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.cli import table
from rerankguard.config import load_config
from rerankguard.m5_index import MODEL_PATH
from rerankguard.m5_source import RERANKER_PATH
from rerankguard.m6_evaluate import sealed
from rerankguard.m6_preflight import freeze_fingerprint, frozen_folds, predict_weights
from rerankguard.m6_retrieve import COUNTS, ROOT, exact_index, open_corpus
from rerankguard.retrieval import dense, rerank
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.routing.features import document_frequencies, extract

METHODS = ("hybrid", "always_rerank", "gain_only", "harm_aware")
ENCODER: dense.Encoder
RERANKER: rerank.CrossEncoder


def init_worker():
    global ENCODER, RERANKER
    ENCODER = dense.Encoder(MODEL_PATH, 16, 4)
    RERANKER = rerank.CrossEncoder(RERANKER_PATH)


def encode(text):
    return ENCODER.encode([text], dense.PREFIX)[0][0]


def score(text, documents):
    return RERANKER.score(text, documents)


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def time_query(
    query, corpus, lexical, semantic, df, config, method, policy, pool, clock=perf_counter_ns
):
    started = clock()
    sparse = lexical.search(query, config.top_k)
    sparse_end = clock()
    vector = pool.submit(encode, query).result()
    nearest = semantic.search(vector, config.top_k)
    dense_end = clock()
    base = fuse(sparse, nearest, config.constant)[: config.top_k]
    fused = clock()
    count = 0
    select = method == "always_rerank"
    if method in {"gain_only", "harm_aware"}:
        features = {"query": extract(query, sparse, nearest, base, df, len(corpus))}
        gain, harm = predict_weights(policy["weights"], features)
        value = gain["query"] - (0.10 * harm["query"] if method == "harm_aware" else 0)
        select = value >= policy["thresholds"][method]["0.25"]["threshold"]
    routed = clock()
    if select:
        cand = [corpus[hit.doc_id] for hit in base[: rerank.DEPTH]]
        logits, _ = pool.submit(score, query, cand).result()
        count = len(logits)
        rerank.reorder(base, logits)
    ended = clock()
    times = (
        sparse_end - started,
        dense_end - sparse_end,
        fused - dense_end,
        routed - fused,
        ended - routed,
        ended - started,
    )
    return dict(
        zip(
            ("sparse_ns", "dense_ns", "fusion_ns", "routing_ns", "rerank_ns", "wall_ns"),
            times,
            strict=True,
        )
    ) | {"pairs": count}


def run(target, root):
    folder = root / target
    manifest, payload = sealed(target, folder)
    policy, _ = frozen_folds()[target]
    config, _ = load_config(Path("configs/base.yaml"))
    corpus, dev, data = open_corpus(target)
    queries = payload["queries"]
    sample = sorted(queries, key=lambda qid: sha256(f"{target}:timing:42:{qid}".encode()))[:100]
    warm = sorted(
        data["split"]["validation"]["query_ids"],
        key=lambda qid: sha256(f"{target}:warmup:42:{qid}".encode()),
    )[:10]
    cached = folder / "live"
    cached.mkdir(exist_ok=True)
    key = {
        "freeze_sha256": freeze_fingerprint(),
        "query_ids": sample,
        "methods": METHODS,
        "archive_sha256": data["archive_sha256"],
        "unlabeled_sha256": sha256(canonical(manifest).encode()),
        "warmup": 10,
        "passes": 3,
        "mode": "streaming",
        "device": "cpu",
        "threads": 4,
        "includes_process_ipc": True,
    }
    key_path = cached / "plan.json"
    text = canonical(key) + "\n"
    if key_path.exists() and key_path.read_text() != text:
        raise ValueError("live timing plan changed")
    atomic_write(key_path, text)
    lexical = BM25(corpus, config)
    semantic = exact_index(target, corpus, data)
    df = document_frequencies(corpus)
    all_rows = []
    query_set = set(sample)
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=init_worker
    ) as pool:
        for qid in warm:
            time_query(
                dev[qid], corpus, lexical, semantic, df, config, "always_rerank", policy, pool
            )
        for iteration in range(1, 4):
            methods = list(METHODS)
            random.Random(42 + iteration).shuffle(methods)
            for method in methods:
                path = cached / f"{iteration}-{method}.json"
                if path.exists():
                    rows = json.loads(path.read_text())
                else:
                    rows = [
                        {
                            "dataset": target,
                            "split": "test",
                            "query_id": qid,
                            "pass": iteration,
                            "method": method,
                            **time_query(
                                queries[qid],
                                corpus,
                                lexical,
                                semantic,
                                df,
                                config,
                                method,
                                policy,
                                pool,
                            ),
                        }
                        for qid in sample
                    ]
                    atomic_write(path, canonical(rows) + "\n")
                if len(rows) != len(sample) or {r["query_id"] for r in rows} != query_set:
                    raise ValueError("live timing query coverage mismatch")
                all_rows.extend(rows)
                print(f"{target} live timing pass {iteration} {method}: {len(rows)}", flush=True)
        worker_peak = pool.submit(peak).result()
    summaries = {}
    for method in METHODS:
        passes = []
        for iteration in range(1, 4):
            rows = [row for row in all_rows if row["method"] == method and row["pass"] == iteration]
            values = [row["wall_ns"] / 1e6 for row in rows]
            passes.append(
                {
                    "mean_ms": mean(values),
                    "median_ms": median(values),
                    "p95_ms": float(np.quantile(values, 0.95)),
                    "pairs": sum(row["pairs"] for row in rows),
                }
            )
        summaries[method] = {"passes": passes}
        for name in ("mean_ms", "median_ms", "p95_ms"):
            vals = [row[name] for row in passes]
            summaries[method][name] = {"median": median(vals), "range": [min(vals), max(vals)]}
    atomic_write(
        folder / "live_timing.csv",
        table(all_rows, [key for key in all_rows[0] if key not in ("dataset", "split")]),
    )
    atomic_write(
        folder / "live_timing.json",
        canonical(
            {
                "plan": key,
                "summary": summaries,
                "worker_peak_rss_raw": worker_peak,
                "search_peak_rss_raw": peak(),
            }
        )
        + "\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=tuple(COUNTS))
    run(parser.parse_args().target, ROOT)


if __name__ == "__main__":
    main()
