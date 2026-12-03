"""Prepare target queries and save frozen decisions without opening test judgments."""

import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.beir_dev import load_retrieval_inputs
from rerankguard.config import load_config
from rerankguard.m5_freeze import publish_frozen
from rerankguard.m5_index import MODEL_PATH
from rerankguard.m5_source import document_index
from rerankguard.m6_preflight import freeze_fingerprint, frozen_folds, predict_weights
from rerankguard.retrieval import dense
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.routing.features import document_frequencies, extract
from rerankguard.routing.policy import BUDGETS, exact_selection, policy_scores, streaming_selection
from rerankguard.scifact import encode_in_worker
from rerankguard.splits import load_inputs

COUNTS = {"scifact": 300, "nfcorpus": 323, "fiqa": 648}
ROOT = Path("runs/heldout-m6")


def open_corpus(target):
    folder = Path("data") / target / "development"
    if target == "scifact":
        return load_inputs(folder, 42)
    return load_retrieval_inputs(target, folder)


def verified_archive(target, manifest):
    archive = Path("data") / target / "source.zip"
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["archive_sha256"]:
            raise ValueError("target archive integrity check failed")
    return archive


def target_queries(target, manifest, archive):
    source_ids = set().union(*(row["query_ids"] for row in manifest["split"].values()))
    queries, seen = {}, set()
    with ZipFile(archive) as source, source.open(f"{target}/queries.jsonl") as stream:
        for line in stream:
            row = json.loads(line)
            qid, text = row["_id"], row["text"]
            if (
                not isinstance(qid, str)
                or qid in seen
                or not isinstance(text, str)
                or not text.strip()
            ):
                raise ValueError("invalid target query input")
            seen.add(qid)
            if qid not in source_ids:
                queries[qid] = text
    if not source_ids.issubset(seen) or len(queries) != COUNTS[target]:
        raise ValueError("unlabeled query count differs from the frozen benchmark plan")
    return dict(sorted(queries.items()))


def exact_index(target, corpus, manifest):
    if target != "scifact":
        return document_index(corpus, manifest)
    m2 = json.loads(Path("runs/scifact/m2-train/manifest.json").read_text())
    key = {k: v for k, v in m2["encoder"].items() if k not in {"model", "query_prefix"}}
    if key["revision"] != dense.REVISION or key["corpus"] != manifest["files"]["corpus.jsonl"]:
        raise ValueError("SciFact cache does not match target corpus")
    path = Path("cache/scifact/embeddings") / sha256(canonical(key).encode())
    cached = dense.load_cache(path, key, len(corpus))
    if cached is None:
        raise ValueError("SciFact verified index is missing")
    return dense.ExactIndex(sorted(corpus), cached[0])


def select(scores, thresholds):
    return [
        {"mode": mode, "policy": policy, "budget": budget, "ids": sorted(ids)}
        for policy, values in scores.items()
        for budget in BUDGETS
        for mode, ids in (
            ("exact", exact_selection(values, budget)),
            ("streaming", streaming_selection(values, thresholds[policy][str(budget)])),
        )
    ]


def run(target, root):
    policy, _ = frozen_folds()[target]
    corpus, _, manifest = open_corpus(target)
    queries = target_queries(target, manifest, verified_archive(target, manifest))
    config, raw = load_config(Path("configs/base.yaml"))
    key = {
        "target": target,
        "archive_sha256": manifest["archive_sha256"],
        "config": raw,
        "encoder_revision": dense.REVISION,
        "queries_sha256": sha256(canonical(queries).encode()),
        "global_freeze_sha256": freeze_fingerprint(),
        "encoder_files": dense.model_hashes(MODEL_PATH),
    }
    root.mkdir(parents=True, exist_ok=True)
    vector_path = root / "query_vectors"
    cached = dense.load_cache(vector_path, key, len(queries))
    if cached is None:
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as p:
            _, (vectors, truncate), _ = p.submit(
                encode_in_worker, MODEL_PATH, [], list(queries.values())
            ).result()
        dense.save_cache(vector_path, key, vectors, truncate)
    else:
        vectors, truncate = cached
    lexical = BM25(corpus, config)
    semantic = exact_index(target, corpus, manifest)
    df = document_frequencies(corpus)
    feats, runs = {}, {}
    for qid, vector in zip(queries, vectors, strict=True):
        query = queries[qid]
        bm25 = lexical.search(query, config.top_k)
        bge = semantic.search(vector, config.top_k)
        hybrid = fuse(bm25, bge, config.constant)[: config.top_k]
        feats[qid] = extract(query, bm25, bge, hybrid, df, len(corpus))
        runs[qid] = {
            method: [asdict(hit) for hit in hits]
            for method, hits in zip(("B1", "B2", "B3"), (bm25, bge, hybrid), strict=True)
        }
    gain, risk = predict_weights(policy["weights"], feats)
    scores = policy_scores(feats, gain, risk, dataset=target)
    decisions = select(scores, policy["thresholds"])
    values = {
        "queries.json": queries,
        "rankings.json": runs,
        "features.json": feats,
        "predictions.json": {"gain": gain, "harm": risk, "scores": scores},
        "decisions.json": decisions,
    }
    encoded = {name: canonical(value) + "\n" for name, value in values.items()}
    publish_frozen({root / name: payload for name, payload in encoded.items()})
    atomic_write(
        root / "unlabeled.json",
        canonical(
            {
                **key,
                "status": "predictions_sealed",
                "query_ids": list(queries),
                "truncated_queries": truncate,
                "files": {name: sha256(payload.encode()) for name, payload in encoded.items()},
            }
        )
        + "\n",
    )
    print(f"{target}: sealed frozen decisions for {len(queries)} target queries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=tuple(COUNTS))
    target = parser.parse_args().target
    run(target, ROOT / target)


if __name__ == "__main__":
    main()
