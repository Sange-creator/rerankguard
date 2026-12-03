"""Run the SciFact development baseline on CPU."""

import argparse
import json
import logging
import multiprocessing
import resource
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from rerankguard.artifacts import atomic_write, canonical, rankings_jsonl, sha256
from rerankguard.cli import environment, git_value, table
from rerankguard.config import load_config
from rerankguard.evaluation.metrics import MEASURES, evaluate
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.dense import (
    LENGTH,
    MODEL,
    PREFIX,
    REVISION,
    Encoder,
    ExactIndex,
    load_cache,
    model_hashes,
    save_cache,
)
from rerankguard.retrieval.fusion import fuse
from rerankguard.schema import Hit, RankedList
from rerankguard.splits import load_inputs, prepare, qualified_hash, read_judgments

METHODS = ("bm25", "dense", "rrf", "rrf_union")
BATCH, THREADS = 16, 4


def encode_in_worker(model_dir, documents, queries):
    """Load PyTorch in a separate process from FAISS's OpenMP runtime."""
    start = perf_counter()
    encoder = Encoder(model_dir, BATCH, THREADS)
    model_seconds = perf_counter() - start
    start = perf_counter()
    corpus = encoder.encode(documents) if documents else None
    corpus_seconds = perf_counter() - start
    start = perf_counter()
    query_vectors = encoder.encode(queries, PREFIX)
    timings = {
        "model_load_seconds": model_seconds,
        "corpus_encoding_seconds": corpus_seconds if documents else None,
        "query_encoding_seconds": perf_counter() - start,
        "encoder_peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    return corpus, query_vectors, timings


def retrieve(args):
    config, raw = load_config(args.config)
    corpus, queries, data = load_inputs(args.data_dir, config.seed)
    ids = sorted(corpus)
    selected = data["split"][args.split]["query_ids"]
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("limit must be positive")
        selected = sorted(selected, key=lambda q: qualified_hash(q, config.seed))[: args.limit]
    selected = sorted(selected)
    libraries = {
        name: version(name)
        for name in ("torch", "transformers", "tokenizers", "faiss-cpu", "safetensors")
    }
    key = {
        "corpus": data["files"]["corpus.jsonl"],
        "revision": REVISION,
        "files": model_hashes(args.model_dir),
        "libraries": libraries,
        "length": LENGTH,
        "pooling": "cls",
        "dtype": "float32",
        "normalize": True,
        "batch_size": BATCH,
        "threads": THREADS,
        "device": "cpu",
    }
    path = args.run_dir
    path.mkdir(parents=True, exist_ok=False)
    atomic_write(path / "status.json", canonical({"status": "started"}) + "\n")
    try:
        start = perf_counter()
        bm25 = BM25(corpus, config)
        bm25_seconds = perf_counter() - start
        directory = args.cache_dir / sha256(canonical(key).encode())
        start = perf_counter()
        cached = load_cache(directory, key, len(ids))
        cache_read_seconds = perf_counter() - start
        documents = [corpus[doc] for doc in ids] if cached is None else []
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            built, (encoded, truncated_queries), encoding = pool.submit(
                encode_in_worker, args.model_dir, documents, [queries[q] for q in selected]
            ).result()
        if cached is None:
            vectors, truncated = built
            save_cache(directory, key, vectors, truncated)
        else:
            vectors, truncated = cached
        start = perf_counter()
        index = ExactIndex(ids, vectors)
        index_seconds = perf_counter() - start
        start = perf_counter()
        runs = {method: [] for method in METHODS}
        for query, vector in zip(selected, encoded, strict=True):
            sparse = bm25.search(queries[query], config.top_k)
            dense = index.search(vector, config.top_k)
            union = fuse(sparse, dense, config.constant)
            for method, hits in zip(
                METHODS, (sparse, dense, union[: config.top_k], union), strict=True
            ):
                runs[method].append(RankedList(query, method, hits))
        query_seconds = perf_counter() - start

        (path / "rankings").mkdir()
        run_hashes = {}
        for method, rows in runs.items():
            payload = rankings_jsonl(
                rows,
                method,
                set(selected),
                set(corpus),
                config.top_k * (2 if method == "rrf_union" else 1),
                dataset="scifact",
                split=args.split,
            )
            atomic_write(path / "rankings" / f"{method}.jsonl", payload)
            run_hashes[method] = sha256(payload.encode())
        manifest = {
            **environment(),
            "dataset": "scifact",
            "split": args.split,
            "queries": selected,
            "seed": config.seed,
            "top_k": config.top_k,
            "rankings_sha256": run_hashes,
            "data_sha256": data["archive_sha256"],
            "split_sha256": data["split"][args.split]["sha256"],
            "selected_sha256": sha256(canonical(selected).encode()),
            "config_sha256": sha256(canonical(raw).encode()),
            "commit": git_value("rev-parse", "HEAD"),
            "dirty_tracked": bool(git_value("status", "--porcelain", "-uno")),
            "encoder": {"model": MODEL, "query_prefix": PREFIX, **key},
            "backend": "faiss_index_flat_ip",
            "cache_hit": cached is not None,
            "truncated_documents": truncated,
            "truncated_queries": truncated_queries,
            "bm25_build_seconds": bm25_seconds,
            **encoding,
            "cache_read_seconds": cache_read_seconds,
            "faiss_build_seconds": index_seconds,
            "query_retrieval_seconds": query_seconds,
            "search_peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        atomic_write(path / "resolved_config.json", canonical(raw) + "\n")
        atomic_write(path / "manifest.json", canonical(manifest) + "\n")
        atomic_write(path / "status.json", canonical({"status": "retrieved"}) + "\n")
        print(f"Retrieved {len(selected)} SciFact {args.split} queries into {path}")
    except Exception as error:
        atomic_write(path / "status.json", canonical({"status": "failed", "error": str(error)}))
        raise


def evaluate_run(args):
    status = json.loads((args.run_dir / "status.json").read_text())["status"]
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    if (
        status != "retrieved"
        or manifest["dataset"] != "scifact"
        or manifest["split"] not in ("train", "validation")
    ):
        raise ValueError("expected a completed development retrieval")
    corpus, _, data = load_inputs(args.data_dir, manifest["seed"])
    split = manifest["split"]
    expected = data["split"][split]
    selected = set(manifest["queries"])
    if (
        manifest["data_sha256"] != data["archive_sha256"]
        or manifest["split_sha256"] != expected["sha256"]
        or not selected
        or not selected.issubset(expected["query_ids"])
        or manifest["selected_sha256"] != sha256(canonical(sorted(selected)).encode())
    ):
        raise ValueError("run does not match the development manifest")
    payload = (args.data_dir / "train.tsv").read_bytes()
    if sha256(payload) != data["files"]["train.tsv"]:
        raise ValueError("development judgments hash mismatch")
    judgments = read_judgments(payload.decode())
    measures = [str(measure) for measure in MEASURES]
    summary, per_query = [], []
    for method in METHODS:
        payload = (args.run_dir / "rankings" / f"{method}.jsonl").read_bytes()
        if sha256(payload) != manifest["rankings_sha256"][method]:
            raise ValueError(f"ranking hash mismatch: {method}")
        rankings = []
        for line in payload.splitlines():
            row = json.loads(line)
            if row["dataset"] != "scifact" or row["split"] != split:
                raise ValueError("ranking dataset or split mismatch")
            rankings.append(
                RankedList(row["query_id"], row["method"], tuple(Hit(**hit) for hit in row["hits"]))
            )
        rankings_jsonl(
            rankings,
            method,
            selected,
            set(corpus),
            manifest["top_k"] * (2 if method == "rrf_union" else 1),
            dataset="scifact",
            split=split,
        )
        if method == "rrf_union":
            continue
        rows = []
        for ranking in rankings:
            query = ranking.query_id
            values = evaluate(ranking, judgments[query])
            per_query.append(
                {
                    "dataset": "scifact",
                    "split": split,
                    "method": method,
                    "query_id": query,
                    "status": "eligible" if values is not None else "no_positive_qrels",
                    **(values or {}),
                }
            )
            if values is not None:
                rows.append(values)
        summary.append(
            {
                "dataset": "scifact",
                "split": split,
                "method": method,
                "eligible": len(rows),
                "excluded_no_positive": len(selected) - len(rows),
                **{
                    metric: mean(row[metric] for row in rows) if rows else None
                    for metric in measures
                },
            }
        )
    result = table(summary, ["method", "eligible", "excluded_no_positive", *measures])
    atomic_write(args.run_dir / "summary.csv", result)
    atomic_write(
        args.run_dir / "metrics_per_query.csv",
        table(per_query, ["method", "query_id", "status", *measures]),
    )
    atomic_write(args.run_dir / "status.json", canonical({"status": "completed"}) + "\n")
    print(result, end="")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--archive", type=Path, default=Path("data/scifact/source.zip"))
    for command in ("prepare", "retrieve", "evaluate"):
        sub = prep if command == "prepare" else commands.add_parser(command)
        sub.add_argument("--data-dir", type=Path, default=Path("data/scifact/development"))
        if command != "evaluate":
            sub.add_argument("--config", type=Path, default=Path("configs/scifact.yaml"))
        if command != "prepare":
            sub.add_argument("--run-dir", type=Path, required=True)
        if command == "retrieve":
            sub.add_argument(
                "--model-dir", type=Path, default=Path("cache/models/bge-small-en-v1.5") / REVISION
            )
            sub.add_argument("--cache-dir", type=Path, default=Path("cache/scifact/embeddings"))
            sub.add_argument("--split", choices=("train", "validation"), required=True)
            sub.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            config, _ = load_config(args.config)
            manifest = prepare(args.archive, args.data_dir, config.seed)
            print("SciFact documents:", manifest["documents"])
            for name, split in manifest["split"].items():
                print(f"{name}: {split['count']} queries, SHA-256 {split['sha256']}")
        elif args.command == "retrieve":
            retrieve(args)
        else:
            evaluate_run(args)
    except (OSError, ValueError, KeyError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
