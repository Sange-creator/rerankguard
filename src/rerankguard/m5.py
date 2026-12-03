"""Prepare development-only cross-domain inputs and benchmark a small CPU workload."""

import argparse
import json
import multiprocessing
import resource
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.beir_dev import DATASETS, load_retrieval_inputs, prepare, training_overlap
from rerankguard.cli import git_value
from rerankguard.config import load_config
from rerankguard.retrieval import dense, rerank
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.routing.folds import FOLDS, source_inputs
from rerankguard.scifact import encode_in_worker
from rerankguard.splits import load_inputs


def plan(root: Path, output: Path, train_cap: int | None = None) -> None:
    if train_cap is not None and train_cap < 1:
        raise ValueError("training cap must be positive")
    _, _, scifact = load_inputs(root / "scifact" / "development", 42)
    manifests = {"scifact": scifact}
    exclusions: dict[str, list[str]] = {"scifact": []}
    for dataset in DATASETS:
        _, queries, manifest = load_retrieval_inputs(dataset, root / dataset / "development")
        manifests[dataset] = manifest
        exclusions[dataset] = training_overlap(queries, manifest["split"])
    folds = {}
    for target, sources in FOLDS.items():
        fold = {"target": target, "status": "awaiting_source_counterfactuals"}
        for role in ("train", "validation"):
            fold[role] = source_inputs(
                target,
                {
                    dataset: {
                        "dataset": dataset,
                        "split": role,
                        "count": manifests[dataset]["split"][role]["count"],
                        "split_sha256": manifests[dataset]["split"][role]["sha256"],
                        "archive_sha256": manifests[dataset]["archive_sha256"],
                    }
                    for dataset in sources
                },
                role,
            )
        for dataset in sources:
            excluded = exclusions[dataset]
            fit_ids = sorted(set(manifests[dataset]["split"]["train"]["query_ids"]) - set(excluded))
            included = (
                ordered_sample(fit_ids, dataset, "train-cap", train_cap)
                if train_cap is not None
                else fit_ids
            )
            fold["train"][dataset].update(
                {
                    "eligible_before_compute_cap": len(fit_ids),
                    "allowed_ids_sha256": sha256(canonical(fit_ids).encode()),
                    "planned_fit_count": len(included),
                    "planned_fit_ids_sha256": sha256(canonical(sorted(included)).encode()),
                    "excluded_exact_validation_text": excluded,
                }
            )
        folds[target] = fold
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(
        output, canonical({"mode": "input_plan", "train_cap": train_cap, "folds": folds}) + "\n"
    )
    print(f"Wrote {len(folds)} input plans to {output}")


def rerank_in_worker(path: Path, workloads: list[tuple[str, list[str]]]) -> dict:
    start = perf_counter()
    scorer = rerank.CrossEncoder(path)
    model_seconds = perf_counter() - start
    start = perf_counter()
    pair_count = truncated = 0
    for query, texts in workloads:
        scores, dropped = scorer.score(query, texts)
        pair_count += len(scores)
        truncated += dropped
    return {
        "pairs": pair_count,
        "scoring_seconds": perf_counter() - start,
        "load_seconds": model_seconds,
        "truncated_pairs": truncated,
        "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def ordered_sample(ids, dataset, kind, count):
    return sorted(ids, key=lambda value: sha256(f"{dataset}:{kind}:42:{value}".encode()))[:count]


def benchmark(dataset: str, data_dir: Path, output: Path) -> None:
    corpus, queries, manifest = load_retrieval_inputs(dataset, data_dir / dataset / "development")
    model_root = Path("cache/models")
    encoder_path = model_root / "bge-small-en-v1.5" / dense.REVISION
    reranker_path = model_root / "ms-marco-MiniLM-L6-v2" / rerank.REVISION
    encoder_hashes = dense.model_hashes(encoder_path)
    if sha256((reranker_path / "model.safetensors").read_bytes()) != rerank.WEIGHT_HASH:
        raise ValueError("reranker weight hash mismatch")
    ids = sorted(ordered_sample(corpus, dataset, "documents", 512))
    qids = ordered_sample(manifest["split"]["train"]["query_ids"], dataset, "queries", 10)
    config, _ = load_config(Path("configs/base.yaml"))
    worker = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=1, mp_context=worker) as pool:
        (vectors, truncated_docs), (query_vectors, truncated_queries), embedding = pool.submit(
            encode_in_worker,
            encoder_path,
            [corpus[doc] for doc in ids],
            [queries[qid] for qid in qids],
        ).result()
    start = perf_counter()
    lexical = BM25({doc: corpus[doc] for doc in ids}, config)
    index = dense.ExactIndex(ids, vectors)
    workloads = []
    for qid, vector in zip(qids, query_vectors, strict=True):
        text = queries[qid]
        sparse = lexical.search(text, config.top_k)
        semantic = index.search(vector, config.top_k)
        shortlist = fuse(sparse, semantic, config.constant)[: rerank.DEPTH]
        workloads.append((text, [corpus[hit.doc_id] for hit in shortlist]))
    search_seconds = perf_counter() - start
    with ProcessPoolExecutor(max_workers=1, mp_context=worker) as pool:
        scoring = pool.submit(rerank_in_worker, reranker_path, workloads).result()
    if scoring["pairs"] != rerank.DEPTH * len(qids):
        raise ValueError("benchmark pair count mismatch")
    summary = {
        "mode": "capacity_only_sampled_corpus",
        "device": "cpu",
        "dataset": dataset,
        "source_archive_sha256": manifest["archive_sha256"],
        "commit": git_value("rev-parse", "HEAD"),
        "libraries": {name: version(name) for name in ("torch", "transformers", "faiss-cpu")},
        "encoder_revision": dense.REVISION,
        "encoder_files": encoder_hashes,
        "reranker_revision": rerank.REVISION,
        "reranker_weight_sha256": rerank.WEIGHT_HASH,
        "sample_document_ids_sha256": sha256(canonical(ids).encode()),
        "sample_query_ids_sha256": sha256(canonical(qids).encode()),
        "documents": len(ids),
        "queries": len(qids),
        "truncated_documents": truncated_docs,
        "truncated_queries": truncated_queries,
        "embedding": embedding,
        "search_and_index_seconds": search_seconds,
        "reranking": scoring,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(output, canonical(summary) + "\n")
    print(canonical(summary))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "benchmark", "plan"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-dir", type=Path, default=Path("data"))
        if name != "plan":
            sub.add_argument("--dataset", choices=tuple(DATASETS), required=True)
        if name != "prepare":
            sub.add_argument("--output", type=Path, required=True)
        if name == "plan":
            sub.add_argument("--train-cap", type=int)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        root = args.data_dir / args.dataset
        manifest = prepare(args.dataset, root / "source.zip", root / "development")
        print(
            json.dumps(
                {
                    "archive_sha256": manifest["archive_sha256"],
                    "documents": manifest["documents"],
                    "split": {key: value["count"] for key, value in manifest["split"].items()},
                    "normalized_text_overlap": manifest[
                        "official_train_dev_normalized_text_overlap"
                    ],
                }
            )
        )
    elif args.command == "benchmark":
        benchmark(args.dataset, args.data_dir, args.output)
    else:
        plan(args.data_dir, args.output, args.train_cap)


if __name__ == "__main__":
    main()
