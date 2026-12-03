"""Run SciFact development counterfactuals with a fixed reranking shortlist."""

import argparse
import json
import logging
import resource
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from rerankguard.artifacts import atomic_write, canonical, rankings_jsonl, sha256
from rerankguard.cli import git_value
from rerankguard.retrieval.rerank import (
    BATCH,
    DEPTH,
    MODEL,
    REVISION,
    THREADS,
    WEIGHT_HASH,
    CrossEncoder,
    reorder,
)
from rerankguard.schema import Hit, RankedList
from rerankguard.splits import load_inputs, qualified_hash

SYSTEMS = {"B1": "bm25", "B2": "dense", "B3": "rrf"}
COUNTERFACTUALS = {"B4": "B2", "B5": "B3"}


def read_rankings(root: Path, data: dict, corpus: dict) -> tuple[dict, dict]:
    manifest = json.loads((root / "manifest.json").read_text())
    status = json.loads((root / "status.json").read_text())
    split = manifest["split"]
    if status["status"] != "completed" or split not in ("train", "validation"):
        raise ValueError("expected completed development retrieval")
    expected = data["split"][split]
    queries = set(manifest["queries"])
    if (
        manifest["dataset"] != "scifact"
        or manifest["data_sha256"] != data["archive_sha256"]
        or manifest["split_sha256"] != expected["sha256"]
        or not queries
        or not queries.issubset(expected["query_ids"])
        or manifest["selected_sha256"] != sha256(canonical(sorted(queries)).encode())
    ):
        raise ValueError("M2 run does not match the development manifest")
    rankings = {}
    for system, method in SYSTEMS.items():
        payload = (root / "rankings" / f"{method}.jsonl").read_bytes()
        if sha256(payload) != manifest["rankings_sha256"][method]:
            raise ValueError(f"ranking hash mismatch: {method}")
        rows = []
        for line in payload.splitlines():
            row = json.loads(line)
            if row["dataset"] != "scifact" or row["split"] != split:
                raise ValueError("ranking dataset or split mismatch")
            rows.append(
                RankedList(row["query_id"], row["method"], tuple(Hit(**hit) for hit in row["hits"]))
            )
        rankings_jsonl(
            rows, method, queries, set(corpus), manifest["top_k"], dataset="scifact", split=split
        )
        rankings[system] = {row.query_id: row.hits for row in rows}
    return manifest, rankings


def run(args):
    corpus, queries, data = load_inputs(args.data_dir, 42)
    baseline, rankings = read_rankings(args.baseline, data, corpus)
    if args.limit < 1:
        raise ValueError("limit must be positive")
    selected = sorted(baseline["queries"], key=lambda q: qualified_hash(q, 42))[: args.limit]
    model_files = {
        path.name: sha256(path.read_bytes())
        for path in sorted(args.model_dir.iterdir())
        if path.is_file() and path.suffix in {".json", ".safetensors", ".txt"}
    }
    if model_files.get("model.safetensors") != WEIGHT_HASH:
        raise ValueError("MiniLM weights do not match the published SHA-256")
    args.run_dir.mkdir(parents=True, exist_ok=False)
    status = args.run_dir / "status.json"
    atomic_write(status, canonical({"status": "started"}) + "\n")
    try:
        start = perf_counter()
        scorer = CrossEncoder(args.model_dir)
        model_seconds = perf_counter() - start
        rows = []
        for qid in selected:
            for system, before in COUNTERFACTUALS.items():
                base = rankings[before][qid]
                start = perf_counter()
                texts = [corpus[hit.doc_id] for hit in base[:DEPTH]]
                scores, truncated = scorer.score(queries[qid], texts)
                score_seconds = perf_counter() - start
                start = perf_counter()
                hits = reorder(base, scores)
                rows.append(
                    {
                        "query_id": qid,
                        "system": system,
                        "logits_in_original_order": scores,
                        "hits": [asdict(hit) for hit in hits],
                        "reranked_depth": len(scores),
                        "truncated_pairs": truncated,
                        "scoring_seconds": score_seconds,
                        "reordering_seconds": perf_counter() - start,
                    }
                )
            if len(rows) % 20 == 0:
                print(f"{baseline['split']}: {len(rows) // 2}/{len(selected)} queries", flush=True)
        payload = "".join(canonical(row) + "\n" for row in rows)
        atomic_write(args.run_dir / "reranked.jsonl", payload)
        manifest = {
            "dataset": "scifact",
            "split": baseline["split"],
            "queries": selected,
            "seed": 42,
            "archive_sha256": data["archive_sha256"],
            "split_sha256": baseline["split_sha256"],
            "baseline_manifest_sha256": sha256((args.baseline / "manifest.json").read_bytes()),
            "reranked_sha256": sha256(payload.encode()),
            "model": MODEL,
            "revision": REVISION,
            "model_files": model_files,
            "device": "cpu",
            "threads": THREADS,
            "batch_size": BATCH,
            "max_length": scorer.length,
            "depth": DEPTH,
            "load_seconds": model_seconds,
            "pairs": sum(row["reranked_depth"] for row in rows),
            "truncated_pairs": sum(row["truncated_pairs"] for row in rows),
            "peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "libraries": {name: version(name) for name in ("torch", "transformers", "tokenizers")},
            "commit": git_value("rev-parse", "HEAD"),
        }
        atomic_write(args.run_dir / "manifest.json", canonical(manifest) + "\n")
        atomic_write(status, canonical({"status": "reranked"}) + "\n")
    except Exception as error:
        atomic_write(status, canonical({"status": "failed", "error": str(error)}) + "\n")
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("rerank", "evaluate"):
        sub = commands.add_parser(command)
        sub.add_argument("--baseline", required=True, type=Path)
        sub.add_argument("--run-dir", required=True, type=Path)
        sub.add_argument("--data-dir", type=Path, default=Path("data/scifact/development"))
        if command == "rerank":
            sub.add_argument("--limit", type=int, default=20)
            sub.add_argument(
                "--model-dir",
                type=Path,
                default=(Path("cache/models/ms-marco-MiniLM-L6-v2") / REVISION),
            )
    args = parser.parse_args(argv)
    try:
        if args.command == "rerank":
            run(args)
        else:
            from rerankguard.evaluation.counterfactual import evaluate_run

            evaluate_run(args)
    except (OSError, ValueError, KeyError) as error:
        logging.error("%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
