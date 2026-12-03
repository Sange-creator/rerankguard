"""Generate resumable source-development features and hybrid counterfactuals."""

import argparse
import json
import multiprocessing
import resource
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.beir_dev import DATASETS, load_retrieval_inputs, training_overlap
from rerankguard.cli import git_value
from rerankguard.config import load_config
from rerankguard.evaluation.counterfactual import metric_row
from rerankguard.m5 import ordered_sample
from rerankguard.m5_index import MODEL_PATH, chunks
from rerankguard.retrieval import dense, rerank
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.routing.features import VERSION, document_frequencies, extract
from rerankguard.routing.policy import Label
from rerankguard.schema import Hit
from rerankguard.scifact import encode_in_worker
from rerankguard.splits import read_judgments

CAP = 2000
RERANKER_PATH = Path("cache/models/ms-marco-MiniLM-L6-v2") / rerank.REVISION


def chosen_ids(dataset: str, split: str, queries: dict, manifest: dict) -> list[str]:
    if split not in ("train", "validation"):
        raise ValueError("source scoring only accepts development splits")
    ids = manifest["split"][split]["query_ids"]
    if split == "train":
        eligible = set(ids) - set(training_overlap(queries, manifest["split"]))
        ids = ordered_sample(eligible, dataset, "train-cap", CAP)
    return sorted(ids)


def hit_list(rows) -> tuple[Hit, ...]:
    return tuple(Hit(**row) for row in rows)


def open_checkpoint(path: Path, qid: str, fingerprint: str, corpus: dict):
    wrapper = json.loads(path.read_text())
    row = wrapper["row"]
    if (
        row["query_id"] != qid
        or row["fingerprint"] != fingerprint
        or wrapper["sha256"] != sha256(canonical(row).encode())
    ):
        raise ValueError(f"checkpoint fingerprint or hash mismatch: {qid}")
    base = hit_list(row["hybrid"])
    after = hit_list(row["after"])
    if (
        rerank.reorder(base, row["logits"]) != after
        or row["pairs"] != len(row["logits"])
        or any(hit.doc_id not in corpus for hit in base)
    ):
        raise ValueError(f"invalid shortlist checkpoint: {qid}")
    return row


def document_index(corpus, manifest):
    arrays, ids = [], []
    for path, key, selected in chunks(corpus, manifest):
        cached = dense.load_cache(path, key, len(selected))
        if cached is None:
            raise ValueError(f"missing verified embedding chunk: {path}")
        vectors, _ = cached
        arrays.append(vectors)
        ids.extend(selected)
    return dense.ExactIndex(ids, np.concatenate(arrays))


def input_fingerprint(data, dataset, split, qids):
    model = {
        path.name: sha256(path.read_bytes())
        for path in sorted(RERANKER_PATH.iterdir())
        if path.is_file() and path.suffix in (".json", ".txt", ".safetensors")
    }
    if model.get("model.safetensors") != rerank.WEIGHT_HASH:
        raise ValueError("reranker weight hash mismatch")
    _, config = load_config(Path("configs/base.yaml"))
    payload = {
        "dataset": dataset,
        "split": split,
        "archive": data["archive_sha256"],
        "corpus": data["files"]["corpus.jsonl"],
        "queries": data["files"]["queries.jsonl"],
        "split_sha256": data["split"][split]["sha256"],
        "query_ids": qids,
        "encoder_revision": dense.REVISION,
        "encoder_files": dense.model_hashes(MODEL_PATH),
        "reranker_revision": rerank.REVISION,
        "reranker_files": model,
        "rerank_depth": rerank.DEPTH,
        "rerank_length": rerank.LENGTH,
        "rerank_batch": rerank.BATCH,
        "threads": rerank.THREADS,
        "feature_version": VERSION,
        "libraries": {
            name: version(name)
            for name in ("torch", "transformers", "tokenizers", "faiss-cpu", "rank-bm25")
        },
        "config": config,
    }
    return payload, sha256(canonical(payload).encode())


def prerank(root, corpus, queries, data, qids, key):
    worker = multiprocessing.get_context("spawn")
    query_key = {"source": key, "prefix": dense.PREFIX}
    vectors_path = root / "query_vectors"
    if vectors_path.exists() and not (vectors_path / "manifest.json").exists():
        vectors_path.rename(
            vectors_path.with_name(f"query_vectors.incomplete-{vectors_path.stat().st_mtime_ns}")
        )
    cached = dense.load_cache(vectors_path, query_key, len(qids))
    if cached is None:
        with ProcessPoolExecutor(max_workers=1, mp_context=worker) as pool:
            _, (vectors, truncated), _ = pool.submit(
                encode_in_worker, MODEL_PATH, [], [queries[qid] for qid in qids]
            ).result()
        dense.save_cache(vectors_path, query_key, vectors, truncated)
    else:
        vectors, _ = cached
    config, _ = load_config(Path("configs/base.yaml"))
    lexical = BM25(corpus, config)
    exact = document_index(corpus, data)
    df = document_frequencies(corpus)
    return vectors, config, lexical, exact, df


def init_reranker():
    global _SCORER
    _SCORER = rerank.CrossEncoder(RERANKER_PATH)


def score(query, texts):
    return _SCORER.score(query, texts)


_SCORER: rerank.CrossEncoder


def generate(dataset, split, data_path, root):
    corpus, queries, data = load_retrieval_inputs(dataset, data_path)
    qids = chosen_ids(dataset, split, queries, data)
    inputs, fingerprint = input_fingerprint(data, dataset, split, qids)
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "inputs.json"
    if metadata.exists():
        if json.loads(metadata.read_text()) != inputs:
            raise ValueError("source run inputs changed; choose a new run directory")
    else:
        atomic_write(metadata, canonical(inputs) + "\n")
    checkpoint = root / "rows"
    checkpoint.mkdir(exist_ok=True)
    pending = []
    for qid in qids:
        path = checkpoint / (sha256(qid.encode()) + ".json")
        if path.exists():
            open_checkpoint(path, qid, fingerprint, corpus)
        else:
            pending.append((qid, path))
    print(
        f"{dataset}/{split}: {len(qids) - len(pending)}/{len(qids)} verified checkpoints",
        flush=True,
    )
    if pending:
        vectors, config, lexical, exact, df = prerank(
            root, corpus, queries, data, qids, fingerprint
        )
        by_id = dict(zip(qids, vectors, strict=True))
        worker = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=1, mp_context=worker, initializer=init_reranker
        ) as pool:
            for i, (qid, path) in enumerate(pending, len(qids) - len(pending) + 1):
                text = queries[qid]
                start = perf_counter()
                sparse = lexical.search(text, config.top_k)
                semantic = exact.search(by_id[qid], config.top_k)
                base = fuse(sparse, semantic, config.constant)[: config.top_k]
                features = extract(text, sparse, semantic, base, df, len(corpus))
                retrieval_seconds = perf_counter() - start
                start = perf_counter()
                logits, truncated = pool.submit(
                    score, text, [corpus[hit.doc_id] for hit in base[: rerank.DEPTH]]
                ).result()
                after = rerank.reorder(base, logits)
                row = {
                    "query_id": qid,
                    "fingerprint": fingerprint,
                    "features": features,
                    "hybrid": [asdict(hit) for hit in base],
                    "after": [asdict(hit) for hit in after],
                    "logits": logits,
                    "pairs": len(logits),
                    "truncated_pairs": truncated,
                    "retrieval_seconds": retrieval_seconds,
                    "scoring_seconds": perf_counter() - start,
                }
                atomic_write(
                    path, canonical({"row": row, "sha256": sha256(canonical(row).encode())}) + "\n"
                )
                if i % 25 == 0 or i == len(qids):
                    print(f"{dataset}/{split}: {i}/{len(qids)} counterfactuals", flush=True)
    atomic_write(
        root / "scored.json",
        canonical(
            {
                "status": "scored",
                "dataset": dataset,
                "split": split,
                "fingerprint": fingerprint,
                "queries": len(qids),
                "commit": git_value("rev-parse", "HEAD"),
                "search_peak_rss_raw": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
        )
        + "\n",
    )


def evaluate(dataset, split, data_path, root):
    corpus, queries, data = load_retrieval_inputs(dataset, data_path)
    qids = chosen_ids(dataset, split, queries, data)
    inputs, fingerprint = input_fingerprint(data, dataset, split, qids)
    if (
        json.loads((root / "inputs.json").read_text()) != inputs
        or json.loads((root / "scored.json").read_text())["fingerprint"] != fingerprint
    ):
        raise ValueError("source counterfactuals do not match evaluation inputs")
    qrel_name = {"train": "train.tsv", "validation": "validation.tsv"}[split]
    judgments = (data_path / qrel_name).read_bytes()
    if sha256(judgments) != data["files"][qrel_name]:
        raise ValueError("development judgment checksum mismatch")
    qrels = read_judgments(judgments.decode())
    labels, features = {}, {}
    pairs = truncated = 0
    retrieval_seconds = scoring_seconds = 0.0
    for qid in qids:
        row = open_checkpoint(
            root / "rows" / (sha256(qid.encode()) + ".json"), qid, fingerprint, corpus
        )
        before = metric_row(qid, "B3", hit_list(row["hybrid"]), qrels[qid])
        after = metric_row(qid, "B5", hit_list(row["after"]), qrels[qid])
        if before is None or after is None:
            raise ValueError("expected positive source development judgments")
        if before["R@100"] != after["R@100"]:
            raise ValueError("reranked candidate coverage changed")
        b3, b5 = before["nDCG@10"], after["nDCG@10"]
        labels[qid] = asdict(Label(b3, b5, b5 - b3))
        features[qid] = row["features"]
        pairs += row["pairs"]
        truncated += row["truncated_pairs"]
        retrieval_seconds += row["retrieval_seconds"]
        scoring_seconds += row["scoring_seconds"]
    outputs = {}
    for name, value in (("features", features), ("labels", labels)):
        payload = canonical(value) + "\n"
        atomic_write(root / f"{name}.json", payload)
        outputs[name] = sha256(payload.encode())
    atomic_write(
        root / "completed.json",
        canonical(
            {
                "status": "completed",
                "dataset": dataset,
                "split": split,
                "fingerprint": fingerprint,
                "archive_sha256": data["archive_sha256"],
                "split_sha256": data["split"][split]["sha256"],
                "query_ids_sha256": sha256(canonical(qids).encode()),
                "queries": len(qids),
                "outputs": outputs,
                "pairs": pairs,
                "truncated_pairs": truncated,
                "retrieval_seconds": retrieval_seconds,
                "scoring_seconds": scoring_seconds,
            }
        )
        + "\n",
    )
    print(f"{dataset}/{split}: evaluated {len(qids)} queries ({pairs} scored pairs)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("generate", "evaluate"))
    parser.add_argument("dataset", choices=tuple(DATASETS))
    parser.add_argument("split", choices=("train", "validation"))
    args = parser.parse_args()
    data = Path("data") / args.dataset / "development"
    root = Path("runs/cross-domain/source") / args.dataset / args.split
    job = generate if args.command == "generate" else evaluate
    job(args.dataset, args.split, data, root)


if __name__ == "__main__":
    main()
