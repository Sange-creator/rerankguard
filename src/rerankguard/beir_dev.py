"""Prepare only the official BEIR development members for NFCorpus and FiQA."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.data import read_jsonl
from rerankguard.splits import normalized, read_judgments

BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"
DATASETS = {
    "nfcorpus": ("a89dba18a62ef92f7d323ec890a0d38d", 3633),
    "fiqa": ("17918ed23cd04fb15047f73e6c3bd9d9", 57638),
}
MEMBERS = {"train": "train", "validation": "dev"}


def split_entry(ids: set[str]) -> dict:
    ordered = sorted(ids)
    return {"query_ids": ordered, "count": len(ids), "sha256": sha256(canonical(ordered).encode())}


def prepare(dataset: str, archive: Path, output: Path) -> dict:
    expected_md5, doc_count = DATASETS[dataset]
    with archive.open("rb") as stream:
        md5 = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
        if md5 != expected_md5:
            raise ValueError(f"{dataset} archive does not match BEIR catalogue MD5")
        stream.seek(0)
        archive_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    with ZipFile(archive) as source:
        corpus = source.read(f"{dataset}/corpus.jsonl").decode()
        rel_payloads = {
            split: source.read(f"{dataset}/qrels/{member}.tsv").decode()
            for split, member in MEMBERS.items()
        }
        qrels = {split: read_judgments(text) for split, text in rel_payloads.items()}
        allowed_ids = set().union(*(set(rows) for rows in qrels.values()))
        with source.open(f"{dataset}/queries.jsonl") as stream:
            queries = [row for line in stream if (row := json.loads(line))["_id"] in allowed_ids]
    if qrels["train"].keys() & qrels["validation"].keys():
        raise ValueError("official development split query IDs overlap")
    output.mkdir(parents=True, exist_ok=False)
    files = {
        "corpus.jsonl": corpus,
        "queries.jsonl": "".join(canonical(row) + "\n" for row in queries),
        "train.tsv": rel_payloads["train"],
        "validation.tsv": rel_payloads["validation"],
    }
    for name, text in files.items():
        atomic_write(output / name, text)
    documents = read_jsonl(output / "corpus.jsonl", corpus=True)
    query_texts = read_jsonl(output / "queries.jsonl")
    if len(documents) != doc_count or query_texts.keys() != allowed_ids:
        raise ValueError("BEIR corpus count or query coverage mismatch")
    splits = {}
    for split, rows in qrels.items():
        if not rows or any(
            doc not in documents for judgments in rows.values() for doc in judgments
        ):
            raise ValueError("empty split or unknown document in development judgments")
        splits[split] = split_entry(set(rows)) | {
            "official_member": MEMBERS[split],
            "without_positive": sum(not any(judgments.values()) for judgments in rows.values()),
        }
    query_groups = {
        split: {normalized(query_texts[qid]) for qid in rows} for split, rows in qrels.items()
    }
    manifest = {
        "dataset": dataset,
        "source": f"{BASE_URL}/{dataset}.zip",
        "archive_md5": md5,
        "archive_sha256": archive_sha,
        "documents": len(documents),
        "split": splits,
        "official_train_dev_normalized_text_overlap": len(
            query_groups["train"] & query_groups["validation"]
        ),
        "files": {name: sha256(text.encode()) for name, text in files.items()},
    }
    atomic_write(output / "manifest.json", canonical(manifest) + "\n")
    return manifest


def training_overlap(queries: dict[str, str], slices: dict) -> list[str]:
    validation_text = {normalized(queries[qid]) for qid in slices["validation"]["query_ids"]}
    return sorted(
        qid for qid in slices["train"]["query_ids"] if normalized(queries[qid]) in validation_text
    )


def load_retrieval_inputs(dataset: str, root: Path) -> tuple[dict, dict, dict]:
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest["dataset"] != dataset
        or manifest["archive_md5"] != DATASETS[dataset][0]
        or manifest["split"].keys() != MEMBERS.keys()
    ):
        raise ValueError("invalid development manifest")
    for name in ("corpus.jsonl", "queries.jsonl"):
        if sha256((root / name).read_bytes()) != manifest["files"][name]:
            raise ValueError(f"input file hash mismatch: {name}")
    corpus = read_jsonl(root / "corpus.jsonl", corpus=True)
    queries = read_jsonl(root / "queries.jsonl")
    seen: set[str] = set()
    for split, entry in manifest["split"].items():
        ids = set(entry["query_ids"])
        expected = split_entry(ids)
        if (
            entry["official_member"] != MEMBERS[split]
            or not ids
            or ids & seen
            or any(entry[key] != value for key, value in expected.items())
        ):
            raise ValueError(f"invalid development split: {split}")
        seen.update(ids)
    if seen != queries.keys() or len(corpus) != DATASETS[dataset][1]:
        raise ValueError("development coverage mismatch")
    return corpus, queries, manifest
