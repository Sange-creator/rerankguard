"""Construct SciFact development inputs without opening any test judgments."""

import csv
import hashlib
import io
import json
import unicodedata
from pathlib import Path
from zipfile import ZipFile

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.data import read_jsonl

SOURCE = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
MD5 = "5f7d1de60b170fc8027bb7898e2efca1"


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def qualified_hash(query: str, seed: int) -> str:
    return sha256(f"scifact:{seed}:{query}".encode())


def assignments(queries: dict[str, str], seed: int) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for query, text in sorted(queries.items()):
        groups.setdefault(normalized(text), []).append(query)
    ordered = sorted(groups.values(), key=lambda group: qualified_hash(group[0], seed))
    validation = []
    train = []
    target = round(len(queries) * 0.2)
    for group in ordered:
        (validation if len(validation) < target else train).extend(group)
    if not train or not validation:
        raise ValueError("development split requires nonempty train and validation")
    return {"train": sorted(train), "validation": sorted(validation)}


def read_judgments(text: str) -> dict[str, dict[str, int]]:
    rows = csv.reader(io.StringIO(text), delimiter="\t")
    if next(rows, None) != ["query-id", "corpus-id", "score"]:
        raise ValueError("unexpected qrel header")
    judgments: dict[str, dict[str, int]] = {}
    for query, doc, grade_text in rows:
        grade = int(grade_text)
        entries = judgments.setdefault(query, {})
        if not query.strip() or not doc.strip() or grade < 0 or entries.get(doc, grade) != grade:
            raise ValueError("invalid or conflicting judgment")
        entries[doc] = grade
    return judgments


def prepare(archive: Path, output: Path, seed: int) -> dict:
    with archive.open("rb") as handle:
        if (
            hashlib.file_digest(handle, lambda: hashlib.md5(usedforsecurity=False)).hexdigest()
            != MD5
        ):
            raise ValueError("SciFact archive failed the BEIR catalogue MD5 check")
        handle.seek(0)
        source_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    with ZipFile(archive) as source:
        corpus_payload = source.read("scifact/corpus.jsonl").decode("utf-8")
        train_payload = source.read("scifact/qrels/train.tsv").decode("utf-8")
        judgments = read_judgments(train_payload)
        with source.open("scifact/queries.jsonl") as queries:
            rows = (json.loads(line) for line in queries)
            selected = [row for row in rows if row.get("_id") in judgments]

    output.mkdir(parents=True, exist_ok=False)
    corpus_path = output / "corpus.jsonl"
    query_path = output / "queries.jsonl"
    atomic_write(corpus_path, corpus_payload)
    atomic_write(query_path, "".join(canonical(row) + "\n" for row in selected))
    corpus = read_jsonl(corpus_path, corpus=True)
    queries = read_jsonl(query_path)
    if len(corpus) != 5183 or queries.keys() != judgments.keys():
        raise ValueError("SciFact corpus count or development query coverage mismatch")
    if any(doc not in corpus for docs in judgments.values() for doc in docs):
        raise ValueError("SciFact judgments reference unknown documents")
    split = {
        name: {"query_ids": ids, "count": len(ids), "sha256": sha256(canonical(ids).encode())}
        for name, ids in assignments(queries, seed).items()
    }
    atomic_write(output / "train.tsv", train_payload)
    manifest = {
        "dataset": "scifact",
        "source": SOURCE,
        "seed": seed,
        "archive_md5": MD5,
        "archive_sha256": source_hash,
        "documents": len(corpus),
        "split": split,
        "files": {
            name: sha256((output / name).read_bytes())
            for name in ("corpus.jsonl", "queries.jsonl", "train.tsv")
        },
    }
    atomic_write(output / "manifest.json", canonical(manifest) + "\n")
    return manifest


def load_inputs(root: Path, seed: int) -> tuple[dict, dict, dict]:
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["dataset"] != "scifact" or manifest["seed"] != seed:
        raise ValueError("wrong dataset or seed in development manifest")
    for name in ("corpus.jsonl", "queries.jsonl"):
        if sha256((root / name).read_bytes()) != manifest["files"][name]:
            raise ValueError(f"development input hash mismatch: {name}")
    corpus = read_jsonl(root / "corpus.jsonl", corpus=True)
    queries = read_jsonl(root / "queries.jsonl")
    for name, ids in assignments(queries, seed).items():
        entry = manifest["split"][name]
        if entry != {
            "query_ids": ids,
            "count": len(ids),
            "sha256": sha256(canonical(ids).encode()),
        }:
            raise ValueError(f"invalid development split: {name}")
    return corpus, queries, manifest
