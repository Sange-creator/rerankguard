"""Read the checked-in synthetic fixture by explicit filenames."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Fixture:
    corpus: dict[str, str]
    queries: dict[str, str]
    qrels: dict[str, dict[str, int]]


def read_jsonl(path: Path, *, corpus: bool = False) -> dict[str, str]:
    records = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"expected a JSON object in {path.name}")
        key, text, title = row.get("_id"), row.get("text"), row.get("title", "")
        if not isinstance(key, str) or not key.strip() or key in records:
            raise ValueError(f"invalid or duplicate ID in {path.name}: {key!r}")
        if not isinstance(text, str) or (corpus and not isinstance(title, str)):
            raise ValueError(f"invalid text or title in {path.name}")
        if not corpus and not text.strip():
            raise ValueError(f"blank query in {path.name}")
        records[key] = f"{title}\n{text}" if corpus and title else text
    if not records:
        raise ValueError(f"{path.name} is empty")
    return records


def load_fixture(root: Path) -> Fixture:
    corpus = read_jsonl(root / "corpus.jsonl", corpus=True)
    queries = read_jsonl(root / "queries.jsonl")
    qrels = {query: {} for query in queries}
    with (root / "qrels" / "synthetic.tsv").open(encoding="utf-8", newline="") as file:
        rows = csv.reader(file, delimiter="\t")
        if next(rows, None) != ["query-id", "corpus-id", "score"]:
            raise ValueError("unexpected qrels header")
        for query, doc, raw_grade in rows:
            if query not in queries or doc not in corpus:
                raise ValueError("qrel references an unknown query or document")
            grade = int(raw_grade)
            if grade < 0 or grade != qrels[query].get(doc, grade):
                raise ValueError("negative grade or conflicting duplicate qrel")
            qrels[query][doc] = grade
    return Fixture(corpus, queries, qrels)
