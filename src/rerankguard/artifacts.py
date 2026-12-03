"""Validate and serialize ordered ranking data without rewriting raw scores."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from rerankguard.schema import RankedList, validate_hits


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def atomic_write(path: Path, content: str) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            file.write(content.encode("utf-8"))
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def rankings_jsonl(
    rows: Iterable[RankedList],
    method: str,
    query_ids: set[str],
    doc_ids: set[str],
    limit: int,
    *,
    dataset: str = "tiny_beir",
    split: str = "synthetic",
) -> str:
    seen = set()
    records = []
    for row in sorted(rows, key=lambda r: r.query_id):
        if row.method != method or row.query_id not in query_ids or row.query_id in seen:
            raise ValueError("unexpected method or unknown/duplicate query")
        validate_hits(row.hits)
        if len(row.hits) > limit or any(hit.doc_id not in doc_ids for hit in row.hits):
            raise ValueError("ranking exceeds cutoff or contains unknown document")
        seen.add(row.query_id)
        records.append(canonical({"dataset": dataset, "split": split, **asdict(row)}))
    if seen != query_ids:
        raise ValueError("missing expected query rankings")
    return "".join(record + "\n" for record in records)
