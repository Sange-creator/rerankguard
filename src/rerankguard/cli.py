import argparse
import csv
import io
import json
import logging
import platform
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path
from statistics import mean

import yaml

from rerankguard.artifacts import atomic_write, canonical, rankings_jsonl, sha256
from rerankguard.config import Config, load_config
from rerankguard.data import load_fixture
from rerankguard.evaluation.metrics import MEASURES, evaluate
from rerankguard.retrieval import synthetic
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.schema import RankedList

FIXTURE = Path("tests/fixtures/tiny_beir")
LIBRARIES = ("rerankguard", "numpy", "rank-bm25", "ir-measures", "pytrec-eval-terrier", "PyYAML")
LOG = logging.getLogger(__name__)


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "libraries": {name: version(name) for name in LIBRARIES},
        "device": "cpu",
    }


def git_value(*args: str) -> str | None:
    if not shutil.which("git"):
        return None
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def table(rows: list[dict], columns: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=["dataset", "split", *columns], lineterminator="\n")
    writer.writeheader()
    writer.writerows({"dataset": "tiny_beir", "split": "synthetic", **row} for row in rows)
    return buffer.getvalue()


def smoke(config: Config, raw: dict, path: Path) -> str:
    fixture = load_fixture(FIXTURE)
    vectors = json.loads((FIXTURE / "vectors.json").read_text(encoding="utf-8"))
    if vectors["documents"].keys() != fixture.corpus.keys():
        raise ValueError("synthetic vectors must cover the corpus")
    if vectors["queries"].keys() != fixture.queries.keys():
        raise ValueError("synthetic vectors must cover the queries")

    bm25 = BM25(fixture.corpus, config)
    runs = {name: [] for name in ("bm25", "fake_dense", "rrf", "rrf_union")}
    all_zero = []
    for query, words in sorted(fixture.queries.items()):
        sparse = bm25.search(words, config.top_k)
        dense = synthetic.search(vectors["queries"][query], vectors["documents"], config.top_k)
        union = fuse(sparse, dense, config.constant)
        if all(hit.score == 0 for hit in sparse):
            all_zero.append(query)
        for method, hits in zip(runs, (sparse, dense, union[: config.top_k], union), strict=True):
            runs[method].append(RankedList(query, method, hits))

    serialized = {
        method: rankings_jsonl(
            rankings,
            method,
            set(fixture.queries),
            set(fixture.corpus),
            config.top_k * (2 if method == "rrf_union" else 1),
        )
        for method, rankings in runs.items()
    }
    names = [str(measure) for measure in MEASURES]
    excluded = sorted(q for q, grades in fixture.qrels.items() if not any(grades.values()))
    results, per_query = [], []
    for method, rankings in runs.items():
        if method == "rrf_union":
            continue
        rows = []
        for ranking in rankings:
            metrics = evaluate(ranking, fixture.qrels[ranking.query_id])
            per_query.append(
                {
                    "method": method,
                    "query_id": ranking.query_id,
                    "status": "eligible" if metrics is not None else "no_positive_qrels",
                    **(metrics or {}),
                }
            )
            if metrics is not None:
                rows.append(metrics)
        results.append(
            {
                "method": method,
                "eligible": len(rows),
                "excluded_no_positive": len(excluded),
                **{name: mean(row[name] for row in rows) if rows else None for name in names},
            }
        )

    fixture_hashes = {
        str(item.relative_to(FIXTURE)): sha256(item.read_bytes())
        for item in sorted(FIXTURE.rglob("*"))
        if item.is_file()
    }
    git_status = git_value("status", "--porcelain")
    manifest = {
        **environment(),
        "dataset": "tiny_beir",
        "split": "synthetic",
        "seed": config.seed,
        "config_sha256": sha256(canonical(raw).encode()),
        "fixture_sha256": fixture_hashes,
        "query_ids_sha256": sha256(canonical(sorted(fixture.queries)).encode()),
        "model_revisions": {},
        "commit": git_value("rev-parse", "HEAD"),
        "dirty": None if git_status is None else bool(git_status),
        "bm25_all_zero_queries": all_zero,
        "excluded_no_positive_queries": excluded,
    }
    summary = table(results, ["method", "eligible", "excluded_no_positive", *names])
    path.mkdir(parents=True, exist_ok=False)
    atomic_write(path / "status.json", canonical({"status": "started"}) + "\n")
    try:
        (path / "rankings").mkdir()
        for method, payload in serialized.items():
            atomic_write(path / "rankings" / f"{method}.jsonl", payload)
        atomic_write(path / "manifest.json", canonical(manifest) + "\n")
        atomic_write(path / "resolved_config.yaml", yaml.safe_dump(raw, sort_keys=True))
        atomic_write(
            path / "metrics_per_query.csv",
            table(per_query, ["method", "query_id", "status", *names]),
        )
        atomic_write(path / "summary.csv", summary)
        atomic_write(path / "status.json", canonical({"status": "completed"}) + "\n")
    except OSError as error:
        atomic_write(path / "status.json", canonical({"status": "failed", "error": str(error)}))
        raise
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RerankGuard offline milestones M0 and M1")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("doctor", "smoke"):
        sub = commands.add_parser(command)
        sub.add_argument(
            "--config",
            type=Path,
            default=Path(f"configs/{'base' if command == 'doctor' else 'smoke'}.yaml"),
        )
        sub.add_argument("--run-dir", type=Path, default=Path("runs/synthetic/smoke"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        config, raw = load_config(args.config)
        LOG.info("validated config %s", args.config)
        if args.command == "doctor":
            print(
                canonical(
                    {
                        **environment(),
                        "disk_free_bytes": shutil.disk_usage(Path.cwd()).free,
                        "fixture_present": (FIXTURE / "corpus.jsonl").is_file(),
                        "cache_present": Path("cache").is_dir(),
                        "data_present": Path("data").is_dir(),
                        "synthetic_run_dir": str(args.run_dir),
                    }
                )
            )
        else:
            print("SYNTHETIC ONLY (hand-authored vectors and judgments)")
            print(smoke(config, raw, args.run_dir), end="")
    except (OSError, ValueError, yaml.YAMLError) as error:
        LOG.error("%s", error)
        return 1
    return 0
