"""Run a synthetic demo or export the verified text-free benchmark aggregates."""

import argparse
import csv
import json
from pathlib import Path

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.cli import FIXTURE
from rerankguard.config import load_config
from rerankguard.data import load_fixture
from rerankguard.evaluation.metrics import evaluate
from rerankguard.retrieval import synthetic
from rerankguard.retrieval.bm25 import BM25
from rerankguard.retrieval.fusion import fuse
from rerankguard.schema import Hit, RankedList

RESULT = Path("results/heldout_m6")
AUDITED_RUN = "d93294baf7852d12242303afde3016ed4e0262bc2b8cf561804067a2ff1b1226"
FREEZE = "327e7b8c84718b64ed811fe3ecd762cef1d470cb4e7b1d1f0ef7da22e0740f1b"
COPY = ("intervals.json", "summary.csv", "exact_budget_curves.png", "paired_intervals.png")


def verified_bytes(path, expected):
    content = path.read_bytes()
    if sha256(content) != expected:
        raise ValueError(f"sha256 mismatch: {path}")
    return content


def export(source: Path, target: Path):
    manifest = json.loads(verified_bytes(source / "run_manifest.json", AUDITED_RUN))
    if manifest["status"] != "completed" or manifest["frozen_manifest_sha256"] != FREEZE:
        raise ValueError("not the audited official evaluation")
    report = json.loads(
        verified_bytes(source / "report_data.json", manifest["outputs"]["report_data.json"])
    )
    aggregate = {
        "domains": manifest["targets"],
        "baselines": report["baselines"],
        "timing": {
            domain: {
                method: {key: row[key] for key in ("mean_ms", "median_ms", "p95_ms", "passes")}
                for method, row in methods.items()
            }
            for domain, methods in report["timing"].items()
        },
    }
    files = {name: verified_bytes(source / name, manifest["outputs"][name]) for name in COPY}
    summary = list(csv.DictReader(files["summary.csv"].decode().splitlines()))
    if not summary or "query_id" in summary[0] or any(row["split"] != "test" for row in summary):
        raise ValueError("expected only aggregate official observations")
    files["aggregate.json"] = (canonical(aggregate) + "\n").encode()
    target.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = target / name
        if path.exists() and path.read_bytes() != content:
            raise ValueError(f"refusing to overwrite different export: {path}")
        path.write_bytes(content)
    atomic_write(
        target / "manifest.json",
        canonical(
            {
                "source_run_manifest_sha256": AUDITED_RUN,
                "frozen_policy_manifest_sha256": FREEZE,
                "contents": {name: sha256(content) for name, content in files.items()},
            }
        )
        + "\n",
    )


def demo(results: Path):
    print("SYNTHETIC WALK-THROUGH | eight made-up documents, no model downloads")
    fixture = load_fixture(FIXTURE)
    config, _ = load_config(Path("configs/smoke.yaml"))
    vectors = json.loads((FIXTURE / "vectors.json").read_text())
    qid = "001"
    query = fixture.queries[qid]
    sparse = BM25(fixture.corpus, config).search(query, config.top_k)
    dense = synthetic.search(vectors["queries"][qid], vectors["documents"], config.top_k)
    hybrid = fuse(sparse, dense, config.constant)
    for name, hits in (("BM25", sparse), ("toy dense", dense), ("RRF", hybrid)):
        print(f"{name:>9}: " + ", ".join(f"{hit.doc_id} (#{hit.rank})" for hit in hits[:3]))
    print(f"Query {query!r}: 01 and 02 swap positions in the two source lists.")
    print(f"Each receives 1/61 + 1/62 = {hybrid[0].score:.5f}; the ID breaks the tie.")
    bad = json.loads((FIXTURE / "harmful_mock.json").read_text())["ranking"]
    first = evaluate(RankedList(qid, "hybrid", hybrid), fixture.qrels[qid])
    mocked = tuple(Hit(doc, -i, i) for i, doc in enumerate(bad, 1))
    later = evaluate(RankedList(qid, "mock", mocked), fixture.qrels[qid])
    print(
        f"Hand-authored harmful reordering: nDCG@10 {first['nDCG@10']:.3f} → "
        f"{later['nDCG@10']:.3f}. Both retain the relevant documents."
    )
    print("Toy routing calculation: predicted gain 0.05 − 0.10 × harm risk 0.30 = 0.02.")

    manifest = json.loads((results / "manifest.json").read_text())
    if manifest["source_run_manifest_sha256"] != AUDITED_RUN:
        raise ValueError("unexpected portfolio source run")
    intervals = json.loads(
        verified_bytes(results / "intervals.json", manifest["contents"]["intervals.json"])
    )
    print("\nMEASURED M6 AGGREGATES | saved results, no benchmark execution")
    for key in ("harm", "ndcg", "utility"):
        point, lo, hi = intervals[key]["macro"]
        scale, unit = (100, " percentage points") if key == "harm" else (1, "")
        print(f"{key:>7}: {point * scale:+.4f} [{lo * scale:+.4f}, {hi * scale:+.4f}]{unit}")
    print("Differences are harm-aware minus gain-only at the same 25% batch budget.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sample = sub.add_parser("demo")
    sample.add_argument("--results", type=Path, default=RESULT)
    bundle = sub.add_parser("export")
    bundle.add_argument("--source", type=Path, default=Path("runs/heldout-m6"))
    bundle.add_argument("--output", type=Path, default=RESULT)
    args = parser.parse_args()
    if args.action == "demo":
        demo(args.results)
    else:
        export(args.source, args.output)


if __name__ == "__main__":
    main()
