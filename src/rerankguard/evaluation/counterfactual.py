"""Score frozen SciFact development rankings and export paired gain diagnostics."""

import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, median

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.cli import table
from rerankguard.evaluation.metrics import MEASURES, evaluate
from rerankguard.m3 import COUNTERFACTUALS, SYSTEMS, read_rankings
from rerankguard.retrieval.rerank import DEPTH, MODEL, REVISION, WEIGHT_HASH, reorder
from rerankguard.schema import Hit, RankedList
from rerankguard.splits import load_inputs, read_judgments

EPSILON = 0.01


def outcome(delta: float) -> str:
    if delta > EPSILON:
        return "improved"
    if delta < -EPSILON:
        return "harmed"
    return "neutral"


def metric_row(qid: str, system: str, ranking: tuple[Hit, ...], qrels: dict):
    # The prefix has cross-encoder logits, while the unchanged tail has baseline scores.
    # Only rank is comparable across the two segments.
    positioned = tuple(Hit(hit.doc_id, -hit.rank, hit.rank) for hit in ranking)
    return evaluate(RankedList(qid, system, positioned), qrels)


def histogram(path: Path, split: str, deltas: list[float]) -> None:
    boundaries = (-1.0, -0.5, -0.25, -0.1, -0.01, 0.01, 0.1, 0.25, 0.5, 1.0)
    counts = [0] * (len(boundaries) - 1)
    for delta in deltas:
        for i, (low, high) in enumerate(zip(boundaries[:-1], boundaries[1:], strict=True)):
            if (low < delta <= high) or (i == 0 and delta == low):
                counts[i] += 1
                break
    rows = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="810" height="310" viewBox="0 0 810 310">',
        '<rect width="810" height="310" fill="#fff"/>',
        '<g font-family="sans-serif" fill="#20364b">',
        f'<text x="34" y="32" font-size="20">SciFact {split}: signed nDCG@10 gain</text>',
        '<text x="34" y="56" font-size="13">B5 (hybrid + MiniLM) minus B3 (hybrid)</text>',
        '<path d="M34 237 H780" stroke="#20364b"/>',
    ]
    for i, count in enumerate(counts):
        x = 40 + i * 82
        height = 145 * count / max(1, *counts)
        rows.append(
            f'<rect x="{x}" y="{237 - height}" width="64" height="{height}" fill="#306f91"/>'
            f'<text x="{x + 32}" y="{230 - height}" text-anchor="middle">{count}</text>'
            f'<text x="{x + 32}" y="257" text-anchor="middle" font-size="11">'
            f"{boundaries[i]:g} to {boundaries[i + 1]:g}</text>"
        )
    rows.append(
        f'<text x="34" y="291" font-size="13">Count per bin, n={len(deltas)}. '
        "Internal intervals include their right endpoint.</text></g></svg>"
    )
    atomic_write(path, "\n".join(rows) + "\n")


def validate_counterfactuals(payload, rankings, selected):
    rows = {}
    for line in payload.splitlines():
        row = json.loads(line)
        qid, system = row["query_id"], row["system"]
        if qid not in selected or system not in COUNTERFACTUALS or (qid, system) in rows:
            raise ValueError("unexpected or duplicate counterfactual row")
        base = rankings[COUNTERFACTUALS[system]][qid]
        actual = tuple(Hit(**hit) for hit in row["hits"])
        expected = reorder(base, row["logits_in_original_order"])
        if actual != expected or row["reranked_depth"] != min(DEPTH, len(base)):
            raise ValueError("counterfactual changed candidates, scores, rank, or untouched tail")
        if not 0 <= row["truncated_pairs"] <= row["reranked_depth"]:
            raise ValueError("invalid pair truncation count")
        for key in ("scoring_seconds", "reordering_seconds"):
            if not isfinite(row[key]) or row[key] < 0:
                raise ValueError("invalid stage timing")
        rows[qid, system] = (
            actual,
            {
                key: row[key]
                for key in (
                    "reranked_depth",
                    "truncated_pairs",
                    "scoring_seconds",
                    "reordering_seconds",
                )
            },
        )
    if rows.keys() != {(qid, system) for qid in selected for system in COUNTERFACTUALS}:
        raise ValueError("reranker is missing query results")
    return rows


def inspect(qid, category, ranks, judgments, delta, queries):
    relevant = {doc for doc, grade in judgments.items() if grade > 0}
    locations, top = {}, {}
    for system in ("B3", "B5"):
        locations[system] = {
            hit.doc_id: hit.rank for hit in ranks[system] if hit.doc_id in relevant
        }
        top[system] = [
            {"rank": hit.rank, "doc_id": hit.doc_id, "grade": judgments.get(hit.doc_id)}
            for hit in ranks[system][:10]
        ]
    return {
        "query_id": qid,
        "query": queries[qid],
        "category": category,
        "delta_ndcg": delta,
        "relevant_ranks": locations,
        "top10": top,
        "missed_by_hybrid_50": sorted(relevant - {hit.doc_id for hit in ranks["B3"][:DEPTH]}),
        "missed_by_hybrid_100": sorted(relevant - locations["B3"].keys()),
    }


def evaluate_run(args):
    root = args.run_dir
    status = json.loads((root / "status.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    corpus, queries, data = load_inputs(args.data_dir, manifest["seed"])
    baseline, rankings = read_rankings(args.baseline, data, corpus)
    split = baseline["split"]
    selected = manifest["queries"]
    if (
        status["status"] != "reranked"
        or manifest["dataset"] != "scifact"
        or manifest["archive_sha256"] != data["archive_sha256"]
        or manifest["split"] != split
        or manifest["split_sha256"] != baseline["split_sha256"]
        or manifest["baseline_manifest_sha256"]
        != sha256((args.baseline / "manifest.json").read_bytes())
        or not selected
        or len(set(selected)) != len(selected)
        or not set(selected).issubset(baseline["queries"])
        or manifest["model"] != MODEL
        or manifest["revision"] != REVISION
        or manifest["model_files"].get("model.safetensors") != WEIGHT_HASH
    ):
        raise ValueError("counterfactual manifest does not match development rankings")
    payload = (root / "reranked.jsonl").read_bytes()
    if sha256(payload) != manifest["reranked_sha256"]:
        raise ValueError("counterfactual payload hash mismatch")
    counterfactuals = validate_counterfactuals(payload, rankings, selected)
    if manifest["pairs"] != sum(row[1]["reranked_depth"] for row in counterfactuals.values()):
        raise ValueError("counterfactual pair count mismatch")
    qrel_data = (args.data_dir / "train.tsv").read_bytes()
    if sha256(qrel_data) != data["files"]["train.tsv"]:
        raise ValueError("development judgments hash mismatch")
    qrels = read_judgments(qrel_data.decode())
    metrics_by_system = {system: [] for system in (*SYSTEMS, *COUNTERFACTUALS)}
    per_query, labels, audits = [], [], []
    counts = dict.fromkeys(("improved", "harmed", "neutral", "missed_shortlist"), 0)
    for qid in selected:
        judgments = qrels[qid]
        ranks = {system: rankings[system][qid] for system in SYSTEMS}
        ranks.update({system: counterfactuals[qid, system][0] for system in COUNTERFACTUALS})
        results = {
            system: metric_row(qid, system, ranking, judgments) for system, ranking in ranks.items()
        }
        for system, values in results.items():
            if values is not None:
                metrics_by_system[system].append(values)
            per_query.append(
                {
                    "dataset": "scifact",
                    "split": split,
                    "query_id": qid,
                    "system": system,
                    "eligible": values is not None,
                    **(values or {}),
                }
            )
        b3, b5 = results["B3"], results["B5"]
        if b3 is None:
            labels.append(
                {
                    "dataset": "scifact",
                    "split": split,
                    "query_id": qid,
                    "category": "no_positive_qrels",
                }
            )
            continue
        if b5 is None or not isclose(b3["R@100"], b5["R@100"]):
            raise ValueError("hybrid and reranked candidate coverage differs")
        delta = b5["nDCG@10"] - b3["nDCG@10"]
        category = outcome(delta)
        counts[category] += 1
        labels.append(
            {
                "dataset": "scifact",
                "split": split,
                "query_id": qid,
                "category": category,
                "ndcg_b3": b3["nDCG@10"],
                "ndcg_b5": b5["nDCG@10"],
                "delta_ndcg": delta,
                "candidate_recall_50": b3["R@50"],
                "candidate_recall_100": b3["R@100"],
            }
        )
        audit = inspect(qid, category, ranks, judgments, delta, queries)
        if audit["missed_by_hybrid_50"]:
            counts["missed_shortlist"] += 1
        audits.append(audit)

    examples = []
    for category in counts:
        pool = [
            row
            for row in audits
            if (
                bool(row["missed_by_hybrid_50"])
                if category == "missed_shortlist"
                else row["category"] == category
            )
        ]
        examples.extend({**row, "sampled_for": category} for row in pool[:5])
    keys = [str(metric) for metric in MEASURES]
    summaries = [
        {
            "dataset": "scifact",
            "split": split,
            "system": system,
            "eligible": len(rows),
            **{key: mean(row[key] for row in rows) if rows else None for key in keys},
        }
        for system, rows in metrics_by_system.items()
    ]
    summary = table(summaries, ["system", "eligible", *keys])
    timing = [
        {
            "dataset": "scifact",
            "split": split,
            "query_id": qid,
            "system": system,
            **counterfactuals[qid, system][1],
        }
        for qid in selected
        for system in COUNTERFACTUALS
    ]
    deltas = [row["delta_ndcg"] for row in labels if "delta_ndcg" in row]
    summary_meta = {
        "counts": counts,
        "eligible": len(deltas),
        "pairs": manifest["pairs"],
        "truncated_pairs": manifest["truncated_pairs"],
        "mean_delta_ndcg": mean(deltas) if deltas else None,
    }
    for system in COUNTERFACTUALS:
        seconds = [row["scoring_seconds"] for row in timing if row["system"] == system]
        summary_meta[system] = {
            "total_scoring_seconds": sum(seconds),
            "median_per_query_scoring_seconds": median(seconds),
        }
    for filename, rows, columns in (
        ("metrics_per_query.csv", per_query, ["query_id", "system", "eligible", *keys]),
        (
            "labels.csv",
            labels,
            [
                "query_id",
                "category",
                "ndcg_b3",
                "ndcg_b5",
                "delta_ndcg",
                "candidate_recall_50",
                "candidate_recall_100",
            ],
        ),
        (
            "timing.csv",
            timing,
            [
                "query_id",
                "system",
                "reranked_depth",
                "truncated_pairs",
                "scoring_seconds",
                "reordering_seconds",
            ],
        ),
    ):
        atomic_write(root / filename, table(rows, columns))
    atomic_write(root / "summary.csv", summary)
    atomic_write(root / "analysis.json", canonical(summary_meta) + "\n")
    atomic_write(root / "examples.jsonl", "".join(canonical(row) + "\n" for row in examples))
    histogram(root / "signed_gain.svg", split, deltas)
    atomic_write(root / "status.json", canonical({"status": "completed"}) + "\n")
    print(summary + canonical(summary_meta), flush=True)
