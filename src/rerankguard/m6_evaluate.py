"""Evaluate sealed target decisions. Official judgments require an explicit CLI flag."""

import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter
from zipfile import ZipFile

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.cli import table
from rerankguard.evaluation.bootstrap import paired_interval
from rerankguard.evaluation.counterfactual import metric_row
from rerankguard.m4 import evaluate as budget_rows
from rerankguard.m5_freeze import checked_json
from rerankguard.m5_source import hit_list, init_reranker, score
from rerankguard.m6_preflight import freeze_fingerprint, frozen_folds, predict_weights
from rerankguard.m6_retrieve import COUNTS, ROOT, open_corpus, select, verified_archive
from rerankguard.retrieval.rerank import DEPTH, REVISION, WEIGHT_HASH, reorder
from rerankguard.routing.policy import BETA, Label, policy_scores
from rerankguard.splits import read_judgments


def sealed(target: str, root: Path) -> tuple[dict, dict]:
    policy, _ = frozen_folds()[target]
    manifest = json.loads((root / "unlabeled.json").read_text())
    if (
        manifest["target"] != target
        or manifest["status"] != "predictions_sealed"
        or manifest["global_freeze_sha256"] != freeze_fingerprint()
    ):
        raise ValueError("invalid sealed predictions")
    names = ("queries", "rankings", "features", "predictions", "decisions")
    files = {
        name: checked_json(root / f"{name}.json", manifest["files"][f"{name}.json"])
        for name in names
    }
    if any(list(files[name]) != manifest["query_ids"] for name in names[:3]):
        raise ValueError("sealed query coverage mismatch")
    gain, risk = predict_weights(policy["weights"], files["features"])
    scores = policy_scores(files["features"], gain, risk, dataset=target)
    if (
        files["predictions"] != {"gain": gain, "harm": risk, "scores": scores}
        or select(scores, policy["thresholds"]) != files["decisions"]
    ):
        raise ValueError("decisions differ from frozen policy")
    return manifest, files


def sealed_all(root: Path):
    return {target: sealed(target, root / target) for target in COUNTS}


def counterfactuals(target, root):
    root = root / target
    manifest, files = sealed(target, root)
    corpus, _, data = open_corpus(target)
    if manifest["archive_sha256"] != data["archive_sha256"]:
        raise ValueError("target corpus changed")
    local = Path("cache/models/ms-marco-MiniLM-L6-v2") / REVISION
    files_hashes = {
        name.name: sha256(name.read_bytes()) for name in sorted(local.iterdir()) if name.is_file()
    }
    if files_hashes.get("model.safetensors") != WEIGHT_HASH:
        raise ValueError("reranker weight hash mismatch")
    key = sha256(
        canonical({"unlabeled": manifest, "reranker": REVISION, "files": files_hashes}).encode()
    )
    paths = root / "counterfactuals"
    paths.mkdir(exist_ok=True)
    count = len(manifest["query_ids"])
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn"), initializer=init_reranker
    ) as pool:
        for i, qid in enumerate(manifest["query_ids"], 1):
            path = paths / (sha256(qid.encode()) + ".json")
            if path.exists():
                checkpoint(path, qid, key, files["rankings"][qid])
                continue
            row = {}
            for method, baseline in (("B4", "B2"), ("B5", "B3")):
                before = hit_list(files["rankings"][qid][baseline])
                start = perf_counter()
                values, truncated = pool.submit(
                    score, files["queries"][qid], [corpus[hit.doc_id] for hit in before[:DEPTH]]
                ).result()
                row[method] = {
                    "hits": [asdict(hit) for hit in reorder(before, values)],
                    "logits": values,
                    "truncated": truncated,
                    "seconds": perf_counter() - start,
                }
            payload = {"qid": qid, "key": key, "results": row}
            atomic_write(
                path,
                canonical({"payload": payload, "hash": sha256(canonical(payload).encode())}) + "\n",
            )
            if i % 25 == 0 or i == count:
                print(f"{target}: {i}/{count} scored", flush=True)
    atomic_write(
        root / "counterfactuals.json",
        canonical(
            {
                "status": "scored",
                "key": key,
                "queries": count,
                "reranker_files": files_hashes,
            }
        )
        + "\n",
    )


def checkpoint(path, qid, key, source):
    record = json.loads(path.read_text())
    payload = record["payload"]
    if (
        record["hash"] != sha256(canonical(payload).encode())
        or payload["key"] != key
        or payload["qid"] != qid
        or set(payload["results"]) != {"B4", "B5"}
    ):
        raise ValueError("counterfactual checkpoint mismatch")
    for method, original in (("B4", "B2"), ("B5", "B3")):
        row = payload["results"][method]
        baseline = hit_list(source[original])
        if reorder(baseline, row["logits"]) != hit_list(row["hits"]):
            raise ValueError("counterfactual changed shortlist/tail")
    return payload["results"]


def official_judgments(target, data, *, allow_test_evaluation: bool):
    if not allow_test_evaluation:
        raise ValueError("official test access requires --allow-test-evaluation")
    with ZipFile(verified_archive(target, data)) as source:
        return read_judgments(source.read(f"{target}/qrels/test.tsv").decode())


def derived(labels, choices):
    selected = choices["ids"]
    return {
        qid: (
            label.reranked if qid in selected else label.baseline,
            int(qid in selected and label.harm),
        )
        for qid, label in labels.items()
    }


def run_evaluation(root, *, allow_test_evaluation):
    if not allow_test_evaluation:
        raise ValueError("official test access requires --allow-test-evaluation")
    sealed_sets = sealed_all(root)
    raw, intervals, cases = [], {}, {}
    domain_outcomes, counts = {}, {}
    for target, (manifest, sealed_data) in sealed_sets.items():
        folder = root / target
        checkpoint_info = json.loads((folder / "counterfactuals.json").read_text())
        if checkpoint_info["status"] != "scored" or checkpoint_info["queries"] != len(
            manifest["query_ids"]
        ):
            raise ValueError(f"incomplete counterfactuals for {target}")
        _, _, data = open_corpus(target)
        ids = manifest["query_ids"]
        judgments = official_judgments(target, data, allow_test_evaluation=allow_test_evaluation)
        if judgments.keys() != set(ids) or not all(any(row.values()) for row in judgments.values()):
            raise ValueError("official judgment eligibility differs from sealed query set")
        labels, pairs, baselines = {}, {}, {}
        counts[target] = {
            "evaluated": len(ids),
            "pairs": 0,
            "score_seconds": 0.0,
            "truncated_pairs": 0,
        }
        for qid in ids:
            source = sealed_data["rankings"][qid]
            extra = checkpoint(
                folder / "counterfactuals" / (sha256(qid.encode()) + ".json"),
                qid,
                checkpoint_info["key"],
                source,
            )
            ranks = {method: hit_list(hits) for method, hits in source.items()}
            ranks.update({method: hit_list(value["hits"]) for method, value in extra.items()})
            metrics = {
                method: metric_row(qid, method, hits, judgments[qid])
                for method, hits in ranks.items()
            }
            b3, b5 = metrics["B3"], metrics["B5"]
            if b3["R@100"] != b5["R@100"] or b3["R@50"] != b5["R@50"]:
                raise ValueError("hybrid candidate coverage differs")
            labels[qid] = Label(b3["nDCG@10"], b5["nDCG@10"], b5["nDCG@10"] - b3["nDCG@10"])
            pairs[qid] = len(extra["B5"]["logits"])
            counts[target]["pairs"] += sum(len(row["logits"]) for row in extra.values())
            counts[target]["score_seconds"] += sum(row["seconds"] for row in extra.values())
            counts[target]["truncated_pairs"] += sum(row["truncated"] for row in extra.values())
            baselines[qid] = metrics
        summaries = {
            method: {
                metric: mean(row[method][metric] for row in baselines.values())
                for metric in baselines[ids[0]][method]
            }
            for method in ("B1", "B2", "B3", "B4", "B5")
        }
        chosen = [
            {
                "mode": "streaming_calibration" if row["mode"] == "streaming" else "exact",
                "budget": row["budget"],
                "policy": row["policy"],
                "selected_ids": set(row["ids"]),
            }
            for row in sealed_data["decisions"]
        ]
        for row in budget_rows(labels, pairs, chosen):
            if row["mode"] == "streaming_calibration":
                row["mode"] = "streaming"
            raw.append({"dataset": target, "split": "test", **row})
        primary = {
            row["policy"]: derived(labels, row)
            for row in sealed_data["decisions"]
            if row["budget"] == 0.25 and row["mode"] == "exact"
        }
        diff = {"ndcg": {}, "harm": {}, "utility": {}}
        for qid in ids:
            gain, gain_harm = primary["gain_only"][qid]
            harm, harm_harm = primary["harm_aware"][qid]
            diff["ndcg"][qid] = harm - gain
            diff["harm"][qid] = harm_harm - gain_harm
            diff["utility"][qid] = (harm - gain) - BETA * (harm_harm - gain_harm)
        domain_outcomes[target] = diff
        selected_ids = next(
            row["ids"]
            for row in sealed_data["decisions"]
            if row["mode"] == "exact" and row["budget"] == 0.25 and row["policy"] == "harm_aware"
        )
        cases[target] = {
            "selected_harmed": sorted(
                (qid for qid in selected_ids if labels[qid].harm), key=lambda x: sha256(x.encode())
            )[:5],
            "skipped_improved": sorted(
                (qid for qid in set(ids) - set(selected_ids) if labels[qid].delta > 0.01),
                key=lambda x: sha256(x.encode()),
            )[:5],
        }
        atomic_write(
            folder / "official_metrics.json",
            canonical(
                {
                    "baselines": summaries,
                    "by_query": baselines,
                    "archive_sha256": data["archive_sha256"],
                    "manifest_sha256": freeze_fingerprint(),
                    "judgments_sha256": sha256(canonical(judgments).encode()),
                }
            )
            + "\n",
        )
    for metric in ("ndcg", "harm", "utility"):
        values = {ds: rows[metric] for ds, rows in domain_outcomes.items()}
        intervals[metric] = {ds: paired_interval({ds: pairs}) for ds, pairs in values.items()}
        intervals[metric]["macro"] = paired_interval(values)
    columns = list(
        dict.fromkeys(key for row in raw for key in row if key not in ("dataset", "split"))
    )
    atomic_write(root / "summary.csv", table(raw, columns))
    atomic_write(root / "intervals.json", canonical(intervals) + "\n")
    atomic_write(root / "analysis.json", canonical({"counts": counts, "cases": cases}) + "\n")
    print(canonical({"counts": counts, "intervals": intervals}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    counter = sub.add_parser("counterfactuals")
    counter.add_argument("target", choices=tuple(COUNTS))
    ev = sub.add_parser("evaluate")
    ev.add_argument("--allow-test-evaluation", action="store_true", required=True)
    args = parser.parse_args()
    if args.command == "counterfactuals":
        counterfactuals(args.target, ROOT)
    else:
        run_evaluation(ROOT, allow_test_evaluation=args.allow_test_evaluation)


if __name__ == "__main__":
    main()
