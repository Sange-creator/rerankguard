"""Fit and freeze one or all capped development folds using verified source artifacts."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.beir_dev import load_retrieval_inputs
from rerankguard.cli import git_value
from rerankguard.m4 import SPEC, build_features, diagnostics, read_labels, summarize
from rerankguard.m5_source import CAP, chosen_ids
from rerankguard.retrieval import dense, rerank
from rerankguard.routing.folds import FOLDS, calibrate_sources, fit_sources, source_inputs
from rerankguard.routing.policy import (
    BUDGETS,
    SEED,
    Label,
    exact_selection,
    matrix,
    policy_scores,
    streaming_selection,
)
from rerankguard.splits import load_inputs

PLAN = Path("runs/cross-domain/m5-capped-option.json")
PLAN_SHA = "7a3fca087ff3bcd89c156b14c23011e4cefe98eac34d182b27893115d1ff22cf"
OUTPUT = Path("runs/cross-domain/frozen")
SPEC_HASH = "200441ce3b956d209279a7765c63d6f962ebc104670d7140a1a2b6b058e0d4d1"
EVALUATION_PLAN = {
    "batch_budgets": BUDGETS,
    "primary_budget": 0.25,
    "primary_metric": "ndcg@10",
    "streaming_selection": "score >= source-only equal-domain threshold",
    "bootstrap_replicates": 5000,
    "bootstrap_seed": 20261202,
    "live_timing": {
        "subset": "min(100, eligible unlabeled target queries), per domain by seeded SHA-256",
        "seed": SEED,
        "passes": 3,
        "device": "cpu",
        "timing_mode": "streaming",
    },
    "optional_perturbations": False,
    "end_to_end_qa": False,
    "official_test_evaluation_approved": False,
}


def checked_json(path, checksum):
    payload = path.read_bytes()
    if sha256(payload) != checksum:
        raise ValueError(f"artifact fingerprint mismatch: {path}")
    return json.loads(payload)


def publish_frozen(files: dict[Path, str]) -> None:
    for path, payload in files.items():
        if path.exists() and path.read_text() != payload:
            raise ValueError(f"refusing to replace frozen artifact: {path}")
    for path, payload in files.items():
        if not path.exists():
            atomic_write(path, payload)


def verify_input_plan():
    plan = checked_json(PLAN, PLAN_SHA)
    if (
        plan["mode"] != "input_plan"
        or plan["train_cap"] != CAP
        or plan["folds"].keys() != FOLDS.keys()
        or sha256(canonical(SPEC).encode()) != SPEC_HASH
    ):
        raise ValueError("input plan or primary router specification mismatch")
    return plan["folds"]


def verify_labels(raw: dict, ids: list[str]) -> dict[str, Label]:
    if set(raw) != set(ids):
        raise ValueError("development label IDs do not match the plan")
    result = {}
    for qid in ids:
        label = Label(**raw[qid])
        if (
            not 0 <= label.baseline <= 1
            or not 0 <= label.reranked <= 1
            or not abs(label.reranked - label.baseline - label.delta) < 1e-12
        ):
            raise ValueError("invalid source label")
        result[qid] = label
    return result


def new_source(dataset, split, entry, *, labels: bool):
    root = Path("runs/cross-domain/source") / dataset / split
    _, queries, data = load_retrieval_inputs(dataset, Path("data") / dataset / "development")
    ids = chosen_ids(dataset, split, queries, data)
    expected_ids = entry["planned_fit_ids_sha256"] if split == "train" else entry["split_sha256"]
    ids_hash = sha256(canonical(ids).encode())
    manifest = json.loads((root / "completed.json").read_text())
    if (
        manifest["status"] != "completed"
        or manifest["dataset"] != dataset
        or manifest["split"] != split
        or manifest["archive_sha256"] != entry["archive_sha256"]
        or manifest["split_sha256"] != entry["split_sha256"]
        or manifest["query_ids_sha256"] != ids_hash
        or ids_hash != expected_ids
        or manifest["queries"] != len(ids)
        or manifest["pairs"] != rerank.DEPTH * len(ids)
        or manifest["fingerprint"]
        != sha256(canonical(json.loads((root / "inputs.json").read_text())).encode())
    ):
        raise ValueError(f"source artifact does not match frozen plan: {dataset}/{split}")
    features = checked_json(root / "features.json", manifest["outputs"]["features"])
    if set(features) != set(ids):
        raise ValueError("feature IDs do not match source selection")
    features = {qid: features[qid] for qid in ids}
    matrix(features)
    result = {
        "dataset": dataset,
        "split": split,
        "features": features,
        "provenance": manifest,
        "excluded_ids": entry.get("excluded_exact_validation_text", []),
    }
    if labels:
        result["labels"] = verify_labels(
            checked_json(root / "labels.json", manifest["outputs"]["labels"]), ids
        )
    return result


def scifact_sources():
    corpus, queries, data = load_inputs(Path("data/scifact/development"), SEED)
    baseline = {split: Path("runs/scifact") / f"m2-{split}" for split in ("train", "validation")}
    return baseline, build_features(corpus, queries, data, baseline)


def scifact_pick(entry, baseline, built, *, labels: bool):
    features, _, manifests = built
    split = entry["split"]
    manifest = manifests[split]
    ids = sorted(features[split])
    ids_hash = sha256(canonical(ids).encode())
    expected_ids = entry.get("planned_fit_ids_sha256", entry["split_sha256"])
    if (
        manifest["data_sha256"] != entry["archive_sha256"]
        or manifest["split_sha256"] != entry["split_sha256"]
        or ids_hash != expected_ids
    ):
        raise ValueError("SciFact source does not match capped plan")
    result = {
        "dataset": "scifact",
        "split": split,
        "features": features[split],
        "excluded_ids": [],
        "provenance": {
            "archive_sha256": manifest["data_sha256"],
            "split_sha256": manifest["split_sha256"],
            "query_ids_sha256": ids_hash,
            "queries": len(ids),
            "features_sha256": sha256(canonical(features[split]).encode()),
        },
    }
    if labels:
        result["labels"], fingerprint = read_labels(
            Path("runs/scifact") / f"m3-{split}-full", baseline[split], manifest, set(ids)
        )
        result["provenance"]["labels_sha256"] = fingerprint
    return result


def fold_fit(target: str, inputs: dict, read_source):
    sources = set(FOLDS[target])
    if inputs["target"] != target or inputs["train"].keys() != sources:
        raise ValueError("held-out domain leaked into train plan")
    if inputs["validation"].keys() != sources:
        raise ValueError("held-out domain leaked into validation plan")
    train = {name: read_source(entry, labels=True) for name, entry in inputs["train"].items()}
    model = fit_sources(target, train)
    calibration = {
        name: read_source(entry, labels=False) for name, entry in inputs["validation"].items()
    }
    source_inputs(target, calibration, "validation")
    predictions = {}
    for name, row in calibration.items():
        gain, risk = model.predict(row["features"])
        scores = policy_scores(row["features"], gain, risk, dataset=name)
        predictions[name] = (gain, risk, scores)
    names = next(iter(predictions.values()))[2].keys()
    thresholds = {
        policy: {
            str(rate): calibrate_sources(
                target,
                {
                    name: {"dataset": name, "split": "validation", "scores": values[2][policy]}
                    for name, values in predictions.items()
                },
                rate,
            )
            for rate in BUDGETS
        }
        for policy in names
    }
    return model, train, calibration, predictions, thresholds


def freeze_fold(target, inputs, output):
    scifact = None

    def read_source(entry, *, labels):
        dataset, split = entry["dataset"], entry["split"]
        if (
            dataset == target
            or dataset not in FOLDS[target]
            or split not in ("train", "validation")
        ):
            raise ValueError("refusing held-out or official test source input")
        if dataset == "scifact":
            nonlocal scifact
            if scifact is None:
                scifact = scifact_sources()
            return scifact_pick(entry, *scifact, labels=labels)
        return new_source(dataset, split, entry, labels=labels)

    model, train, calibration, predictions, thresholds = fold_fit(target, inputs, read_source)
    policies = {
        "status": "frozen",
        "target": target,
        "sources": sorted(train),
        "spec": SPEC,
        "spec_sha256": SPEC_HASH,
        "input_plan_sha256": PLAN_SHA,
        "weights": model.weights(),
        "thresholds": thresholds,
        "evaluation_plan": EVALUATION_PLAN,
        "encoder_revision": dense.REVISION,
        "reranker_revision": rerank.REVISION,
        "source_train": {name: row["provenance"] for name, row in train.items()},
        "source_calibration": {name: row["provenance"] for name, row in calibration.items()},
        "commit": git_value("rev-parse", "HEAD"),
        "scikit_learn": version("scikit-learn"),
    }
    result = {}
    for name, entry in inputs["validation"].items():
        source = read_source(entry, labels=True)
        gain, risk, scores = predictions[name]
        labels = source["labels"]
        pairs = dict.fromkeys(labels, rerank.DEPTH)
        result[name] = {
            "risk": diagnostics(source["features"], gain, risk, labels),
            "training_harm_prevalence": mean(
                label.harm for label in train[name]["labels"].values()
            ),
            "evaluation_provenance": source["provenance"],
            "primary_budget": {
                policy: {
                    "exact": summarize(labels, pairs, exact_selection(scores[policy], 0.25)),
                    "streaming_on_calibration_data": summarize(
                        labels,
                        pairs,
                        streaming_selection(scores[policy], thresholds[policy]["0.25"]),
                    ),
                }
                for policy in ("gain_only", "harm_aware", "disagreement", "low_confidence")
            },
        }
    output.mkdir(parents=True, exist_ok=True)
    diagnostic_payload = canonical(result) + "\n"
    policies["source_validation_sha256"] = sha256(diagnostic_payload.encode())
    payload = canonical(policies) + "\n"
    publish_frozen(
        {
            output / "source_validation.json": diagnostic_payload,
            output / "policy.json": payload,
        }
    )
    print(f"Frozen {target}: {sha256(payload.encode())}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=tuple(FOLDS))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    plans = verify_input_plan()
    targets = [args.target] if args.target else list(FOLDS)
    for target in targets:
        freeze_fold(target, plans[target], args.output / target)
    if not args.target:
        hashes = {
            target: sha256((args.output / target / "policy.json").read_bytes()) for target in FOLDS
        }
        publish_frozen(
            {
                args.output / "manifest.json": canonical(
                    {
                        "status": "frozen",
                        "fold_policy_sha256": hashes,
                        "input_plan_sha256": PLAN_SHA,
                        "official_test_evaluation_approved": False,
                    }
                )
                + "\n"
            }
        )


if __name__ == "__main__":
    main()
