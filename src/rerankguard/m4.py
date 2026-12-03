"""Fit and evaluate SciFact development routing policies at matched budgets."""

import argparse
import csv
import json
from importlib.metadata import version
from math import isclose, isfinite
from pathlib import Path
from statistics import mean, pstdev

from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.cli import git_value, table
from rerankguard.m3 import read_rankings
from rerankguard.routing.features import NAMES, VERSION, document_frequencies, extract
from rerankguard.routing.policy import (
    BETA,
    BUDGETS,
    EPSILON,
    RANDOM_SEEDS,
    SEED,
    Label,
    calibrate,
    exact_selection,
    fit,
    policy_scores,
    streaming_selection,
)
from rerankguard.splits import load_inputs

SYSTEM_NAMES = ("gain_only", "harm_aware", "disagreement", "low_confidence")
METRICS = (
    "selected",
    "pairs",
    "realized_rate",
    "mean_ndcg",
    "mean_delta",
    "harm_rate",
    "conditional_harm",
    "benefit_rate",
    "utility",
    "strict_harm_rate",
    "mean_harm_loss",
    "mean_regret",
)
SPEC = {
    "feature_version": VERSION,
    "features": NAMES,
    "beta": BETA,
    "epsilon": EPSILON,
    "budgets": BUDGETS,
    "primary_budget": 0.25,
    "random_seeds": RANDOM_SEEDS,
    "ridge_alpha": 1.0,
    "logistic_c": 1.0,
    "logistic_max_iter": 1000,
    "seed": SEED,
    "scaler": "StandardScaler",
    "tie_break": "ascending query ID",
}


def read_labels(root: Path, baseline_root: Path, baseline: dict, ids: set[str]) -> tuple:
    manifest = json.loads((root / "manifest.json").read_text())
    status = json.loads((root / "status.json").read_text())["status"]
    if (
        status != "completed"
        or manifest["dataset"] != "scifact"
        or baseline["split"] not in ("train", "validation")
        or manifest["split"] != baseline["split"]
        or manifest["split_sha256"] != baseline["split_sha256"]
        or manifest["archive_sha256"] != baseline["data_sha256"]
        or manifest["baseline_manifest_sha256"]
        != sha256((baseline_root / "manifest.json").read_bytes())
        or len(manifest["queries"]) != len(ids)
        or set(manifest["queries"]) != ids
        or manifest["depth"] != 50
    ):
        raise ValueError("expected a completed full development counterfactual run")
    path = root / "labels.csv"
    labels = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            qid = row["query_id"]
            if row["dataset"] != "scifact" or row["split"] != baseline["split"] or qid in labels:
                raise ValueError("unexpected label split or duplicate query")
            b3, b5, delta = (float(row[key]) for key in ("ndcg_b3", "ndcg_b5", "delta_ndcg"))
            if (
                not 0 <= b3 <= 1
                or not 0 <= b5 <= 1
                or not isfinite(delta)
                or not isclose(b5 - b3, delta, rel_tol=0, abs_tol=1e-12)
            ):
                raise ValueError("invalid gain label")
            expected = (
                "harmed" if delta < -EPSILON else "improved" if delta > EPSILON else "neutral"
            )
            if row["category"] != expected:
                raise ValueError("gain label category mismatch")
            labels[qid] = Label(b3, b5, delta)
    if labels.keys() != ids:
        raise ValueError("missing or extra query labels")
    return labels, sha256(path.read_bytes())


def build_features(corpus, queries, data, baseline_paths):
    df = document_frequencies(corpus)
    features, cases, manifests = {}, {}, {}
    for split, path in baseline_paths.items():
        manifest, runs = read_rankings(path, data, corpus)
        ids = set(data["split"][split]["query_ids"])
        if manifest["split"] != split or set(manifest["queries"]) != ids:
            raise ValueError("M4 requires complete development split rankings")
        features[split] = {
            qid: extract(
                queries[qid], runs["B1"][qid], runs["B2"][qid], runs["B3"][qid], df, len(corpus)
            )
            for qid in sorted(ids)
        }
        cases[split] = {qid: min(50, len(runs["B3"][qid])) for qid in ids}
        manifests[split] = manifest
    if features["train"].keys() & features["validation"].keys():
        raise ValueError("train and validation overlap")
    return features, cases, manifests


def decisions(scores: dict) -> tuple[dict, list[dict]]:
    thresholds, rows = {}, []
    for name, values in scores.items():
        thresholds[name] = {}
        for budget in BUDGETS:
            rule = calibrate(values, budget, split="validation")
            thresholds[name][str(budget)] = rule
            for mode, selected in (
                ("exact", exact_selection(values, budget)),
                ("streaming_calibration", streaming_selection(values, rule)),
            ):
                rows.append(
                    {"mode": mode, "budget": budget, "policy": name, "selected_ids": selected}
                )
    return thresholds, rows


def summarize(labels: dict[str, Label], pairs: dict[str, int], chosen: set[str]) -> dict:
    n = len(labels)
    picked = [label for qid, label in labels.items() if qid in chosen]
    harms = [label.delta for label in picked if label.harm]
    rate = len(harms) / n
    ndcg = mean(
        label.reranked if qid in chosen else label.baseline for qid, label in labels.items()
    )
    return {
        "selected": len(chosen),
        "pairs": sum(pairs[qid] for qid in chosen),
        "realized_rate": len(chosen) / n,
        "mean_ndcg": ndcg,
        "mean_delta": sum(label.delta for label in picked) / n,
        "harm_rate": rate,
        "conditional_harm": len(harms) / len(chosen) if chosen else None,
        "benefit_rate": sum(label.delta > EPSILON for label in picked) / n,
        "utility": ndcg - BETA * rate,
        "strict_harm_rate": sum(label.delta < -1e-9 for label in picked) / n,
        "mean_harm_loss": -mean(harms) if harms else None,
        "mean_regret": mean(
            max(label.baseline, label.reranked)
            - (label.reranked if qid in chosen else label.baseline)
            for qid, label in labels.items()
        ),
    }


def evaluate(labels, pairs, selected):
    rows = []
    for row in selected:
        rows.append(
            {key: value for key, value in row.items() if key != "selected_ids"}
            | summarize(labels, pairs, row["selected_ids"])
        )
    for budget in BUDGETS:
        for name, scores in (
            ("oracle_quality", {qid: label.delta for qid, label in labels.items()}),
            (
                "oracle_utility",
                {qid: label.delta - BETA * label.harm for qid, label in labels.items()},
            ),
        ):
            rows.append(
                {"mode": "exact", "budget": budget, "policy": name}
                | summarize(labels, pairs, exact_selection(scores, budget))
            )
    for mode in ("exact", "streaming_calibration"):
        for budget in BUDGETS:
            runs = [
                row
                for row in rows
                if row["mode"] == mode
                and row["budget"] == budget
                and row["policy"].startswith("random_")
                and row["policy"] != "random_mean"
            ]
            summary = {"mode": mode, "budget": budget, "policy": "random_mean"}
            for key in METRICS:
                values = [row[key] for row in runs if row[key] is not None]
                summary[key] = mean(values) if values else None
            summary["random_ndcg_std"] = pstdev(row["mean_ndcg"] for row in runs)
            summary["random_harm_std"] = pstdev(row["harm_rate"] for row in runs)
            rows.append(summary)
    return rows


def diagnostics(features, gain, risk, labels):
    ids = list(features)
    y = [labels[qid].delta for qid in ids]
    flags = [labels[qid].harm for qid in ids]
    predicted = [risk[qid] for qid in ids]

    def correlation(values):
        value = float(spearmanr(values, y).statistic)
        return value if isfinite(value) else None

    bins = []
    for low in range(10):
        group = [i for i, p in enumerate(predicted) if min(int(p * 10), 9) == low]
        if group:
            bins.append(
                {
                    "lower": low / 10,
                    "n": len(group),
                    "predicted": mean(predicted[i] for i in group),
                    "observed": mean(flags[i] for i in group),
                }
            )
    return {
        "n": len(ids),
        "harm_count": sum(flags),
        "harm_prevalence": mean(flags),
        "brier": mean((p - flag) ** 2 for p, flag in zip(predicted, flags, strict=True)),
        "constant_train_reference_brier": None,
        "roc_auc": float(roc_auc_score(flags, predicted)) if len(set(flags)) == 2 else None,
        "average_precision": float(average_precision_score(flags, predicted))
        if len(set(flags)) == 2
        else None,
        "gain_mae": mean(abs(gain[qid] - labels[qid].delta) for qid in ids),
        "gain_spearman": correlation([gain[qid] for qid in ids]),
        "disagreement_spearman": correlation([1 - features[qid]["top10_jaccard"] for qid in ids]),
        "reliability": bins,
    }


def charts(root, rows, risk):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shown = (*SYSTEM_NAMES, "random_mean", "oracle_quality")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name in shown:
        series = [row for row in rows if row["mode"] == "exact" and row["policy"] == name]
        for ax, key, ylabel in zip(
            axes, ("mean_ndcg", "harm_rate"), ("Mean nDCG@10", "Harmed fraction"), strict=True
        ):
            ax.plot(
                [row["realized_rate"] for row in series],
                [row[key] for row in series],
                marker="o",
                label=name,
            )
            ax.set(xlabel="Realized reranked fraction", ylabel=ylabel)
            ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    figure.suptitle("SciFact development validation | exact batch budgets | n = 162")
    figure.savefig(root / "budgets.png", dpi=160)
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey")
    for row in risk["reliability"]:
        ax.scatter(row["predicted"], row["observed"], s=16 + row["n"])
    ax.set(
        xlim=(0, 1),
        ylim=(-0.025, 1.025),
        xlabel="Predicted harm probability",
        ylabel="Observed harmed fraction",
        title="SciFact development validation | risk bins",
    )
    figure.savefig(root / "reliability.png", dpi=160)
    plt.close(figure)


def validation_csv(rows, columns, split="validation"):
    return table([{"dataset": "scifact", "split": split, **row} for row in rows], columns)


def run(args):
    corpus, queries, source = load_inputs(args.data_dir, SEED)
    baseline = {split: args.scifact_runs / f"m2-{split}" for split in ("train", "validation")}
    reranked = {split: args.scifact_runs / f"m3-{split}-full" for split in baseline}
    features, pairs, manifests = build_features(corpus, queries, source, baseline)
    train, train_hash = read_labels(
        reranked["train"], baseline["train"], manifests["train"], set(features["train"])
    )
    router = fit(features["train"], train, split="train")
    val = features["validation"]
    gain, risk = router.predict(val)
    scores = policy_scores(val, gain, risk)
    thresholds, selected = decisions(scores)
    root = args.run_dir
    root.mkdir(parents=True, exist_ok=False)
    atomic_write(root / "status.json", canonical({"status": "started"}) + "\n")
    for split, values in features.items():
        atomic_write(
            root / f"features_{split}.csv",
            validation_csv(
                [{"query_id": qid, **row} for qid, row in values.items()],
                ["query_id", *NAMES],
                split,
            ),
        )
    atomic_write(
        root / "predictions.csv",
        validation_csv(
            [
                {"query_id": qid, "predicted_gain": gain[qid], "predicted_harm": risk[qid]}
                for qid in val
            ],
            ["query_id", "predicted_gain", "predicted_harm"],
        ),
    )
    decisions_payload = "".join(
        canonical({**row, "selected_ids": sorted(row["selected_ids"])}) + "\n" for row in selected
    )
    atomic_write(root / "decisions.jsonl", decisions_payload)
    atomic_write(
        root / "policy.json",
        canonical(
            {
                "spec": SPEC,
                "spec_sha256": sha256(canonical(SPEC).encode()),
                "weights": router.weights(),
                "thresholds": thresholds,
                "fit_split": "train",
                "calibration_split": "validation",
                "train_labels_sha256": train_hash,
                "decisions_sha256": sha256(decisions_payload.encode()),
                "dataset_sha256": source["archive_sha256"],
                "splits": {name: manifest["split_sha256"] for name, manifest in manifests.items()},
                "commit": git_value("rev-parse", "HEAD"),
                "scikit_learn": version("scikit-learn"),
            }
        )
        + "\n",
    )
    labels, val_hash = read_labels(
        reranked["validation"], baseline["validation"], manifests["validation"], set(val)
    )
    results = evaluate(labels, pairs["validation"], selected)
    measures = diagnostics(val, gain, risk, labels)
    train_rate = mean(label.harm for label in train.values())
    measures["train_harm_prevalence"] = train_rate
    measures["constant_train_reference_brier"] = mean(
        (train_rate - label.harm) ** 2 for label in labels.values()
    )
    measures["validation_labels_sha256"] = val_hash
    at_primary = next(
        row["selected_ids"]
        for row in selected
        if row["mode"] == "exact" and row["policy"] == "harm_aware" and row["budget"] == 0.25
    )
    measures["case_ids"] = {
        "selected_harmed": sorted(
            (qid for qid in at_primary if labels[qid].harm),
            key=lambda qid: (labels[qid].delta, qid),
        )[:5],
        "skipped_improved": sorted(
            (qid for qid in val.keys() - at_primary if labels[qid].delta > EPSILON),
            key=lambda qid: (-labels[qid].delta, qid),
        )[:5],
    }
    atomic_write(
        root / "summary.csv",
        validation_csv(
            results,
            [
                "mode",
                "budget",
                "policy",
                *METRICS,
                "random_ndcg_std",
                "random_harm_std",
            ],
        ),
    )
    atomic_write(root / "risk.json", canonical(measures) + "\n")
    charts(root, results, measures)
    atomic_write(root / "status.json", canonical({"status": "completed"}) + "\n")
    for row in results:
        if (
            row["mode"] == "exact"
            and row["budget"] == 0.25
            and (not row["policy"].startswith("random_") or row["policy"] == "random_mean")
        ):
            print(row["policy"], row["mean_ndcg"], row["harm_rate"], row["pairs"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/scifact/development"))
    parser.add_argument("--scifact-runs", type=Path, default=Path("runs/scifact"))
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
