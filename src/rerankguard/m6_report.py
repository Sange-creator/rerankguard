"""Generate local figures and verify the M6 official and live output bundle."""

import csv
import json
from pathlib import Path

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.m6_preflight import freeze_fingerprint
from rerankguard.m6_retrieve import COUNTS, ROOT
from rerankguard.m6_timing import METHODS
from rerankguard.routing.policy import BUDGETS

POLICIES = (
    ("gain_only", "Gain-only"),
    ("harm_aware", "Harm-aware"),
    ("disagreement", "Disagreement"),
    ("low_confidence", "Low confidence"),
    ("random_mean", "Random (10 seeds)"),
)


def report(root: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (root / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    info = json.loads((root / "analysis.json").read_text())
    intervals = json.loads((root / "intervals.json").read_text())
    figure, axes = plt.subplots(3, 2, figsize=(11, 11), layout="constrained")
    primary, timings, baseline = {}, {}, {}
    for y, (target, count) in enumerate(COUNTS.items()):
        folder = root / target
        official = json.loads((folder / "official_metrics.json").read_text())
        if (
            len(official["by_query"]) != count
            or official["manifest_sha256"] != freeze_fingerprint()
            or info["counts"][target]["pairs"] != count * 100
        ):
            raise ValueError("missing official test outcomes")
        baseline[target] = official["baselines"]
        primary[target] = {}
        for mode in ("exact", "streaming"):
            available = [row for row in rows if row["dataset"] == target and row["mode"] == mode]
            by_budget = [row for row in available if float(row["budget"]) == 0.25]
            primary[target][mode] = {row["policy"]: row for row in by_budget}
            for key in ("gain_only", "harm_aware"):
                series = [row for row in available if row["policy"] == key]
                if sorted(float(row["budget"]) for row in series) != list(BUDGETS):
                    raise ValueError("missing policy budgets")
                if mode == "exact" and any(
                    int(row["pairs"]) != 50 * int(count * float(row["budget"])) for row in series
                ):
                    raise ValueError("unexpected exact-budget pair counts")
        live = json.loads((folder / "live_timing.json").read_text())
        if (
            live["plan"]["freeze_sha256"] != freeze_fingerprint()
            or len(live["plan"]["query_ids"]) != 100
        ):
            raise ValueError("live timing plan mismatch")
        with (folder / "live_timing.csv").open() as stream:
            trials = list(csv.DictReader(stream))
        for method in METHODS:
            for step in (1, 2, 3):
                found = [
                    row for row in trials if row["pass"] == str(step) and row["method"] == method
                ]
                if len(found) != 100 or {row["query_id"] for row in found} != set(
                    live["plan"]["query_ids"]
                ):
                    raise ValueError("live timing coverage differs from locked subset")
        timings[target] = live["summary"]
        for name, label in POLICIES:
            series = sorted(
                [
                    row
                    for row in rows
                    if row["dataset"] == target and row["mode"] == "exact" and row["policy"] == name
                ],
                key=lambda row: float(row["budget"]),
            )
            for ax, metric in zip(axes[y], ("mean_ndcg", "harm_rate"), strict=True):
                ax.plot(
                    [float(row["realized_rate"]) * 100 for row in series],
                    [float(row[metric]) for row in series],
                    marker="o",
                    label=label,
                )
                ax.grid(alpha=0.2)
                ax.set(xlabel="Reranked queries (%)", title=f"{target} (n={count})")
        axes[y, 0].set_ylabel("Mean nDCG@10")
        axes[y, 1].set_ylabel("Harmed-query rate")
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("Held-out BEIR | exact batch budgets | frozen policies")
    figure.savefig(root / "exact_budget_curves.png", dpi=170)
    plt.close(figure)

    figure, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    names = [*COUNTS, "macro"]
    for ax, (metric, label) in zip(
        axes,
        (
            ("ndcg", "nDCG@10"),
            ("harm", "Harmed-query rate"),
            ("utility", "Utility"),
        ),
        strict=True,
    ):
        for i, name in enumerate(names):
            mid, low, high = intervals[metric][name]
            ax.hlines(i, low, high, color="#1c6286")
            ax.scatter(mid, i, color="#1c6286", zorder=2)
        ax.set_yticks(range(len(names)), names)
        ax.axvline(0, color="#777777", linestyle="--")
        ax.set_xlabel(label)
    figure.suptitle("Harm-aware minus gain-only | 25% budget | paired 95% intervals")
    figure.savefig(root / "paired_intervals.png", dpi=170)
    plt.close(figure)
    atomic_write(
        root / "report_data.json",
        canonical(
            {
                "status": "completed",
                "frozen_manifest_sha256": freeze_fingerprint(),
                "primary": primary,
                "timing": timings,
                "baselines": baseline,
                "intervals": intervals,
                "evaluation": info,
            }
        )
        + "\n",
    )
    files = [
        "summary.csv",
        "intervals.json",
        "analysis.json",
        "report_data.json",
        "exact_budget_curves.png",
        "paired_intervals.png",
    ]
    atomic_write(
        root / "run_manifest.json",
        canonical(
            {
                "status": "completed",
                "frozen_manifest_sha256": freeze_fingerprint(),
                "development_only": False,
                "targets": COUNTS,
                "outputs": {name: sha256((root / name).read_bytes()) for name in files},
            }
        )
        + "\n",
    )


if __name__ == "__main__":
    report(ROOT)
