"""Verify frozen policies and replay source validation without reading test data."""

import argparse
import os
import re
from math import isfinite
from pathlib import Path

import numpy as np
from scipy.special import expit

from rerankguard.artifacts import canonical, sha256
from rerankguard.m4 import summarize
from rerankguard.m5_freeze import (
    EVALUATION_PLAN,
    OUTPUT,
    PLAN_SHA,
    SPEC_HASH,
    checked_json,
    new_source,
    scifact_pick,
    scifact_sources,
    verify_input_plan,
)
from rerankguard.routing.features import NAMES
from rerankguard.routing.folds import FOLDS
from rerankguard.routing.policy import (
    BUDGETS,
    RANDOM_SEEDS,
    exact_selection,
    matrix,
    policy_scores,
    streaming_selection,
)

FREEZE_SHA = "327e7b8c84718b64ed811fe3ecd762cef1d470cb4e7b1d1f0ef7da22e0740f1b"


def freeze_fingerprint() -> str:
    """Pin an independently reproduced freeze explicitly, or verify the released one."""
    value = os.environ.get("RERANKGUARD_FREEZE_SHA256", FREEZE_SHA)
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError("RERANKGUARD_FREEZE_SHA256 must be a lowercase SHA-256 digest")
    return value


POLICIES = {
    "gain_only",
    "harm_aware",
    "disagreement",
    "low_confidence",
    *(f"random_{seed}" for seed in RANDOM_SEEDS),
}


def frozen_folds(root: Path = OUTPUT) -> dict:
    manifest = checked_json(root / "manifest.json", freeze_fingerprint())
    if (
        manifest["status"] != "frozen"
        or manifest["official_test_evaluation_approved"] is not False
        or manifest["input_plan_sha256"] != PLAN_SHA
        or manifest["fold_policy_sha256"].keys() != FOLDS.keys()
    ):
        raise ValueError("invalid global freeze manifest")
    result = {}
    for target, sources in FOLDS.items():
        folder = root / target
        policy = checked_json(folder / "policy.json", manifest["fold_policy_sha256"][target])
        if (
            policy["status"] != "frozen"
            or policy["target"] != target
            or set(policy["sources"]) != set(sources)
            or set(policy["source_train"]) != set(sources)
            or set(policy["source_calibration"]) != set(sources)
            or policy["spec_sha256"] != SPEC_HASH
            or sha256(canonical(policy["spec"]).encode()) != SPEC_HASH
            or canonical(policy["evaluation_plan"]) != canonical(EVALUATION_PLAN)
            or policy["thresholds"].keys() != POLICIES
        ):
            raise ValueError(f"invalid frozen policy: {target}")
        for rules in policy["thresholds"].values():
            if (
                set(rules) != set(map(str, BUDGETS))
                or rules["0.0"] != {"rule": "never"}
                or rules["1.0"] != {"rule": "always"}
                or any(
                    rules[str(b)].get("rule") != "gte" or not isfinite(rules[str(b)]["threshold"])
                    for b in BUDGETS[1:-1]
                )
            ):
                raise ValueError("invalid frozen thresholds")
        diagnostics = checked_json(
            folder / "source_validation.json", policy["source_validation_sha256"]
        )
        if diagnostics.keys() != set(sources):
            raise ValueError("invalid source validation provenance")
        result[target] = (policy, diagnostics)
    return result


def predict_weights(weights: dict, features: dict) -> tuple[dict, dict]:
    """Reproduce the frozen ridge prediction and logistic probability without fitting."""
    values = matrix(features)

    def raw(head):
        parameters = []
        for key in ("mean", "scale", "coefficient"):
            if head[key].keys() != set(NAMES):
                raise ValueError("invalid weights schema")
            parameters.append(np.asarray([head[key][name] for name in NAMES], dtype=float))
        means, scales, coefficients = parameters
        intercept = float(head["intercept"])
        if not np.isfinite(parameters).all() or not isfinite(intercept) or np.any(scales <= 0):
            raise ValueError("invalid fitted weights")
        return (values - means) / scales @ coefficients + intercept

    gain = raw(weights["gain"]).clip(-1, 1)
    harm = weights["harm"]
    if "smoothed_constant" in harm:
        if not 0 <= harm["smoothed_constant"] <= 1:
            raise ValueError("invalid constant risk")
        risk = np.full(len(features), harm["smoothed_constant"])
    else:
        risk = expit(raw(harm))
    return dict(zip(features, gain.tolist(), strict=True)), dict(
        zip(features, risk.tolist(), strict=True)
    )


def replay_source_validation():
    plans = verify_input_plan()
    frozen = frozen_folds()
    scifact = None
    for target, (policy, saved) in frozen.items():
        for source, entry in plans[target]["validation"].items():
            if source == "scifact":
                if scifact is None:
                    scifact = scifact_sources()
                data = scifact_pick(entry, *scifact, labels=True)
            else:
                data = new_source(source, "validation", entry, labels=True)
            gain, risk = predict_weights(policy["weights"], data["features"])
            scores = policy_scores(data["features"], gain, risk, dataset=source)
            expected = saved[source]["primary_budget"]
            for name, metrics in expected.items():
                pairs = dict.fromkeys(data["labels"], 50)
                for mode, selected in (
                    ("exact", exact_selection(scores[name], 0.25)),
                    (
                        "streaming_on_calibration_data",
                        streaming_selection(scores[name], policy["thresholds"][name]["0.25"]),
                    ),
                ):
                    actual = summarize(data["labels"], pairs, selected)
                    if actual != metrics[mode]:
                        raise ValueError(f"frozen replay mismatch: {target}/{source}/{name}/{mode}")
            print(f"{target} held out: {source} source-validation decisions reproduced")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-source-validation", action="store_true")
    args = parser.parse_args()
    if args.replay_source_validation:
        replay_source_validation()
    else:
        for target, (policy, _) in frozen_folds().items():
            print(f"{target}: verified frozen policy using {', '.join(policy['sources'])}")


if __name__ == "__main__":
    main()
