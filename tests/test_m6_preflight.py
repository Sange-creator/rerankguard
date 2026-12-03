import pytest

from rerankguard.evaluation.bootstrap import paired_interval
from rerankguard.m6_preflight import checked_json, freeze_fingerprint, predict_weights
from rerankguard.routing.features import NAMES
from rerankguard.routing.policy import Label, fit


@pytest.mark.parametrize("all_neutral", [False, True])
def test_serialized_frozen_weights_match_trained_estimator(all_neutral):
    train = {"a": dict.fromkeys(NAMES, -1.0), "b": dict.fromkeys(NAMES, 2.0)}
    train_labels = {"a": Label(0.5, 0.4, -0.1), "b": Label(0.5, 0.7, 0.2)}
    if all_neutral:
        train_labels = dict.fromkeys(train_labels, Label(0.5, 0.5, 0.0))
    router = fit(train, train_labels, split="train")
    inputs = {"x": dict.fromkeys(NAMES, 1.0), "y": dict.fromkeys(NAMES, 100.0)}
    expected = router.predict(inputs)
    observed = predict_weights(router.weights(), inputs)
    for actual, want in zip(observed, expected, strict=True):
        assert actual == pytest.approx(want)


def test_manifest_rejects_changed_payload(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text('{"status":"frozen"}')
    with pytest.raises(ValueError, match="fingerprint"):
        checked_json(path, "wrong-hash")


def test_equal_domain_bootstrap_gives_equal_weight_despite_count_difference():
    assert paired_interval({"small": {"q": 1}, "big": {str(i): 0 for i in range(100)}}) == (
        0.5,
        0.5,
        0.5,
    )
    first = {"scifact": {"x": 0.1, "y": -0.2, "z": 0.4}}
    second = {"scifact": dict(reversed(list(first["scifact"].items())))}
    assert paired_interval(first) == paired_interval(second)
    assert paired_interval({"fiqa": {"x": 0.0, "y": 0.0}}) == (0.0, 0.0, 0.0)


def test_independent_freeze_requires_an_explicit_valid_fingerprint(monkeypatch):
    monkeypatch.delenv("RERANKGUARD_FREEZE_SHA256", raising=False)
    original = freeze_fingerprint()
    assert len(original) == 64
    monkeypatch.setenv("RERANKGUARD_FREEZE_SHA256", "a" * 64)
    assert freeze_fingerprint() == "a" * 64
    monkeypatch.setenv("RERANKGUARD_FREEZE_SHA256", "auto")
    with pytest.raises(ValueError, match="SHA-256"):
        freeze_fingerprint()
