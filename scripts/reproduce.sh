#!/usr/bin/env bash
# Run from any directory with an installed, locked environment.
set -euo pipefail
cd "$(dirname "$0")/.."
python_bin=.venv/bin/python
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [[ ! -x "$python_bin" ]]; then
  printf '%s\n' 'Install first: uv sync --python 3.11 --locked --group m2' >&2
  exit 2
fi

case "${1:-}" in
  development)
    config=configs/scifact.yaml
    if [[ ! -f data/scifact/development/manifest.json ]]; then
      "$python_bin" -m rerankguard.scifact prepare
    fi
    for split in train validation; do
      baseline="runs/scifact/m2-$split"
      outcomes="runs/scifact/m3-$split-full"
      if [[ ! -d "$baseline" ]]; then
        "$python_bin" -m rerankguard.scifact retrieve --config "$config" --split "$split" --run-dir "$baseline"
      fi
      if [[ "$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$baseline/status.json")" != completed ]]; then
        "$python_bin" -m rerankguard.scifact evaluate --run-dir "$baseline"
      fi
      if [[ "$split" = train ]]; then limit=647; else limit=162; fi
      if [[ ! -d "$outcomes" ]]; then
        "$python_bin" -m rerankguard.m3 rerank --baseline "$baseline" --run-dir "$outcomes" --limit "$limit"
      fi
      if [[ "$("$python_bin" -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$outcomes/status.json")" != completed ]]; then
        "$python_bin" -m rerankguard.m3 evaluate --baseline "$baseline" --run-dir "$outcomes"
      fi
    done
    for dataset in nfcorpus fiqa; do
      if [[ ! -f "data/$dataset/development/manifest.json" ]]; then
        "$python_bin" -m rerankguard.m5 prepare --dataset "$dataset"
      fi
    done
    "$python_bin" -m rerankguard.m5 plan --train-cap 2000 --output runs/cross-domain/m5-capped-option.json
    for dataset in nfcorpus fiqa; do
      "$python_bin" -m rerankguard.m5_index "$dataset"
      for split in train validation; do
        "$python_bin" -m rerankguard.m5_source generate "$dataset" "$split"
        "$python_bin" -m rerankguard.m5_source evaluate "$dataset" "$split"
      done
    done
    "$python_bin" -m rerankguard.m5_freeze
    ;;
  official)
    if [[ "${2:-}" != --allow-test-evaluation ]]; then
      printf '%s\n' 'Official evaluation requires --allow-test-evaluation.' >&2
      exit 2
    fi
    : "${RERANKGUARD_FREEZE_SHA256:?Set the verified freeze fingerprint first. See docs/REPRODUCE.md.}"
    "$python_bin" -m rerankguard.m6_preflight --replay-source-validation
    for target in scifact nfcorpus fiqa; do
      if [[ ! -f "runs/heldout-m6/$target/unlabeled.json" ]]; then
        "$python_bin" -m rerankguard.m6_retrieve "$target"
      fi
    done
    for target in scifact nfcorpus fiqa; do
      "$python_bin" -m rerankguard.m6_evaluate counterfactuals "$target"
    done
    "$python_bin" -m rerankguard.m6_evaluate evaluate --allow-test-evaluation
    for target in scifact nfcorpus fiqa; do
      "$python_bin" -m rerankguard.m6_timing "$target"
    done
    "$python_bin" -m rerankguard.m6_report
    ;;
  *)
    printf '%s\n' "Usage: $0 development | official --allow-test-evaluation" >&2
    exit 2
    ;;
esac
