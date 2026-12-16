# Reproduce the demo and audit the benchmark results

Run commands from the repository root. The verified environment was CPython
3.11.15 on an Apple Silicon MacBook Pro with 8 GiB RAM, using CPU. The exact
Python package resolution is in [uv.lock](../uv.lock).

## 1. Run the demo without models or corpora

```sh
uv sync --python 3.11 --locked
uv run --offline --locked python -m rerankguard.portfolio demo
uv run --offline --locked rerankguard smoke --config configs/smoke.yaml --run-dir runs/synthetic/repro
uv run --offline --locked pytest -q
uv run --offline --locked ruff check .
```

The toy demo calculates three rankings for a single query and then shows
separate measured M6 aggregates from disk. The smoke runner processes the
entire toy fixture. Pick a new output directory for every smoke run.
The first environment installation may need access to the Python package
registry, unless the wheels are already cached. The demo and tests make
no model or corpus downloads. Optional FAISS tests can be enabled by
including `--group m2` when syncing and running pytest.

## 2. Verify the released aggregates

The [aggregate directory](../results/heldout_m6) contains the full budget
summary, confidence intervals, baseline and live timing aggregates, and two
plots. Its [export manifest](../results/heldout_m6/manifest.json) records the
SHA-256 for each file. It binds them to the original local evaluation and
policy-freeze hashes below. To regenerate the export from the original run:

```sh
uv run --offline --locked python -m rerankguard.portfolio export --source runs/heldout-m6 --output results/heldout_m6
```

The export verifies the source manifest and the individual files before
writing. The packaged plots and outputs are text-free benchmark aggregates.
They are sufficient to check the report tables without official qrels.

The compact frozen router policies are also included in
[`artifacts/frozen-router-v1`](../artifacts/frozen-router-v1). Their manifest
binds each policy to a SHA-256 checksum. The API verifies these checksums
before inference. The policy files support artifact-based use; reproducing
their training and replaying source-validation decisions still requires the
development data and intermediate run artifacts described below.

| Artifact | SHA-256 |
| --- | --- |
| M6 run manifest, `runs/heldout-m6/run_manifest.json` | `d93294baf7852d12242303afde3016ed4e0262bc2b8cf561804067a2ff1b1226` |
| M5 global policies, `artifacts/frozen-router-v1/manifest.json` | `327e7b8c84718b64ed811fe3ecd762cef1d470cb4e7b1d1f0ef7da22e0740f1b` |
| Approved capped source plan | `7a3fca087ff3bcd89c156b14c23011e4cefe98eac34d182b27893115d1ff22cf` |
| Locked M4 feature and model specification | `200441ce3b956d209279a7765c63d6f962ebc104670d7140a1a2b6b058e0d4d1` |

## Repeat the full benchmark

Review the [source terms](SOURCES.md) before downloading the datasets.
The full workflow was measured on an Apple Silicon MacBook CPU. The short
command-line demo is the quick way to review the project. The steps below
can take hours and keep models and benchmark data local.

```sh
uv sync --python 3.11 --locked --group m2
./scripts/fetch_inputs.sh
./scripts/reproduce.sh development
```

Development preparation verifies the archive checksums and uses train and
validation judgments. It builds the SciFact baselines, records reranking
outcomes, and freezes three policies. Long cross-domain runs checkpoint
document vectors and scored queries. If an early SciFact output directory
is incomplete, move it aside before retrying that stage. Keep original
run folders separate from new runs.

Pin the manifest from your independently reproduced development freeze.
The released evaluation defaults to the fingerprint of its archived
policies. Your new freeze can have different bytes because manifests
include run provenance and fitted coefficients.

```sh
export RERANKGUARD_FREEZE_SHA256="$(
  .venv/bin/python -c 'from pathlib import Path; from hashlib import sha256; print(sha256(Path("runs/cross-domain/frozen/manifest.json").read_bytes()).hexdigest())'
)"
.venv/bin/python -m rerankguard.m6_preflight --replay-source-validation

# Run this only after approving official test access.
./scripts/reproduce.sh official --allow-test-evaluation
```

The official workflow seals target decisions before loading judgments,
checks those decisions against the pinned freeze, and saves quality,
uncertainty, and separate live timing in `runs/heldout-m6/`. A new freeze
needs a clean official run directory. Runtime varies by machine and
system load. The aggregate export reproduces the historical run only.
See [PROGRESS.md](PROGRESS.md) for the historical commands and hashes.
