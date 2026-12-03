# RerankGuard

RerankGuard studies when a hybrid search engine should spend extra compute on a
cross-encoder reranker. At the same **25% reranking budget**, a harm-aware router
reduced the average harmed-query rate by **0.81 percentage points** across
**1,271 held-out queries** from SciFact, NFCorpus, and FiQA. The 95% interval for
the change in mean nDCG@10 included zero.

[Technical report](report/TECHNICAL_REPORT.md) ·
[Five-minute demo](docs/DEMO.md) ·
[Reproduction guide](docs/REPRODUCE.md) ·
[Results and figures](results/heldout_m6) ·
[Data and model credits](docs/SOURCES.md)

## Run the demo

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and use a
shell from the repository root. uv can install Python 3.11 if needed.

```sh
git clone https://github.com/Sange-creator/rerankguard.git
cd rerankguard
uv sync --python 3.11 --locked
uv run --offline --locked python -m rerankguard.portfolio demo
```

The demo runs an eight-document example and then shows measured benchmark
aggregates. The toy results and the measured results are labeled separately.
After setup, the demo requires no credentials, benchmark files, model weights,
or GPU. The initial dependency installation may need internet access.

## What the experiment compares

BM25 and BGE fetch candidate documents, and reciprocal rank fusion combines
the two rankings. The router decides which queries to pass to MiniLM, which
reranks the hybrid top 50. Both learned policies use the same gain predictor.
The harm-aware policy also subtracts a penalty for the probability of
lowering nDCG@10 by more than 0.01.

| Held-out domain | Pairs per policy | Harmed queries, gain-only → harm-aware | nDCG@10, gain-only → harm-aware |
| --- | ---: | ---: | ---: |
| SciFact | 3,750 | 8 → 4 | 0.7191 → 0.7228 |
| NFCorpus | 4,000 | 14 → 11 | 0.3479 → 0.3490 |
| FiQA | 8,100 | 32 → 31 | 0.3547 → 0.3520 |

The paired 95% interval for the average harm-rate difference was **−1.60 to
−0.07 percentage points**. The nDCG@10 difference was **+0.0007** (−0.0018 to
+0.0031). These results describe one fixed hybrid system and three datasets.
Dense-only retrieval did better than both learned hybrid policies on FiQA.

## Verify or reproduce

```sh
uv run --offline --locked pytest -q
uv run --offline --locked ruff check .
uv run --offline --locked rerankguard smoke --run-dir runs/synthetic/example
```

For the **full benchmark**, follow the
[reproduction guide](docs/REPRODUCE.md#repeat-the-full-benchmark). It covers
pinned downloads, development training, policy freezing, the separate official
test command, and live CPU timing. The original full run took several hours
on an Apple Silicon laptop. The checked-in aggregates let you inspect the
results without repeating the benchmark.

## Project layout

```text
.github/workflows/   Offline demo and test checks
configs/            Retrieval and smoke-test settings
docs/               Protocol, run log, reproduction and interview guides
report/             Technical report
results/heldout_m6/ Aggregate tables, plots and provenance hashes
scripts/            Opt-in model/data acquisition and benchmark entry points
src/rerankguard/    Retrieval, router, evaluation and command modules
tests/              Unit tests and hand-authored fixture
```

Model weights, benchmark inputs, and per-query runs stay in ignored directories.
See the [contributions note](docs/CONTRIBUTIONS.md) for assistance and review status.
