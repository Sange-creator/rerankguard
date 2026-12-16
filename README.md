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

## Run the interactive search website

The website is a small interactive demonstration of the full decision flow. It
searches the eight-document synthetic fixture with BM25 and BGE, combines their
rankings with reciprocal rank fusion (RRF), extracts the router's query
features, and applies a frozen harm-aware policy to a batch. MiniLM reranks
exactly `floor(0.25 * batch size)` queries selected by the router. This is
separate from the full benchmark described below. The toy fixture does not
establish retrieval quality on a real document collection.

Install the model dependencies and download the exact model revisions used by
the project. These model files are kept locally in the ignored `cache/`
directory and are not stored in Git.

```sh
uv sync --python 3.11 --locked --group m2

uv run --group m2 hf download BAAI/bge-small-en-v1.5 \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  special_tokens_map.json vocab.txt \
  --revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a \
  --local-dir cache/models/bge-small-en-v1.5/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a

uv run --group m2 hf download cross-encoder/ms-marco-MiniLM-L6-v2 \
  config.json model.safetensors tokenizer.json tokenizer_config.json \
  special_tokens_map.json vocab.txt \
  --revision 233902d25c440f23af6f7d6e94d2946bac0bee0a \
  --local-dir cache/models/ms-marco-MiniLM-L6-v2/233902d25c440f23af6f7d6e94d2946bac0bee0a
```

Run the API and website locally:

```sh
uv run --group m2 uvicorn rerankguard.api:app --reload
```

Open `http://127.0.0.1:8000/` in a browser. Enter at least four queries, one
per line, and select the target-domain policy. The first batch loads the models
and may take longer than later batches. The `/health` endpoint checks that the
API responds. `POST /batch-search` returns each query's router decision and
ranked results. `GET /search?query=QUASAR` remains available as an
always-reranked comparison endpoint.

The three frozen policies are included in
[`artifacts/frozen-router-v1`](artifacts/frozen-router-v1). The web demo checks
their checksums before use. To reproduce the policies from development data,
follow the development workflow in the
[reproduction guide](docs/REPRODUCE.md#repeat-the-full-benchmark). The full
workflow can take hours. Official held-out test evaluation is a separate step.

### Evaluate the demo

The website has three sections:

- **Try your own queries:** inspect the router's decisions on free-text batches.
  Without relevance labels, router scores alone do not measure search quality.
- **Labeled evaluation:** run the four eligible synthetic queries and compare
  hybrid search, always-rerank, and the frozen RerankGuard policy. It reports
  nDCG@10, harmed-query counts (a drop greater than 0.01), rerank counts, and
  per-query document order and relevance labels. The fixture's `ocean` query
  is excluded because it has no positive judgment. The evaluation actually
  runs MiniLM for all four queries to measure the counterfactual; the selective
  result uses MiniLM only for the one query selected by the policy.
- **Held-out research benchmark:** inspect the saved, checksum-verified
  aggregates for 1,271 queries, without running the full experiment.

The labeled toy evaluation illustrates the metrics and decision process. It
does not demonstrate that the policy generalizes to new collections. See
[M6 results](docs/M6_RESULTS.md) for the held-out evidence and limitations.

The same evaluation data is available as JSON:

```sh
curl 'http://127.0.0.1:8000/evaluation?target_domain=scifact'
curl 'http://127.0.0.1:8000/benchmark'
```

### Search architecture

```mermaid
flowchart TD
    A[Browser or API client] --> B[FastAPI]
    B --> C[BM25 keyword search]
    B --> D[BGE semantic search]
    C --> E[RRF hybrid ranking]
    D --> E
    E --> F[Frozen harm-aware router]
    F -->|Selected| G[MiniLM reranking]
    F -->|Skipped| H[Return hybrid ranking]
    G --> I[Return reranked ranking]
```

BM25 and BGE retrieve candidates. MiniLM is an existing pretrained model,
while RerankGuard's learned router predicts whether spending additional
compute on reranking is worthwhile. The bundled router weights are separate
from the downloaded Hugging Face models.

## Run the website in Docker

Build the image from the repository root:

```sh
docker build -t rerankguard-demo .
```

Start the container and mount the downloaded models read-only:

```sh
docker run --rm -p 8000:8000 \
  -v "$PWD/cache/models:/app/cache/models:ro" \
  rerankguard-demo
```

Open `http://127.0.0.1:8000/` in a browser. The image contains the application
and its Python dependencies. The model weights remain in `cache/models/` on
the host and are made available to the container through a read-only mount.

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
artifacts/          Frozen router policies and provenance
configs/            Retrieval and smoke-test settings
docs/               Protocol, run log, reproduction and interview guides
report/             Technical report
results/heldout_m6/ Aggregate tables, plots and provenance hashes
scripts/            Opt-in model/data acquisition and benchmark entry points
src/rerankguard/    Retrieval, router, evaluation and command modules
static/             Interactive search and evaluation page
tests/              Unit tests and hand-authored fixture
```

Model weights, benchmark inputs, and per-query runs stay in ignored directories.
