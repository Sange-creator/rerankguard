# Progress

See [ROADMAP.md](ROADMAP.md) for current status, next decisions, and hardware planning.

## 2026-12-02 — M0 and M1 acceptance gate

**Result:** Both local gates passed. The executed run used the synthetic fixture only.
Official test qrels were never accessed, and no models were downloaded. No BEIR,
neural retrieval, reranking, or routing experiment was executed.

### M0 — setup, inputs, protocol

- Inspected the ORAN workspace before editing. Git had no commits, and the only existing
  workspace files were prior PDF deliverables and scratch files under `output/` and
  `tmp/`. Kept those files intact. Used the original research plan as the implementation specification.
- Added `pyproject.toml`, `uv.lock`, `.gitignore`, the CLI entry points, strict YAML
  validation, the synthetic fixture loader, README, and protocol. The fixture keeps
  leading zeros in IDs and validates duplicates, links, and relevance grades.
- Used installed CPython 3.11.15 via uv 0.11.13. The shell's default Python was 3.14.7.
  Machine was an arm64 MacBookPro17,1 with 8 GiB RAM, running macOS 26.4.1. Smoke ran on CPU.
  Runtime versions include rank-bm25 0.2.2, NumPy 2.4.6, PyYAML 6.0.4,
  ir-measures 0.4.3, and pytrec-eval-terrier 0.5.11. Dev versions are pytest 9.2.0
  and Ruff 0.17.6. See the lockfile for transitive dependencies.

### M1 — rankings, metrics, and smoke

- Added word tokenization, rank-bm25 Okapi, exact cosine for hand-authored vectors,
  and reciprocal rank fusion. A stable document order resolves ties. The BM25 index
  is reused in memory within the smoke run. Persistent indexing and cache reuse are
  deferred to the real-data stage.
- Added a canonical `ir_measures` adapter, ranking validation, atomic file writes, and
  a deterministic manifest with config and fixture hashes. A smoke run writes ranked
  IDs, raw scores and ranks for future feature extraction, plus the full RRF union.
  Its CSVs identify the split as synthetic. Historical PDF scratch files are excluded
  from Ruff, so checks cover RerankGuard source and tests.
- The executed smoke covered eight documents and five queries. It scored four queries
  and explicitly excluded query `005` because it has no positive judgments. BM25
  returned all-zero scores for query `003`. The run emitted synthetic mean nDCG@10 of
  0.8288662192 for BM25, 0.8569093336 for the toy vectors, and 0.8576691395 for RRF.
  These values check that the pipeline produces scores from the fixture.
- The metric tests check hand-calculated binary recall, precision and reciprocal
  rank, and graded nDCG using linear gain. A hand-authored harmful reordering tests
  the metric; it does not invoke a reranker. Changing fixture judgments changed the
  scores while leaving all ranking files byte-identical.

### Commands and observed outcomes

| Command | Outcome |
| --- | --- |
| `git status --short --branch`, `python3 --version`, `uv python list --only-installed`, `uname -sm`, `sysctl -n hw.memsize hw.model` | No Git commits, Python 3.11.15 available alongside the system/default Pythons, Darwin arm64, 8 GiB, MacBookPro17,1. |
| `uv sync --python 3.11` | Resolved 14 packages and installed 13, including the local package. Downloads were Python packages only. |
| `uv sync --python 3.11 --locked` | Checked 13 installed packages with the same resolution. |
| `uv run --offline --locked python -m rerankguard --help` | Exit 0. Listed `doctor` and `smoke`. |
| `uv run --offline --locked rerankguard doctor` | Exit 0. Validated base config, found the fixture, reported the CPU environment and about 19.9 GB of free disk, and found no local data/cache directories. |
| `.venv/bin/ruff check src tests --fix` | Initial pass found three issues. The import order was fixed automatically. Formatting resolved the two overlong lines. A subsequent scope check passed. |
| `uv run --offline --locked pytest -q` | First suite passed 25 tests. Final suite passed 26 tests in 0.25 seconds. |
| `uv run --offline --locked ruff check .` | All checks passed. |
| `uv run --offline --locked ruff format --check src tests` | All 15 Python files were already formatted. |
| `uv run --offline --locked rerankguard smoke --config configs/smoke.yaml --run-dir runs/synthetic/demo` | Exit 0. Wrote the synthetic table, per-query metrics, four ranking files, resolved config, manifest, and completed status. |
| `uv run --offline --locked rerankguard smoke --config configs/smoke.yaml --run-dir runs/synthetic/gate-repeat` | Exit 0 with the same table. |
| `diff -r runs/synthetic/demo runs/synthetic/gate-repeat` | Exit 0 with no differences. |

No blockers for M0 or M1. The CLI resolves config and fixture paths from the checkout
root. The manifest records a null Git commit because this workspace has no commits.
Only M0/M1 settings are active. The protocol describes the later test lock and fold rules;
the current CLI has no path for official datasets, models, or labels. M2 remains pending
user approval.

Review the [worked example](learning_notes.md) and answer these questions before moving on:

1. What is a qrel, and why is it kept out of retrieval and policy decisions?
2. How does RRF handle swapped first and second positions across two retrieval lists?
3. How can nDCG drop even if a reranked list still contains every relevant document?

## 2026-12-03 — M2 SciFact development retrieval

M2 was explicitly approved. The SciFact retrieval workflow has three separate
commands for preparing data, generating rankings, and evaluating them. Preparation
reads the combined query file and keeps only IDs in the official training judgments.
The downloaded archive contains the benchmark's official test member, which stayed
unopened and unextracted. No cross-encoder or router was run.

### Inputs and reproducibility

- [BEIR catalogue](https://github.com/beir-cellar/beir/wiki/Datasets-available) and
  [original SciFact project](https://github.com/allenai/scifact). The downloaded
  archive matched catalogue MD5 `5f7d1de60b170fc8027bb7898e2efca1`. Archive SHA-256
  was `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`.
  The [BEIR dataset card](https://huggingface.co/datasets/BeIR/scifact) identifies
  CC BY-SA 4.0. The dataset is kept locally and excluded from Git.
- 5,183 documents and 809 official training queries. Hash split with seed 42 keeps
  two groups of exact normalized duplicates together. The train subset has 647
  queries with hash `aa5fd2e6e60e18ce193a76a199ba45ec2ffa8a83db108614f3a13e91d71f5535`.
  The validation subset has 162 with hash
  `2fcfad9657e296b058e1949f73b3a7180dedd65edc9ee4f58c6db43f02d3e98a`.
- [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5/tree/5c38ec7c405ec4b44b94cc5a9bb96e735b38267a)
  has MIT licensing and is pinned to `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`.
  Downloaded only `config.json`, `model.safetensors`, `tokenizer.json`,
  `tokenizer_config.json`, `special_tokens_map.json`, and `vocab.txt` from the
  pinned revision's `resolve` URLs. Safetensors SHA-256 matched the publisher:
  `3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad`. The
  model and each tokenizer file hash are recorded in the run manifest. Inference
  uses local files, no remote code, CLS pooling, 512 tokens maximum, and unit-normalized
  float32 vectors. The exact backend is FAISS IndexFlatIP. The run uses CPU,
  batch size 16 and four PyTorch threads on the 8 GiB Apple Silicon Mac.
- Python 3.11.15. M2 installed Torch 2.15.0, Transformers 5.25.1, FAISS CPU 1.16.0,
  Tokenizers 0.23.3 and Safetensors 0.8.0. See `uv.lock` for the full environment.
  No reranker/model fitting is part of the M2 dependency or run protocol.

### Commands and observed outcomes

| Command | Outcome |
| --- | --- |
| Local synthetic baseline checkpoint | Preserved the M0/M1 implementation before the SciFact run. |
| `curl -fsSL --max-time 25 https://raw.githubusercontent.com/wiki/beir-cellar/beir/Datasets-available.md` | Located the published SciFact archive and MD5. |
| `curl -fL --retry 1 --max-time 90 -o data/scifact/source.zip.part https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip` | Downloaded the 2.7 MiB archive and moved it to `data/scifact/source.zip`. |
| `curl -fsSL --max-time 25 https://huggingface.co/api/models/BAAI/bge-small-en-v1.5` | Returned the full revision recorded above. |
| `curl -fsSL --retry 2 --max-time 180 -o <file>.part https://huggingface.co/BAAI/bge-small-en-v1.5/resolve/<revision>/<file>` | Downloaded each of the six files above to the pinned local directory, then renamed them. `shasum -a 256` matched the published weight hash. |
| `uv sync --python 3.11 --group m2` | Resolved 70 packages, installed 38 new packages in this environment. |
| `.venv/bin/python -m rerankguard.scifact prepare` | Verified archive, opened only the corpus, query, and official train judgment members, and wrote both development split counts and hashes. |
| `.venv/bin/ruff check src --fix`, `.venv/bin/ruff format src` | Initial lint flagged five long lines. Formatting resolved all five. |
| `.venv/bin/ruff check .`, `uv run --offline --locked --group m2 pytest -q` | Ruff passed and 31 tests passed. Tests cover exact cutoff ties, deterministic grouped splits, exclusive development extraction, and cache validation. |
| `git diff --cached --check`, `git commit -m 'Add pinned SciFact development retrieval and evaluation'` | Checks passed and code was committed at `a8a1304`. |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.scifact retrieve --split train --limit 20 --run-dir runs/scifact/pilot-20` | Exit 134. Torch and FAISS tried to load conflicting OpenMP runtimes in the same macOS process. The verified vector cache was written before the abort. The interval from run start to cache manifest was 335.7 s by file timestamps, including setup and saving. The failed run has no evaluation results. |
| `git commit -m 'Isolate PyTorch and FAISS OpenMP runtimes on macOS'` | Committed at `840dcec`. A spawned encoder process isolates the runtimes while retaining exact FAISS search. |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.scifact retrieve --split train --limit 20 --run-dir runs/scifact/pilot-20-retry` and `.venv/bin/python -m rerankguard.scifact evaluate --run-dir runs/scifact/pilot-20-retry` | Both exit 0. Evaluated all 20 claims on BM25, BGE, and RRF. |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.scifact retrieve --split "$split" --run-dir "runs/scifact/m2-$split"` and `.venv/bin/python -m rerankguard.scifact evaluate --run-dir "runs/scifact/m2-$split"`, for `train` and `validation` | Both complete development splits ran successfully, with 647 train and 162 validation claims scored per method. |
| `uv run --offline --locked --group m2 pytest -q`, `.venv/bin/ruff check .`, `.venv/bin/ruff format --check src tests` | Final rerun passed all 31 tests. Lint passed and 19 files were already formatted. |

### Actual development results

| Run | Queries | BM25 nDCG@10 | BGE nDCG@10 | Hybrid nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| Train pilot | 20 | 0.6958 | 0.6989 | 0.7026 |
| Full development train | 647 | 0.6604 | 0.7546 | 0.7283 |
| Development validation | 162 | 0.6479 | 0.7165 | 0.7148 |

On validation, Recall@100 was 0.9192 (BM25), 0.9763 (BGE), and 0.9794 (hybrid).
BGE put relevant documents slightly higher on average than hybrid by nDCG@10, while
hybrid recovered slightly more relevant documents at depth 100. These are descriptive
development results. The 20-query pilot is part of train and can disagree with the
full train set. This baseline does not measure a reranker or establish any policy gain.

Query `109` in the pilot was verified against the source corpus. Its judged document
`4319174` appeared at BM25 rank 2, BGE rank 1, and RRF rank 1. Every run checked
original IDs, complete query coverage, ranking order, cutoffs, and artifact hashes.

The successful pilot reused the cold cache in 0.012 s. It built the BM25 index in
0.365 s and the in-memory FAISS index in 0.192 s. Encoding the 20 queries took
0.374 s after loading the model. BM25, exact dense search, and fusion together took
0.548 s for that batch. Peak RSS was 395 MiB for the encoder worker and 301 MiB for
the search process during this warm pilot, reported per process. Cold-encoding peak
RSS was not captured after the abort. The model truncated 455 of 5,183 documents
at 512 tokens and no queries in either development split. These timings describe the
Mac and are not cross-encoder or deployment latency measurements.

**Gate passed.** Run manifests use code commit `840dcec`. No remaining M2 blockers.
M3 is the next decision and requires separate approval. Model weights, dataset files,
and runner outputs remain local and ignored by Git. See [interview notes](INTERVIEW.md).

## 2026-12-03 — M3 bounded reranking pilots

**Status:** Pilot passed across both SciFact development splits. The full-split gate
still requires the longer run. No official test judgments were accessed, no
controller was fitted, and no jobs are left running.

- Pinned [MiniLM](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a)
  at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. Safetensors SHA-256 matched
  `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae`.
  Used config, weights, tokenizer JSON/config, special tokens map, and vocabulary,
  all from pinned URLs. CPU, four PyTorch threads, batches of 16, 512-token cap.
- Took the first 20 query IDs by seeded hash in each development split. B4 reranks
  the dense top 50. B5 reranks the hybrid top 50. B3 keeps the hybrid list as is.
  Each reranked list held exactly the same documents as its source, kept the tail
  byte-for-byte at the hit level, and broke score ties by original rank.
- The evaluator separately opened the prepared development judgments. It verified
  source and reranked artifact hashes, query coverage, exact score-to-rank ordering,
  shortlist and tail preservation, pair counts, and unchanged B3/B5 Recall@100.
  Per-query diagnostics distinguish known relevant, judged zero, and unjudged IDs.

| Check | Actual command | Outcome |
| --- | --- | --- |
| Git branch | Created the local reranking branch | Branched from the documented M2 checkpoint. |
| Model metadata and files | Python `urlopen('https://huggingface.co/api/models/cross-encoder/ms-marco-MiniLM-L6-v2', timeout=30)`, then `curl -fsSL --retry 2 --max-time 150 -o <file>.part <pinned-resolve-url>` for six files | Revision resolved and all downloads succeeded. `shasum -a 256 cache/models/ms-marco-MiniLM-L6-v2/*/model.safetensors` matched the published hash. |
| Train and validation scoring | `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.m3 rerank --baseline runs/scifact/m2-$split --run-dir runs/scifact/m3-$split-pilot` for each split | Both exit 0. Each scored 2,000 query-document pairs. |
| Train and validation evaluation | `.venv/bin/python -m rerankguard.m3 evaluate --baseline runs/scifact/m2-$split --run-dir runs/scifact/m3-$split-pilot` for each split | Both exit 0. Produced baseline, paired metrics and labels, timings, selected examples, and signed-gain SVGs. Both SVGs parsed and their bin counts summed to 20. |
| Lint and tests | `.venv/bin/ruff check .`, `uv run --offline --locked --group m2 pytest -q`, `.venv/bin/ruff format --check src tests` | Ruff passed, 42 tests passed, 23 files already formatted. An initial unused import in the new evaluator was removed. |

### Results observed on 20 queries per split

| Split | B1 BM25 | B2 dense | B3 hybrid | B4 dense + MiniLM | B5 hybrid + MiniLM | B5 − B3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train nDCG@10 | 0.6958 | 0.6989 | 0.7026 | 0.6431 | 0.6409 | −0.0617 |
| Validation nDCG@10 | 0.5701 | 0.7915 | 0.6522 | 0.7512 | 0.7577 | +0.1055 |

Train had 1 improved, 4 harmed, and 15 neutral hybrid queries. Validation had
7 improved, 5 harmed, and 8 neutral. Across the two pilots, reviewed 6 improved,
9 harmed, 10 neutral, and 3 missed-shortlist diagnostic rows selected by seeded
query order (up to five per category per split). Train's improved and harmed
categories contained fewer than five examples. Raw examples stay in ignored runs.
Validation query `506` went from rank 31 to rank 1 for its judged document.
Train query `799` went from rank 1 to rank 5. Train query `1212` had one relevant
document below the reranked prefix and one outside the first 100. B3/B5
Recall@50 and Recall@100 matched across both runs. The validation sample's average
gain does not establish a gain on the whole split.

The train scoring stages totaled 63.46 s and the validation stages 66.67 s,
covering 4,000 pairs overall. These measurements include preparing text and
tokenization/forward passes and exclude model loading (3.54 and 3.24 s) and
reordering. The highest observed process peak was 779 MiB RSS. Tokenization
truncated 396 train pairs and 285 validation pairs. These observations are for
local CPU pilots, without a separate warmed live-latency benchmark.
Finishing both reranked methods for all 809 development queries would involve
80,900 pairs across a fresh full run. The observed rate projects about 44 minutes
of CPU scoring, or about 41 minutes for the remaining 76,900 pairs if reused later.
This is an estimate and excludes other stages. The bounded pilots were the
approved next step. Seek approval for the roughly 45-minute full run before
M3's full-data gate and any M4 work.

## 2026-12-03 — M3 full SciFact development reranking

Approved the full CPU run. Used the same pinned MiniLM, 50-candidate prefix,
thresholds, and frozen M2 runs as the pilots. The full run rescored the pilot
queries alongside all other development queries so each split has one complete
artifact and one traceable timing record. No official test judgments were opened.

| Command | Observed outcome |
| --- | --- |
| `uv run --offline --locked --group m2 pytest -q` | 42 passed in 0.70 seconds. |
| `.venv/bin/ruff check .` and `.venv/bin/ruff format --check src tests` | All checks passed. All 23 Python files were already formatted. |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.m3 rerank --baseline runs/scifact/m2-train --run-dir runs/scifact/m3-train-full --limit 647` | Exit 0. Scored 64,700 train pairs across B4 and B5. |
| `.venv/bin/python -m rerankguard.m3 evaluate --baseline runs/scifact/m2-train --run-dir runs/scifact/m3-train-full` | Exit 0. All 647 queries scored, artifact coverage and signed-gain histogram verified. |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.m3 rerank --baseline runs/scifact/m2-validation --run-dir runs/scifact/m3-validation-full --limit 162` | Exit 0. Scored 16,200 validation pairs across B4 and B5. |
| `.venv/bin/python -m rerankguard.m3 evaluate --baseline runs/scifact/m2-validation --run-dir runs/scifact/m3-validation-full` | Exit 0. All 162 queries scored. |
| `.venv/bin/python` with a local audit of both run directories | Matched query IDs to the M2 manifests, verified one result per query for each of B1–B5, confirmed 50 pairs per query and reranked method, recomputed every gain label, checked SVG bin totals and inspected seeded examples. |

### Full development results

| Split | Queries | B1 BM25 | B2 dense | B3 hybrid | B4 dense + MiniLM | B5 hybrid + MiniLM | B5 − B3 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train nDCG@10 | 647 | 0.6604 | 0.7546 | 0.7283 | 0.7258 | 0.7220 | −0.0063 |
| Validation nDCG@10 | 162 | 0.6479 | 0.7165 | 0.7148 | 0.6979 | 0.6845 | −0.0304 |

| Split | Improved | Harmed | Neutral | Missed at least one relevant document in hybrid top 50 | B3/B5 Recall@50 | B3/B5 Recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 104 | 110 | 433 | 35 | 0.9469 | 0.9732 |
| Validation | 28 | 38 | 96 | 7 | 0.9609 | 0.9794 |

The 20-query validation pilot showed a positive average gain. On all 162 validation
queries the average gain was negative. The gain and harm labels use the fixed
±0.01 thresholds. Unchanged recall at 50 and 100 confirms there was no change in
candidate coverage at those cutoffs. nDCG changed because positions within the
candidate set changed. This is a descriptive development result from one dataset
and one pinned reranker. It does not establish whether a router will help.

Reviewed five seeded cases per category and split (improved, harmed, neutral, and
missed shortlist). In train query `1294`, two relevant documents moved from ranks
16 and 10 to 1 and 2. In validation query `1302`, the judged relevant document fell
from rank 6 to 47. In validation query `225`, the relevant document at rank 57
stayed untouched. The examples preserve judged grades and mark unjudged documents
separately. Local run directories contain `summary.csv`, `labels.csv`,
`metrics_per_query.csv`, `timing.csv`, `examples.jsonl`, and `signed_gain.svg`.

Measured 80,900 pair scores across B4 and B5. The scoring stages totaled 2,461.73 s
(41 min 2 s), excluding model load, ranking reordering, output, and evaluation.
Median B5 scoring per query was 1.449 s on train and 1.409 s on validation.
Peak process RSS was 578 MiB on train and 629 MiB on validation. The model
truncated 12,008 pairs. No GPU was used. These timings describe local scoring
stages rather than end-to-end deployment latency.

**M3 gate passed.** Both full development splits have complete, verified pairs
and rankings tied to Git checkpoint `2f4af32`. No controller was trained and
there are no M3 blockers. Run artifacts, data, and model weights remain outside
Git. M4 is the next milestone.

## 2026-12-03 — M4 SciFact development router

**M4 gate passed.** Reviewed close prior work in [literature.md](literature.md).
Trained Ridge for signed nDCG gain and logistic regression for the probability of
a drop larger than 0.01. The 647 SciFact development train queries were the only
inputs to model and scaler fitting. Generated features from pre-rerank inputs
only. On the 162 validation queries, wrote predictions, exact-budget decisions
and source-validation thresholds before loading validation outcomes for scoring.
The streaming numbers describe the same validation data used to set thresholds.
No official test judgments, target data, model downloads, or paid compute were used.

| Command | Observed outcome |
| --- | --- |
| Created the local routing branch | Branched from the completed M3 checkpoint. |
| `uv sync --python 3.11 --group m4 --group m2` | Installed locked Python packages, including scikit-learn 1.9.1 and matplotlib 3.11.2. |
| `uv run --offline --locked --group m2 --group m4 pytest -q` | 51 tests passed. |
| `MPLBACKEND=Agg .venv/bin/python -m rerankguard.m4 --run-dir runs/scifact/m4-validation` | Exit 0. Fit both heads, evaluated all six budgets and ten random seeds, and saved predictions, weights, thresholds, metrics, and charts. |
| `uv sync --offline --group m2`, `uv run --offline --locked --group m2 pytest -q` | Default dev group now includes the M4 test dependencies. Final run passed all 51 tests in 1.50 seconds. |
| `.venv/bin/ruff check .` and `.venv/bin/ruff format --check src tests` | Lint passed and all 27 Python files were already formatted. |
| `MPLBACKEND=Agg .venv/bin/python -m rerankguard.m4 --run-dir runs/scifact/m4-validation-repeat` | Exit 0. `cmp` verified byte equality for both feature files, predictions, decisions, summary, and risk diagnostics. |
| `.venv/bin/python` with an audit of the completed run files | Verified the exact 50-pair cost per selected query, endpoint equality, both oracle bounds, risk diagnostics, and chart integrity. |

### Validation at the primary 25% exact budget

All selectors used 40 of 162 queries (24.69% realized budget) and 2,000
counterfactual pairs each. Harm is measured across all 162 queries. Utility
is nDCG@10 minus 0.10 times the harmed fraction.

| Policy | nDCG@10 | Harm rate | Utility |
| --- | ---: | ---: | ---: |
| Gain-only | 0.7260 | 4.32% | 0.7217 |
| Harm-aware | 0.7245 | 3.70% | 0.7208 |
| Random, mean of seeds 42–51 | 0.7076 | 5.80% | 0.7018 |
| Rank disagreement | 0.7085 | 6.79% | 0.7017 |
| Low dense confidence | 0.7013 | 8.02% | 0.6933 |
| Quality oracle, labels available offline | 0.7724 | 0.00% | 0.7724 |

Harm-aware routing reduced the number of harmed queries from 7 to 6 and
slightly reduced quality and utility versus gain-only. At 50%, harm-aware
also hurt fewer queries (15 vs. 17), with lower mean nDCG@10 (0.7168 vs.
0.7215) and lower utility (0.7075 vs. 0.7110). Always skipping gave 0.7148
nDCG@10. Always reranking gave 0.6845. These are single-domain descriptive
comparisons with no claim of reliable improvement on new data. The oracles
are diagnostic upper bounds that know the measured outcome for every query.

At the 25% nominal streaming threshold, tied disagreement scores selected
68 queries. The two learned policies each selected 40. A threshold applied
independently can select more queries than the batch budget requires.

### What the router learned and where it failed

Training harm prevalence was 110/647 (17.00%). Validation prevalence was 38/162
(23.46%). Gain prediction had MAE 0.164 and Spearman 0.131. Rank disagreement
alone had Spearman approximately zero against signed gain. The harm head had
ROC-AUC 0.714, average precision 0.394, and Brier error 0.165 versus 0.184 for
a constant forecast based on the training harm rate. The four most populated
risk bins underestimated observed harm. Probabilities need further evaluation.

The gain head's largest absolute standardized coefficient was top-result
agreement (−0.0293), followed by the dense score margin (+0.0284). With other
inputs held fixed, the fitted gain model assigned a smaller expected gain to
agreement on the first result. The strongest standardized harm coefficient was
dense margin (−0.798 log odds), so a larger margin lowered estimated risk in
this fit. These are associations between related input signals. The harm-aware
policy reranked query `1304` despite its measured −0.631 change, and skipped
query `1127`, whose measured change was +1.000. The model remains far from the
oracle.

The primary feature schema and hyperparameters are frozen in the M4 code
(`hybrid-v1`, spec SHA-256
`200441ce3b956d209279a7765c63d6f962ebc104670d7140a1a2b6b058e0d4d1`).
Validation results did not change the feature selection, thresholds' rule,
beta, or learned model hyperparameters. Model weights and scaler details,
thresholds, both charts, and run diagnostics are under the ignored
`runs/scifact/m4-validation-repeat/` directory. There are no M4 blockers.
M5 needs approval for the additional development datasets and the resulting
compute. Official test evaluation remains a separate later gate.

## 2026-12-03 — M5 development data and capacity planning

**Preparation complete. M5's full gate remains open.** Downloaded and verified the
two BEIR archives and prepared development-only inputs. The three fold input
plans and source-only weighting/threshold helpers exist. Fold fitting was
tested with synthetic features. No real cross-domain policy or official
test evaluation ran. Neither archive's official test judgment member was
opened or extracted.

| Dataset | BEIR documents | Official train | Official dev | Archive SHA-256 |
| --- | ---: | ---: | ---: | --- |
| NFCorpus | 3,633 | 2,590 | 324 | `efe5be03f8c5b86a5870102d0599d227c8c6e2484328e68c6522560385671b0b` |
| FiQA | 57,638 | 5,500 | 500 | `32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02` |

Both archives matched the [BEIR catalogue](https://github.com/beir-cellar/beir/wiki/Datasets-available)
MD5 (NFCorpus `a89dba18a62ef92f7d323ec890a0d38d`, FiQA
`17918ed23cd04fb15047f73e6c3bd9d9`). Corpus counts matched the plan.
The [original NFCorpus project](https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/)
allows academic use and requests citation of Boteva et al. The [FiQA organizers](https://sites.google.com/view/fiqa/home)
state noncommercial use for their Task 2 data. The BEIR cards for
[NFCorpus](https://huggingface.co/datasets/BeIR/nfcorpus) and
[FiQA](https://huggingface.co/datasets/BeIR/fiqa) label the mirrors CC BY-SA 4.0.
The source data is used locally for noncommercial research and stays out of Git.

Development split IDs were disjoint, all referenced documents existed, and all
queries had a positive judgment. Four normalized question strings appeared
under different NFCorpus train/dev IDs. The plan excludes four train-side IDs
before any fit while preserving the official development inputs. FiQA had no
exact normalized text overlap. No attempt was made to compare with official
test judgments. Counts and hashes are in the local manifests.

| Held-out domain | Permitted source train and validation |
| --- | --- |
| SciFact | NFCorpus and FiQA |
| NFCorpus | SciFact and FiQA |
| FiQA | SciFact and NFCorpus |

The uncapped input-plan SHA-256 is
`358468bee405f10b9d378603cb56f3e4ca89e64e686aa13db50c6a819536648f`.
An unselected option applies the plan's deterministic 2,000-query training cap
to every source before fitting, after duplicate exclusions, leaving SciFact's
647 training queries and all development validation counts intact. Its
input-plan SHA-256 is
`7a3fca087ff3bcd89c156b14c23011e4cefe98eac34d182b27893115d1ff22cf`.
Neither input plan is a frozen policy. Weighted fitting gives equal total
weight to the two training domains, including when fitting each scaler.
Threshold calibration gives equal total weight to the two validation domains.

### Commands and observed outcomes

| Command | Outcome |
| --- | --- |
| Created the local cross-domain branch | Created the local M5 branch. |
| `curl -fsSL --retry 2 --max-time 120 -o "data/$dataset/source.zip.part" "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/$dataset.zip"` | Downloaded NFCorpus and FiQA, then moved the completed ZIPs into place. |
| `.venv/bin/python -m rerankguard.m5 prepare --dataset "$dataset"` for both datasets | Verified hashes, document counts and development judgments. Wrote prepared inputs, hashes and overlap counts. |
| `.venv/bin/python -m rerankguard.m5 plan --output runs/cross-domain/m5-input-plan.json` | Wrote and audited all three uncapped fold input plans. |
| `.venv/bin/python -m rerankguard.m5 plan --train-cap 2000 --output runs/cross-domain/m5-capped-option.json` | Wrote and audited the capped proposal with deterministic fit ID hashes. |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.m5 benchmark --dataset "$dataset" --output "runs/cross-domain/$dataset-capacity.json"` | Both CPU trials completed. Each encoded 512 sampled documents and scored 500 hybrid pairs from 10 train queries. No judgment scoring or quality metrics. |
| `uv run --offline --locked --group m2 pytest -q`, `.venv/bin/ruff check .`, `.venv/bin/ruff format --check src tests` | All 55 tests passed, lint passed, and 31 Python files were already formatted. Tests enforce source-only fit/calibration, equal domain weighting, and never opening the official test member. |
| Same benchmark with output suffixed `-capacity-repeat.json` | Both repeats exited 0 at code commit `d97c7e9`. Workload sample hashes, pair counts, and document truncation counts matched the initial run. |
| `.venv/bin/python` with an audit of prepared files, splits and capacity manifests | Both datasets had only expected prepared files. No normalized query text appeared in one dataset's train and a different dataset's validation among the three development datasets. Fold source membership and cap counts matched the plan. |

### Capacity and next gate

| Dataset | Encode 512 sampled documents | Score 500 hybrid pairs | Peak process RSS across sampled stages |
| --- | ---: | ---: | ---: |
| NFCorpus | 30.13 s | 14.79 s | 714 MiB |
| FiQA | 26.40 s | 13.40 s | 781 MiB |

Figures are from the committed-code repeats on Apple Silicon CPU. Sampled
candidate lists use a 512-document corpus slice. The small benchmark measures
compute only. Projecting by document/query count estimates roughly 53 minutes
of full-corpus BGE encoding across the two domains. The hybrid reranking pass
would score 445,500 pairs uncapped, or 241,200 with the predeclared cap. The
observed rates suggest roughly 4 hours 20 minutes uncapped or 2 hours 45 minutes
capped for encoding plus MiniLM pair scoring. The estimates exclude full-corpus
lexical/dense search, job setup, artifact writing and checks. Larger-corpus
shortlists can differ from the sample in length and cost. This estimate does not
include the independent dense + MiniLM baseline for final evaluation.

Recommend the 2,000-query per-source train cap for this Mac. It preserves all
validation queries, uses the same training subset for every learned method,
and cuts the new hybrid pair count by 46%. The cap remains a proposal.
Remaining work is the checkpointed full-corpus retrieval and counterfactual
run for selected source queries, then real three-fold fits, source-only
threshold calibration, policy manifests, and final M5 gate checks. The
[research protocol](protocol.md)
requires approval for long jobs. No multi-hour job was started. Official test
evaluation still needs separate approval after M5 is complete.

## 2026-12-03 — Approved capped M5 CPU run

Approved the 2,000-query cap from the recorded option
(`7a3fca087ff3bcd89c156b14c23011e4cefe98eac34d182b27893115d1ff22cf`).
The queued order is NFCorpus index, train, validation, then FiQA index, train,
validation. SciFact reuses its 647 train and 162 validation artifacts. Total
new reranking workload is 241,200 hybrid pairs, all on source development
data. Preserve the full corpus index on both domains and all validation IDs.

| Command | Observed outcome |
| --- | --- |
| `.venv/bin/ruff check .`, `uv run --offline --locked --group m2 pytest -q`, `.venv/bin/ruff format --check src tests` | 58 tests passed. Lint passed and all 35 Python files were already formatted. |
| `.venv/bin/python -c 'from rerankguard.m5_freeze import verify_input_plan; print(sorted(verify_input_plan()))'` | Verified the approved cap plan and unchanged M4 feature/model spec hashes. |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.m5_index nfcorpus` | Encoded all 3,633 NFCorpus documents in verified chunks. |
| `.venv/bin/python -m rerankguard.m5_source generate nfcorpus train` | Started real capped source scoring and emitted the first per-query checkpoints. |

The working commands and restart behavior are documented in the README.
Only the earlier M4 SciFact model is trained at the time this run starts.

### Capped run results and freeze gate

**M5 passed.** All capped source counterfactuals completed and all three held-out
policies are frozen. The run produced 4,824 new development rows and scored
241,200 MiniLM pairs. It encoded 61,271 documents on the Mac CPU. It reused the
existing SciFact development artifacts. Official test judgments stayed unopened.

| Dataset | Split | Queries | MiniLM pairs | Retrieval seconds | Scoring seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| NFCorpus | Train | 2,000 | 100,000 | 57.88 | 3,268.77 |
| NFCorpus | Validation | 324 | 16,200 | 6.98 | 477.97 |
| FiQA | Train | 2,000 | 100,000 | 1,099.60 | 2,833.62 |
| FiQA | Validation | 500 | 25,000 | 257.81 | 694.07 |

Index jobs took 220.86 s for NFCorpus and 3,433.57 s for FiQA. Index, retrieval
and scoring stages summed to about 3 h 26 min, of which about 2 h 1 min was
scoring. This excludes separate evaluation and includes worker startup in the
first scoring duration. FiQA search across the full 57,638-document corpus
took substantially longer than the small capacity pilot could capture.

| Held-out target | Source training rows | Source validation rows | Policy SHA-256 |
| --- | --- | --- | --- |
| FiQA | NFCorpus 2,000 + SciFact 647 | NFCorpus 324 + SciFact 162 | `5da7168a6070ecefb385978c7a4b9ac5751177368108bc12e6cfef931f603177` |
| NFCorpus | FiQA 2,000 + SciFact 647 | FiQA 500 + SciFact 162 | `40d4f5856d7d4f5ccebf5e8d901757fe994fc36bdd81d893781ef542bed7b09b` |
| SciFact | FiQA 2,000 + NFCorpus 2,000 | FiQA 500 + NFCorpus 324 | `3ddf8d958ed63242870415dc61f4b8aae92865a89e8452c6faaf1525ef33e8e5` |

The global freeze manifest SHA-256 is
`327e7b8c84718b64ed811fe3ecd762cef1d470cb4e7b1d1f0ef7da22e0740f1b`.
Policies store coefficients, scalers, equal-domain-weighted thresholds
for 14 policies and all six budgets, accepted source split hashes, and model
provenance. Diagnostics are source-validation only. The harm model's ROC-AUC
ranged from 0.567 to 0.700 across the six fold/source validation combinations.
These values do not measure performance on the held-out domain. The evaluation
plan fixes the top-25% exact budget as the primary result, the paired bootstrap
settings, a seeded CPU timing subset of up to 100 queries per domain with
three passes, and leaves perturbation and QA studies out of M6.

| Command | Observed outcome |
| --- | --- |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.m5_index fiqa` | Exit 0. Verified full-corpus embeddings. |
| `.venv/bin/python -m rerankguard.m5_source generate "$dataset" "$split"` followed by `.venv/bin/python -m rerankguard.m5_source evaluate "$dataset" "$split"` for both datasets and both development splits | All calls exited 0. Scoring used offline local models. Evaluators validated fixed candidate lists and emitted separate hashed features and labels. |
| `.venv/bin/python -m rerankguard.m5_freeze --target fiqa` | Exit 0 before FiQA data finished. This fold used only NFCorpus and SciFact artifacts. |
| `.venv/bin/python -m rerankguard.m5_freeze` | Exit 0. Reproduced the existing FiQA freeze byte for byte, froze both remaining policies, and wrote the global manifest. |
| `.venv/bin/python` with a local final manifest audit | All source sample counts and hashes matched the approved cap plan. Validated checkpoints, pair counts, coefficients, thresholds, diagnostic hashes, and local test approval flags across the three folds. |
| `uv run --offline --locked --group m2 pytest -q`, `.venv/bin/ruff check .`, `.venv/bin/ruff format --check src tests` | 59 tests passed, lint passed, and all 35 files were already formatted. |

All scoring finished. No M5 blockers remain. Data, model weights, logs, and
policy artifacts stay in ignored local paths. M6 needs explicit approval for
official test evaluation. No M6 run was started.

## 2026-12-03 — M6 preflight, before official test approval

Verified the unchanged global freeze and all three local policies against
their hashes. Implemented inference directly from serialized model and
scaler coefficients, with no refit. Replayed the primary-budget exact and
streaming decisions on all six allowed fold/source validation combinations
and reproduced their recorded summaries. Added the paired query bootstrap
helper using the frozen 5,000 replicates and seed 20261202. It resamples
within domains and gives each domain equal weight in the macro result.

| Command | Observed outcome |
| --- | --- |
| `.venv/bin/python -m rerankguard.m6_preflight --replay-source-validation` | Exit 0. Replayed both source-validation sets for each of the three frozen policies. |
| `uv run --offline --locked --group m2 pytest -q`, `.venv/bin/ruff check .`, `.venv/bin/ruff format --check src tests` | All 63 tests passed, lint passed, and all 38 Python files were already formatted. |
| `git diff --cached --check` | No whitespace errors before committing the preflight code. |

### Proposed official run

Use the frozen SciFact, NFCorpus, and FiQA policies without refitting. First
prepare the target query manifests and write exact-budget and streaming
decisions before loading official relevance judgments for scoring. Then
evaluate the fixed hybrid baseline and reranked counterfactuals, compare
the learned policies at 25% exact budget with the same pair counts, and
report paired intervals for quality, harm, and utility. Run the frozen
CPU timing plan separately. The benchmark catalogue's planned query counts
are approximately 1,271 across the three splits. At 50 candidates per query
per reranker baseline, B4 and B5 together may require about 127,100
counterfactual pair scores. At the M5 observed hybrid-scoring pace that
suggests roughly an hour of model scoring, plus retrieval, file output,
and the separate live-timing passes. This is a workload estimate.

M6 still needs integration of the approved official evaluator and timing
runner, plus actual execution. Explicit approval for official test judgment
access and the long local CPU run is the next gate. No official test query
text, official test judgments, or held-out results were read or produced
during preflight.

## 2026-12-03 — M6 official held-out evaluation

The user directed us to proceed with the official CPU run described at the
previous approval gate. The frozen M5 policy bytes and thresholds stayed
fixed. This run is scoped to core retrieval and streaming latency. It does
not include query perturbation or answer-generation experiments.

The unlabeled retrieval job derived each target query set from the verified
archive's query file minus its official development IDs. It found exactly
300 SciFact, 323 NFCorpus, and 648 FiQA queries. Retrieval, features and
decisions were generated and sealed before invoking the official evaluator.
The decision audit reproduced all 168 decisions per target (14 policies,
six budgets, two modes). At the 25% exact budget, each method selected 75,
80 and 162 queries respectively, using 3,750, 4,000 and 8,100 hybrid pairs.

The live timing subset is the first 100 query IDs per target ordered by the
frozen seeded SHA-256 rule. The operational comparison runs the hybrid
baseline, always rerank, gain-only streaming, and harm-aware streaming at
the 25% nominal threshold. It warms up on 10 development queries, repeats
three passes, shuffles method order with fixed seeds, and recomputes every
query stage under the timer. Corpus indices and the loaded model processes
are reused. Interprocess messaging required by the Mac backend is part of
the measured end-to-end query time.

### Actual M6 commands and gate checks

| Command | Observed outcome |
| --- | --- |
| `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m rerankguard.m6_retrieve "$target"` for each target | Exit 0 for all three. Sealed 1,271 unlabeled rankings and policy decisions. |
| `.venv/bin/python -m rerankguard.m6_evaluate counterfactuals "$target"` with offline model flags for each target | Exit 0 for all three. Scored 127,100 B4/B5 pairs in 3,767.48 seconds of scoring, including worker startup. |
| `.venv/bin/python -m rerankguard.m6_evaluate evaluate --allow-test-evaluation` | Exit 0. Verified the sealed decision and counterfactual hashes, opened the three official judgment members, and scored all 1,271 queries. All three official judgment ID sets matched the sealed ID sets. |
| `caffeinate -i .venv/bin/python -m rerankguard.m6_timing "$target"` with offline model flags for each target | Exit 0 for all three. Recorded 3,600 timed streaming query runs and 59,550 live MiniLM pairs, excluding warm-up. |
| `.venv/bin/python -m rerankguard.m6_report` | Exit 0. Audited target and live coverage and produced charts, report data, and the global run manifest. Both chart PNGs were inspected. |
| `uv run --offline --locked --group m2 pytest -q`, `.venv/bin/ruff check .`, `.venv/bin/ruff format --check src tests` | 65 tests passed, lint passed, and 43 Python files were already formatted. Tests cover fail-closed official access and uncached timing pair counts. |

**M6 passed.** The [results report](M6_RESULTS.md) records the primary
matched-budget results, intervals, baselines, streaming timing, and
limitations. The local run manifest SHA-256 is
`d93294baf7852d12242303afde3016ed4e0262bc2b8cf561804067a2ff1b1226`.
The original policy freeze hash still matches `327e7b8c84718b64ed811fe3ecd762cef1d470cb4e7b1d1f0ef7da22e0740f1b`.
Official judgments were read only during the approved evaluator call and
were not copied out of the archives. Raw artifacts remain ignored. No
policies were changed after results. The optional M7 work was not run.

## 2026-12-03 — M8 portfolio package

Packaged an unpublished [technical report](../report/TECHNICAL_REPORT.md),
[five-minute demo](DEMO.md), [reproduction guide](REPRODUCE.md),
[source credits](SOURCES.md), and [contributions note](CONTRIBUTIONS.md).
The report includes the negative baselines, conditions on uncertainty, and
live timing caveats. Chose to skip optional M7 robustness and answer
generation and recorded that choice in the roadmap.

| Command or check | Observed outcome |
| --- | --- |
| `.venv/bin/python -m rerankguard.portfolio export` | Verified the M6 run hash and exported only the aggregate tables, charts, and provenance. |
| `.venv/bin/python -m rerankguard.portfolio export --source runs/heldout-m6 --output "$audit_dir"` then `diff -r results/heldout_m6 "$audit_dir"` | New export matched the tracked bundle byte for byte. |
| `git worktree add --detach "$repro_dir" HEAD` then `uv sync --offline --locked --python 3.11 --group m2` | Fresh checkout and virtual environment at `54bb56a`. Used cached Python packages. No corpus or model directories existed there. |
| `uv run --offline --locked --group m2 python -m rerankguard.portfolio demo` | Exit 0 in fresh checkout. Printed the synthetic example and clearly labeled saved M6 results. |
| `uv run --offline --locked --group m2 rerankguard smoke --config configs/smoke.yaml --run-dir runs/synthetic/repro-a`, repeated at `repro-b` | Both exit 0 in fresh checkout. `diff -r runs/synthetic/repro-a runs/synthetic/repro-b` found no differences. |
| `uv run --offline --locked --group m2 pytest -q`, `ruff check .`, `ruff format --check src tests` via the same offline locked environment | 65 tests passed in 36.21 s. Lint passed. All 44 source and test files were already formatted. |
| `.venv/bin/python` aggregate consistency audit; `git ls-files data cache runs` | Verified export hashes, 1,271 official queries, matched pair counts, all reported harm counts, the equal-domain harm difference, and the quality interval crossing zero. No raw data, model cache, or run files are tracked. |

Portfolio package is ready for local use. The claims were checked internally
against the measured artifacts. A personal demo rehearsal and independent
human review remain open under the M8 gate. No new benchmark was run and
nothing was pushed or published.
