# RerankGuard project roadmap

Status as of 2026-12-03. [PROGRESS.md](PROGRESS.md) records commands, verified outcomes,
and blockers. [protocol.md](protocol.md) records the rules that must stay fixed during
evaluation. Update this roadmap when a milestone passes or its next decision changes.

## Research question

Under the same compute budget, can a small decision model pick better queries to
rerank if it considers both expected improvement and the chance of making rankings
worse? The goal is evidence about which queries benefit, which get worse, and whether
a rule learned in two domains transfers to a third.

1. **BM25 finds lexical matches.** It rewards matches on rarer words and adjusts for
   document length.
2. **BGE finds semantic matches.** It encodes queries and documents separately into
   vectors. Document vectors can be reused across queries.
3. **Reciprocal rank fusion (RRF) combines the lists.** It uses rank positions so BM25
   and vector similarity can contribute without sharing a score scale.
4. **A router decides whether to rerank.** It uses cheap signals such as the overlap
   between the two original lists. The planned comparison holds the gain model fixed
   and tests whether subtracting a penalty for predicted harm improves selection.
5. **MiniLM reorders up to 50 results when selected.** It scores each query and document
   together. It only sees the shortlist and cannot recover a missing document.
6. **Offline evaluation scores the resulting rankings.** Keep relevance judgments
   out of retrieval and policy inference. Compare nDCG@10, harmed-query rate, pair
   counts, and measured latency against skip, always rerank, and budget-matched policies.

The models for embedding and reranking are frozen. The learned router uses small
ridge and logistic regression models over tabular features.

## Milestones and gates

| Milestone | Status | Deliverable and decision |
| --- | --- | --- |
| M0 — Setup and protocol | Passed | Locked Python 3.11 packages, config validation, CLI, fixture loader, and protocol. |
| M1 — Synthetic pipeline | Passed | BM25, RRF, metric checks, and reproducible artifacts. 26 tests and Ruff passed. Two smoke runs matched byte for byte. |
| M2 — SciFact development retrieval | Passed | Verified archive and model, built development splits and exact dense retrieval, then scored a 20-query pilot and all 809 development queries. |
| M3 — Measure reranking effects | Passed | Scored all 809 SciFact development queries, verified paired outputs and candidate coverage, and recorded error cases and 41 minutes of CPU scoring. |
| M4 — Selective routing | Passed | Trained on SciFact development train, compared six matched budgets on validation, froze the feature and model spec, and recorded quality and harm trade-offs. |
| M5 — Cross-domain setup | Passed | Completed 241,200 source-development pair scores and froze all three policies with audited source-only training and thresholds. |
| M6 — Final evaluation | Passed | Evaluated all 1,271 official queries using frozen policies and published local results, uncertainty, and live CPU measurements. |
| M7 — Optional extensions | Skipped for this portfolio | No robustness or answer-generation metrics are claimed. |
| M8 — Portfolio | Packaged locally | Technical report, aggregate results, and demo are ready for personal rehearsal and independent review. |

## MacBook and compute

The current host is an Apple Silicon MacBook Pro (MacBookPro17,1) with 8 CPU cores,
8 GiB RAM and about 19 GiB free disk at inspection. The CPU already ran M0/M1. The Mac CPU completed SciFact development retrieval as well. The first corpus vector
build wrote its cache after approximately 5 min 36 s including setup and save. The
successful warm pilot used the cache. The full M3 run scored 80,900 query-document pairs in 41 minutes of CPU scoring.
Its higher split peak was 629 MiB RSS. The bounded pilots observed 779 MiB.

- **M2 embeddings:** One 384-dimensional float32 vector per document is about 7.6 MiB
  for 5,183 SciFact documents and about 84.4 MiB for 57,638 FiQA documents. Those are
  vector array sizes only. Model weights, tokenizer, corpus text, index overhead, and
  temporary buffers add memory. Encode in small batches and store the completed
  vectors for reuse. Record whether exact search uses FAISS or the planned NumPy
  fallback.
- **M3 cross-encoder:** Scoring up to 50 query-document pairs per query is likely the
  largest compute expense. A 20-query pilot has at most 1,000 pairs per candidate
  pipeline. Measure pairs per second, elapsed time, peak memory, swap pressure and
  available disk. Estimate large-job time as planned pairs divided by observed
  throughput and account separately for setup and additional diagnostics.
- **M4–M6:** Fit the lightweight router on CPU. Reuse versioned embeddings and
  counterfactual reranker scores for offline policy comparisons. Measure live latency
  in a separate run. Try Apple GPU acceleration through PyTorch MPS only after a CPU
  reference and a compatibility check. Consider temporary GPU compute if measured
  full-run time or memory exceeds the project's practical budget. The laptop remains
  suitable for analysis and reporting.

Model and backend references: [BAAI BGE-small](https://huggingface.co/BAAI/bge-small-en-v1.5),
[MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2),
[PyTorch MPS](https://docs.pytorch.org/docs/main/notes/mps.html).

## Next decision

The core experiment and local portfolio package are complete. Run the short
demo personally and ask an independent reader to check the report before
sharing it. The optional M7 studies remain outside the current portfolio.
