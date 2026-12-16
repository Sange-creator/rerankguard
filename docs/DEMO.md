# Five-minute interview demo

Run from the repository root after `uv sync --python 3.11 --locked`.

```sh
uv run --offline --locked python -m rerankguard.portfolio demo
```

1. **0:00–0:35 — Question.** A cross-encoder reads a query and each candidate
   jointly. Running it on every query costs more and can push a relevant
   document down. Can we spend the same budget on better opportunities?
2. **0:35–1:35 — Toy ranking.** BM25 puts document 01 first; toy vectors put
   02 first. Calculate the shared RRF score, 1/61 + 1/62. Then point out that
   the deliberately harmful mock changes the order while retaining the
   relevant documents. Explain why nDCG drops.
3. **1:35–2:30 — Experiment.** Explain “leave one domain out.” On each fold,
   train on two domains, freeze the model, and run on the third. Both policies
   choose the same number of queries, and each rerank uses 50 pairs.
4. **2:30–3:40 — Measured result.** Open the [interval plot](../results/heldout_m6/paired_intervals.png).
   The harm difference was −0.81 percentage points. The quality interval
   crosses zero. FiQA dense-only retrieval beat both selective hybrid
   policies. This remains visible in the results.
5. **3:40–4:40 — Limitation and compute.** Streaming thresholds resulted in
   different reranking rates across domains. The live CPU test found lower
   average latency than always reranking, with some slow queries still
   appearing in the tail. We measured retrieval performance only.

Practice without reading the answers. Why is an unjudged item not necessarily
irrelevant? Why does fixing the shortlist make this a more controlled
comparison? What uncertainty is missing from the paired interval? How
would you decide whether to test another domain or another reranker next?

See [INTERVIEW.md](INTERVIEW.md) for natural-language answers and earlier
milestones. The first part of the command displays invented data. The
second reads saved, verified M6 aggregates. Neither makes a network request
or regenerates benchmark outputs.


## Interactive website

Follow the [website setup](../README.md#run-the-interactive-search-website)
or [Docker instructions](../README.md#run-the-website-in-docker). First try
a free-text batch and examine the router scores and decisions. Then click
**Evaluate labeled queries** to compare three methods on the four synthetic
queries with positive relevance judgments. Expand a query to inspect the
document IDs, labels and change in nDCG@10.

The fixed toy batch may make good or bad router decisions. Its labels are
hand-authored and its size is too small to establish generalization. The
held-out benchmark section displays the saved official comparison at the
same 25% budget, including paired uncertainty intervals. Mention these
limitations when presenting the demo.
