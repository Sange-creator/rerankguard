# RerankGuard held-out retrieval results

## Question and protocol

Can a router reduce harmful ranking changes without sacrificing retrieval
quality when it has the same reranking budget as a gain-only router? This is a
three-domain held-out comparison with one frozen policy per target. Models and
thresholds were fit using only the two source domains of each fold. The initial
hybrid ranking and selected top-50 reranker are the same in both policies.
The difference is a penalty of 0.10 times the predicted chance of a meaningful
drop. A query is harmed when its nDCG@10 decreases by more than 0.01.

## Main result at the 25% exact budget

| Target | Queries | Pairs per policy | Gain-only nDCG@10 | Harm-aware nDCG@10 | Gain-only harmed | Harm-aware harmed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SciFact | 300 | 3,750 | 0.7191 | 0.7228 | 8 | 4 |
| NFCorpus | 323 | 4,000 | 0.3479 | 0.3490 | 14 | 11 |
| FiQA | 648 | 8,100 | 0.3547 | 0.3520 | 32 | 31 |

The equal-domain mean harmed-query rate decreased **0.81 percentage points**
(95% paired bootstrap interval −1.60 to −0.07 pp). Mean nDCG@10 moved
**+0.0007** (−0.0018 to +0.0031) and utility moved **+0.0015** (−0.0015 to
+0.0045). These intervals do not establish a quality improvement, an
equivalence margin, or reliable utility improvement. They hold the
predictions and selected batches fixed and resample queries within each
domain. They do not cover model-training variation or sampling of additional
domains.

| Target | nDCG@10 change, paired 95% interval | Harm rate change, paired 95% interval |
| --- | --- | --- |
| SciFact | +0.0036 [−0.0012, +0.0086] | −1.33 pp [−2.67, −0.33] |
| NFCorpus | +0.0011 [−0.0009, +0.0032] | −0.93 pp [−2.48, +0.62] |
| FiQA | −0.0028 [−0.0074, +0.0015] | −0.15 pp [−1.08, +0.77] |

## Baseline context

| Target | B1 BM25 | B2 BGE dense | B3 hybrid | B4 dense + MiniLM | B5 hybrid + MiniLM |
| --- | ---: | ---: | ---: | ---: | ---: |
| SciFact | 0.6539 | 0.7127 | 0.7055 | 0.6959 | 0.6956 |
| NFCorpus | 0.3043 | 0.3438 | 0.3465 | 0.3497 | 0.3560 |
| FiQA | 0.2225 | 0.4035 | 0.3328 | 0.3811 | 0.3746 |

All scores are nDCG@10. The 25% harm-aware policy improved on skip-all hybrid
on all three splits. It beat always reranking on SciFact, fell short on NFCorpus
and FiQA, and fell short of dense-only retrieval on FiQA. The claim is scoped to
deciding when to modify a fixed hybrid ranking.

At the same 25% exact budget, the random baseline's mean nDCG@10 across seeds
42–51 was 0.7048, 0.3495 and 0.3433 for SciFact, NFCorpus and FiQA. Simple
disagreement achieved 0.7104, 0.3493 and 0.3486 respectively. Neither learned
policy led by nDCG on NFCorpus. Confidence, random replicates, and offline
oracles are included in the full budget table.

## Streaming is a separate comparison

At a 25% source-calibrated threshold, the gain-only and harm-aware policies
reranked 69 and 60 of 300 SciFact queries, 68 and 74 of 323 NFCorpus queries,
and 84 and 81 of 648 FiQA queries. These unequal counts show why the streaming
comparison is not a matched-budget claim. The amount of compute selected by
a fixed threshold changed across domains.

## Live CPU timing

Each method used the same 100 seeded queries per domain and ran three passes
with uncached query encoding and inference. Values below are the median across
the three pass means and pass P95s. Full pass ranges and per-stage times are in
the local run artifacts. Cold model and index setup are excluded.

| Domain | Hybrid mean / P95 | Always rerank mean / P95 | Gain-only streaming mean / P95 | Harm-aware streaming mean / P95 |
| --- | --- | --- | --- | --- |
| SciFact | 36 / 55 ms | 1,486 / 1,671 ms | 338 / 1,513 ms | 285 / 1,495 ms |
| NFCorpus | 21 / 27 ms | 1,725 / 2,301 ms | 283 / 1,552 ms | 350 / 1,689 ms |
| FiQA | 475 / 827 ms | 2,177 / 2,926 ms | 679 / 1,992 ms | 833 / 2,290 ms |

Harm-aware streaming used 850, 1,000 and 600 MiniLM pairs per 100-query pass
on SciFact, NFCorpus and FiQA respectively. Always rerank used 5,000 per pass
on every domain. The lower means do not remove slow reranked queries from
the tails. FiQA's larger index also makes the initial search a larger share
of latency. These measurements describe this MacBook CPU and our separate
model process, including interprocess communication.

## Failure cases and limits

Seeded sampled audit examples show both kinds of policy error. On SciFact
query 51 the policy reranked and the first judged relevant result moved
from rank 1 to rank 2 (nDCG@10 1.0000 to 0.6309). On query 636 it skipped an
available improvement from 0.6309 to 1.0000. On NFCorpus query PLAIN-977
it reranked and moved the first judged relevant result outside the top 10.
On FiQA query 4539 it skipped a query where reranking would have produced a
first judged hit at rank 10. A document without a positive judgment can
still be useful, so these examples measure harm against the benchmark.

The results are for one hybrid construction, one frozen cross-encoder, three
domains, a capped source-training set, and fixed retrieval judgments. They
do not measure answer generation or quality for arbitrary future datasets.
