# RerankGuard: When to rerank a hybrid search result

*Unpublished portfolio report. Results from the frozen M6 run, December 2026.*

## Abstract

Cross-encoder reranking consumes compute and can move relevant results down.
We evaluated a query router that penalizes the predicted probability of a
meaningful ranking loss in addition to predicting signed nDCG gain. Three
leave-one-domain-out folds used SciFact, NFCorpus, and FiQA. At the primary
25% exact query budget, the harm-aware router reduced the equal-domain
harmed-query rate by **0.81 percentage points** relative to gain-only
(paired 95% interval: 0.07–1.60 points lower). The mean nDCG@10 change was
**+0.0007** (−0.0018 to +0.0031). The result supports lower harm under the
specified protocol. The evidence does not establish better or equivalent
ranking quality. A separate CPU experiment measured streaming latency under
fixed thresholds learned from source validation data.

## 1. Question and related work

Search systems often combine a lexical retriever with a learned embedding
retriever. A cross-encoder can then read a query and each shortlisted
document jointly. This extra pass can improve the order, but selecting every
query pays the highest pair count and can lower measured relevance. Our
question is whether a router can select safer queries when two policies have
the same number of pair scores available.

Adaptive and risk-aware reranking already have precedents. Genc et al.
frame per-query model selection using a utility based on retrieval quality and
latency. Albishre uses a training-free risk estimate and ranking protections to
gate dense refinement. RerankGuard studies a narrower comparison: given a
fixed hybrid shortlist and a shared signed-gain model, what changes when a
separate supervised harm penalty is added? This work is a controlled
comparison of that choice. See the [literature checkpoint](../docs/literature.md).

## 2. System and decision rule

```mermaid
flowchart LR
  Q[Query] --> L[BM25 top 100]
  Q --> D[BGE exact top 100]
  L --> F[Rank fusion]
  D --> F
  L --> P[Pre-rerank features]
  D --> P
  F --> P
  P --> S[Choose skip or rerank]
  F --> S
  S -->|Skip| H[Hybrid order]
  S -->|Rerank| R[MiniLM reorders top 50]
  H --> E[Offline evaluation]
  R --> E
  J[Relevance judgments] --> E
```

BM25 Okapi uses lowercase word tokens, k1 = 1.2, and b = 0.75. The exact
dense retriever encodes the title and abstract or answer text with the pinned
BGE-small model. It uses normalized vectors and FAISS inner products, which
correspond to cosine similarity for unit vectors. Reciprocal rank fusion
sums 1 / (60 + rank) across the two lists and caps the hybrid ranking at 100.

MiniLM scores the pairs in the first 50 hybrid results. It reorders only those
results. Ties preserve their original order. The reranker cannot recover
a relevant document outside the shortlist. Candidate coverage at ranks
50 and 100 is therefore identical before and after the intervention.

For each training query, the target gain is reranked nDCG@10 minus hybrid
nDCG@10. A meaningful drop is a change below −0.01. Ridge regression
predicts the signed gain; logistic regression estimates the probability of
a meaningful drop. Both use features available before reranking, including
query length, uncommon terms, retriever agreement, and score margins.
The models and standardization fit only source training examples. When two
sources have unequal counts, each source has equal total fitting weight.

The gain-only score is the predicted gain. The harm-aware score subtracts
0.10 times predicted harm probability. The penalty has units of nDCG.
It expresses a preference for fewer harmful interventions. It cannot
guarantee safety or predict the outcome for every query.

## 3. Evaluation design

For each fold, two datasets supply training examples and source validation
queries, while the third supplies the official held-out queries. Training
was capped at 2,000 per source, selected by seeded hash. SciFact retained
all 647 local training queries. Four NFCorpus training query IDs with exact
normalized matches in source validation were excluded. All source validation
queries were kept. Neither development labels nor test labels from the
held-out domain entered its model fitting or threshold calibration.

The primary batch budget is 25%. With N unlabeled queries, each policy
selects exactly floor(0.25 × N) by descending score with a query-ID tie
break. The suite also includes 0%, 10%, 50%, 75%, and 100%, plus seeded
random, retriever disagreement, low dense confidence, and offline oracles.
Each selected query uses 50 pairs. Oracles see the measured outcomes and
serve only as bounds. We also report dense and lexical baselines.

The primary outcome is mean linear-gain nDCG@10. Harm is the fraction
of all eligible queries whose selected reranking reduced nDCG by more
than 0.01. Utility subtracts 0.10 times that rate from nDCG. Paired intervals
use 5,000 query resamples within domain and give each domain equal weight.
The policies and batch actions stay fixed across resamples.

Streaming decisions use thresholds learned from source validation scores.
Each query is scored independently, so actual pair counts can differ across
policies. Live timing used 100 seeded queries per target, three passes, and
uncached query computation on the MacBook CPU. Timing includes the local
model worker communication and excludes model and index startup.

## 4. Results

| Held-out domain | Queries | Pairs per policy | Gain-only nDCG@10 | Harm-aware nDCG@10 | Harmed, gain-only → harm-aware |
| --- | ---: | ---: | ---: | ---: | ---: |
| SciFact | 300 | 3,750 | 0.7191 | 0.7228 | 8 → 4 |
| NFCorpus | 323 | 4,000 | 0.3479 | 0.3490 | 14 → 11 |
| FiQA | 648 | 8,100 | 0.3547 | 0.3520 | 32 → 31 |

![Paired intervals for the primary 25% decision comparison](../results/heldout_m6/paired_intervals.png)

The equal-domain harm difference was −0.81 percentage points. SciFact
showed the strongest reduction. The per-domain intervals for NFCorpus and
FiQA included zero. The macro utility difference was +0.0015 (−0.0015 to
+0.0045). Results vary by metric and domain. On FiQA the dense-only baseline
scored 0.4035 nDCG@10, higher than either selective hybrid policy. On NFCorpus
always reranking outperformed both learned selectors in quality. The
selective system is not a universal replacement for those baselines.

![Exact batch budget curves across three held-out datasets](../results/heldout_m6/exact_budget_curves.png)

The streaming threshold selected approximately 20% of SciFact, 23% of
NFCorpus, and 13% of FiQA for harm-aware reranking. The SciFact and FiQA
live timing means decreased from 1,486 to 285 ms and 2,177 to 833 ms
respectively versus always reranking. FiQA P95 remained 2,290 ms, because
slow selected queries still appear in the tail. The streaming comparison
uses unequal pair counts and answers a different question from batch routing.

## 5. Failure analysis and limitations

The selector made both kinds of error. In one SciFact case, a selected
intervention dropped the first judged relevant document from rank 1 to 2.
In another case, the router skipped an intervention that would have moved
a judged document from rank 2 to 1. Some useful documents never enter the
first 50 and therefore cannot be promoted by this reranker. Ranked-list
metrics count unjudged documents according to benchmark convention.
An unjudged item may still be relevant.

Only three domains, one fixed fusion recipe, and one reranker were evaluated.
The paired intervals condition on those domains, trained models, and fixed
batch decisions. They do not estimate training variation or generalization to
all other domains. The fixed 50-pair cost ignores differing token lengths,
which is one reason to measure live latency separately. The SciFact pilot
and full development set gave different signs for average reranking gain,
so pilot observations were used to validate the pipeline and estimate compute.
Optional robustness experiments and answer evaluation were skipped.

## 6. Reproducibility and conclusion

The repository includes a locked Python environment, training and evaluation
interfaces, a synthetic walk-through, and text-free aggregate artifacts for the
official run. The [reproduction guide](../docs/REPRODUCE.md) distinguishes running
the synthetic demonstration, verifying the checked-in aggregates, and repeating
the full experiment. The [results appendix](../docs/M6_RESULTS.md) gives the
baseline and timing tables. Approval to open official labels is a separate
step after policy freeze.

At a fixed budget, the harm penalty reduced harmful changes against these
benchmark judgments. The small quality differences remain uncertain.
The practical finding is that a preset amount of reranking can be allocated
with different harm profiles, and the best choice can vary across domains.

## References and credits

- Robertson and Zaragoza (2009), [BM25 and the probabilistic relevance framework](https://doi.org/10.1561/1500000019).
- Cormack, Clarke, and Büttcher (2009), [Reciprocal Rank Fusion](https://doi.org/10.1145/1571941.1572114).
- Thakur et al. (2021), [BEIR](https://arxiv.org/abs/2104.08663).
- Genc, Korukluoglu, and Allan (2026 preprint), [Adaptive Re-Ranking](https://arxiv.org/abs/2606.25249).
- Albishre (2026), [Risk-Aware Selective Neural Refinement for Reliable Dense Retrieval](https://ieeexplore.ieee.org/document/11571775/).
- Original datasets, pinned models, and usage terms are listed in
  [source credits](../docs/SOURCES.md).
