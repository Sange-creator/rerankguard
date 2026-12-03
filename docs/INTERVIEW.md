# Explain RerankGuard in an interview

## 30-second introduction

“I’m studying when a document search system should spend extra compute to reorder its
results. I built and tested a keyword baseline, a semantic baseline, and a way to
combine them. The next research question is whether a small decision model can pick
which queries benefit from reranking while avoiding cases where it makes the ranking
worse. I’ll compare policies at the same budget and test them on domains they haven’t
trained on.”

## M1: Prove the pipeline on a toy problem

Imagine a tiny library with eight documents. For the query `quasar`, BM25 finds two
matching documents. It ranks the shorter one first in the fixture. The fixture also
contains made-up vectors that place the other document first. We know in advance what
the combined ranking should be, so we can catch errors before trying a real dataset.

- **BM25** is a keyword baseline. A rare matching word usually contributes more than
  a common one. Length normalization makes it harder for a long document to rank high
  just because it has more opportunities to contain query words.
- **RRF** rewards high positions in either list. A document first in one list and
  second in the other gets `1/61 + 1/62 ≈ 0.03252`. If two documents swap those positions,
  their totals match. Our deterministic tie rule sorts by document ID.
- **Metrics** compare ranked IDs with relevance judgments, or qrels. Recall asks how
  many known relevant documents we retrieved. Reciprocal rank rewards the position
  of the first relevant result. nDCG@10 rewards highly relevant documents near the
  top, compared with the ideal ordering. Moving the best document down can hurt
  nDCG even when the set of retrieved documents stays the same.

M1 established that this behavior matches hand calculations. The toy scores only
validate the implementation.

## M2: Try real retrieval on SciFact development data

SciFact gives us scientific claims, a collection of paper abstracts, and judgments
about which abstracts contain evidence for each claim. We index all 5,183 documents.
The 809 queries in the official training judgments are divided into 647 development
training queries and 162 validation queries. Identical normalized claim text stays
in one partition. An initial 20-query run checks the real pipeline before scaling.

1. BM25 searches the abstracts and titles for query words.
2. BGE converts each title and abstract into a vector with 384 numbers. It also
   converts each query into a vector, with one query-specific instruction prefix.
   During encoding, each query and document is processed separately.
3. FAISS compares each query against all document vectors. We make each vector length
   one, so the inner product equals cosine similarity. The exact search checks every
   document. FAISS returns internal positions, which we map to the original IDs.
4. RRF merges the top 100 keyword results and top 100 semantic results. The combined
   evaluation list is capped at 100, with the full union kept for inspection.
5. A separate command reads the development qrels and scores all three methods on
   the same claims. The retrieval command has no judgment input.

The expensive part of M2 is turning the corpus into vectors once. The cache stores
these vectors under a fingerprint of the corpus, model revision, tokenizer files,
and encoding settings. Reusing them also lets us isolate query retrieval time from
corpus encoding. See [verified results and commands](PROGRESS.md).

## Questions to rehearse

| Interview question | A short answer you can adapt |
| --- | --- |
| Why compare against BM25? | Exact terms such as a gene name can be very informative. BM25 gives us a strong, understandable baseline and catches cases where semantic search misses a literal term. |
| Why fuse ranks instead of adding raw scores? | A BM25 score is a keyword relevance number and a dense score is a cosine similarity. Rank positions let both methods contribute without relying on a shared numeric scale. |
| What is the difference between an embedding model and a reranker? | BGE encodes each document once and compares vectors cheaply. A cross-encoder reads each query-document pair together and can judge the match more closely, but it must run again for every pair. |
| Does a better nDCG mean every query improved? | No. An average can hide regressions. Later we’ll report how many individual queries got worse and by how much. |
| How did you prevent test leakage? | We opened only the official train judgment member, then split those IDs into local train and validation. Retrieval used only documents and query text. Evaluation read the judgments after rankings were written. The official test judgments stayed unopened. |
| Can these results prove the router helps? | No. M2 establishes the BM25, dense, and hybrid baselines on one domain’s development data. Measuring reranking and comparing trained policies are later milestones. |
| Why equal budgets? | If one policy reranks more queries, it spends more compute. At the same number of reranked queries, we can test whether a policy chooses better opportunities. |
| What would you show live? | Run the tiny fixture, trace one query through BM25 and RRF, then show the real SciFact summary and an original document ID in all three ranked lists. |

## Practice on your own

- Reproduce the `quasar` example using a fresh run directory, then inspect the two
  source rankings and the fused ranking. Explain why swapping ranks one and two
  gives equal RRF totals.
- Open a SciFact development summary, name its split, and explain why that split
  is different from the official test split. Find one query where the three methods
  rank a judged document differently.
- Give a cautious interpretation of any score difference. It summarizes results on
  a specific set of development queries and does not establish transfer to another
  domain or the value of a reranker.
- Describe what you personally checked. For example, recalculate one RRF score,
  run a test yourself, and trace a ranked document ID back to its source record.

### One practical hardware answer

“The development baseline runs locally on the MacBook CPU. We keep the encoder
frozen and reuse the document vectors, so we pay the corpus encoding cost once per
verified configuration. The more expensive later step is the cross-encoder because
it runs once per selected query-document pair. I would measure that workload on a
small batch before deciding whether to use a GPU.”

## One result you can explain

On 162 validation claims, BM25 nDCG@10 was 0.6479, BGE was 0.7165, and hybrid
was 0.7148. Hybrid had slightly higher Recall@100 than BGE (0.9794 vs. 0.9763).
A method can find more of the relevant documents somewhere in the first 100
positions while ranking a little worse in the first 10. The 20-query pilot ranked
hybrid first on nDCG@10, but the full validation set ranked BGE first. This is a good
example of why a pilot is for checking the pipeline before reporting performance.

If asked what went wrong and how you diagnosed it, explain that the Mac produced
the document vectors but the combined Torch/FAISS process aborted because both
libraries loaded OpenMP. Running encoding and search in separate processes fixed
the issue. The retry verified and reused the saved vectors, then scored both
development splits. This preserved the planned exact search and kept the failed
attempt in the run history.

## M3: What does a reranker actually change?

Imagine the search stage hands you 50 abstracts and asks you to put the best ones
first. MiniLM reads the claim and one abstract together, produces a score, and does
that 50 times. The first 50 results may move around. Results at ranks 51–100 stay
where they were. A paper missing from the shortlist stays out of the reranker's reach.

We can now compare two actions for the exact same query and shortlist. **B3** keeps
the hybrid order. **B5** reranks the hybrid shortlist. B5 minus B3 nDCG@10 tells us
whether the change helped or hurt that query. Differences greater than 0.01 count
as improvement, differences less than −0.01 count as harm, and the rest count as
neutral. We also run **B4**, which reranks the dense shortlist as a separate baseline.

Practice answering “Can a stronger scorer do harm?” In train pilot query 799, the
only known relevant document fell from first to fifth. Its top-10 nDCG dropped
by 0.613 even though the document stayed in the same candidate set. For query 90,
the relevant document moved from rank 4 to rank 3 and nDCG increased by 0.069.
The model scored each pair independently and sometimes preferred documents that
the benchmark had not judged. An unjudged document may still be useful. The example
demonstrates harm against the available labels.

Practice answering “What can the reranker not fix?” In query 1212, one relevant
document was at rank 68, outside the reranked 50, and another was missing from the
first 100. Neither can reach the top 10 through this reranker. That separates a
candidate retrieval problem from a reordering problem.

These outcomes come from the completed development pilots. They illustrate why we
want a router. They do not measure what a trained router would achieve.

## What the full M3 run taught us

On all 162 validation queries, always reranking the hybrid list lowered average
nDCG@10 from 0.7148 to 0.6845. It improved 28 queries, hurt 38, and left 96 within
the neutral range. On the smaller 20-query validation pilot the average change
was positive. If asked why both are useful, say that the pilot verified the
pipeline and estimated compute, while the full split gave a more complete account
of this development set's outcomes.

The relevant candidate coverage stayed the same at ranks 50 and 100. For example,
one relevant document fell from rank 6 to rank 47 after reranking. Another was
already at rank 57 and could never move under a top-50 reranker. Those are distinct
failure modes. M4 asks whether inexpensive signals available before reranking can
help select better queries at the same compute budget.

## M4: Teach the system when to rerank

The gain head uses ridge regression to predict how much nDCG might change.
A negative number means the model expects reranking to make the ranking worse.
The risk head uses logistic regression to estimate the chance of a meaningful
drop. Harm-aware routing uses the same gain prediction and subtracts 0.10
times the harm probability. For example, a predicted gain of 0.05 with a
predicted harm probability of 0.30 gives priority 0.02.

At the 25% budget both learned policies picked 40 of 162 validation queries
and spent 2,000 pairs. Harm-aware hurt 6 queries, versus 7 for gain-only, and
its average ranking quality and predefined utility were slightly lower. A good
interview answer acknowledges the trade-off and says what would matter next:
check whether it holds across unseen domains. The SciFact result helps explain
the method and its limitations.

A batch policy sees the whole set of queries and picks the top 40 scores.
A streaming policy uses a threshold as each query arrives. With many tied
scores near the threshold, the streaming policy can select more than 40.
Keep these modes separate when reporting compute.

## M5: Why hold out a whole domain?

A random split keeps questions about the same subject on both sides. In the
cross-domain experiment, we hold out an entire dataset, for example FiQA.
The router learns on SciFact and NFCorpus and gets its thresholds from their
development queries. Later the frozen router will see financial queries with
different writing styles and search score distributions. This tests transfer
rather than performance on another sample of the training domain.

“The retrieval index contains documents, so it can search the target corpus.
Relevance judgments are separate. The router learns exclusively from the two
source domains and doesn't use the target judgments or outcome labels. I also
checked that different IDs do not hide duplicate question text between
training and validation.”

We completed the full-corpus development runs and froze all three policies.
For the FiQA fold, for example, the router trained on SciFact and NFCorpus
and calibrated from their validation queries only. We still need the separate
official test evaluation before we can say whether it transfers.

## M6: What did the held-out test show?

“At the same 25% budget, the harm-aware router reduced the average harm rate
across three unseen domains by 0.81 percentage points versus gain-only.
Average ranking quality was almost unchanged, and the quality interval
included zero, so I can report less harm in this experiment but can't claim
better or equivalent quality. In FiQA, dense retrieval alone still beat
the hybrid variants. The study tells us about decisions on one fixed
hybrid ranking.”

For a compute answer, separate the fixed budget from the live threshold.
The fixed budget uses the same number of pairs for both policies.
The live threshold picks each query independently, so costs differ across
domains. On the Mac, it cut mean latency versus always reranking even though
slow reranked queries still appeared in the tail.
