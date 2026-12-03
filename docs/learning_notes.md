# Trace a query through M0 and M1

A **corpus** is the collection of documents we search. A **query** is the search text.
**Qrels** are judgments that connect a query ID to a document ID and a relevance grade.
A **ranking** lists the retrieved documents in order. The run **manifest** identifies
the inputs, settings, and software that produced the rankings so another person can
reproduce them.

For query `001`, the tokenizer turns `QUASAR` into `quasar`. It lowercases Unicode
letter and digit runs and splits on punctuation. This simple rule does no stemming,
accent folding, or language-specific word segmentation. BM25 uses inverse document
frequency (IDF) to give rarer words more influence. It also adjusts for document length,
so two documents with one match each do not automatically score equally. In the fixture,
`01` is shorter than `02` and ranks first in BM25. The hand-authored vector ranking
puts `02` first and `01` second. Each therefore gets
`1/(60+1) + 1/(60+2) ≈ 0.03252`. RRF breaks the tie by ascending ID and puts `01`
first. It uses positions so a BM25 score and a cosine score never need a common scale.

Recall asks how many known relevant documents were retrieved. Precision asks how many
of the slots at the cutoff contain a relevant hit. In the list `[A, X, B]` with relevant
documents A and B, at depth two both are 1/2, for different reasons. Reciprocal rank is
1 because the first hit is relevant. nDCG gives more credit to more relevant documents
near the top and divides by the score of the ideal ranking. For grades 3 and 1,
`[02, 04, 01]` scores `(1 + 3/log2(4)) / (3 + 1/log2(3)) ≈ 0.689`, below the ideal
`[01, 02]` score of 1. Inspect this example in `tests/test_metrics.py`.

The retrievers take document and query text or toy vectors. Judgments are consulted
when evaluating the finished rankings. Keeping official test judgments isolated
preserves the ability to test choices made on development data against a held-out set.

1. Why does an unused query word produce an all-zero BM25 ranking, and what determines
   its document order?
2. Calculate the RRF contribution of a document found at rank three in just one list.
3. Why does moving a highly relevant document down affect nDCG even when recall stays fixed?
