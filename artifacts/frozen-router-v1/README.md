# Frozen RerankGuard router artifact

This directory contains the three small, frozen router policies from the
development workflow. Each policy is selected by target domain and was trained
on the other two source domains. The manifest binds the policy files to their
SHA-256 checksums and to the approved development input plan.

These files are included for inference and inspection. They do not include raw
queries, documents, relevance judgments, or benchmark run data. The original
models used to create retrieval features are pinned separately in the code
and downloaded from Hugging Face.

The policies are not a claim of general performance on arbitrary corpora. The
reported evaluation is limited to the protocol and three held-out datasets in
the technical report. The official test evaluation is recorded as not approved
in this policy artifact. See `docs/REPRODUCE.md` for the development training,
source-validation replay, and separate official evaluation workflow.

The API verifies the manifest and selected policy checksums before using them.
The web demo applies one selected policy to a submitted query batch and reranks
exactly `floor(0.25 * batch_size)` queries. Its eight-document synthetic corpus
is an integration demo, not a quality evaluation.
