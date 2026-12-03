# Planned research protocol

The study asks whether a policy that predicts both improvement and the chance of a worse
ranking can select better queries for cross-encoder reranking than a gain-only policy at
the same compute budget. M0 and M1 check the inputs, ranking, and evaluation on synthetic
examples. The benchmark, policies, and real evaluation stay pending.

- **Primary comparison.** Compare harm-aware (S5) with gain-only (S4) at the 25% exact
  batch budget, per held-out domain and with equal domain weight in the macro average.
  Quality is mean nDCG@10 with TREC-style linear graded gain, over queries with at least
  one positive judgment. Missing hits on eligible queries count toward zero quality.
  Report harm rate across all eligible queries and conditional on reranking, raw quality,
  utility (mean nDCG@10 minus beta times harm rate), and actual query-document pair counts.
- **Fixed inputs.** Hybrid uses the union of the top 100 each from BM25 and dense retrieval,
  with equal-weight RRF at constant 60 and evaluation cutoff 100. The cross-encoder
  reorders only the first 50 hybrid candidates. Gain is reranked minus original nDCG@10.
  Harm uses delta < -0.01, improvement uses delta > 0.01, and beta is 0.10 nDCG units.
- **Budgets.** Batch rates are 0%, 10%, 25%, 50%, 75%, and 100%. Select exactly
  floor(rate × query count) by policy score and then ascending query ID. Use 50% as a
  secondary operating point. Compare at matched counts and report any difference in pair
  costs. The secondary streaming protocol freezes thresholds from equal-domain-weighted
  source validation and reports actual target rates. Compare with random (seeds 42–51),
  disagreement, and dense-margin policies. Paired query bootstrap uses 5,000 replicates
  (seed 20261202), with stratification for the macro-domain comparison.
- **Folds and split rules.** Hold out SciFact (source NFCorpus + FiQA), NFCorpus (source
  SciFact + FiQA), and FiQA (source SciFact + NFCorpus) in turn. SciFact development is an
  80/20 deterministic hash split of official train by dataset-qualified query ID with
  seed 42, grouping exact normalized duplicates when found. NFCorpus and FiQA use
  official train and dev. Check ID and exact normalized text overlap, record counts and
  hashes, and share only the corpus across splits. Train with equal source-domain weight.
- **Test lock.** Retrieval and prediction inputs contain corpus/query manifests. Evaluators
  receive judgments separately. Future labeling, fitting, and calibration must reject
  official test and target-domain labels. Official evaluation requires frozen config and
  policy manifests and explicit approval with `--allow-test-evaluation`. The current
  CLI only reads fixed synthetic fixture filenames and accepts no official split flag.

## Hypotheses

1. Lexical/dense disagreement carries information about signed reranking gain, possibly
   in a non-monotonic way.
2. An explicit harm penalty can reduce harmed queries at comparable pair cost.
3. Source-trained controllers can lose effectiveness on a new domain.
4. Optional deterministic query noise may make rankings and decisions less stable.
5. Optional answer evaluation separately tests whether improved retrieval helps grounding.

## Milestone gates

M0 requires a usable install or a recorded dependency blocker, CLI help, config and
fixture tests, and working README commands. M1 requires offline tests, hand-verified
RRF and metrics, a deterministic synthetic smoke run, and a traceable example. M2 needs
approval before any real development data or models are accessed. Later gates are
recorded in the [milestone log](PROGRESS.md).
Only M0/M1 settings are executable in the YAML files. Planned neural and router values
are documented here and in the plan for later gates.
