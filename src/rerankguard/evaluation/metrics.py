"""Canonical IR measures with explicit query eligibility and tie handling."""

import ir_measures
from ir_measures import RR, Judged, P, Recall, nDCG

from rerankguard.schema import RankedList, validate_hits

MEASURES = (nDCG @ 10, Recall @ 10, Recall @ 50, Recall @ 100, RR @ 10, P @ 10, Judged @ 10)


def evaluate(
    ranking: RankedList, judgments: dict[str, int], measures=MEASURES
) -> dict[str, float] | None:
    validate_hits(ranking.hits)
    if not any(grade > 0 for grade in judgments.values()):
        return None
    qrels = [ir_measures.Qrel(ranking.query_id, doc, grade) for doc, grade in judgments.items()]
    run = [ir_measures.ScoredDoc(ranking.query_id, hit.doc_id, -hit.rank) for hit in ranking.hits]
    return {
        str(measure): value
        for measure, value in ir_measures.calc_aggregate(measures, qrels, run).items()
    }
