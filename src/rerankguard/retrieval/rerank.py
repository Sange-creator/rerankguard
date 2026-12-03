"""Score query-document pairs and reorder a fixed prefix."""

from collections.abc import Sequence
from math import isfinite
from pathlib import Path

from rerankguard.schema import Hit, validate_hits

MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
REVISION = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
WEIGHT_HASH = "821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae"
DEPTH, LENGTH, BATCH, THREADS = 50, 512, 16, 4


def reorder(base: tuple[Hit, ...], scores: Sequence[float], depth: int = DEPTH) -> tuple[Hit, ...]:
    validate_hits(base)
    if depth < 1 or len(scores) != min(depth, len(base)) or not all(map(isfinite, scores)):
        raise ValueError("need one finite score per shortlist candidate")
    ordered = sorted(
        zip(base[:depth], scores, strict=True), key=lambda pair: (-pair[1], pair[0].rank)
    )
    return (
        tuple(Hit(hit.doc_id, score, rank) for rank, (hit, score) in enumerate(ordered, 1))
        + base[depth:]
    )


class CrossEncoder:
    def __init__(self, path: Path):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(THREADS)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True
        ).eval()
        self.length = min(LENGTH, self.model.config.max_position_embeddings)

    def score(self, query: str, documents: list[str]) -> tuple[list[float], int]:
        scores, truncated = [], 0
        with self.torch.inference_mode():
            for offset in range(0, len(documents), BATCH):
                passages = documents[offset : offset + BATCH]
                queries = [query] * len(passages)
                lengths = self.tokenizer(queries, passages, truncation=False, verbose=False)[
                    "input_ids"
                ]
                truncated += sum(len(tokens) > self.length for tokens in lengths)
                inputs = self.tokenizer(
                    queries,
                    passages,
                    truncation=True,
                    max_length=self.length,
                    padding=True,
                    return_tensors="pt",
                )
                logits = self.model(**inputs).logits
                if logits.shape != (len(passages), 1):
                    raise ValueError("expected exactly one MiniLM logit per pair")
                scores.extend(logits[:, 0].tolist())
        return scores, truncated
