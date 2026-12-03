from rank_bm25 import BM25Okapi

from rerankguard.config import Config
from rerankguard.retrieval.tokenize import tokenize
from rerankguard.schema import Hit, order


class BM25:
    def __init__(self, corpus: dict[str, str], config: Config):
        self.ids = tuple(sorted(corpus))
        tokens = [tokenize(corpus[doc]) for doc in self.ids]
        self.index = (
            BM25Okapi(tokens, k1=config.k1, b=config.b, epsilon=config.epsilon)
            if any(tokens)
            else None
        )

    def search(self, query_text: str, k: int) -> tuple[Hit, ...]:
        if not query_text.strip() or type(k) is not int or k < 1:
            raise ValueError("search requires a nonblank query and positive integer k")
        tokens = tokenize(query_text)
        values = self.index.get_scores(tokens) if self.index is not None else [0] * len(self.ids)
        return order(dict(zip(self.ids, values, strict=True)))[:k]
