"""Validate the active milestone settings and reject unknown fields."""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in result:
                raise ValueError(f"invalid or duplicate config key: {key!r}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


@dataclass(frozen=True)
class Config:
    seed: int
    top_k: int
    k1: float
    b: float
    epsilon: float
    constant: int


def fields(value, *keys):
    if not isinstance(value, dict) or value.keys() != set(keys):
        raise ValueError(f"expected exactly these config fields: {', '.join(keys)}")
    return [value[key] for key in keys]


def load_config(path: Path) -> tuple[Config, dict]:
    raw = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueLoader)
    seed, retrieval, evaluation, runtime = fields(raw, "seed", "retrieval", "evaluation", "runtime")
    top_k, bm25, rrf = fields(retrieval, "top_k", "bm25", "rrf")
    k1, b, epsilon = fields(bm25, "k1", "b", "epsilon")
    (constant,) = fields(rrf, "constant")
    metric, locked = fields(evaluation, "primary", "test_locked")
    (device,) = fields(runtime, "device")
    if metric != "ndcg@10" or locked is not True or device != "cpu":
        raise ValueError("smoke requires ndcg@10, test_locked: true and device: cpu")
    if any(type(v) is not int for v in (seed, top_k, constant)):
        raise ValueError("seed, top_k and RRF constant must be integers")
    if seed < 0 or not 1 <= top_k <= 100 or constant < 1:
        raise ValueError("invalid seed, top_k or RRF constant")
    if any(type(v) not in (float, int) or not math.isfinite(v) for v in (k1, b, epsilon)):
        raise ValueError("BM25 parameters must be finite numbers")
    if k1 <= 0 or not 0 <= b <= 1 or not 0 <= epsilon <= 1:
        raise ValueError("BM25 requires k1 > 0 and b and epsilon in [0, 1]")
    return Config(seed, top_k, k1, b, epsilon, constant), raw
