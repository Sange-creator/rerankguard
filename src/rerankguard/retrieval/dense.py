"""Pinned BGE encoding and exact CPU search."""

import io
import json
from pathlib import Path

import numpy as np

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.schema import Hit, order

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
WEIGHT_HASH = "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad"
PREFIX = "Represent this sentence for searching relevant passages: "
LENGTH = 512
DIM = 384
MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)


def model_hashes(path: Path) -> dict[str, str]:
    hashes = {name: sha256((path / name).read_bytes()) for name in MODEL_FILES}
    if hashes["model.safetensors"] != WEIGHT_HASH:
        raise ValueError("BGE weights do not match the published SHA-256")
    return hashes


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("expected a finite vector matrix")
    lengths = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(lengths == 0) or not np.isfinite(lengths).all():
        raise ValueError("expected nonzero finite vector norms")
    return np.ascontiguousarray(values / lengths)


class Encoder:
    def __init__(self, path: Path, batch: int, threads: int):
        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(threads)
        self.torch = torch
        self.batch = batch
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.model = AutoModel.from_pretrained(
            path, local_files_only=True, trust_remote_code=False, use_safetensors=True
        ).eval()

    def encode(self, texts: list[str], prefix: str = "") -> tuple[np.ndarray, int]:
        vectors = []
        truncated = 0
        with self.torch.inference_mode():
            for start in range(0, len(texts), self.batch):
                batch = [prefix + text for text in texts[start : start + self.batch]]
                lengths = self.tokenizer(batch, truncation=False, verbose=False)["input_ids"]
                truncated += sum(len(tokens) > LENGTH for tokens in lengths)
                features = self.tokenizer(
                    batch, max_length=LENGTH, truncation=True, padding=True, return_tensors="pt"
                )
                vectors.append(self.model(**features).last_hidden_state[:, 0].numpy())
        return normalize(np.concatenate(vectors)), truncated


class ExactIndex:
    def __init__(self, ids: list[str], vectors: np.ndarray):
        import faiss

        self.ids = ids
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, query: np.ndarray, k: int) -> tuple[Hit, ...]:
        # Search the whole tiny corpus so FAISS cannot discard cutoff ties by internal ID.
        values, indexes = self.index.search(query[None, :], len(self.ids))
        return order({self.ids[i]: float(v) for v, i in zip(values[0], indexes[0], strict=True)})[
            :k
        ]


def load_cache(root: Path, key: dict, count: int) -> tuple[np.ndarray, int] | None:
    meta = root / "manifest.json"
    if not meta.exists():
        return None
    expected = json.loads(meta.read_text())
    payload = (root / "vectors.npy").read_bytes()
    if expected["key"] != key or sha256(payload) != expected["vectors_sha256"]:
        raise ValueError("invalid embedding cache fingerprint")
    values = np.load(io.BytesIO(payload), allow_pickle=False)
    if (
        values.shape != (count, DIM)
        or values.dtype != np.float32
        or not np.isfinite(values).all()
        or not np.allclose(np.linalg.norm(values, axis=1), 1.0, atol=1e-5)
    ):
        raise ValueError("invalid cached embedding matrix")
    return values, expected["truncated"]


def save_cache(root: Path, key: dict, values: np.ndarray, truncated: int) -> None:
    root.mkdir(parents=True, exist_ok=False)
    path = root / "vectors.npy"
    temp = root / "vectors.tmp"
    with temp.open("wb") as file:
        np.save(file, values, allow_pickle=False)
    temp.replace(path)
    atomic_write(
        root / "manifest.json",
        canonical(
            {
                "key": key,
                "vectors_sha256": sha256(path.read_bytes()),
                "truncated": truncated,
            }
        )
        + "\n",
    )
