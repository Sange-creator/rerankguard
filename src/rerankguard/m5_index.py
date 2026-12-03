"""Build verified document-vector chunks for a full BEIR development corpus."""

import argparse
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

from rerankguard.artifacts import atomic_write, canonical, sha256
from rerankguard.beir_dev import DATASETS, load_retrieval_inputs
from rerankguard.retrieval import dense
from rerankguard.scifact import BATCH, THREADS

CHUNK = 1024
MODEL_PATH = Path("cache/models/bge-small-en-v1.5") / dense.REVISION
CACHE = Path("cache/m5")


def index_key(manifest: dict) -> dict:
    return {
        "dataset": manifest["dataset"],
        "corpus": manifest["files"]["corpus.jsonl"],
        "revision": dense.REVISION,
        "files": dense.model_hashes(MODEL_PATH),
        "libraries": {name: version(name) for name in ("torch", "transformers", "tokenizers")},
        "batch": BATCH,
        "threads": THREADS,
        "chunk": CHUNK,
        "length": dense.LENGTH,
        "pooling": "cls",
        "normalize": True,
        "dtype": "float32",
        "device": "cpu",
    }


def chunks(corpus: dict, manifest: dict):
    key = index_key(manifest)
    fingerprint = sha256(canonical(key).encode())
    root = CACHE / manifest["dataset"] / "embeddings" / fingerprint
    ids = sorted(corpus)
    for offset in range(0, len(ids), CHUNK):
        selected = ids[offset : offset + CHUNK]
        yield (
            root / str(offset),
            key | {"ids_sha256": sha256(canonical(selected).encode())},
            selected,
        )


def build(dataset: str):
    corpus, _, manifest = load_retrieval_inputs(dataset, Path("data") / dataset / "development")
    encoder = None
    start = perf_counter()
    truncated_total = 0
    for path, key, selected in chunks(corpus, manifest):
        if path.exists() and not (path / "manifest.json").exists():
            # Incomplete prior attempts cannot have been selected as verified input.
            path.rename(path.with_name(path.name + f".incomplete-{path.stat().st_mtime_ns}"))
        cached = dense.load_cache(path, key, len(selected))
        if cached is None:
            if encoder is None:
                encoder = dense.Encoder(MODEL_PATH, BATCH, THREADS)
            vectors, truncated = encoder.encode([corpus[doc] for doc in selected])
            dense.save_cache(path, key, vectors, truncated)
        else:
            _, truncated = cached
        truncated_total += truncated
        print(
            f"{dataset}: {min(int(path.name) + len(selected), len(corpus))}/{len(corpus)} "
            f"documents, {'cached' if cached is not None else 'encoded'}",
            flush=True,
        )
    atomic_write(
        CACHE / dataset / "index-complete.json",
        canonical(
            {
                "dataset": dataset,
                "documents": len(corpus),
                "truncated": truncated_total,
                "elapsed_seconds": perf_counter() - start,
                "fingerprint": path.parent.name,
            }
        )
        + "\n",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(DATASETS))
    build(parser.parse_args().dataset)


if __name__ == "__main__":
    main()
