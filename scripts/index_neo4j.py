import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.graph.neo4j_store import (
    EMBEDDING_LABELS,
    EMBEDDING_DIMENSIONS,
    Neo4jStore,
)
from src.retrieval.embeddings import ENCODING_BATCH_SIZE, load_sentence_transformer


def _embedding_text(record: dict) -> str:
    parts = (
        record.get("name"),
        record.get("text"),
        record.get("guideline_title"),
        record.get("specialty"),
    )
    return " | ".join(dict.fromkeys(
        value.strip() for value in parts if isinstance(value, str) and value.strip()
    ))


def index_embeddings(
    store: Neo4jStore,
    model,
    encode_batch_size: int = ENCODING_BATCH_SIZE,
    write_batch_size: int = 250,
) -> dict[str, int]:
    if encode_batch_size < 1 or write_batch_size < 1:
        raise ValueError("Embedding batch sizes must be positive.")
    counts = {}
    for label in EMBEDDING_LABELS:
        encoded = 0
        while True:
            records = store.missing_embedding_batch(label, limit=write_batch_size)
            if not records:
                break
            pending = []
            for start in range(0, len(records), encode_batch_size):
                encode_records = records[start:start + encode_batch_size]
                texts = [_embedding_text(record) for record in encode_records]
                if any(not text for text in texts):
                    raise ValueError(f"{label} contains a node without embedding text.")
                vectors = model.encode(
                    texts,
                    batch_size=encode_batch_size,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                )
                vectors = np.asarray(vectors, dtype=np.float32)
                if vectors.shape != (len(encode_records), EMBEDDING_DIMENSIONS):
                    raise ValueError(
                        f"{label} encoder returned shape {vectors.shape}; expected "
                        f"({len(encode_records)}, {EMBEDDING_DIMENSIONS})."
                    )
                pending.extend(
                    {"id": record["id"], "embedding": vector.tolist()}
                    for record, vector in zip(encode_records, vectors)
                )
            encoded += store.write_embeddings(label, pending, batch_size=write_batch_size)
            print(f"{label}: {encoded} new embeddings written", flush=True)
        remaining = store.missing_embedding_batch(label, limit=1)
        if remaining:
            raise RuntimeError(
                f"Embedding run did not finish {label}; at least one node remains unindexed."
            )
        counts[label] = encoded
        print(f"{label}: added embeddings to {encoded} previously-missing nodes")
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Add local MiniLM embeddings and native retrieval indexes to Neo4j."
    )
    parser.add_argument("--encode-batch-size", type=int, default=ENCODING_BATCH_SIZE)
    parser.add_argument("--write-batch-size", type=int, default=250)
    parser.add_argument("--index-timeout-seconds", type=int, default=180)
    args = parser.parse_args()
    if args.encode_batch_size < 1 or args.write_batch_size < 1:
        parser.error("Batch sizes must be positive.")

    store = Neo4jStore()
    try:
        before = store.verification_counts()
        model = load_sentence_transformer(allow_download=True)
        index_embeddings(store, model, args.encode_batch_size, args.write_batch_size)
        indexes = store.ensure_retrieval_indexes(args.index_timeout_seconds)
        after = store.verification_counts()
        for key in ("total_unique_nodes", "node_count_by_label", "total_relationships"):
            if before[key] != after[key]:
                raise RuntimeError(f"Embedding indexing unexpectedly changed {key}.")
        print(f"Connected Neo4j database: {after['database']}")
        print(f"Preserved node and relationship counts: {after['total_unique_nodes']} / {after['total_relationships']}")
        print("Retrieval indexes:", ", ".join(
            f"{item['name']}={item['state']}" for item in indexes
        ))
    finally:
        store.close()


if __name__ == "__main__":
    main()
