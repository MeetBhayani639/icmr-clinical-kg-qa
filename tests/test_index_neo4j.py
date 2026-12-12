import numpy as np

from scripts.index_neo4j import index_embeddings
from src.graph.neo4j_store import EMBEDDING_LABELS


class FakeEmbeddingStore:
    def __init__(self):
        self.pending = {
            label: [
                {"id": f"{label.lower()}:{index}", "name": f"clinical concept {index}"}
                for index in range(300)
            ]
            for label in EMBEDDING_LABELS
        }
        self.write_sizes = []

    def missing_embedding_batch(self, label, limit):
        return self.pending[label][:limit]

    def write_embeddings(self, label, rows, batch_size):
        self.write_sizes.append(len(rows))
        del self.pending[label][:len(rows)]
        return len(rows)


class FakeEncoder:
    def __init__(self):
        self.batch_sizes = []

    def encode(self, texts, **kwargs):
        self.batch_sizes.append(len(texts))
        return np.ones((len(texts), 384), dtype=np.float32)


def test_indexing_encodes_in_small_batches_and_writes_in_batches_of_250():
    store = FakeEmbeddingStore()
    model = FakeEncoder()

    counts = index_embeddings(store, model, encode_batch_size=64, write_batch_size=250)

    assert counts == {label: 300 for label in EMBEDDING_LABELS}
    assert max(model.batch_sizes) <= 64
    assert max(store.write_sizes) <= 250
    assert store.write_sizes.count(250) == len(EMBEDDING_LABELS)
    assert store.write_sizes.count(50) == len(EMBEDDING_LABELS)
