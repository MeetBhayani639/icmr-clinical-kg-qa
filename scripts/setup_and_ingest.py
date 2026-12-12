from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.registry import register_documents
from src.ingestion.extract import extract_pdf
from src.graph.local_store import LocalStore


RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
REGISTRY = ROOT / "data" / "registry"


def main():
    registry = register_documents(RAW, REGISTRY)
    store = LocalStore(REGISTRY / "clinical.sqlite")
    store.initialize()
    store.reset()
    store.add_documents(registry)
    all_chunks = []
    for document in registry:
        path = Path(document["local_path"])
        extracted = extract_pdf(path, PROCESSED)
        all_chunks.extend(extracted["chunks"])
        print(f"Extracted {len(extracted['chunks'])} chunks from {path.name}")
    store.add_chunks(all_chunks)
    print(store.counts())


if __name__ == "__main__":
    main()
