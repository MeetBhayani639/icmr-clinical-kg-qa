import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.graph.neo4j_store import Neo4jStore


def main():
    parser = argparse.ArgumentParser(description="Ingest saved local extractions into Neo4j AuraDB.")
    parser.add_argument("--batch-size", type=int, default=500)
    args = parser.parse_args()
    store = Neo4jStore()
    try:
        store.ensure_schema()
        results = store.ingest_directory(ROOT / "data" / "processed" / "entities", args.batch_size)
        for result in results:
            print(
                f"{result['document_id']}: upserted {result['nodes_upserted']} nodes "
                f"and {result['relationships_upserted']} relationships"
            )
        print(f"Connected Neo4j database: {store.connected_database()}")
    finally:
        store.close()


if __name__ == "__main__":
    main()
