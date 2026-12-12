import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.clinical_extractor import ClinicalExtractor


def main():
    parser = argparse.ArgumentParser(description="Extract source-grounded clinical entities locally.")
    parser.add_argument("--force", action="store_true", help="Rebuild cached per-document entity files.")
    args = parser.parse_args()
    source_dir = ROOT / "data" / "processed"
    output_dir = source_dir / "entities"
    files = sorted(path for path in source_dir.glob("*.json") if path.parent != output_dir)
    if not files:
        raise SystemExit(f"No processed per-workflow JSON files found in {source_dir}")
    extractor = ClinicalExtractor()
    node_ids_by_label = {}
    relationship_ids = set()
    titles_by_document = {}
    for source in files:
        result = extractor.extract_file(source, output_dir, force=args.force)
        titles_by_document[result["document_id"]] = result["guideline_title"]
        for node in result["nodes"]:
            node_ids_by_label.setdefault(node["label"], set()).add(node["id"])
        relationship_ids.update(relationship["id"] for relationship in result["relationships"])
        print(f"{source.name}: {result['node_count']} nodes, {result['relationship_count']} relationships")
    registry_path = ROOT / "data" / "registry" / "documents.json"
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
        for document in registry:
            title = titles_by_document.get(document.get("document_id"))
            if title:
                document["title"] = title
        registry_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Documents: {len(files)}")
    unique_counts = {label: len(ids) for label, ids in sorted(node_ids_by_label.items())}
    print(f"Globally deduplicated local candidate nodes: {sum(unique_counts.values())}")
    print(f"Globally unique relationship records: {len(relationship_ids)}")
    print("Unique node types:", unique_counts)
    print(f"Saved resumable outputs under {output_dir}")


if __name__ == "__main__":
    main()
