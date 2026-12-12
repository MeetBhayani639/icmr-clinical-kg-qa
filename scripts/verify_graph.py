import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.graph.neo4j_store import ENTITY_LABELS, Neo4jStore


def official_corpus_summary(registry_path: Path) -> dict:
    if not registry_path.exists():
        return {
            "total_official_pdfs": 0,
            "total_official_pdf_pages": 0,
            "documents_missing_page_count": 0,
        }
    documents = json.loads(registry_path.read_text(encoding="utf-8"))
    processed = [
        item for item in documents
        if item.get("status", item.get("processing_status")) == "processed"
    ]
    return {
        "total_official_pdfs": len(processed),
        "total_official_pdf_pages": sum(item.get("page_count") or 0 for item in processed),
        "documents_missing_page_count": sum(not item.get("page_count") for item in processed),
    }


def local_extraction_summary(directory: Path) -> dict:
    node_labels = {}
    nodes_by_id = {}
    relationship_ids = set()
    relationships = []
    documents = 0
    for path in sorted(directory.glob("*.entities.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        documents += 1
        for node in data.get("nodes", []):
            node_labels[node["id"]] = node["label"]
            nodes_by_id[node["id"]] = node
        relationships.extend(data.get("relationships", []))
        relationship_ids.update(rel["id"] for rel in data.get("relationships", []))
    by_label = {}
    for label in node_labels.values():
        by_label[label] = by_label.get(label, 0) + 1
    by_label = {label: by_label.get(label, 0) for label in (
        "Organization", "Specialty", "Guideline", "Workflow", "Section", "ClinicalChunk",
        "Disease", "ICD10Code", "Symptom", "ClinicalFinding", "DiagnosticTest", "Medication",
        "Treatment", "Recommendation", "Contraindication", "RedFlag", "ReferralCriteria",
    )}
    return {
        "documents_extracted": documents,
        "unique_candidate_nodes": len(node_labels),
        "unique_candidate_nodes_by_label": dict(sorted(by_label.items())),
        "unique_candidate_clinical_entity_nodes": sum(by_label.get(label, 0) for label in ENTITY_LABELS),
        "unique_candidate_structural_and_chunk_nodes": len(node_labels)
        - sum(by_label.get(label, 0) for label in ENTITY_LABELS),
        "unique_candidate_relationships": len(relationship_ids),
        "candidate_nodes_missing_source_provenance": sum(
            not node.get("source_provenance") for node in nodes_by_id.values()
        ),
        "candidate_relationships_missing_source_provenance": sum(
            not relationship.get("source_provenance") for relationship in relationships
        ),
        "candidate_gap_to_14001": max(0, 14001 - len(node_labels)),
    }


def main():
    report_path = ROOT / "reports" / "verification.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    local_summary = local_extraction_summary(ROOT / "data" / "processed" / "entities")
    corpus_summary = official_corpus_summary(ROOT / "data" / "registry" / "documents.json")
    try:
        store = Neo4jStore()
    except RuntimeError as exc:
        report = {
            "connected": False,
            "database": None,
            "live_total_unique_nodes": None,
            "live_gap_to_14001": None,
            "requirement_14000_verified": False,
            "connection_error": str(exc),
            "local_extraction_only": local_summary,
            "official_corpus": corpus_summary,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        raise SystemExit(1)

    try:
        report = store.verification_counts()
    finally:
        store.close()
    report["local_extraction_only"] = local_summary
    report["official_corpus"] = corpus_summary
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["requirement_14000_verified"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
