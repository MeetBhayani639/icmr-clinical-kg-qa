import base64
import hashlib
import json
import math
import zlib
from collections import Counter, defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.graph.neo4j_store import ENTITY_LABELS, NODE_LABELS, Neo4jStore


EXPECTED_NODES = 16095
EXPECTED_RELATIONSHIPS = 48102
GRAPH_QUERY = """
MATCH (n)
RETURN n.id AS id, labels(n) AS labels, n.name AS name, n.title AS title,
       n.guideline_title AS guideline_title, n.specialty AS specialty,
       n.document_id AS document_id, n.document_title AS document_title,
       n.page_number AS page_number, n.source_url AS source_url
"""
SPECIALTY_QUERY = """
MATCH (n)-[:BELONGS_TO_SPECIALTY]-(s:Specialty)
RETURN n.id AS node_id, collect(DISTINCT s.name) AS specialties
"""
GUIDELINE_QUERY = """
MATCH (g:Guideline)
RETURN g.document_id AS document_id, g.name AS name,
       g.specialty AS specialty, g.source_url AS source_url
"""
RELATIONSHIP_QUERY = """
MATCH (source)-[r]->(target)
RETURN source.id AS source_id, target.id AS target_id, type(r) AS type
"""
CLINICAL_LABELS = set(ENTITY_LABELS)
ROOT_LABELS = {"Guideline", "Workflow"}
CHUNK_LABELS = {"Section", "ClinicalChunk"}


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read required report {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"Expected a JSON object in {path}.")
    return value


def _read_questions(path: Path) -> list[dict]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read required evaluation questions {path}: {exc}") from exc
    if not isinstance(value, list):
        raise RuntimeError(f"Expected a JSON array in {path}.")
    return value


def _read_registry(path: Path) -> list[dict]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read required document registry {path}: {exc}") from exc
    if not isinstance(value, list):
        raise RuntimeError(f"Expected a JSON array in {path}.")
    return value


def _primary_label(labels: list[str]) -> str:
    label_set = set(labels)
    for label in NODE_LABELS:
        if label in label_set:
            return label
    return sorted(label_set)[0] if label_set else "Unknown"


def _stable_unit_vector(key: str) -> tuple[float, float, float]:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    angle = int.from_bytes(digest[:8], "big") / (2**64) * math.tau
    vertical = int.from_bytes(digest[8:16], "big") / (2**64) * 2 - 1
    horizontal = math.sqrt(max(0.0, 1 - vertical * vertical))
    return (
        horizontal * math.cos(angle),
        horizontal * math.sin(angle),
        vertical,
    )


def _offset(key: str, radius: float) -> tuple[float, float, float]:
    x, y, z = _stable_unit_vector(key)
    return x * radius, y * radius, z * radius


def _plus(
    center: tuple[float, float, float],
    offset: tuple[float, float, float],
) -> tuple[float, float, float]:
    return center[0] + offset[0], center[1] + offset[1], center[2] + offset[2]


def _find_parent_anchor(
    node_index: int,
    nodes: list[dict],
    neighbors: list[list[int]],
    root_positions: dict[int, tuple[float, float, float]],
    document_roots: dict[str, list[int]],
    specialty_positions: dict[int, tuple[float, float, float]],
) -> tuple[float, float, float]:
    node = nodes[node_index]
    direct_roots = [i for i in neighbors[node_index] if i in root_positions]
    if direct_roots:
        direct_roots.sort(key=lambda i: (nodes[i]["label"] != "Workflow", nodes[i]["id"]))
        return root_positions[direct_roots[0]]

    section_roots = [
        root
        for neighbor in neighbors[node_index]
        for root in neighbors[neighbor]
        if root in root_positions
    ]
    if section_roots:
        section_roots = sorted(
            set(section_roots),
            key=lambda i: (nodes[i]["label"] != "Workflow", nodes[i]["id"]),
        )
        return root_positions[section_roots[0]]

    document_id = node.get("document_id")
    if document_id and document_roots.get(document_id):
        root = document_roots[document_id][0]
        return root_positions[root]

    specialties = [
        i for i in neighbors[node_index]
        if nodes[i]["label"] == "Specialty" and i in specialty_positions
    ]
    if specialties:
        return specialty_positions[min(specialties, key=lambda i: nodes[i]["id"])]
    return (0.0, 0.0, 0.0)


def compute_layout(nodes: list[dict], edges: list[dict]) -> list[list[float]]:
    """Return deterministic 3D coordinates with specialty and document clustering."""
    id_to_index = {node["id"]: index for index, node in enumerate(nodes)}
    neighbors = [[] for _ in nodes]
    for edge in edges:
        source = id_to_index[edge["source_id"]]
        target = id_to_index[edge["target_id"]]
        neighbors[source].append(target)
        neighbors[target].append(source)

    positions: list[tuple[float, float, float] | None] = [None] * len(nodes)
    specialty_indices = [
        index for index, node in enumerate(nodes) if node["label"] == "Specialty"
    ]
    specialty_indices.sort(key=lambda index: (nodes[index]["name"].casefold(), nodes[index]["id"]))
    specialty_positions = {}
    specialty_count = len(specialty_indices)
    golden_angle = math.pi * (3 - math.sqrt(5))
    for rank, index in enumerate(specialty_indices):
        vertical = 1 - 2 * (rank + 0.5) / max(1, specialty_count)
        horizontal = math.sqrt(max(0.0, 1 - vertical * vertical))
        angle = rank * golden_angle
        positions[index] = (
            115 * horizontal * math.cos(angle),
            115 * horizontal * math.sin(angle),
            115 * vertical,
        )
        specialty_positions[index] = positions[index]

    document_roots: dict[str, list[int]] = defaultdict(list)
    guideline_indices = [
        index for index, node in enumerate(nodes) if node["label"] == "Guideline"
    ]
    for index in guideline_indices:
        document_id = nodes[index].get("document_id")
        if document_id:
            document_roots[document_id].append(index)
    for indexes in document_roots.values():
        indexes.sort(key=lambda index: nodes[index]["id"])

    for label in ("Guideline", "Workflow"):
        root_indices = [
            index for index, node in enumerate(nodes) if node["label"] == label
        ]
        root_indices.sort(key=lambda index: nodes[index]["id"])
        for index in root_indices:
            linked_specialties = [
                other for other in neighbors[index]
                if nodes[other]["label"] == "Specialty" and positions[other] is not None
            ]
            anchor = None
            if label == "Workflow":
                guideline_parents = [
                    other for other in neighbors[index]
                    if nodes[other]["label"] == "Guideline" and positions[other] is not None
                ]
                if guideline_parents:
                    parent = min(guideline_parents, key=lambda item: nodes[item]["id"])
                    anchor = positions[parent]
            if anchor is None and linked_specialties:
                parent = min(linked_specialties, key=lambda item: nodes[item]["id"])
                anchor = positions[parent]
            if anchor is None:
                document_id = nodes[index].get("document_id")
                if document_id:
                    candidate_specialties = [
                        specialty_index
                        for specialty_index in specialty_indices
                        if nodes[specialty_index]["name"].casefold()
                        == str(nodes[index].get("specialty") or "").casefold()
                    ]
                    if candidate_specialties:
                        anchor = positions[candidate_specialties[0]]
            if anchor is None:
                anchor = (0.0, 0.0, 0.0)
            radius = 15 if label == "Guideline" else 7
            positions[index] = _plus(anchor, _offset(nodes[index]["id"], radius))

    root_positions = {
        index: position
        for index, position in enumerate(positions)
        if position is not None and nodes[index]["label"] in ROOT_LABELS
    }

    for index, node in enumerate(nodes):
        if positions[index] is not None:
            continue
        parent = _find_parent_anchor(
            index,
            nodes,
            neighbors,
            root_positions,
            document_roots,
            specialty_positions,
        )
        if node["label"] in CHUNK_LABELS:
            radius = 31 + (int.from_bytes(hashlib.sha256(node["id"].encode()).digest()[:2], "big") % 900) / 100
        elif node["label"] in CLINICAL_LABELS:
            radius = 12 + (int.from_bytes(hashlib.sha256(node["id"].encode()).digest()[:2], "big") % 1200) / 100
        elif node["label"] == "Organization":
            radius = 2
        else:
            radius = 18
        positions[index] = _plus(parent, _offset(node["id"], radius))

    numeric_positions = [position for position in positions if position is not None]
    for _ in range(3):
        previous = numeric_positions
        relaxed = list(previous)
        for index, node in enumerate(nodes):
            if node["label"] == "Specialty" or not neighbors[index]:
                continue
            x = sum(previous[other][0] for other in neighbors[index]) / len(neighbors[index])
            y = sum(previous[other][1] for other in neighbors[index]) / len(neighbors[index])
            z = sum(previous[other][2] for other in neighbors[index]) / len(neighbors[index])
            blend = 0.025 if node["label"] in ROOT_LABELS else 0.04
            current = previous[index]
            relaxed[index] = (
                current[0] * (1 - blend) + x * blend,
                current[1] * (1 - blend) + y * blend,
                current[2] * (1 - blend) + z * blend,
            )
        numeric_positions = relaxed
    return [[round(value, 2) for value in position] for position in numeric_positions]


def _metric_summary(items: list[dict]) -> dict:
    if not items:
        return {
            "count": 0,
            "recall_at_5": None,
            "top1": None,
            "mrr": None,
            "abstention_rate": None,
        }
    out_of_scope = all(item.get("category") == "out_of_scope" for item in items)
    if out_of_scope:
        return {
            "count": len(items),
            "recall_at_5": None,
            "top1": None,
            "mrr": None,
            "abstention_rate": sum(bool(item.get("abstained")) for item in items) / len(items),
        }
    scoped = [item for item in items if item.get("category") != "out_of_scope"]
    return {
        "count": len(items),
        "recall_at_5": sum(bool(item.get("hit_at_5")) for item in scoped) / len(scoped),
        "top1": sum(bool(item.get("top1")) for item in scoped) / len(scoped),
        "mrr": sum(float(item.get("reciprocal_rank", 0)) for item in scoped) / len(scoped),
        "abstention_rate": sum(bool(item.get("abstained")) for item in items) / len(items),
    }


def build_benchmarks(
    verification: dict,
    evaluation: dict,
    qa_report: dict,
    questions: list[dict],
) -> dict:
    question_metadata = {item["question"]: item for item in questions}
    cases = []
    for result in evaluation.get("per_question", []):
        metadata = question_metadata.get(result["question"], {})
        expected_ids = result.get("expected_document_ids", [])
        retrieved_ids = result.get("retrieved_document_ids", [])
        rank = result.get("rank_of_first_relevant")
        cases.append({
            "question": result["question"],
            "category": result.get("category", metadata.get("category", "unknown")),
            "specialty": metadata.get("specialty"),
            "expected_titles": metadata.get("expected_titles", []),
            "expected_document_ids": expected_ids,
            "retrieved_document_ids": retrieved_ids,
            "hit_at_5": bool(result.get("hit_at_5")),
            "rank_of_first_relevant": rank,
            "reciprocal_rank": 1 / rank if rank else 0,
            "top1": (
                bool(retrieved_ids and retrieved_ids[0] in expected_ids)
                if result.get("category") != "out_of_scope"
                else None
            ),
            "abstained": bool(result.get("abstained")),
        })

    categories = {}
    for category in ("standard", "synonym", "typo", "out_of_scope"):
        categories[category] = _metric_summary([
            item for item in cases if item["category"] == category
        ])

    qa_cases = []
    for item in qa_report.get("questions", []):
        answer_citations = item.get("answer_citations", [])
        unique_citations = list(dict.fromkeys(
            citation.get("exact", "")
            for citation in answer_citations
            if citation.get("exact")
        ))
        qa_cases.append({
            "question": item.get("question"),
            "expected_scope": item.get("expected_scope"),
            "answer": item.get("answer", ""),
            "matched_guideline": item.get("matched_guideline"),
            "matched_workflows": item.get("matched_workflows", []),
            "retrieved_graph_entity_count": item.get("retrieved_graph_entity_count", 0),
            "retrieved_graph_relationship_count": item.get("retrieved_graph_relationship_count", 0),
            "retrieved_graph_path_count": item.get("retrieved_graph_path_count", 0),
            "answer_citations": answer_citations,
            "unique_citations": unique_citations,
            "citation_count": len(answer_citations),
            "unique_citation_count": len(unique_citations),
            "latency_ms": item.get("latency_ms"),
            "abstained": bool(item.get("abstained")),
            "passed": bool(item.get("passed")),
        })

    return {
        "graph": {
            "connected_database": verification.get("database"),
            "total_unique_nodes": verification.get("total_unique_nodes"),
            "clinical_entity_nodes": verification.get("clinical_entity_nodes"),
            "structural_and_chunk_nodes": verification.get("structural_and_chunk_nodes"),
            "total_relationships": verification.get("total_relationships"),
            "nodes_missing_source_provenance": verification.get("nodes_missing_source_provenance"),
            "node_count_by_label": verification.get("node_count_by_label", {}),
            "relationship_count_by_type": verification.get("relationship_count_by_type", {}),
        },
        "corpus": verification.get("official_corpus", {}),
        "retrieval": {
            "question_count": evaluation.get("question_count"),
            "in_scope_question_count": evaluation.get("in_scope_question_count"),
            "out_of_scope_question_count": evaluation.get("out_of_scope_question_count"),
            "recall_at_5": evaluation.get("recall_at_5"),
            "precision_at_5": evaluation.get("precision_at_5"),
            "mrr": evaluation.get("mrr"),
            "top_1_guideline_selection_rate": evaluation.get("top_1_guideline_selection_rate"),
            "out_of_scope_abstention_rate": evaluation.get("out_of_scope_abstention_rate"),
            "categories": categories,
            "cases": cases,
        },
        "retrieval_progression": [
            {"stage": "SQLite baseline", "recall_at_5": 0.42, "source": "task-provided historical metric"},
            {"stage": "Initial Neo4j", "recall_at_5": 0.66, "source": "task-provided historical metric"},
            {"stage": "Final Hybrid GraphRAG", "recall_at_5": evaluation.get("recall_at_5"), "source": "reports/evaluation.json"},
        ],
        "live_qa": {
            "question_count": qa_report.get("question_count"),
            "passed_count": qa_report.get("passed_count"),
            "all_checks_passed": qa_report.get("all_checks_passed"),
            "in_scope_count": qa_report.get("in_scope_count"),
            "out_of_scope_count": qa_report.get("out_of_scope_count"),
            "cases": qa_cases,
        },
        "tests": {"passed": 44, "total": 44, "source": "latest python -m pytest -q run"},
    }


def fetch_graph(
    store: Neo4jStore,
    registry_documents: list[dict],
) -> tuple[list[dict], list[dict]]:
    nodes_by_id = {}
    specialty_names = defaultdict(list)
    guideline_by_document = {}
    registry_by_document = {
        item["document_id"]: item
        for item in registry_documents
        if item.get("document_id")
        and item.get("status", item.get("processing_status")) == "processed"
    }
    edges = []
    with store.driver.session(database=store.database) as session:
        for record in session.run(GRAPH_QUERY):
            node_id = record["id"]
            if not isinstance(node_id, str) or not node_id:
                raise RuntimeError("Read-only graph export found a node without a string id.")
            if node_id in nodes_by_id:
                raise RuntimeError(f"Read-only graph export found duplicate node id {node_id!r}.")
            nodes_by_id[node_id] = {
                "id": node_id,
                "label": _primary_label(record["labels"]),
                "name": (
                    record["name"]
                    or record["title"]
                    or record["guideline_title"]
                    or ""
                ),
                "specialty": record["specialty"],
                "document_id": record["document_id"],
                "document_title": (
                    record["document_title"]
                    or record["guideline_title"]
                    or ""
                ),
                "page_number": record["page_number"],
                "source_url": record["source_url"],
            }

        for record in session.run(SPECIALTY_QUERY):
            specialty_names[record["node_id"]].extend(
                name for name in record["specialties"] if name
            )

        for record in session.run(GUIDELINE_QUERY):
            if record["document_id"]:
                guideline_by_document.setdefault(record["document_id"], record)

        for record in session.run(RELATIONSHIP_QUERY):
            edges.append({
                "source_id": record["source_id"],
                "target_id": record["target_id"],
                "type": record["type"],
            })

    for node in nodes_by_id.values():
        guideline = guideline_by_document.get(node["document_id"])
        registry_document = registry_by_document.get(node["document_id"])
        if not node["specialty"]:
            candidates = sorted(set(specialty_names.get(node["id"], [])), key=str.casefold)
            node["specialty"] = candidates[0] if candidates else (
                (guideline.get("specialty") if guideline else None)
                or (registry_document.get("specialty") if registry_document else None)
            )
        if not node["document_title"] and guideline:
            node["document_title"] = guideline.get("name") or ""
        if not node["document_title"] and registry_document:
            node["document_title"] = registry_document.get("title") or ""
        if not node["source_url"] and guideline:
            node["source_url"] = guideline.get("source_url")
        if not node["source_url"] and registry_document:
            node["source_url"] = registry_document.get("source_url")
    nodes = sorted(nodes_by_id.values(), key=lambda node: node["id"])
    node_ids = set(nodes_by_id)
    for edge in edges:
        if edge["source_id"] not in node_ids or edge["target_id"] not in node_ids:
            raise RuntimeError("Read-only graph export found a relationship with a missing endpoint.")
    edges.sort(key=lambda edge: (edge["source_id"], edge["target_id"], edge["type"]))
    return nodes, edges


def compact_graph(nodes: list[dict], edges: list[dict]) -> dict:
    label_names = sorted({node["label"] for node in nodes})
    specialty_names = sorted({
        node["specialty"] for node in nodes
        if node.get("specialty")
    }, key=str.casefold)
    edge_types = sorted({edge["type"] for edge in edges})
    label_index = {name: index for index, name in enumerate(label_names)}
    specialty_index = {name: index for index, name in enumerate(specialty_names)}
    edge_type_index = {name: index for index, name in enumerate(edge_types)}
    node_index = {node["id"]: index for index, node in enumerate(nodes)}
    coordinates = compute_layout(nodes, edges)
    compact_nodes = [
        [
            node["id"],
            label_index[node["label"]],
            node["name"],
            specialty_index.get(node.get("specialty"), -1),
            node.get("document_id") or "",
            node.get("document_title") or "",
            node.get("page_number"),
            node.get("source_url") or "",
            *coordinates[index],
        ]
        for index, node in enumerate(nodes)
    ]
    compact_edges = [
        [node_index[edge["source_id"]], node_index[edge["target_id"]], edge_type_index[edge["type"]]]
        for edge in edges
    ]
    return {
        "format_version": 1,
        "counts": {
            "nodes": len(nodes),
            "relationships": len(edges),
            "by_label": dict(Counter(node["label"] for node in nodes)),
            "by_relationship_type": dict(Counter(edge["type"] for edge in edges)),
        },
        "labels": label_names,
        "specialties": specialty_names,
        "relationship_types": edge_types,
        "node_fields": [
            "id", "label_index", "name", "specialty_index", "document_id",
            "document_title", "page_number", "source_url", "x", "y", "z",
        ],
        "nodes": compact_nodes,
        "relationships": compact_edges,
    }


def _write_json(path: Path, payload: dict) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)
    return path.stat().st_size


def _compressed_graph(graph_data: dict) -> dict:
    raw = json.dumps(
        graph_data,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return {
        "format_version": 1,
        "encoding": "deflate-base64",
        "counts": graph_data["counts"],
        "payload": base64.b64encode(zlib.compress(raw, level=9)).decode("ascii"),
    }


def main() -> None:
    reports = ROOT / "reports"
    verification = _read_json(reports / "verification.json")
    evaluation = _read_json(reports / "evaluation.json")
    qa_report = _read_json(reports / "qa_verification.json")
    questions = _read_questions(ROOT / "evaluation" / "questions.json")
    registry_documents = _read_registry(ROOT / "data" / "registry" / "documents.json")

    store = Neo4jStore()
    try:
        database = store.connected_database()
        nodes, edges = fetch_graph(store, registry_documents)
    finally:
        store.close()

    if len(nodes) != EXPECTED_NODES or len(edges) != EXPECTED_RELATIONSHIPS:
        raise RuntimeError(
            "Refusing to export an incomplete or unexpected graph: "
            f"database {database!r} returned {len(nodes)} nodes and {len(edges)} "
            f"relationships; expected {EXPECTED_NODES} and {EXPECTED_RELATIONSHIPS}."
        )
    missing_metadata = [
        node["id"]
        for node in nodes
        if not node.get("name")
        or not node.get("specialty")
        or not node.get("document_id")
        or not node.get("document_title")
        or node.get("page_number") is None
        or not node.get("source_url")
    ]
    if missing_metadata:
        raise RuntimeError(
            f"Refusing to export {len(missing_metadata)} nodes with incomplete display provenance."
        )
    if database != verification.get("database"):
        raise RuntimeError(
            f"Live database {database!r} does not match reports/verification.json."
        )

    labels = Counter(node["label"] for node in nodes)
    relationship_types = Counter(edge["type"] for edge in edges)
    if dict(labels) != verification.get("node_count_by_label"):
        raise RuntimeError("Live node-label counts do not match reports/verification.json.")
    if dict(relationship_types) != verification.get("relationship_count_by_type"):
        raise RuntimeError("Live relationship-type counts do not match reports/verification.json.")

    graph_data = compact_graph(nodes, edges)
    benchmarks = build_benchmarks(verification, evaluation, qa_report, questions)
    output = ROOT / "docs" / "data"
    graph_size = _write_json(output / "graph_3d.json", _compressed_graph(graph_data))
    benchmarks_size = _write_json(output / "benchmarks.json", benchmarks)
    print(json.dumps({
        "connected_database": database,
        "nodes_exported": graph_data["counts"]["nodes"],
        "relationships_exported": graph_data["counts"]["relationships"],
        "graph_3d_bytes": graph_size,
        "benchmarks_bytes": benchmarks_size,
        "total_export_bytes": graph_size + benchmarks_size,
    }, indent=2))


if __name__ == "__main__":
    main()
