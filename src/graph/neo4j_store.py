import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv


NODE_LABELS = (
    "Organization",
    "Specialty",
    "Guideline",
    "Workflow",
    "Section",
    "ClinicalChunk",
    "Disease",
    "ICD10Code",
    "Symptom",
    "ClinicalFinding",
    "DiagnosticTest",
    "Medication",
    "Treatment",
    "Recommendation",
    "Contraindication",
    "RedFlag",
    "ReferralCriteria",
)

ENTITY_LABELS = (
    "Disease",
    "ICD10Code",
    "Symptom",
    "ClinicalFinding",
    "DiagnosticTest",
    "Medication",
    "Treatment",
    "Recommendation",
    "Contraindication",
    "RedFlag",
    "ReferralCriteria",
)

RELATIONSHIP_TYPES = (
    "PUBLISHED_BY",
    "BELONGS_TO_SPECIALTY",
    "PART_OF_GUIDELINE",
    "HAS_SECTION",
    "HAS_CHUNK",
    "MENTIONS",
    "HAS_SYMPTOM",
    "HAS_FINDING",
    "DIAGNOSED_BY",
    "REQUIRES_TEST",
    "TREATED_WITH",
    "HAS_RECOMMENDATION",
    "CONTRAINDICATED_IN",
    "HAS_RED_FLAG",
    "REFER_IF",
    "SUPPORTED_BY",
)

EMBEDDING_LABELS = ("Workflow", "Guideline", "Disease", "ClinicalChunk")
VECTOR_INDEXES = {
    "clinical_chunk_vector": "ClinicalChunk",
    "workflow_vector": "Workflow",
    "disease_vector": "Disease",
    "guideline_vector": "Guideline",
}
FULLTEXT_INDEX_NAME = "clinical_content_fulltext"
FULLTEXT_LABELS = (
    "Guideline",
    "Workflow",
    "Disease",
    "ICD10Code",
    "Symptom",
    "DiagnosticTest",
    "Medication",
    "ClinicalChunk",
)
EMBEDDING_DIMENSIONS = 384


class Neo4jStore:
    def __init__(self, driver=None, database: str | None = None):
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        self.database = database or os.getenv("NEO4J_DATABASE", "neo4j")
        self.driver = driver
        if self.driver is None:
            uri = os.getenv("NEO4J_URI")
            username = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER")
            password = os.getenv("NEO4J_PASSWORD")
            if not all((uri, username, password)):
                raise RuntimeError(
                    "Neo4j is not configured. Set NEO4J_URI, NEO4J_USERNAME, and "
                    "NEO4J_PASSWORD in the project .env file."
                )
            try:
                from neo4j import GraphDatabase, NotificationMinimumSeverity
            except ImportError as exc:
                raise RuntimeError("Install the Neo4j driver from requirements.txt.") from exc
            try:
                self.driver = GraphDatabase.driver(
                    uri,
                    auth=(username, password),
                    connection_timeout=15,
                    notifications_min_severity=NotificationMinimumSeverity.OFF,
                )
            except Exception:
                raise RuntimeError("Could not initialize the Neo4j driver; check the AuraDB configuration.") from None
        try:
            self.driver.verify_connectivity()
            with self.driver.session(database=self.database) as session:
                session.run("CALL db.info() YIELD name RETURN name AS database").consume()
        except Exception:
            self.close()
            raise RuntimeError(
                "Neo4j connectivity verification failed. Check AuraDB availability, URI, and credentials."
            ) from None

    def close(self):
        if self.driver is not None:
            self.driver.close()

    def connected_database(self) -> str:
        with self.driver.session(database=self.database) as session:
            record = session.run("CALL db.info() YIELD name RETURN name AS database").single()
            return record["database"]

    def ensure_schema(self):
        with self.driver.session(database=self.database) as session:
            for label in NODE_LABELS:
                constraint = f"unique_{label.lower()}_id"
                session.run(
                    f"CREATE CONSTRAINT {constraint} IF NOT EXISTS "
                    f"FOR (n:{label}) REQUIRE n.id IS UNIQUE"
                ).consume()

    def missing_embedding_batch(self, label: str, limit: int = 64) -> list[dict]:
        if label not in EMBEDDING_LABELS:
            raise ValueError(f"Unsupported embedding label: {label!r}")
        if limit < 1:
            raise ValueError("Embedding batch limit must be positive.")
        query = f"""
        MATCH (n:{label})
        WHERE properties(n)["embedding"] IS NULL
        RETURN n.id AS id,
               properties(n)["name"] AS name,
               properties(n)["text"] AS text,
               properties(n)["guideline_title"] AS guideline_title,
               properties(n)["specialty"] AS specialty
        ORDER BY n.id
        LIMIT $limit
        """
        with self.driver.session(database=self.database) as session:
            return [
                dict(record)
                for record in session.run(query, limit=limit)
            ]

    def write_embeddings(self, label: str, rows: list[dict], batch_size: int = 250) -> int:
        if label not in EMBEDDING_LABELS:
            raise ValueError(f"Unsupported embedding label: {label!r}")
        if batch_size < 1:
            raise ValueError("Embedding write batch size must be positive.")
        validated = []
        for row in rows:
            vector = row.get("embedding")
            if not isinstance(row.get("id"), str) or not isinstance(vector, list):
                raise ValueError("Each embedding row must contain a string id and a list vector.")
            if len(vector) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"Embedding for {row['id']} must have {EMBEDDING_DIMENSIONS} dimensions."
                )
            values = [float(value) for value in vector]
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"Embedding for {row['id']} contains a non-finite value.")
            validated.append({"id": row["id"], "embedding": values})

        updated = 0
        query = f"""
        UNWIND $rows AS row
        MATCH (n:{label} {{id: row.id}})
        WHERE properties(n)["embedding"] IS NULL
        SET n.embedding = row.embedding
        RETURN count(n) AS updated
        """
        with self.driver.session(database=self.database) as session:
            for start in range(0, len(validated), batch_size):
                batch = validated[start:start + batch_size]
                result = session.execute_write(
                    lambda tx: tx.run(query, rows=batch).single()["updated"]
                )
                updated += result
        return updated

    def ensure_retrieval_indexes(self, timeout_seconds: int = 180) -> list[dict]:
        if timeout_seconds < 1:
            raise ValueError("Index readiness timeout must be positive.")
        with self.driver.session(database=self.database) as session:
            for index_name, label in VECTOR_INDEXES.items():
                session.run(
                    f"CREATE VECTOR INDEX {index_name} IF NOT EXISTS "
                    f"FOR (n:{label}) ON (n.embedding) "
                    "OPTIONS {indexConfig: {"
                    "`vector.dimensions`: 384, "
                    "`vector.similarity_function`: 'cosine'"
                    "}}"
                ).consume()
            label_pattern = "|".join(FULLTEXT_LABELS)
            session.run(
                f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX_NAME} IF NOT EXISTS "
                f"FOR (n:{label_pattern}) ON EACH [n.name, n.text, n.guideline_title]"
            ).consume()

            names = list(VECTOR_INDEXES) + [FULLTEXT_INDEX_NAME]
            expected_labels = {
                **{name: [label] for name, label in VECTOR_INDEXES.items()},
                FULLTEXT_INDEX_NAME: list(FULLTEXT_LABELS),
            }
            expected_types = {
                **{name: "VECTOR" for name in VECTOR_INDEXES},
                FULLTEXT_INDEX_NAME: "FULLTEXT",
            }
            deadline = time.monotonic() + timeout_seconds
            while True:
                indexes = [
                    dict(record)
                    for record in session.run(
                        "SHOW INDEXES YIELD name, type, state, labelsOrTypes, properties "
                        "WHERE name IN $names RETURN name, type, state, labelsOrTypes, properties",
                        names=names,
                    )
                ]
                by_name = {index["name"]: index for index in indexes}
                if set(by_name) != set(names):
                    raise RuntimeError("Neo4j did not create all requested retrieval indexes.")
                for name, index in by_name.items():
                    if index["type"] != expected_types[name]:
                        raise RuntimeError(
                            f"Neo4j index {name} has type {index['type']}, "
                            f"expected {expected_types[name]}."
                        )
                    if set(index["labelsOrTypes"] or []) != set(expected_labels[name]):
                        raise RuntimeError(f"Neo4j index {name} has unexpected labels.")
                    if index["properties"] != (
                        ["embedding"] if name in VECTOR_INDEXES
                        else ["name", "text", "guideline_title"]
                    ):
                        raise RuntimeError(f"Neo4j index {name} has unexpected properties.")
                    if index["state"] == "FAILED":
                        raise RuntimeError(f"Neo4j retrieval index {name} failed to build.")
                if all(index["state"] == "ONLINE" for index in indexes):
                    return indexes
                if time.monotonic() >= deadline:
                    pending = [
                        f"{index['name']}={index['state']}"
                        for index in indexes if index["state"] != "ONLINE"
                    ]
                    raise TimeoutError(
                        "Neo4j retrieval indexes did not become online: " + ", ".join(pending)
                    )
                time.sleep(1)

    def _upsert_nodes(self, nodes: list[dict], batch_size: int):
        grouped = defaultdict(list)
        for node in nodes:
            label = node.get("label")
            if label not in NODE_LABELS:
                raise ValueError(f"Unsupported graph node label: {label!r}")
            provenance = node.get("source_provenance") or []
            if not provenance:
                raise ValueError(f"Node {node.get('id')} has no source provenance.")
            properties = dict(node.get("properties") or {})
            properties.update({
                "name": node["name"],
                "document_id": node["document_id"],
                "guideline_title": node["guideline_title"],
                "page_number": node["page_number"],
                "extraction_method": node["extraction_method"],
            })
            grouped[label].append({
                "id": node["id"],
                "properties": properties,
                "provenance": [json.dumps(item, ensure_ascii=False, sort_keys=True) for item in provenance],
            })

        with self.driver.session(database=self.database) as session:
            for label, rows in grouped.items():
                query = f"""
                UNWIND $rows AS row
                MERGE (n:{label} {{id: row.id}})
                SET n += row.properties
                SET n.source_provenance =
                    reduce(all_sources = coalesce(n.source_provenance, []),
                           source IN row.provenance |
                           CASE WHEN source IN all_sources
                                THEN all_sources
                                ELSE all_sources + source
                           END)
                """
                for start in range(0, len(rows), batch_size):
                    batch = rows[start:start + batch_size]
                    session.execute_write(lambda tx: tx.run(query, rows=batch).consume())

    def _upsert_relationships(self, relationships: list[dict], batch_size: int):
        grouped = defaultdict(list)
        for relationship in relationships:
            rel_type = relationship.get("type")
            source_label = relationship.get("source_label")
            target_label = relationship.get("target_label")
            if rel_type not in RELATIONSHIP_TYPES:
                raise ValueError(f"Unsupported relationship type: {rel_type!r}")
            if source_label not in NODE_LABELS or target_label not in NODE_LABELS:
                raise ValueError("Relationship contains an unsupported endpoint label.")
            if not relationship.get("source_provenance"):
                raise ValueError(f"Relationship {relationship.get('id')} has no source provenance.")
            grouped[(rel_type, source_label, target_label)].append({
                "id": relationship["id"],
                "source_id": relationship["source_id"],
                "target_id": relationship["target_id"],
                "document_id": relationship["document_id"],
                "guideline_title": relationship["guideline_title"],
                "page_number": relationship["page_number"],
                "extraction_method": relationship["extraction_method"],
                "source_provenance": json.dumps(
                    relationship["source_provenance"], ensure_ascii=False, sort_keys=True
                ),
                "source_text": relationship.get("source_text", ""),
            })

        with self.driver.session(database=self.database) as session:
            for (rel_type, source_label, target_label), rows in grouped.items():
                query = f"""
                UNWIND $rows AS row
                MATCH (source:{source_label} {{id: row.source_id}})
                MATCH (target:{target_label} {{id: row.target_id}})
                MERGE (source)-[r:{rel_type} {{id: row.id}}]->(target)
                SET r.document_id = row.document_id,
                    r.guideline_title = row.guideline_title,
                    r.page_number = row.page_number,
                    r.extraction_method = row.extraction_method,
                    r.source_provenance = row.source_provenance,
                    r.source_text = row.source_text
                """
                for start in range(0, len(rows), batch_size):
                    batch = rows[start:start + batch_size]
                    session.execute_write(lambda tx: tx.run(query, rows=batch).consume())

    def ingest_document(self, path: Path, batch_size: int = 500) -> dict:
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        data = json.loads(path.read_text(encoding="utf-8"))
        nodes = data.get("nodes", [])
        relationships = data.get("relationships", [])
        self._upsert_nodes(nodes, batch_size)
        self._upsert_relationships(relationships, batch_size)
        return {
            "document_id": data["document_id"],
            "nodes_upserted": len(nodes),
            "relationships_upserted": len(relationships),
        }

    def ingest_directory(self, directory: Path, batch_size: int = 500) -> list[dict]:
        files = sorted(directory.glob("*.entities.json"))
        if not files:
            raise FileNotFoundError(f"No extracted entity JSON files found in {directory}")
        return [self.ingest_document(path, batch_size=batch_size) for path in files]

    def verification_counts(self) -> dict:
        with self.driver.session(database=self.database) as session:
            total = session.run("MATCH (n) RETURN count(n) AS count").single()["count"]
            raw_by_label = {
                record["label"]: record["count"]
                for record in session.run(
                    "MATCH (n) UNWIND labels(n) AS label "
                    "RETURN label, count(DISTINCT n) AS count ORDER BY label"
                )
            }
            by_label = {label: raw_by_label.get(label, 0) for label in NODE_LABELS}
            by_label.update({label: count for label, count in raw_by_label.items() if label not in by_label})
            raw_relationships_by_type = {
                record["type"]: record["count"]
                for record in session.run(
                    "MATCH ()-[r]->() RETURN type(r) AS type, count(r) AS count ORDER BY type"
                )
            }
            relationships_by_type = {
                rel_type: raw_relationships_by_type.get(rel_type, 0)
                for rel_type in RELATIONSHIP_TYPES
            }
            relationships_by_type.update({
                rel_type: count
                for rel_type, count in raw_relationships_by_type.items()
                if rel_type not in relationships_by_type
            })
            missing_nodes = session.run(
                "MATCH (n) WHERE n.document_id IS NULL OR n.guideline_title IS NULL "
                "OR n.page_number IS NULL OR n.extraction_method IS NULL "
                "OR size(coalesce(n.source_provenance, [])) = 0 RETURN count(n) AS count"
            ).single()["count"]
            missing_relationships = session.run(
                "MATCH ()-[r]->() WHERE r.document_id IS NULL OR r.guideline_title IS NULL "
                "OR r.page_number IS NULL OR r.extraction_method IS NULL "
                "OR r.source_provenance IS NULL RETURN count(r) AS count"
            ).single()["count"]
            embedded_nodes = session.run(
                "MATCH (n) WHERE properties(n)['embedding'] IS NOT NULL "
                "RETURN count(n) AS count"
            ).single()["count"]
            retrieval_indexes = list(session.run(
                "SHOW INDEXES YIELD type, state "
                "WHERE type IN ['VECTOR', 'FULLTEXT'] "
                "RETURN type, state"
            ))
        entity_nodes = sum(by_label.get(label, 0) for label in ENTITY_LABELS)
        structural_nodes = total - entity_nodes
        return {
            "connected": True,
            "database": self.connected_database(),
            "total_unique_nodes": total,
            "node_count_by_label": by_label,
            "clinical_entity_nodes": entity_nodes,
            "structural_and_chunk_nodes": structural_nodes,
            "total_relationships": sum(relationships_by_type.values()),
            "relationship_count_by_type": relationships_by_type,
            "nodes_missing_source_provenance": missing_nodes,
            "relationships_missing_source_provenance": missing_relationships,
            "embedded_nodes": embedded_nodes,
            "online_retrieval_indexes": sum(
                index["state"] == "ONLINE" for index in retrieval_indexes
            ),
            "retrieval_index_count": len(retrieval_indexes),
            "required_nodes": 14001,
            "requirement_14000_verified": total > 14000,
            "gap_to_14001": max(0, 14001 - total),
        }
