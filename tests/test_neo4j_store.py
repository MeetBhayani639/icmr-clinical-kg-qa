import json

import neo4j
import pytest

from src.graph.neo4j_store import Neo4jStore


def test_store_fails_explicitly_when_aura_settings_are_missing(monkeypatch):
    monkeypatch.setattr("src.graph.neo4j_store.load_dotenv", lambda *args, **kwargs: None)
    for key in ("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(RuntimeError, match="Neo4j is not configured"):
        Neo4jStore()


class FakeResult:
    def __init__(self, record=None, records=None):
        self.record = record or {"database": "neo4j"}
        self.records = records or []

    def consume(self):
        return None

    def single(self):
        return self.record

    def __iter__(self):
        return iter(self.records)


class FakeTransaction:
    def __init__(self, queries):
        self.queries = queries

    def run(self, query, **parameters):
        self.queries.append((query, parameters))
        if "RETURN count(n) AS updated" in query:
            return FakeResult({"updated": len(parameters["rows"])})
        return FakeResult()


class FakeSession:
    def __init__(self, queries):
        self.queries = queries

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def run(self, query, **parameters):
        self.queries.append((query, parameters))
        if "SHOW INDEXES" in query:
            from src.graph.neo4j_store import FULLTEXT_INDEX_NAME, FULLTEXT_LABELS, VECTOR_INDEXES

            names = list(VECTOR_INDEXES) + [FULLTEXT_INDEX_NAME]
            records = []
            for name in names:
                is_vector = name in VECTOR_INDEXES
                records.append({
                    "name": name,
                    "type": "VECTOR" if is_vector else "FULLTEXT",
                    "state": "ONLINE",
                    "labelsOrTypes": (
                        [VECTOR_INDEXES[name]] if is_vector else list(FULLTEXT_LABELS)
                    ),
                    "properties": (
                        ["embedding"] if is_vector
                        else ["name", "text", "guideline_title"]
                    ),
                })
            return FakeResult(records=records)
        return FakeResult()

    def execute_write(self, callback):
        return callback(FakeTransaction(self.queries))


class FakeDriver:
    def __init__(self):
        self.queries = []

    def verify_connectivity(self):
        return None

    def session(self, database=None):
        return FakeSession(self.queries)

    def close(self):
        return None


def test_driver_disables_unsupported_query_notifications(monkeypatch):
    monkeypatch.setattr("src.graph.neo4j_store.load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("NEO4J_URI", "bolt://example.test:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "test-password")
    driver = FakeDriver()
    options = {}

    def create_driver(uri, **kwargs):
        options.update(kwargs)
        return driver

    monkeypatch.setattr("neo4j.GraphDatabase.driver", create_driver)
    store = Neo4jStore()
    try:
        assert options["notifications_min_severity"] == neo4j.NotificationMinimumSeverity.OFF
    finally:
        store.close()


def test_schema_and_document_ingestion_use_idempotent_batched_merges(tmp_path):
    driver = FakeDriver()
    store = Neo4jStore(driver=driver)
    assert any(
        "CALL db.info() YIELD name RETURN name AS database" in query
        for query, _ in driver.queries
    )
    store.ensure_schema()
    source = {
        "document_id": "doc-1",
        "guideline_title": "Official guideline",
        "nodes": [
            {
                "id": "guideline:doc-1",
                "label": "Guideline",
                "name": "Official guideline",
                "document_id": "doc-1",
                "guideline_title": "Official guideline",
                "page_number": 1,
                "extraction_method": "rule_nlp_extracted",
                "source_provenance": [{
                    "document_id": "doc-1", "guideline_title": "Official guideline",
                    "page_number": 1, "extraction_method": "rule_nlp_extracted",
                }],
                "properties": {},
            },
            {
                "id": "organization:icmr",
                "label": "Organization",
                "name": "ICMR",
                "document_id": "doc-1",
                "guideline_title": "Official guideline",
                "page_number": 1,
                "extraction_method": "rule_nlp_extracted",
                "source_provenance": [{
                    "document_id": "doc-1", "guideline_title": "Official guideline",
                    "page_number": 1, "extraction_method": "rule_nlp_extracted",
                }],
                "properties": {},
            },
        ],
        "relationships": [{
            "id": "relationship-1",
            "type": "PUBLISHED_BY",
            "source_id": "guideline:doc-1",
            "source_label": "Guideline",
            "target_id": "organization:icmr",
            "target_label": "Organization",
            "document_id": "doc-1",
            "guideline_title": "Official guideline",
            "page_number": 1,
            "extraction_method": "rule_nlp_extracted",
            "source_provenance": {
                "document_id": "doc-1", "guideline_title": "Official guideline",
                "page_number": 1, "extraction_method": "rule_nlp_extracted",
            },
            "source_text": "ICMR",
        }],
    }
    path = tmp_path / "doc.entities.json"
    path.write_text(json.dumps(source), encoding="utf-8")

    result = store.ingest_document(path, batch_size=1)

    assert result == {
        "document_id": "doc-1",
        "nodes_upserted": 2,
        "relationships_upserted": 1,
    }
    query_text = "\n".join(query for query, _ in driver.queries)
    assert "CREATE CONSTRAINT unique_guideline_id" in query_text
    assert "MERGE (n:Guideline {id: row.id})" in query_text
    assert "MERGE (source)-[r:PUBLISHED_BY {id: row.id}]->(target)" in query_text


def test_embedding_writes_only_missing_vectors_in_batched_unwind():
    driver = FakeDriver()
    store = Neo4jStore(driver=driver)

    updated = store.write_embeddings(
        "ClinicalChunk",
        [{"id": "chunk-1", "embedding": [0.25] * 384}],
        batch_size=250,
    )

    assert updated == 1
    query_text = "\n".join(query for query, _ in driver.queries)
    assert 'WHERE properties(n)["embedding"] IS NULL' in query_text
    assert "SET n.embedding = row.embedding" in query_text
    assert "SET n += row.properties" not in query_text


def test_embedding_writer_rejects_wrong_dimensions():
    store = Neo4jStore(driver=FakeDriver())

    with pytest.raises(ValueError, match="384 dimensions"):
        store.write_embeddings(
            "Disease",
            [{"id": "disease-1", "embedding": [0.1, 0.2]}],
        )


def test_retrieval_indexes_include_required_labels_and_properties():
    driver = FakeDriver()
    store = Neo4jStore(driver=driver)

    indexes = store.ensure_retrieval_indexes(timeout_seconds=1)

    assert len(indexes) == 5
    query_text = "\n".join(query for query, _ in driver.queries)
    assert "CREATE VECTOR INDEX clinical_chunk_vector" in query_text
    assert "CREATE FULLTEXT INDEX clinical_content_fulltext" in query_text
    assert "`vector.dimensions`: 384" in query_text
