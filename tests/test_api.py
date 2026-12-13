from types import SimpleNamespace

from fastapi.testclient import TestClient

from src.api import main


def evidence_item():
    return {
        "document_id": "ICMR_STW_Volume_1",
        "document_title": "ICMR Standard Treatment Workflow",
        "filename": "ICMR_STW_Volume_1.pdf",
        "page": 1,
        "text": "The guideline describes clinical evaluation and follow-up.",
        "specialty": "Cardiology",
        "source_url": "https://stw.icmr.org.in/Pdfs/Vol1.pdf",
    }


class FakeStore:
    def connected_database(self):
        return "773dd1c1"

    def verification_counts(self):
        return {"database": "773dd1c1", "total_unique_nodes": 16095}


def test_ask_endpoint_returns_evidence_only_when_openai_key_missing(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(
        main,
        "get_retriever",
        lambda: SimpleNamespace(search=lambda question: {
            "evidence": [evidence_item()],
            "matched_guideline": {"name": "ICMR Standard Treatment Workflow"},
            "matched_workflows": [],
            "graph_context": {
                "clinical_entities": [],
                "relationships": [],
                "paths": [{"from": {"name": "Workflow"}, "to": {"name": "Disease"}, "relationships": []}],
            },
            "question_analysis": {},
        }),
    )

    response = TestClient(main.app).post("/ask", json={"question": "What does the guideline say?"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["generation_status"] == "unavailable"
    assert payload["citations"][0]["page"] == 1
    assert payload["citations"][0]["specialty"] == "Cardiology"
    assert payload["graph_context"]["paths"]


def test_retriever_factory_reuses_the_cached_instance(monkeypatch):
    class Retriever:
        def __init__(self, store):
            self.store = store

    main.get_retriever.cache_clear()
    monkeypatch.setattr(main, "get_store", lambda: FakeStore())
    monkeypatch.setattr(main, "HybridRetriever", Retriever)
    try:
        first = main.get_retriever()
        second = main.get_retriever()
    finally:
        main.get_retriever.cache_clear()

    assert first is second


def test_health_reports_actual_storage_backend(monkeypatch):
    monkeypatch.setattr(main, "get_store", lambda: FakeStore())
    response = TestClient(main.app).get("/health")
    explorer_response = TestClient(main.app).get("/explorer")

    assert response.json() == {
        "status": "ok",
        "database": "773dd1c1",
        "backend": "neo4j",
    }
    assert explorer_response.status_code == 200
    assert "ICMR Clinical Knowledge Graph Explorer" in explorer_response.text


def test_dashboard_includes_the_official_pdf_count(monkeypatch):
    monkeypatch.setattr(main, "get_store", lambda: FakeStore())
    monkeypatch.setattr(main, "get_official_pdf_count", lambda: 122)

    response = TestClient(main.app).get("/dashboard")

    assert response.status_code == 200
    assert response.json()["official_pdf_count"] == 122


def test_ask_fails_explicitly_when_neo4j_is_unavailable(monkeypatch):
    def unavailable_store():
        raise RuntimeError("Neo4j connectivity verification failed.")

    monkeypatch.setattr(main, "get_store", unavailable_store)

    response = TestClient(main.app).post("/ask", json={"question": "heart failure"})

    assert response.status_code == 503
    assert "Live Neo4j retrieval is unavailable" in response.json()["detail"]
