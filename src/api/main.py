from contextlib import asynccontextmanager
from functools import lru_cache
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from neo4j.exceptions import Neo4jError

from src.graph.neo4j_store import Neo4jStore
from src.retrieval.hybrid import HybridRetriever
from src.qa.answer import generate_answer

@lru_cache(maxsize=1)
def get_store() -> Neo4jStore:
    return Neo4jStore()


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    return HybridRetriever(get_store())


@lru_cache(maxsize=1)
def get_official_pdf_count() -> int:
    registry_path = Path(__file__).resolve().parents[2] / "data" / "registry" / "documents.json"
    try:
        documents = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("The processed official ICMR document registry is unavailable.") from exc
    return sum(
        item.get("status", item.get("processing_status")) == "processed"
        for item in documents
    )


def _service_unavailable(error: Exception) -> HTTPException:
    return HTTPException(status_code=503, detail=f"Live Neo4j retrieval is unavailable: {error}")


@asynccontextmanager
async def lifespan(_app):
    yield
    if get_store.cache_info().currsize:
        store = get_store()
        get_retriever.cache_clear()
        get_store.cache_clear()
        store.close()


app = FastAPI(title="ICMR Clinical Knowledge Graph Q&A", lifespan=lifespan)
DOCS_DIR = Path(__file__).resolve().parents[2] / "docs"


@app.get("/health")
def health():
    try:
        store = get_store()
        return {
            "status": "ok",
            "database": store.connected_database(),
            "backend": "neo4j",
        }
    except (RuntimeError, Neo4jError) as exc:
        raise _service_unavailable(exc) from exc


@app.get("/dashboard")
def dashboard():
    try:
        counts = get_store().verification_counts()
        counts["official_pdf_count"] = get_official_pdf_count()
        return counts
    except (RuntimeError, Neo4jError) as exc:
        raise _service_unavailable(exc) from exc


@app.post("/ask")
def ask(payload: dict):
    question = str(payload.get("question", "")).strip()
    if not question:
        return {
            "answer": "Please provide a clinical question.",
            "citations": [],
            "safety": "Input required.",
            "graph_context": {"clinical_entities": [], "relationships": [], "paths": []},
        }
    try:
        retrieval = get_retriever().search(question)
        return generate_answer(question, retrieval)
    except (RuntimeError, Neo4jError) as exc:
        raise _service_unavailable(exc) from exc


@app.get("/explorer", include_in_schema=False)
def explorer():
    return RedirectResponse("/explorer/", status_code=307)


app.mount("/explorer", StaticFiles(directory=DOCS_DIR, html=True), name="explorer-static")
