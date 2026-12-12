from pathlib import Path

import pytest

from src.graph.local_store import LocalStore
from src.retrieval.hybrid import HybridRetriever


def tmp_store(tmp_path: Path):
    store = LocalStore(tmp_path / "test.sqlite")
    store.initialize()
    store.add_documents([{
        "document_id": "ICMR_STW_Volume_1",
        "title": "ICMR Standard Treatment Workflow",
        "publisher": "ICMR",
        "specialty": "Cardiology",
        "source_url": "https://stw.icmr.org.in/Pdfs/Vol1.pdf",
        "publication_date": None,
        "version": None,
        "filename": "ICMR_STW_Volume_1.pdf",
        "local_path": "data/raw/ICMR_STW_Volume_1.pdf",
        "checksum": "test",
        "processing_status": "processed",
        "authority": "Official ICMR Standard Treatment Workflow",
    }])
    store.add_chunks([{
        "id": "chunk-1",
        "document_id": "ICMR_STW_Volume_1",
        "document_title": "ICMR Standard Treatment Workflow",
        "filename": "ICMR_STW_Volume_1.pdf",
        "page": 12,
        "text": "Management of acute myocardial infarction includes aspirin and urgent referral.",
        "status": "extracted",
    }])
    return store


def test_hybrid_retrieval_rejects_local_store_fallback(tmp_path):
    store = tmp_store(tmp_path)
    with pytest.raises(TypeError, match="SQLite fallback is disabled"):
        HybridRetriever(store)
