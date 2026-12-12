import json

from src.ingestion.registry import register_documents


def test_registration_preserves_existing_official_source_metadata(tmp_path):
    raw_dir = tmp_path / "raw"
    registry_dir = tmp_path / "registry"
    raw_dir.mkdir()
    registry_dir.mkdir()
    pdf_path = raw_dir / "icmr-guideline.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 test")
    (registry_dir / "documents.json").write_text(json.dumps([{
        "document_id": "guideline-1",
        "title": "Official ICMR guideline",
        "publisher": "ICMR",
        "specialty": "Cardiology",
        "publication_year": 2022,
        "version": "2022",
        "source_url": "https://www.icmr.gov.in/official.pdf",
        "filename": pdf_path.name,
        "page_count": 12,
        "status": "processed",
    }]), encoding="utf-8")

    documents = register_documents(raw_dir, registry_dir)

    assert len(documents) == 1
    assert documents[0]["source_url"] == "https://www.icmr.gov.in/official.pdf"
    assert documents[0]["publication_year"] == 2022
    assert documents[0]["page_count"] == 12
    assert documents[0]["status"] == "processed"
