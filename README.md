# ICMR Clinical Knowledge Graph Q&A

Evidence-grounded retrieval over the live ICMR Neo4j AuraDB graph. Retrieval embeddings and question vectors use the local `sentence-transformers/all-MiniLM-L6-v2` model; the API does not fall back to SQLite when Neo4j is unavailable. Answer generation supports OpenAI Responses API by default and OpenAI-compatible Chat Completions endpoints such as Groq when `OPENAI_BASE_URL` is configured.

## Setup

```powershell
python -m pip install -r requirements.txt
# Configure Neo4j and LLM settings in a local .env (use config/openai.env.example as a placeholder template).
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In another PowerShell terminal:

```powershell
$env:CLINICAL_API_URL = "http://127.0.0.1:8000"
streamlit run src/frontend/app.py
```

The Streamlit app has three tabs: Clinical Q&A, 3D / 2D Knowledge Graph, and Benchmarks & Performance Matrix. The graph and benchmark tabs use the checked-in `docs/` snapshot; the graph assets are synced on Streamlit startup into the ignored `src/frontend/static/explorer/` directory and served by Streamlit itself. The explorer works without FastAPI; the Clinical Q&A tab still requires the FastAPI service.

### Static graph explorer

Open the [interactive 3D Graph & Benchmarks page](docs/index.html) from GitHub Pages after configuring Pages to publish the repository's `docs/` folder, or open it in the Streamlit Knowledge Graph tab. FastAPI also serves the standalone page at [http://127.0.0.1:8000/explorer](http://127.0.0.1:8000/explorer). The page loads a compact static snapshot from `docs/data/` and does not write to Neo4j. `graph_3d.json` uses deflate-compressed indexed arrays and is transparently decoded by the browser.

To refresh the snapshot from the currently configured live AuraDB graph, run:

```powershell
python scripts/export_web_viz.py
```

The exporter verifies the live database and exact graph counts before replacing the static JSON assets. It uses read-only Cypher queries and combines existing verification, retrieval evaluation, and live Q&A reports; it does not rerun extraction, ingestion, indexing, or retrieval evaluation.

FastAPI keeps one Neo4j driver and hybrid retriever per process; the local MiniLM model is cached once on CPU. Streamlit caches its API client and dashboard response and uses the FastAPI singleton rather than loading a second model or opening a second AuraDB driver. The configured answer provider receives only the question, retrieved graph context, and up to three short cited ICMR passages. Use an OpenAI API key with `OPENAI_BASE_URL` unset, or configure a compatible endpoint URL and supported model in `.env` (for example Groq). Retrieval stays local; answer generation requires the configured provider.

For the local, zero-cost ICMR corpus expansion and AuraDB graph ingestion, run:

```powershell
python scripts/expand_icmr_corpus.py --refresh-existing
python scripts/extract_entities.py
python scripts/ingest_neo4j.py
python scripts/verify_graph.py
```

Corpus expansion discovers PDF links from official ICMR listings, filters already-covered STWs and aggregate bundles, deduplicates downloads by title and SHA-256, and records source metadata and page counts in `data/registry/documents.json`. PyMuPDF extracts page text and table rows; local pytesseract OCR is attempted only for low-text pages when both pytesseract and the Tesseract executable are installed. Otherwise those pages remain marked as requiring OCR.

Entity extraction is deterministic and local in Python; it does not call OpenAI or another LLM API. It uses section-scoped bullets, table rows, local clinical vocabularies, and source-page provenance. Per-document results are resumable under `data/processed/entities/`. Neo4j ingestion and verification require a successful connection using `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD`; they do not fall back to SQLite.

For an already-ingested corpus, do not rerun corpus expansion or entity extraction to enable retrieval. `python scripts/index_neo4j.py` fills missing embeddings on `Workflow`, `Guideline`, `Disease`, and `ClinicalChunk` nodes and creates the vector/full-text indexes when explicitly requested. Run `python scripts/evaluate.py` for the live, 55-question hybrid retrieval evaluation, and `python scripts/verify_qa.py` for six live grounded-answer and abstention checks.

Do not submit patient-identifiable details. Common email, phone, Aadhaar-like number, MRN, date-of-birth, and titled-name patterns are blocked before an external request. The question, bounded graph context, and up to three short retrieved excerpts are sent to the configured LLM provider. The app does not intentionally send patient identifiers, but pattern checks cannot guarantee detection of every identifying detail.

The unsafe root `.env.example` was removed. Use the placeholder-only `config/openai.env.example` as a local template; keep real credentials only in the ignored `.env` file and rotate any credential that may have been exposed previously. Never copy credentials into chat or source files.

## Current verification

The processed official corpus contains 122 PDFs and 3,277 pages: 4 original STW volumes, 66 additional STW PDFs, and 52 official guidelines. Page text and tables were extracted locally. Eighty-six low-text pages are marked `ocr_required`; OCR was unavailable because Tesseract and pytesseract are not installed.

The deterministic Python extractor produced 16,095 deduplicated node candidates (5,352 clinical entities and 10,743 structural/chunk nodes) and 48,078 relationship candidates. AuraDB database `773dd1c1` currently has 16,095 unique nodes, 48,102 relationships, 10,133 embedded nodes, five online retrieval indexes, and zero nodes or relationships missing source provenance. The corpus registry contains 122 processed official ICMR PDFs totaling 3,277 pages. Bulk extraction did not call an LLM API, and graph ingestion does not fall back to SQLite. Detailed label counts are in [reports/verification.json](reports/verification.json).

The live 55-question evaluation was run against AuraDB database `773dd1c1` with local `all-MiniLM-L6-v2` embeddings: 50 in-scope questions and 5 out-of-scope abstention cases across standard topics, synonyms, and typos. Evaluation labels are checked against both `Guideline` and page-cited `ClinicalChunk` provenance; official STW volume documents are included when the matching page is sourced from a volume rather than a standalone workflow PDF. Measured Recall@5 is 0.98, Precision@5 is 0.864, MRR is 0.98, Top-1 guideline selection is 0.98, and out-of-scope abstention is 1.00 (5/5). One in-scope miss remains: adult extrapulmonary tuberculosis microbiological tests. Detailed per-question results are in [reports/evaluation.json](reports/evaluation.json).

The six-case live Q&A verification is recorded in [reports/qa_verification.json](reports/qa_verification.json): all six checks passed, with four in-scope answers generated and page-cited, and both out-of-scope questions abstaining without an LLM call. The configured Groq-compatible model was not available, so verification used a user-approved process-only model override; `.env` was not changed and its configured model must be updated locally before normal answer generation. `python -m pytest -q` passes **38 tests**.

These retrieval metrics measure document-level page-citation matching only; they do not establish clinical correctness, citation accuracy, or answer faithfulness.

## Safety

This is a guideline-retrieval assistant, not a diagnostic or treatment system. Answers are not patient-specific recommendations.
