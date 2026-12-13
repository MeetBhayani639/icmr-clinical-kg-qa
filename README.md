# ICMR Clinical Knowledge Graph Q&A

This project turns ICMR Standard Treatment Workflows and clinical guidelines into a page-cited knowledge graph. It combines local, rule-based extraction with Neo4j retrieval and a small Streamlit interface. I built it to explore whether a graph can make guideline evidence easier to find; it is a prototype, not a clinical decision system.

Bulk extraction runs locally in Python and does not call an LLM API. Live Q&A uses Neo4j AuraDB and sends the question plus a bounded amount of retrieved evidence to the configured answer provider. There is no automatic SQLite fallback.

## Setup

The commands below are for PowerShell. Create a virtual environment, install the project dependencies, then copy the example settings file and replace its placeholders:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item config\openai.env.example .env
```

The development requirements add the local FastAPI service, PDF tools, and test dependencies to the smaller app install. Set `NEO4J_URI`, `NEO4J_USERNAME`, and `NEO4J_PASSWORD` in `.env`. For generated answers, set `OPENAI_API_KEY`; OpenAI is used when `OPENAI_BASE_URL` is empty. A compatible endpoint such as Groq can be configured with `OPENAI_BASE_URL` and `OPENAI_MODEL`. Keep real credentials in `.env`, not in source control.

## Running

Start the API in one terminal:

```powershell
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Then start Streamlit in another:

```powershell
$env:CLINICAL_API_URL = "http://127.0.0.1:8000"
streamlit run src/frontend/app.py
```

Open [http://localhost:8501](http://localhost:8501). The app has Clinical Q&A, Knowledge Graph, and Benchmarks tabs. The graph tab and standalone [explorer page](docs/index.html) use the checked-in snapshot in `docs/data/`; neither writes to Neo4j. The snapshot can also be published with GitHub Pages from the `docs/` folder.

FastAPI is optional. If `CLINICAL_API_URL` is set, Streamlit uses that service; if it is unset, Streamlit connects to Neo4j and retrieves answers in-process. The graph and benchmark tabs use the static snapshot either way. Live Q&A needs Neo4j, and generated answers also need a working answer-provider configuration.

To run Streamlit without FastAPI locally, clear that variable before starting the app:

```powershell
Remove-Item Env:CLINICAL_API_URL -ErrorAction SilentlyContinue
streamlit run src/frontend/app.py
```

## Deploying on Streamlit Community Cloud

Create a Community Cloud app from this repository and set the app file to `src/frontend/app.py`. Choose Python 3.11 in Advanced settings. Cloud installs the runtime packages from `requirements.txt`; the Linux PyTorch entry points at the CPU wheel index.

Add these values under the app's **Settings → Secrets**, replacing the placeholders:

```toml
NEO4J_URI = "neo4j+s://your-aura-host"
NEO4J_USERNAME = "your-neo4j-user"
NEO4J_PASSWORD = "your-neo4j-password"
NEO4J_DATABASE = "neo4j"
OPENAI_API_KEY = "your-provider-key"
OPENAI_BASE_URL = ""
OPENAI_MODEL = "gpt-4o-mini"
EXPLORER_EMBED_URL = "https://meetbhayani639.github.io/icmr-clinical-kg-qa/?embed=1&view=graph"
```

Leave `CLINICAL_API_URL` out to let Streamlit connect to Neo4j and answer in-process. Set it only when you have a FastAPI service reachable from the Cloud app; the local two-process setup above still works. Without an answer-provider key, the app can still retrieve and show evidence, but it won't generate a free-form answer.

## Working with the corpus

The processed corpus and registry are under `data/`. The extraction pipeline is resumable; use these commands only when you intend to refresh or rebuild the graph:

```powershell
python scripts/expand_icmr_corpus.py --refresh-existing
python scripts/extract_entities.py
python scripts/ingest_neo4j.py
python scripts/verify_graph.py
```

Corpus discovery uses official ICMR pages. Extraction uses PyMuPDF and local Python rules over section headings, bullets, tables, and clinical terms. OCR is attempted only when the optional Tesseract tools are installed. Neo4j ingestion requires a working AuraDB connection and changes the live graph.

For an existing corpus, `python scripts/index_neo4j.py` fills missing embeddings and creates the retrieval indexes. This also writes to Neo4j, so it is not needed for ordinary app startup. `python scripts/evaluate.py` runs the live retrieval evaluation; `python scripts/verify_qa.py` runs the live answer and abstention checks. `python scripts/export_web_viz.py` refreshes the static graph and benchmark snapshot from live Neo4j and the local reports.

## Current status

The registry lists 122 processed official PDFs (3,277 pages). The live graph snapshot records 16,095 unique nodes and 48,102 relationships, with no missing source provenance. The latest recorded 55-question retrieval evaluation reports Recall@5 0.98, Precision@5 0.864, MRR 0.98, Top-1 guideline selection 0.98, and 5/5 out-of-scope abstentions. Six live Q&A checks passed in the recorded run. These figures are useful checks on retrieval and wiring, not evidence that answers are clinically correct.

The current extraction marks 86 low-text pages as `ocr_required`; OCR was not run because Tesseract and pytesseract were unavailable. The recorded Q&A verification used a process-only model override after the configured model was unavailable. Check `OPENAI_MODEL` and the endpoint in `.env` before relying on live generation. The latest local test run passed 44 tests; `requirements-dev.txt` has the test dependencies.

## Safety and limitations

This is guideline retrieval, not diagnosis or patient-specific treatment advice. Do not enter patient-identifiable details. Common name, phone, email, Aadhaar-like number, MRN, and date-of-birth patterns are blocked before an external answer-generation request, but pattern checks cannot catch every identifier. A question and selected evidence are sent to the configured provider for answer generation.

Retrieval metrics compare document-level citations against evaluation labels; they do not measure clinical correctness, citation accuracy, or answer faithfulness. Some scanned or low-text pages may have incomplete extraction until OCR is run. The graph and Q&A also depend on third-party Neo4j and model-provider availability.
