# ICMR Corpus and Neo4j Verification Report

## Verified corpus and extraction

- Processed 122 official ICMR PDFs (4 original STW volumes, 66 additional STW PDFs, and 52 guidelines), totaling 3,277 pages.
- Extracted page text and tables locally with PyMuPDF. Eighty-six low-text pages are marked `ocr_required`; OCR was not run because Tesseract and pytesseract are unavailable.
- Bulk entity and relationship extraction is deterministic and local in Python; no LLM API was called.
- Current extraction contains 16,095 globally deduplicated node candidates: 5,352 clinical entities and 10,743 structural/chunk nodes, with 48,078 relationship candidates. All candidates include source provenance.
- The candidate graph exceeds the 14,000-node target by 2,095 nodes.

## Live AuraDB verification

AuraDB connectivity was verified against database `773dd1c1`; no SQLite fallback was used. The live graph contains **16,095 unique nodes**, **48,102 relationships**, and **zero nodes or relationships missing source provenance**.

| Node label | Live count |
|---|---:|
| Organization | 2 |
| Specialty | 9 |
| Guideline | 121 |
| Workflow | 164 |
| Section | 784 |
| ClinicalChunk | 9,663 |
| Disease | 185 |
| ICD10Code | 128 |
| Symptom | 442 |
| ClinicalFinding | 561 |
| DiagnosticTest | 582 |
| Medication | 223 |
| Treatment | 801 |
| Recommendation | 528 |
| Contraindication | 350 |
| RedFlag | 546 |
| ReferralCriteria | 1,006 |

Clinical entities account for 5,352 nodes; structural and chunk nodes account for 10,743.

| Relationship type | Live count |
|---|---:|
| PUBLISHED_BY | 188 |
| BELONGS_TO_SPECIALTY | 130 |
| PART_OF_GUIDELINE | 233 |
| HAS_SECTION | 1,254 |
| HAS_CHUNK | 11,410 |
| MENTIONS | 12,717 |
| HAS_SYMPTOM | 1,148 |
| HAS_FINDING | 1,078 |
| DIAGNOSED_BY | 126 |
| REQUIRES_TEST | 1,185 |
| TREATED_WITH | 1,005 |
| HAS_RECOMMENDATION | 1,041 |
| CONTRAINDICATED_IN | 261 |
| HAS_RED_FLAG | 698 |
| REFER_IF | 1,000 |
| SUPPORTED_BY | 14,628 |

There are 24 additional live `HAS_CHUNK` relationships beyond the current extraction candidates. They have source provenance and connect current section/chunk nodes; they were retained rather than deleting edges that remain source-backed. Sixty obsolete or malformed nodes from earlier extraction output, and their incident relationships, were removed after confirming they were absent from the current candidates.

The machine-readable counts are in [verification.json](./verification.json).

## Final retrieval and runtime verification

- The processed corpus contains **122 official ICMR PDFs** totaling **3,277 pages**. Eighty-six low-text pages remain marked `ocr_required`; OCR was unavailable because Tesseract and pytesseract are not installed.
- Read-only live verification on AuraDB database `773dd1c1` confirmed **16,095 unique nodes** (5,352 clinical entities; 10,743 structural/chunk nodes), **48,102 relationships**, **zero nodes and relationships missing provenance**, **10,133 embedded nodes**, and **five online retrieval indexes**.
- The live 55-question hybrid retrieval evaluation measured **Recall@5 0.98**, **Precision@5 0.864**, **MRR 0.98**, **Top-1 guideline selection 0.98**, and **out-of-scope abstention 100% (5/5)**. One in-scope miss remains: microbiological tests for adult extrapulmonary tuberculosis. These document-level retrieval metrics do not establish clinical correctness, citation accuracy, or answer faithfulness.
- Live six-case Q&A verification passed **6/6**: all four in-scope questions received generated answers with citations validated against retrieved title/page pairs; canine parvovirus and smartphone repair both abstained with no evidence, citations, or LLM calls. The final per-question answers, matched roots, graph counts, citations, latency, and abstention statuses are in [qa_verification.json](./qa_verification.json). The configured Groq-compatible model was unavailable, so the user approved a process-only model override for verification; the local `.env` was not changed and must be updated to a model supported by the endpoint before normal answer generation.
- The Neo4j driver uses `NotificationMinimumSeverity.OFF` as its default notification threshold. The dashboard reads live graph statistics and the local processed-document registry. FastAPI caches a single Neo4j store and retriever; Streamlit reuses the API and caches its client and dashboard response.
- `python -m pytest -q`: **38 passed**. FastAPI `/health` and `/dashboard` returned the live database `773dd1c1` and verified graph counts. Streamlit returned HTTP 200. Both temporary servers were stopped after verification.
- Run the API with `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`; in another terminal set `$env:CLINICAL_API_URL = "http://127.0.0.1:8000"` and run `streamlit run src/frontend/app.py`. Run `python scripts/verify_qa.py` for the six-case live Q&A check and `python -m pytest -q` for the test suite.
