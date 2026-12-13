# Implementation notes

These notes capture the current corpus, live graph, and retrieval checks. The JSON files beside this report contain the detailed counts and per-question results.

## Corpus and extraction

The registry has 122 processed official ICMR PDFs: four original STW volumes, 66 additional STW PDFs, and 52 guidelines, for 3,277 pages total. PyMuPDF extracted page text and tables. Eighty-six low-text pages are still marked `ocr_required`; Tesseract and pytesseract were not installed when extraction ran.

Entity extraction is deterministic and local. It produced 16,095 deduplicated node candidates (5,352 clinical entities and 10,743 structural or chunk nodes) and 48,078 relationship candidates. No LLM API was used for bulk extraction.

## Live AuraDB

Connectivity was verified against database `773dd1c1`. The live graph contains 16,095 unique nodes and 48,102 relationships. No nodes or relationships are missing required source provenance. There are 10,133 embedded nodes and five online retrieval indexes.

The detailed label and relationship-type counts are in [verification.json](./verification.json). The live graph has 24 more `HAS_CHUNK` relationships than the current extraction candidates. They remain because they are source-backed and connect current section/chunk nodes. Sixty obsolete or malformed nodes from earlier output, along with incident relationships, were removed after comparison with the current candidates.

## Retrieval and answer checks

The live 55-question retrieval run measured Recall@5 **0.98**, Precision@5 **0.864**, MRR **0.98**, and Top-1 guideline selection **0.98**. All five out-of-scope questions abstained. One in-scope miss remains: microbiological tests for adult extrapulmonary tuberculosis. The detailed cases are in [evaluation.json](./evaluation.json).

The recorded Q&A run passed all six checks. Four in-scope questions returned page-cited answers; canine parvovirus and smartphone repair were answered with abstentions and no LLM calls. The run used a process-only model override because the configured Groq-compatible model was unavailable; `.env` was not changed. Confirm the local endpoint and model setting before expecting normal answer generation. Per-question results are in [qa_verification.json](./qa_verification.json).

These evaluation numbers are retrieval and integration checks only. They do not establish clinical correctness, citation accuracy, or that a generated answer is faithful to every retrieved passage.

## Running and tests

For local use, start FastAPI with `python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000`, then run `streamlit run src/frontend/app.py` in another terminal with `CLINICAL_API_URL` set to that address. The graph explorer and benchmark view use the static `docs/` snapshot; live Q&A and graph status require the API and AuraDB.

The latest `python -m pytest -q` run passed **44 tests**. FastAPI's `/health` and `/dashboard` endpoints were checked against the live database during the recorded verification. See the [README](../README.md) for setup and the corpus/indexing commands.
