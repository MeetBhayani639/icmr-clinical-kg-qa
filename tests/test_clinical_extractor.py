from src.ingestion.clinical_extractor import ClinicalExtractor, EXTRACTION_METHOD


def test_extracts_layout_entities_and_source_grounded_relationships():
    page_text = """Standard Treatment Workflow (STW) for the Management of
ACUTE CORONARY SYNDROME
ICD-10-I21.3
SYMPTOMS
Chest pain
INVESTIGATIONS
ECG
TREATMENT
Administer aspirin 325 mg when indicated by the ICMR workflow.
CONTRAINDICATIONS
Do not use aspirin when active bleeding is present.
RED FLAGS
Hypotension with altered sensorium requires urgent evaluation.
REFERRAL CRITERIA
Refer to tertiary care if hypotension persists.
"""
    data = {
        "document": "ICMR_STW_Volume_1.pdf",
        "checksum": "source-checksum",
        "pages": [{
            "page": 12,
            "text": page_text,
            "document_id": "ICMR_STW_Volume_1",
        }],
        "chunks": [{
            "id": "ICMR_STW_Volume_1:p12:c1",
            "document_id": "ICMR_STW_Volume_1",
            "document_title": "ICMR STW Volume 1",
            "filename": "ICMR_STW_Volume_1.pdf",
            "page": 12,
            "text": page_text.replace("\n", " "),
            "status": "extracted",
        }],
    }

    extracted = ClinicalExtractor().extract_document(data)
    nodes = {node["id"]: node for node in extracted["nodes"]}
    relationships = extracted["relationships"]

    assert "workflow:acute-coronary-syndrome" in nodes
    assert "disease:acute-coronary-syndrome" in nodes
    assert "icd10code:i21-3" in nodes
    assert "symptom:chest-pain" in nodes
    assert "medication:aspirin" in nodes
    assert nodes["medication:aspirin"]["properties"]["dosage_mentions"] == ["325 mg"]
    assert any(node["label"] == "Recommendation" for node in nodes.values())
    assert all(
        node["source_provenance"]
        and all(source["page_number"] in {1, 12} for source in node["source_provenance"])
        and all(source["document_id"] == "ICMR_STW_Volume_1" for source in node["source_provenance"])
        and all(source["extraction_method"] == EXTRACTION_METHOD for source in node["source_provenance"])
        for node in nodes.values()
    )
    assert all(edge["source_provenance"]["page_number"] in {1, 12} for edge in relationships)
    assert all(edge["source_id"] in nodes and edge["target_id"] in nodes for edge in relationships)
    assert {"HAS_SYMPTOM", "REQUIRES_TEST", "TREATED_WITH", "HAS_RECOMMENDATION",
            "CONTRAINDICATED_IN", "HAS_RED_FLAG", "REFER_IF", "SUPPORTED_BY"}.issubset(
        {edge["type"] for edge in relationships}
    )


def test_workflow_heading_uses_following_condition_line():
    data = {
        "document": "ICMR_STW_Volume_3.pdf",
        "pages": [{
            "page": 1,
            "text": "Standard Treatment Workflow (STW)\nACNE AND ROSACEA\nICD-10-L70",
        }],
        "chunks": [],
    }

    extracted = ClinicalExtractor().extract_document(data)

    assert any(
        node["label"] == "Workflow" and node["name"] == "ACNE AND ROSACEA"
        for node in extracted["nodes"]
    )


def test_identical_source_chunks_share_canonical_node_id():
    base = {
        "pages": [{"page": 1, "text": "Standard Treatment Workflow\nASTHMA"}],
        "chunks": [{
            "id": "source-one:p1:c1",
            "page": 1,
            "text": "Asthma symptoms and diagnosis are documented in this official workflow.",
        }],
    }
    other = {
        **base,
        "document": "ICMR_STW_Volume_2.pdf",
        "pages": [{**base["pages"][0], "document_id": "ICMR_STW_Volume_2"}],
        "chunks": [{**base["chunks"][0], "id": "source-two:p1:c1"}],
    }
    first = ClinicalExtractor().extract_document({"document": "ICMR_STW_Volume_1.pdf", **base})
    second = ClinicalExtractor().extract_document(other)
    first_chunk = next(node for node in first["nodes"] if node["label"] == "ClinicalChunk")
    second_chunk = next(node for node in second["nodes"] if node["label"] == "ClinicalChunk")

    assert first_chunk["id"] == second_chunk["id"]


def test_common_spelling_and_drug_synonyms_share_canonical_entities():
    text = "Anaemia and anemia may be treated with acetaminophen or paracetamol."
    data = {
        "document": "ICMR_STW_Volume_1.pdf",
        "pages": [{"page": 1, "text": text}],
        "chunks": [{
            "id": "ICMR_STW_Volume_1:p1:c1",
            "page": 1,
            "text": text,
        }],
    }

    extracted = ClinicalExtractor().extract_document(data)
    labels = [node["id"] for node in extracted["nodes"]]

    assert labels.count("disease:anemia") == 1
    assert labels.count("medication:paracetamol") == 1


def test_extracts_section_scoped_bullets_and_table_rows_with_page_provenance():
    page_text = """Standard Treatment Workflow
ACUTE ILLNESS
SYMPTOMS
- Night sweats
- Loss of consciousness
INVESTIGATIONS
- Procalcitonin
TREATMENT
- Cefuroxime 500 mg twice daily
"""
    data = {
        "document": "ICMR_STW_Volume_1.pdf",
        "metadata": {
            "title": "Official guideline title",
            "source_url": "https://www.icmr.gov.in/example.pdf",
            "specialty": "Infectious Diseases",
            "publication_year": 2022,
            "version": "2022",
        },
        "pages": [{
            "page": 7,
            "text": page_text,
            "tables": [{
                "section_heading": "INVESTIGATIONS",
                "rows": [["Test", "When required"], ["Serum procalcitonin", "Suspected bacterial infection"]],
            }],
        }],
        "chunks": [{
            "id": "ICMR_STW_Volume_1:p7:c1",
            "page": 7,
            "text": page_text + " Test When required Serum procalcitonin Suspected bacterial infection",
        }],
    }

    extracted = ClinicalExtractor().extract_document(data)
    nodes = {node["id"]: node for node in extracted["nodes"]}

    assert "symptom:night-sweats" in nodes
    assert "symptom:loss-of-consciousness" in nodes
    assert "diagnostictest:procalcitonin" in nodes
    assert "diagnostictest:serum-procalcitonin" in nodes
    assert nodes["guideline:official-guideline-title"]["properties"]["source_url"] == (
        "https://www.icmr.gov.in/example.pdf"
    )
    assert all(
        node["source_provenance"]
        and all(source["page_number"] == 7 for source in node["source_provenance"])
        for node in nodes.values()
    )


def test_volume_metadata_does_not_override_source_citation_title():
    data = {
        "document": "ICMR_STW_Volume_1.pdf",
        "metadata": {"title": "ICMR Standard Treatment Workflow - ICMR_STW_Volume_1"},
        "pages": [{
            "page": 2,
            "text": "Suggested Citation: Standard Treatment Workflows of India, 2019 Edition, Vol. 1, New Delhi",
        }],
        "chunks": [],
    }

    extracted = ClinicalExtractor().extract_document(data)

    assert extracted["guideline_title"] == "Standard Treatment Workflows of India, 2019 Edition, Vol. 1"
