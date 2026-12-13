import numpy as np
import pytest

from src.retrieval.hybrid import (
    HybridRetriever,
    _is_fuzzy_typo,
    _matches_relevant_source,
    analyze_question,
)


WORKFLOW_ID = "workflow:heart-failure"
DISEASE_ID = "disease:heart-failure"
GUIDELINE_ID = "guideline:heart-failure"
CHUNK_ID = "clinicalchunk:heart-failure-page-2"


class FakeResult(list):
    pass


class FakeSession:
    def __init__(self):
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        return False

    def run(self, query, **parameters):
        if "n:Workflow OR n:Disease OR n:Guideline" in query:
            return FakeResult([
                {"id": WORKFLOW_ID, "labels": ["Workflow"], "name": "Heart failure"},
                {"id": DISEASE_ID, "labels": ["Disease"], "name": "Heart failure"},
                {"id": GUIDELINE_ID, "labels": ["Guideline"], "name": "Heart failure guideline"},
            ])
        if "MATCH (chunk:ClinicalChunk)" in query:
            return FakeResult([])
        if "db.index.fulltext.queryNodes" in query:
            return FakeResult([
                {"id": WORKFLOW_ID, "score": 4.0},
                {"id": CHUNK_ID, "score": 2.0},
            ])
        if "db.index.vector.queryNodes" in query:
            index_name = parameters["index_name"]
            if index_name == "clinical_chunk_vector":
                return FakeResult([{"id": CHUNK_ID, "score": 0.82}])
            if index_name == "workflow_vector":
                return FakeResult([{"id": WORKFLOW_ID, "score": 0.78}])
            return FakeResult([])
        if "UNWIND $seeds AS seed_row" in query:
            return FakeResult([{
                "seed_id": WORKFLOW_ID,
                "seed_labels": ["Workflow"],
                "seed_name": "Heart failure",
                "matched_id": DISEASE_ID,
                "matched_labels": ["Disease"],
                "matched_name": "Heart failure",
                "relationships": [{
                    "type": "MENTIONS",
                    "source_id": WORKFLOW_ID,
                    "target_id": DISEASE_ID,
                }],
                "supported_ids": [CHUNK_ID],
                "seed_score": 0.04,
            }])
        if "UNWIND $ids AS node_id" in query:
            records = {
                WORKFLOW_ID: {
                    "id": WORKFLOW_ID, "labels": ["Workflow"], "name": "Heart failure",
                    "document_id": "doc-heart-failure", "document_title": "Heart failure",
                    "page": 1, "text": "Heart failure", "specialty": "Cardiology",
                    "source_url": "https://example.test/heart-failure.pdf",
                    "filename": "heart-failure.pdf", "guideline_id": GUIDELINE_ID,
                    "linked_guideline_title": "Heart failure",
                },
                DISEASE_ID: {
                    "id": DISEASE_ID, "labels": ["Disease"], "name": "Heart failure",
                    "document_id": "doc-heart-failure", "document_title": "Heart failure",
                    "page": 1, "text": "Heart failure", "specialty": "Cardiology",
                    "source_url": "https://example.test/heart-failure.pdf",
                    "filename": "heart-failure.pdf", "guideline_id": GUIDELINE_ID,
                    "linked_guideline_title": "Heart failure",
                },
                GUIDELINE_ID: {
                    "id": GUIDELINE_ID, "labels": ["Guideline"], "name": "Heart failure",
                    "document_id": "doc-heart-failure", "document_title": "Heart failure",
                    "page": 1, "text": "Heart failure", "specialty": "Cardiology",
                    "source_url": "https://example.test/heart-failure.pdf",
                    "filename": "heart-failure.pdf", "guideline_id": GUIDELINE_ID,
                    "linked_guideline_title": "Heart failure",
                },
                CHUNK_ID: {
                    "id": CHUNK_ID, "labels": ["ClinicalChunk"],
                    "name": "Heart failure management and monitoring",
                    "document_id": "doc-heart-failure", "document_title": "Heart failure",
                    "page": 2,
                    "text": "Heart failure management includes clinical assessment and follow-up. " * 2,
                    "specialty": "Cardiology",
                    "source_url": "https://example.test/heart-failure.pdf",
                    "filename": "heart-failure.pdf", "guideline_id": GUIDELINE_ID,
                    "linked_guideline_title": "Heart failure",
                },
            }
            return FakeResult([
                records[node_id] for node_id in parameters["ids"] if node_id in records
            ])
        raise AssertionError(f"Unexpected Neo4j query: {query}")


class FakeDriver:
    def __init__(self):
        self.session_instance = FakeSession()

    def session(self, database=None):
        assert database == "neo4j"
        return self.session_instance


class FakeStore:
    database = "neo4j"

    def __init__(self):
        self.driver = FakeDriver()

    def connected_database(self):
        return "neo4j"


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 384), dtype=np.float32)


def test_question_analysis_extracts_population_and_clinical_intent():
    analysis = analyze_question("How should a pregnant child be evaluated for heart disease?")

    assert "pregnancy" in analysis["population_qualifiers"]
    assert "pediatric" in analysis["population_qualifiers"]
    assert "diagnosis" in analysis["clinical_intents"]
    assert "heart disease" in analysis["entity_terms"]


def test_question_analysis_keeps_synonym_phrases_out_of_topic_tokens():
    analysis = analyze_question("How should a heart attack be managed?")

    assert "myocardial infarction" in analysis["synonym_expansions"]
    assert "myocardial" not in analysis["topic_terms"]
    assert "heart attack" in analysis["search_terms"]


def test_fuzzy_matching_does_not_treat_plural_forms_as_typos():
    assert _is_fuzzy_typo("cancer", "cancers") is False
    assert _is_fuzzy_typo("diabtes", "diabetes") is True


def test_evidence_source_matching_rejects_unrelated_mentions_outside_stw_volumes():
    chunk = {
        "document_id": "ICMR_Guideline_hospital_infection_control",
        "document_title": "Hospital Infection Control",
        "text": "Neuro-infections are discussed in a reference.",
    }

    assert _matches_relevant_source(
        chunk, {"ICMR_STW_neuro-infections"}, ["Neuro-infections"]
    ) is False


def test_live_hybrid_retrieval_returns_graph_path_and_page_citation():
    retriever = HybridRetriever(FakeStore(), model=FakeModel())

    response = retriever.search("heart failure treatment", limit=5)

    assert response["evidence"][0]["id"] == CHUNK_ID
    assert response["evidence"][0]["page"] == 2
    assert response["evidence"][0]["source_url"].endswith("heart-failure.pdf")
    assert response["matched_guideline"]["document_id"] == "doc-heart-failure"
    assert response["matched_workflows"][0]["name"] == "Heart failure"
    assert response["graph_context"]["paths"][0]["relationships"][0]["type"] == "MENTIONS"
    assert response["graph_context"]["clinical_entities"][0]["name"] == "Heart failure"


def test_hybrid_abstains_when_no_clinical_root_matches():
    response = HybridRetriever(FakeStore(), model=FakeModel()).search(
        "intergalactic dragon disease"
    )

    assert response["abstained"] is True
    assert response["evidence"] == []


def test_hybrid_abstains_for_nonhuman_population():
    response = HybridRetriever(FakeStore(), model=FakeModel()).search(
        "What is the feline kidney failure workflow?"
    )

    assert response["abstained"] is True
    assert response["evidence"] == []


def test_model_download_is_opt_in_and_lazy(monkeypatch):
    calls = []

    def load_model(*, allow_download):
        calls.append(allow_download)
        return FakeModel()

    monkeypatch.setattr("src.retrieval.hybrid.load_sentence_transformer", load_model)
    retriever = HybridRetriever(FakeStore(), allow_model_download=True)

    assert calls == []
    assert len(retriever._query_vector("heart failure")) == 384
    assert calls == [True]


def test_hybrid_retriever_rejects_sqlite_backend():
    with pytest.raises(TypeError, match="live Neo4jStore"):
        HybridRetriever(object())

