import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.graph.neo4j_store import Neo4jStore
from src.retrieval.embeddings import MODEL_NAME
from src.retrieval.hybrid import HybridRetriever


def _title_key(value: str) -> str:
    return " ".join(value.casefold().split())


def _verify_expected_documents(store: Neo4jStore, questions: list[dict]) -> None:
    expected_ids = sorted({
        document_id
        for item in questions
        for document_id in item["expected_document_ids"]
    })
    with store.driver.session(database=store.database) as session:
        rows = session.run(
            "MATCH (g:Guideline) "
            "RETURN g.document_id AS document_id, g.name AS title "
            "UNION ALL "
            "MATCH (chunk:ClinicalChunk) "
            "RETURN chunk.document_id AS document_id, "
            "chunk.guideline_title AS title"
        )
        indexed_titles = {}
        for row in rows:
            indexed_titles.setdefault(row["document_id"], set())
            if row["title"]:
                indexed_titles[row["document_id"]].add(row["title"])
    missing = [document_id for document_id in expected_ids if document_id not in indexed_titles]
    if missing:
        raise ValueError(f"Expected documents are not indexed in Neo4j: {missing}")
    title_mismatches = []
    for item in questions:
        for document_id, expected_title in zip(
            item["expected_document_ids"], item["expected_titles"]
        ):
            actual_titles = indexed_titles[document_id]
            if _title_key(expected_title) not in {_title_key(title) for title in actual_titles}:
                title_mismatches.append({
                    "document_id": document_id,
                    "expected_title": expected_title,
                    "indexed_titles": sorted(actual_titles),
                })
    if title_mismatches:
        raise ValueError(f"Evaluation labels do not match Neo4j Guideline nodes: {title_mismatches}")


def evaluate(questions: list[dict], retriever: HybridRetriever) -> dict:
    in_scope = [item for item in questions if item["expected_document_ids"]]
    out_of_scope = [item for item in questions if not item["expected_document_ids"]]
    if not in_scope or len(out_of_scope) < 3:
        raise ValueError("Evaluation requires in-scope cases and at least three abstention cases.")

    hits_at_5 = 0
    relevant_at_5 = 0
    correct_top_1 = 0
    reciprocal_ranks = []
    correct_abstentions = 0
    category_counts = Counter(item["category"] for item in questions)
    per_question = []

    for index, item in enumerate(questions, start=1):
        response = retriever.search(item["question"], limit=5)
        evidence = response["evidence"]
        expected = set(item["expected_document_ids"])
        relevant_ranks = [
            rank for rank, result in enumerate(evidence, start=1)
            if result["document_id"] in expected
        ]
        if expected:
            if relevant_ranks:
                hits_at_5 += 1
                reciprocal_ranks.append(1 / relevant_ranks[0])
            else:
                reciprocal_ranks.append(0)
            relevant_at_5 += len(relevant_ranks)
            if evidence and evidence[0]["document_id"] in expected:
                correct_top_1 += 1
        else:
            correct_abstentions += not bool(evidence)
        per_question.append({
            "question": item["question"],
            "category": item["category"],
            "expected_document_ids": item["expected_document_ids"],
            "retrieved_document_ids": [result["document_id"] for result in evidence],
            "hit_at_5": bool(relevant_ranks),
            "rank_of_first_relevant": relevant_ranks[0] if relevant_ranks else None,
            "abstained": not bool(evidence),
        })
        print(f"Evaluated {index}/{len(questions)} cases")

    return {
        "connected_database": retriever.store.connected_database(),
        "embedding_model": MODEL_NAME,
        "question_count": len(questions),
        "in_scope_question_count": len(in_scope),
        "out_of_scope_question_count": len(out_of_scope),
        "question_categories": dict(sorted(category_counts.items())),
        "recall_at_5": hits_at_5 / len(in_scope),
        "precision_at_5": relevant_at_5 / (5 * len(in_scope)),
        "mrr": sum(reciprocal_ranks) / len(in_scope),
        "top_1_guideline_selection_rate": correct_top_1 / len(in_scope),
        "out_of_scope_abstention_rate": correct_abstentions / len(out_of_scope),
        "correct_out_of_scope_abstentions": correct_abstentions,
        "method": (
            "A relevant result is a page-cited evidence passage from an expected official "
            "document ID. Recall@5, Precision@5, MRR, and Top-1 use in-scope questions; "
            "out-of-scope cases are evaluated separately by evidence abstention."
        ),
        "per_question": per_question,
    }


def main():
    questions = json.loads(
        (ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8")
    )
    if len(questions) < 50:
        raise ValueError(f"Expected at least 50 evaluation questions, found {len(questions)}.")
    for item in questions:
        if len(item["expected_document_ids"]) != len(item["expected_titles"]):
            raise ValueError("Each expected document ID must have a matching official title.")

    store = Neo4jStore()
    try:
        _verify_expected_documents(store, questions)
        report = evaluate(questions, HybridRetriever(store))
    finally:
        store.close()
    report_path = ROOT / "reports" / "evaluation.json"
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "per_question"}, indent=2))


if __name__ == "__main__":
    main()
