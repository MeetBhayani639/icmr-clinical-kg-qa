import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.graph.neo4j_store import Neo4jStore
from src.qa.answer import generate_answer
from src.qa.openai_provider import CITATION_PATTERN, OpenAIProvider
from src.retrieval.hybrid import HybridRetriever


QUESTIONS = (
    {
        "question": "What is the urgent management pathway for a patient with STEMI?",
        "in_scope": True,
    },
    {
        "question": "How should Type 2 diabetes mellitus be managed according to ICMR guidance?",
        "in_scope": True,
    },
    {
        "question": "What is the management of pediatric severe acute malnutrition?",
        "in_scope": True,
    },
    {
        "question": "What is the recommended management pathway for post partum haemorrhage (PPH)?",
        "in_scope": True,
    },
    {
        "question": "What is the recommended treatment for canine parvovirus?",
        "in_scope": False,
    },
    {
        "question": "How can I repair a cracked smartphone screen?",
        "in_scope": False,
    },
)
ABSTENTION_PATTERN = re.compile(
    r"\b(?:no relevant official evidence|insufficient evidence|does not provide|"
    r"cannot determine|can't determine|unable to determine|not enough evidence)\b",
    re.IGNORECASE,
)


def _citation_label(item: dict) -> str:
    title = item.get("title") or item.get("document_title") or ""
    page = item.get("page")
    return f"[{title}, p. {page}]" if title and page is not None else ""


def verify_question(question: dict, retriever: HybridRetriever, provider: OpenAIProvider) -> dict:
    started = time.perf_counter()
    retrieval = retriever.search(question["question"], limit=5)
    result = generate_answer(question["question"], retrieval, provider=provider)
    latency_ms = round((time.perf_counter() - started) * 1000, 2)

    answer_text = result["answer"]
    answer_citations = [
        {"title": title, "page": int(page), "exact": f"[{title}, p. {page}]"}
        for title, page in CITATION_PATTERN.findall(answer_text)
    ]
    retrieved_citations = [
        label for item in result.get("citations", [])
        if (label := _citation_label(item))
    ]
    graph_context = retrieval.get("graph_context") or {}
    evidence_present = bool(retrieval.get("evidence"))
    explicit_abstention = bool(ABSTENTION_PATTERN.search(answer_text))
    if question["in_scope"]:
        passed = (
            evidence_present
            and result.get("generation_status") == "generated"
            and bool(answer_citations)
        )
    else:
        passed = (
            not evidence_present
            and result.get("generation_status") == "abstained"
            and not answer_citations
            and explicit_abstention
        )

    guideline = result.get("matched_guideline") or {}
    return {
        "question": question["question"],
        "expected_scope": "in_scope" if question["in_scope"] else "out_of_scope",
        "answer": answer_text,
        "answer_provider": result.get("model"),
        "generation_status": result.get("generation_status"),
        "abstained": not evidence_present or explicit_abstention,
        "matched_guideline": guideline.get("document_title") or guideline.get("name"),
        "matched_workflows": [
            workflow.get("name") or workflow.get("document_title")
            for workflow in result.get("matched_workflows", [])
        ],
        "retrieved_graph_entity_count": len(graph_context.get("clinical_entities") or []),
        "retrieved_graph_relationship_count": len(graph_context.get("relationships") or []),
        "retrieved_graph_path_count": len(graph_context.get("paths") or []),
        "retrieved_citations": retrieved_citations,
        "answer_citations": answer_citations,
        "latency_ms": latency_ms,
        "passed": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live ICMR Neo4j-to-LLM Q&A checks.")
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Rerun only failed questions from the existing verification report.",
    )
    args = parser.parse_args()
    report_path = ROOT / "reports" / "qa_verification.json"
    previous_results = {}
    if args.retry_failed:
        if not report_path.exists():
            raise FileNotFoundError(
                "No existing reports/qa_verification.json is available to resume."
            )
        previous = json.loads(report_path.read_text(encoding="utf-8"))
        previous_results = {
            item["question"]: item for item in previous.get("questions", [])
        }

    store = Neo4jStore()
    provider = OpenAIProvider()
    try:
        retriever = HybridRetriever(store)
        results_by_question = dict(previous_results)
        for question in QUESTIONS:
            previous_result = previous_results.get(question["question"])
            if args.retry_failed and previous_result and previous_result.get("passed"):
                continue
            results_by_question[question["question"]] = verify_question(
                question, retriever, provider
            )
        database = store.connected_database()
    finally:
        store.close()

    results = [results_by_question[question["question"]] for question in QUESTIONS]
    report = {
        "database": database,
        "provider": provider.provider_label,
        "question_count": len(results),
        "in_scope_count": sum(question["in_scope"] for question in QUESTIONS),
        "out_of_scope_count": sum(not question["in_scope"] for question in QUESTIONS),
        "passed_count": sum(result["passed"] for result in results),
        "all_checks_passed": all(result["passed"] for result in results),
        "questions": results,
    }
    report_path.parent.mkdir(exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "questions"}, indent=2))
    if not report["all_checks_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
