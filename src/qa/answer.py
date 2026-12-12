from src.qa.openai_provider import OpenAIProvider, ProviderError


def generate_answer(question: str, retrieval: dict | list[dict], provider=None) -> dict:
    if isinstance(retrieval, dict):
        evidence = retrieval.get("evidence", [])
        graph_context = retrieval.get("graph_context", {})
        matched_guideline = retrieval.get("matched_guideline")
        matched_workflows = retrieval.get("matched_workflows", [])
        question_analysis = retrieval.get("question_analysis", {})
    else:
        evidence = retrieval
        graph_context = {}
        matched_guideline = None
        matched_workflows = []
        question_analysis = {}
    if not evidence:
        return {
            "answer": "No relevant official evidence was found in the imported ICMR corpus.",
            "citations": [],
            "model": "none",
            "generation_status": "abstained",
            "safety": "Evidence abstention applied.",
            "matched_guideline": matched_guideline,
            "matched_workflows": matched_workflows,
            "graph_context": graph_context,
            "question_analysis": question_analysis,
        }
    try:
        answer_provider = provider or OpenAIProvider()
        answer = answer_provider.generate(
            question,
            evidence,
            graph_context=graph_context,
            matched_guideline=matched_guideline,
            matched_workflows=matched_workflows,
        )
        model = getattr(answer_provider, "provider_label", "Configured LLM")
        generation_status = "generated"
    except ProviderError as exc:
        answer = (
            f"Evidence-only response: {exc} No clinical answer was generated. "
            "Review the cited guideline passages below."
        )
        model = "evidence-only fallback"
        generation_status = "unavailable"
    citations = [
        {
            "title": item.get("document_title", ""),
            "filename": item.get("filename", ""),
            "specialty": item.get("specialty"),
            "page": item.get("page"),
            "section": "Extracted page text",
            "text": item.get("text", ""),
            "source_url": item.get("source_url") or "",
            "score": item.get("score"),
        }
        for item in evidence
    ]
    return {
        "answer": answer,
        "citations": citations,
        "model": model,
        "generation_status": generation_status,
        "safety": "Evidence-grounded retrieval; not a diagnosis or patient-specific treatment instruction.",
        "matched_guideline": matched_guideline,
        "matched_workflows": matched_workflows,
        "graph_context": graph_context,
        "question_analysis": question_analysis,
    }
