from types import SimpleNamespace

import pytest

from src.qa.answer import generate_answer
from src.qa.openai_provider import OpenAIProvider, ProviderError


def evidence_item(index=1):
    return {
        "document_id": "ICMR_STW_Volume_1",
        "document_title": "ICMR Standard Treatment Workflow",
        "filename": "ICMR_STW_Volume_1.pdf",
        "page": index,
        "text": "The guideline describes clinical evaluation and follow-up.",
        "source_url": "https://stw.icmr.org.in/Pdfs/Vol1.pdf",
    }


class FakeResponses:
    def __init__(self, response):
        self.response = response
        self.arguments = None

    def create(self, **kwargs):
        self.arguments = kwargs
        return self.response


def test_openai_responses_api_uses_configured_model_and_limited_evidence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    responses = FakeResponses(SimpleNamespace(
        output_text="Evidence-based summary [ICMR Standard Treatment Workflow, p. 3]."
    ))
    provider = OpenAIProvider(client=SimpleNamespace(responses=responses))
    evidence = [evidence_item(i) for i in range(1, 6)]

    result = provider.generate("What does the guideline say?", evidence)

    assert result == "Evidence-based summary [ICMR Standard Treatment Workflow, p. 3]."
    assert responses.arguments["model"] == "test-model"
    assert responses.arguments["store"] is False
    assert "[ICMR Standard Treatment Workflow, p. 3]" in responses.arguments["input"]
    assert "[ICMR Standard Treatment Workflow, p. 4]" not in responses.arguments["input"]


def test_openai_compatible_endpoint_uses_chat_completions_and_graph_context(monkeypatch):
    class FakeCompletions:
        def __init__(self):
            self.arguments = None

        def create(self, **kwargs):
            self.arguments = kwargs
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content="Use the cited pathway [ICMR Standard Treatment Workflow, p. 1]."
            ))])

    completions = FakeCompletions()
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("OPENAI_MODEL", "test-groq-model")
    provider = OpenAIProvider(client=SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    ))
    result = provider.generate(
        "What does the guideline say?",
        [evidence_item()],
        graph_context={"clinical_entities": [{"name": "Finding"}]},
        matched_guideline={"name": "ICMR Standard Treatment Workflow"},
    )

    assert result.endswith("[ICMR Standard Treatment Workflow, p. 1].")
    assert completions.arguments["model"] == "test-groq-model"
    assert completions.arguments["max_tokens"] == 2200
    assert completions.arguments["messages"][0]["role"] == "system"
    assert "Finding" in completions.arguments["messages"][1]["content"]
    assert provider.provider_label == "Groq-compatible Chat Completions"


def test_chat_completion_rejects_citations_not_in_retrieved_evidence(monkeypatch):
    class FakeCompletions:
        def create(self, **kwargs):
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
                content="Take this action [Invented Guideline, p. 99]."
            ))])

    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
    provider = OpenAIProvider(client=SimpleNamespace(
        chat=SimpleNamespace(completions=FakeCompletions())
    ))

    with pytest.raises(ProviderError, match="not present in the retrieved evidence"):
        provider.generate("What does the guideline say?", [evidence_item()])


def test_missing_api_key_returns_explicit_evidence_only_answer(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = generate_answer("What does the guideline say?", [evidence_item()])

    assert result["generation_status"] == "unavailable"
    assert "OPENAI_API_KEY is not configured" in result["answer"]
    assert result["citations"][0]["source_url"].endswith("/Vol1.pdf")


def test_empty_retrieval_abstains_without_calling_provider():
    class UnexpectedProvider:
        def generate(self, *args, **kwargs):
            raise AssertionError("The provider must not be called for empty evidence.")

    result = generate_answer(
        "What does the guideline say?",
        {"evidence": [], "graph_context": {}},
        provider=UnexpectedProvider(),
    )

    assert result["generation_status"] == "abstained"
    assert result["citations"] == []


def test_identifier_blocks_external_request(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    responses = FakeResponses(SimpleNamespace(output_text="must not be returned"))
    provider = OpenAIProvider(client=SimpleNamespace(responses=responses))

    with pytest.raises(ProviderError, match="personal identifying information"):
        provider.generate("Question about patient John Smith", [evidence_item()])

    assert responses.arguments is None


def test_invalid_openai_response_is_not_treated_as_success(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    provider = OpenAIProvider(
        client=SimpleNamespace(responses=FakeResponses(SimpleNamespace(output_text=" ")))
    )

    with pytest.raises(ProviderError, match="empty or invalid response"):
        provider.generate("What does the guideline say?", [evidence_item()])


def test_openai_rate_limit_is_reported_without_answering(monkeypatch):
    import openai

    class FakeRateLimitError(Exception):
        pass

    class FailingResponses:
        def create(self, **kwargs):
            raise FakeRateLimitError()

    monkeypatch.setenv("OPENAI_API_KEY", "not-a-real-test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(openai, "RateLimitError", FakeRateLimitError)
    provider = OpenAIProvider(client=SimpleNamespace(responses=FailingResponses()))

    with pytest.raises(ProviderError, match="rate limit"):
        provider.generate("What does the guideline say?", [evidence_item()])
