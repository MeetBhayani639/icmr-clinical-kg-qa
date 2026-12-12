import os
import re
import math
import json
from pathlib import Path
from typing import Protocol

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


SYSTEM_INSTRUCTIONS = """You are an evidence-grounded clinical guideline assistant.
Use only the supplied official ICMR evidence excerpts and Knowledge Graph context.
Do not add information from general medical knowledge. Do not invent diagnoses,
medication doses, recommendations, or contraindications. Cite every clinical
claim with the exact source title and page in this format: [Document Title, p. X].
Use only titles and page numbers present in the supplied excerpts. If evidence is
empty, insufficient, or conflicting, explicitly abstain without guessing. Never
give patient-specific treatment instructions or imply that you replace a clinician.
Place a citation inline after every sentence or bullet containing a clinical claim;
do not place citations only in a separate references section or table column.
Keep the answer concise (at most 180 words), use short bullets instead of tables,
and prioritize the few key source-backed steps over exhaustive detail."""

MAX_QUESTION_LENGTH = 1000
MAX_EVIDENCE_ITEMS = 3
MAX_EVIDENCE_CHARS = 700
MAX_GRAPH_CONTEXT_CHARS = 6000
CITATION_PATTERN = re.compile(r"\[([^\]\n]+),\s*p\.\s*(\d+)\]")
ABSTENTION_PATTERN = re.compile(
    r"\b(?:insufficient evidence|does not provide|do not provide|cannot determine|"
    r"can't determine|unable to determine|no relevant evidence|not enough evidence)\b",
    re.IGNORECASE,
)

IDENTIFIER_PATTERNS = (
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE),
    re.compile(r"\b(?:\+?\d[\d ()-]{8,}\d)\b"),
    re.compile(r"\b\d{12}\b"),
    re.compile(r"\b(?:mrn|medical record(?: number)?|patient id)\s*[:#-]?\s*[A-Z0-9-]+\b", re.IGNORECASE),
    re.compile(r"(?i:\bpatient(?:'s)?\s+(?:name\s+is\s+)?)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b"),
    re.compile(r"\b(?:dob|date of birth|born on)\s*[:#-]?\s*\d{1,4}[/-]\d{1,2}[/-]\d{1,4}\b", re.IGNORECASE),
    re.compile(r"\b(?:mr|mrs|ms|miss|dr)\.?\s+[A-Z][a-z]+\b"),
)


class ProviderError(Exception):
    """Safe, user-facing explanation of why answer generation was unavailable."""


class ResponsesTextResponse(Protocol):
    output_text: str


class ResponsesClient(Protocol):
    class _Responses(Protocol):
        def create(self, **kwargs) -> ResponsesTextResponse: ...

    responses: _Responses


class ChatClient(Protocol):
    class _Chat(Protocol):
        class _Completions(Protocol):
            def create(self, **kwargs): ...

        completions: _Completions

    chat: _Chat


def _contains_identifier(text: str) -> bool:
    return any(pattern.search(text) for pattern in IDENTIFIER_PATTERNS)


def _format_evidence(evidence: list[dict]) -> str:
    excerpts = []
    for item in evidence[:MAX_EVIDENCE_ITEMS]:
        text = str(item.get("text", ""))[:MAX_EVIDENCE_CHARS]
        title = item.get("document_title") or item.get("filename") or "Unknown source"
        page = item.get("page") if item.get("page") is not None else "unknown"
        excerpts.append(
            f"[{title}, p. {page}]\n{text}"
        )
    return "\n\n".join(excerpts)


def _format_graph_context(
    graph_context: dict | None,
    matched_guideline: dict | None,
    matched_workflows: list[dict] | None,
) -> str:
    graph_context = graph_context or {}

    def compact_node(node: dict) -> dict:
        return {
            "name": node.get("name") or node.get("document_title"),
            "labels": node.get("labels", []),
            "specialty": node.get("specialty"),
            "document_id": node.get("document_id"),
        }

    payload = {
        "matched_guideline": compact_node(matched_guideline) if matched_guideline else None,
        "matched_workflows": [
            compact_node(node) for node in (matched_workflows or [])[:10]
        ],
        "clinical_entities": [
            compact_node(node) for node in graph_context.get("clinical_entities", [])[:30]
        ],
        "relationships": graph_context.get("relationships", [])[:50],
        "paths": graph_context.get("paths", [])[:20],
    }
    return json.dumps(payload, ensure_ascii=False)[:MAX_GRAPH_CONTEXT_CHARS]


def _citation_key(title: str, page: str | int) -> tuple[str, str]:
    return " ".join(title.casefold().split()), str(page)


def _validate_answer_citations(answer: str, evidence: list[dict]) -> None:
    citations = CITATION_PATTERN.findall(answer)
    if not citations:
        if ABSTENTION_PATTERN.search(answer):
            return
        raise ProviderError(
            "The answer service returned clinical text without an exact title and page citation."
        )
    allowed = {
        _citation_key(str(item.get("document_title") or ""), item.get("page"))
        for item in evidence
        if item.get("document_title") and item.get("page") is not None
    }
    if any(_citation_key(title, page) not in allowed for title, page in citations):
        raise ProviderError(
            "The answer service cited a title or page that was not present in the retrieved evidence."
        )


class OpenAIProvider:
    def __init__(self, client: ResponsesClient | ChatClient | None = None):
        self.client = client

    @property
    def provider_label(self) -> str:
        base_url = os.getenv("OPENAI_BASE_URL", "").strip().lower()
        if "groq" in base_url:
            return "Groq-compatible Chat Completions"
        if base_url:
            return "OpenAI-compatible Chat Completions"
        return "OpenAI Responses API"

    def generate(
        self,
        question: str,
        evidence: list[dict],
        graph_context: dict | None = None,
        matched_guideline: dict | None = None,
        matched_workflows: list[dict] | None = None,
    ) -> str:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise ProviderError("OPENAI_API_KEY is not configured in the local .env file.")
        if len(question) > MAX_QUESTION_LENGTH:
            raise ProviderError("The question is too long to send to the answer service.")
        if _contains_identifier(question):
            raise ProviderError(
                "The question appears to contain personal identifying information. "
                "Remove it before requesting an externally generated answer."
            )
        if not evidence:
            raise ProviderError("No supporting guideline evidence was retrieved.")

        try:
            from openai import (
                APIConnectionError,
                APIStatusError,
                APITimeoutError,
                AuthenticationError,
                OpenAI,
                OpenAIError,
                RateLimitError,
            )
        except ImportError as exc:
            raise ProviderError("Install the OpenAI SDK with `python -m pip install -r requirements.txt`.") from exc

        try:
            if self.client is None:
                timeout = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "20"))
                if not math.isfinite(timeout) or timeout <= 0:
                    raise ProviderError("OPENAI_TIMEOUT_SECONDS must be greater than zero.")
                client_options = {
                    "api_key": api_key,
                    "timeout": timeout,
                    "max_retries": 0,
                }
                base_url = os.getenv("OPENAI_BASE_URL", "").strip()
                if base_url:
                    client_options["base_url"] = base_url
                client = OpenAI(**client_options)
            else:
                client = self.client
            model = os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip()
            user_content = (
                f"Clinical question:\n{question}\n\n"
                f"Retrieved Knowledge Graph context:\n"
                f"{_format_graph_context(graph_context, matched_guideline, matched_workflows)}\n\n"
                f"Retrieved official guideline evidence:\n{_format_evidence(evidence)}"
            )
            if os.getenv("OPENAI_BASE_URL", "").strip():
                response = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": SYSTEM_INSTRUCTIONS},
                        {"role": "user", "content": user_content},
                    ],
                    max_tokens=2200,
                )
                choices = getattr(response, "choices", None)
                choice = choices[0] if choices else None
                message = getattr(choice, "message", None) if choice else None
                output = getattr(message, "content", None)
                if getattr(choice, "finish_reason", None) == "length":
                    raise ProviderError(
                        "The answer service reached its output limit before completing the response."
                    )
                if isinstance(output, list):
                    output = "".join(
                        part.get("text", "") if isinstance(part, dict)
                        else getattr(part, "text", "")
                        for part in output
                    )
            else:
                response = client.responses.create(
                    model=model,
                    instructions=SYSTEM_INSTRUCTIONS,
                    input=user_content,
                    max_output_tokens=500,
                    store=False,
                )
                output = getattr(response, "output_text", None)
        except AuthenticationError as exc:
            raise ProviderError("The configured answer provider rejected its credentials. Check local configuration.") from exc
        except RateLimitError as exc:
            raise ProviderError("The configured answer provider rate limit was reached. Try again later.") from exc
        except APITimeoutError as exc:
            raise ProviderError("The configured answer provider timed out. Try again later.") from exc
        except APIConnectionError as exc:
            raise ProviderError("The configured answer provider could not be reached. Check the network and try again.") from exc
        except APIStatusError as exc:
            raise ProviderError(
                f"The configured answer provider returned an API error (HTTP {exc.status_code})."
            ) from exc
        except OpenAIError as exc:
            raise ProviderError(
                "The configured answer provider request failed. Retrieved evidence is still available below."
            ) from exc
        except ValueError as exc:
            raise ProviderError("OPENAI_TIMEOUT_SECONDS must be a positive number.") from exc

        if not isinstance(output, str) or not output.strip():
            raise ProviderError("The answer service returned an empty or invalid response. Retrieved evidence is still available below.")
        output = output.strip()
        _validate_answer_citations(output, evidence)
        return output
