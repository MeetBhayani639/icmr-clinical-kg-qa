import json
import os
from pathlib import Path
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.frontend.cloud_config import load_runtime_secrets

load_runtime_secrets()
load_dotenv(ROOT / ".env")

from neo4j.exceptions import Neo4jError

from src.graph.neo4j_store import Neo4jStore
from src.frontend.static_assets import explorer_embed_url, sync_static_directory
from src.qa.answer import generate_answer
from src.qa.openai_provider import OpenAIProvider
from src.retrieval.hybrid import HybridRetriever


API_URL = os.getenv("CLINICAL_API_URL", "").strip().rstrip("/")
EXPLORER_EMBED_URL = os.getenv("EXPLORER_EMBED_URL", "").strip()
DOCS_DIR = ROOT / "docs"
STATIC_EXPLORER_DIR = Path(__file__).resolve().parent / "static" / "explorer"

st.set_page_config(page_title="ICMR Clinical Q&A", layout="wide")
st.title("ICMR Knowledge Graph-Based Clinical Q&A")
st.caption("Official ICMR evidence retrieval with a live Neo4j knowledge graph")
st.info(
    "Do not enter patient names, contact details, record numbers, or dates of birth. "
    "Common identifiers are blocked before any external answer-generation request."
)


@st.cache_resource
def _api_client():
    return urllib.request.build_opener()


@st.cache_resource
def _sync_explorer_static_files() -> str:
    return str(sync_static_directory(DOCS_DIR, STATIC_EXPLORER_DIR))


@st.cache_data(show_spinner=False)
def _load_benchmarks() -> dict:
    report_path = DOCS_DIR / "data" / "benchmarks.json"
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not load the static benchmark report at {report_path}.") from exc
    if not isinstance(report, dict):
        raise RuntimeError("The static benchmark report must contain a JSON object.")
    return report


def _request_json(api_url: str, endpoint: str, payload: dict | None = None, timeout: int = 30):
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(
        f"{api_url}{endpoint}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if data is not None else "GET",
    )
    with _api_client().open(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


@st.cache_data(ttl=60, show_spinner=False)
def _dashboard(api_url: str):
    return _request_json(api_url, "/dashboard", timeout=8)


@st.cache_resource
def _direct_store() -> Neo4jStore:
    return Neo4jStore()


@st.cache_resource
def _direct_retriever() -> HybridRetriever:
    return HybridRetriever(_direct_store(), allow_model_download=True)


@st.cache_resource
def _answer_provider() -> OpenAIProvider:
    return OpenAIProvider()


@st.cache_data(show_spinner=False)
def _official_pdf_count() -> int:
    registry_path = ROOT / "data" / "registry" / "documents.json"
    try:
        documents = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("The processed official ICMR document registry is unavailable.") from exc
    return sum(
        item.get("status", item.get("processing_status")) == "processed"
        for item in documents
    )


@st.cache_data(ttl=300, show_spinner=False)
def _direct_dashboard() -> dict:
    counts = _direct_store().verification_counts()
    counts["official_pdf_count"] = _official_pdf_count()
    return counts


def _dashboard_data() -> dict:
    if API_URL:
        return _dashboard(API_URL)
    return _direct_dashboard()


def _answer_question(question: str) -> dict:
    if API_URL:
        return _request_json(API_URL, "/ask", {"question": question})
    retrieval = _direct_retriever().search(question)
    return generate_answer(question, retrieval, provider=_answer_provider())


def _show_graph_evidence(result: dict):
    graph_context = result.get("graph_context") or {}
    guideline = result.get("matched_guideline")
    workflows = result.get("matched_workflows") or []
    entities = graph_context.get("clinical_entities") or []
    relationships = graph_context.get("relationships") or []
    paths = graph_context.get("paths") or []

    with st.expander("Knowledge Graph Evidence", expanded=False):
        if guideline:
            st.markdown("**Matched ICMR guideline**")
            st.write(guideline.get("document_title") or guideline.get("name") or "Unknown")
            if guideline.get("specialty"):
                st.caption(f"Specialty: {guideline['specialty']}")
        if workflows:
            st.markdown("**Matched workflow(s)**")
            for workflow in workflows:
                st.write(workflow.get("name") or workflow.get("document_title") or "Unknown")

        wanted_labels = {
            "Symptom", "DiagnosticTest", "Medication", "Treatment",
            "Contraindication", "RedFlag", "ReferralCriteria",
        }
        names_by_id = {}
        entities_by_label = {}
        for entity in entities:
            name = entity.get("name")
            labels = entity.get("labels") or []
            if name:
                names_by_id[entity.get("id")] = name
            for label in labels:
                if label in wanted_labels and name:
                    entities_by_label.setdefault(label, []).append(name)

        if entities_by_label:
            st.markdown("**Connected clinical entities**")
            for label, names in sorted(entities_by_label.items()):
                st.write(f"**{label}:** {', '.join(dict.fromkeys(names))}")
        else:
            st.caption("No connected clinical entities were returned for this retrieval.")

        if relationships:
            st.markdown("**Connected relationships**")
            for relationship in relationships[:50]:
                source = names_by_id.get(relationship.get("source_id"), relationship.get("source_id"))
                target = names_by_id.get(relationship.get("target_id"), relationship.get("target_id"))
                st.write(f"{source} —[{relationship.get('type', 'RELATED_TO')}]→ {target}")
        if paths:
            st.markdown("**Graph paths**")
            for path in paths[:20]:
                relation_types = " → ".join(
                    relationship.get("type", "RELATED_TO")
                    for relationship in path.get("relationships", [])
                )
                st.write(
                    f"{path.get('from', {}).get('name', 'Node')} "
                    f"—[{relation_types}]→ {path.get('to', {}).get('name', 'Node')}"
                )


def _show_citations(citations: list[dict]):
    with st.expander("Cited Source Passages", expanded=False):
        if not citations:
            st.info("No page-cited official source passages are available.")
            return
        for citation in citations:
            title = citation.get("title") or citation.get("filename") or "ICMR source"
            page = citation.get("page") if citation.get("page") is not None else "unknown"
            st.markdown(f"**{title} — p. {page}**")
            st.caption(f"Specialty: {citation.get('specialty') or 'Not specified'}")
            st.write(citation.get("text") or "")
            if citation.get("source_url"):
                st.markdown(f"[Official ICMR source]({citation['source_url']})")
            st.divider()


def _format_percent(value):
    return "—" if value is None else f"{value:.0%}"


def _render_benchmarks():
    try:
        report = _load_benchmarks()
    except RuntimeError as exc:
        st.error(str(exc))
        return

    graph = report.get("graph", {})
    corpus = report.get("corpus", {})
    retrieval = report.get("retrieval", {})
    live_qa = report.get("live_qa", {})
    tests = report.get("tests", {})

    kpis = [
        ("Nodes", f"{graph.get('total_unique_nodes', 0):,}", "Unique Neo4j nodes"),
        ("Edges", f"{graph.get('total_relationships', 0):,}", "Neo4j relationships"),
        (
            "Official PDFs / Pages",
            f"{corpus.get('total_official_pdfs', 0):,} / "
            f"{corpus.get('total_official_pdf_pages', 0):,}",
            "PDFs / pages",
        ),
        (
            "Missing provenance",
            f"{graph.get('nodes_missing_source_provenance', 0):,}",
            "Verified graph nodes",
        ),
        (
            "Recall@5 / Top-1",
            f"{_format_percent(retrieval.get('recall_at_5'))} / "
            f"{_format_percent(retrieval.get('top_1_guideline_selection_rate'))}",
            "Live retrieval evaluation",
        ),
        (
            "Out-of-scope abstention",
            _format_percent(retrieval.get("out_of_scope_abstention_rate")),
            "Unsupported questions",
        ),
        (
            "Live Q&A Passed",
            f"{live_qa.get('passed_count', 0)}/{live_qa.get('question_count', 0)}",
            "Verification checks passed",
        ),
        (
            "Tests",
            f"{tests.get('passed', 0)}/{tests.get('total', 0)}",
            "Verified baseline suite; added static-sync tests pass too",
        ),
    ]
    for start in range(0, len(kpis), 4):
        columns = st.columns(4)
        for column, (label, value, help_text) in zip(columns, kpis[start:start + 4]):
            column.metric(label, value, help=help_text)

    progression = report.get("retrieval_progression", [])
    progression_frame = pd.DataFrame(
        {"Recall@5": [item.get("recall_at_5", 0) for item in progression]},
        index=[item.get("stage", "Unknown") for item in progression],
    )
    categories = retrieval.get("categories", {})
    category_names = ("standard", "synonym", "typo", "out_of_scope")
    category_rows = [
        {
            "Category": category.replace("_", " ").title(),
            "Count": categories.get(category, {}).get("count", 0),
            "Recall@5": _format_percent(categories.get(category, {}).get("recall_at_5")),
            "Top-1": _format_percent(categories.get(category, {}).get("top1")),
            "MRR": _format_percent(categories.get(category, {}).get("mrr")),
            "Abstention": _format_percent(categories.get(category, {}).get("abstention_rate")),
        }
        for category in category_names
    ]
    left, right = st.columns(2)
    with left:
        st.subheader("Retrieval progression")
        st.bar_chart(progression_frame)
    with right:
        st.subheader("Category performance matrix")
        st.dataframe(pd.DataFrame(category_rows), hide_index=True, width="stretch")

    node_counts = graph.get("node_count_by_label", {})
    relationship_counts = graph.get("relationship_count_by_type", {})
    node_frame = pd.DataFrame.from_dict(node_counts, orient="index", columns=["Nodes"])
    node_frame.index.name = "Label"
    node_frame = node_frame.sort_values("Nodes", ascending=False)
    relationship_frame = pd.DataFrame.from_dict(
        relationship_counts,
        orient="index",
        columns=["Relationships"],
    )
    relationship_frame.index.name = "Relationship type"
    relationship_frame = relationship_frame.sort_values("Relationships", ascending=False)
    left, right = st.columns(2)
    with left:
        st.subheader(f"Node distribution by label ({len(node_counts)} labels)")
        st.bar_chart(node_frame)
        st.dataframe(node_frame, width="stretch")
    with right:
        st.subheader(
            f"Relationship distribution by type ({len(relationship_counts)} types)"
        )
        st.bar_chart(relationship_frame)
        st.dataframe(relationship_frame, width="stretch")

    retrieval_cases = retrieval.get("cases", [])
    retrieval_categories = ["All categories"] + sorted({
        item.get("category", "unknown") for item in retrieval_cases
    })
    search_col, category_col = st.columns([2, 1])
    with search_col:
        retrieval_query = st.text_input(
            "Search retrieval questions and guidelines",
            key="retrieval_case_search",
        ).strip().casefold()
    with category_col:
        retrieval_category = st.selectbox(
            "Filter retrieval category",
            retrieval_categories,
            key="retrieval_case_category",
        )
    filtered_retrieval = [
        item for item in retrieval_cases
        if (not retrieval_query or retrieval_query in json.dumps(item, ensure_ascii=False).casefold())
        and (retrieval_category == "All categories" or item.get("category") == retrieval_category)
    ]
    retrieval_rows = [
        {
            "Question": item.get("question", ""),
            "Category": item.get("category", "").replace("_", " ").title(),
            "Specialty": item.get("specialty") or "",
            "Expected guideline(s)": "; ".join(item.get("expected_titles", [])),
            "Retrieved document(s)": "; ".join(dict.fromkeys(item.get("retrieved_document_ids", []))),
            "Recall@5": "Yes" if item.get("hit_at_5") else "No",
            "First relevant rank": item.get("rank_of_first_relevant"),
            "Top-1": "—" if item.get("top1") is None else ("Yes" if item["top1"] else "No"),
            "Abstained": bool(item.get("abstained")),
        }
        for item in filtered_retrieval
    ]
    st.subheader(f"Retrieval evaluation cases ({len(filtered_retrieval)}/{len(retrieval_cases)})")
    if retrieval_rows:
        st.dataframe(pd.DataFrame(retrieval_rows), hide_index=True, width="stretch")
    else:
        st.info("No retrieval cases match those filters.")

    qa_cases = live_qa.get("cases", [])
    qa_scopes = ["All scopes"] + sorted({
        item.get("expected_scope", "unknown") for item in qa_cases
    })
    search_col, scope_col = st.columns([2, 1])
    with search_col:
        qa_query = st.text_input(
            "Search live Q&A questions, answers, and citations",
            key="qa_case_search",
        ).strip().casefold()
    with scope_col:
        qa_scope = st.selectbox("Filter Q&A scope", qa_scopes, key="qa_case_scope")
    filtered_qa = [
        item for item in qa_cases
        if (not qa_query or qa_query in json.dumps(item, ensure_ascii=False).casefold())
        and (qa_scope == "All scopes" or item.get("expected_scope") == qa_scope)
    ]
    qa_rows = [
        {
            "Question": item.get("question", ""),
            "Scope": item.get("expected_scope", "").replace("_", " ").title(),
            "Answer": item.get("answer", ""),
            "Matched guideline": item.get("matched_guideline") or "",
            "Matched workflows": "; ".join(item.get("matched_workflows", [])),
            "Graph entities": item.get("retrieved_graph_entity_count", 0),
            "Graph relationships": item.get("retrieved_graph_relationship_count", 0),
            "Citations": "; ".join(item.get("unique_citations", [])),
            "Latency (ms)": item.get("latency_ms"),
            "Abstained": bool(item.get("abstained")),
            "Passed": bool(item.get("passed")),
        }
        for item in filtered_qa
    ]
    st.subheader(f"Live Q&A verification answers ({len(filtered_qa)}/{len(qa_cases)})")
    if qa_rows:
        st.dataframe(pd.DataFrame(qa_rows), hide_index=True, width="stretch")
    else:
        st.info("No live Q&A cases match those filters.")


static_explorer_error = ""
if not EXPLORER_EMBED_URL:
    try:
        _sync_explorer_static_files()
    except OSError:
        static_explorer_error = "Local static files could not be copied."


try:
    dashboard_data = _dashboard_data()
except (
    Neo4jError,
    RuntimeError,
    urllib.error.URLError,
    TimeoutError,
    OSError,
    json.JSONDecodeError,
):
    dashboard_data = None
    if API_URL:
        dashboard_error = "FastAPI is unavailable. Check CLINICAL_API_URL and the API process."
    else:
        dashboard_error = "Neo4j is unavailable. Check the Streamlit secrets and database connection."
else:
    dashboard_error = ""

with st.sidebar:
    st.header("Live Neo4j status")
    if dashboard_data:
        st.success(f"Connected: {dashboard_data.get('database', 'Neo4j')}")
        st.metric("Unique nodes", dashboard_data.get("total_unique_nodes", 0))
        st.metric("Clinical entities", dashboard_data.get("clinical_entity_nodes", 0))
        st.metric("Structural and chunk nodes", dashboard_data.get("structural_and_chunk_nodes", 0))
        st.metric("Relationships", dashboard_data.get("total_relationships", 0))
        st.metric("Official ICMR PDFs", dashboard_data.get("official_pdf_count", 0))
        st.caption(
            f"Embedded nodes: {dashboard_data.get('embedded_nodes', 0)} | "
            f"Online retrieval indexes: {dashboard_data.get('online_retrieval_indexes', 0)}"
        )
    else:
        st.warning(f"{dashboard_error} The explorer and benchmark snapshot are still available.")

selected_view = st.radio(
    "Application view",
    [
    "Clinical Q&A",
    "3D / 2D Knowledge Graph",
    "Benchmarks & Performance Matrix",
    ],
    horizontal=True,
    label_visibility="collapsed",
)

if selected_view == "Clinical Q&A":
    question = st.text_area("Ask a clinical question", height=120)
    if st.button("Submit", type="primary"):
        if not question.strip():
            st.warning("Enter a clinical question.")
        else:
            try:
                result = _answer_question(question)
                st.subheader("Grounded answer")
                st.markdown(result.get("answer", "No answer was returned."))
                if result.get("generation_status") == "unavailable":
                    st.info("LLM generation is unavailable; retrieved citations remain available below.")
                st.warning(result.get(
                    "safety",
                    "This is guideline retrieval, not a diagnosis or patient-specific treatment instruction.",
                ))
                if result.get("model"):
                    st.caption(f"Answer provider: {result['model']}")
                _show_graph_evidence(result)
                _show_citations(result.get("citations") or [])
            except (
                Neo4jError,
                RuntimeError,
                urllib.error.URLError,
                TimeoutError,
                OSError,
                json.JSONDecodeError,
            ):
                if API_URL:
                    st.error("Could not reach the FastAPI Q&A service.")
                else:
                    st.error("Could not retrieve live Neo4j evidence. Check the database connection.")

elif selected_view == "3D / 2D Knowledge Graph":
    explorer_url = explorer_embed_url(
        EXPLORER_EMBED_URL,
        local_assets_ready=not static_explorer_error,
    )
    if static_explorer_error and not EXPLORER_EMBED_URL:
        st.caption("Using the hosted explorer because local static files could not be copied.")
    st.link_button(
        "Open Fullscreen Explorer",
        "https://meetbhayani639.github.io/icmr-clinical-kg-qa/",
    )
    st.iframe(explorer_url, height=820)
else:
    _render_benchmarks()
