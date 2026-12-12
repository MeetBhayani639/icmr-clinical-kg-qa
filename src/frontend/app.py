import json
import os
import urllib.error
import urllib.request

import streamlit as st


API_URL = os.getenv("CLINICAL_API_URL", "http://localhost:8000").rstrip("/")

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


try:
    dashboard_data = _dashboard(API_URL)
except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
    dashboard_data = None
    dashboard_error = str(exc)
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
        st.error(f"Live dashboard unavailable. Start FastAPI first. ({dashboard_error})")

tabs = st.tabs(["Clinical Q&A", "Knowledge Graph Dashboard", "Source Documents"])

with tabs[0]:
    question = st.text_area("Ask a clinical question", height=120)
    if st.button("Submit", type="primary"):
        if not question.strip():
            st.warning("Enter a clinical question.")
        else:
            try:
                result = _request_json(API_URL, "/ask", {"question": question})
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
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                st.error(f"Could not reach the FastAPI Q&A service: {exc}")

with tabs[1]:
    if dashboard_data:
        st.subheader(f"Neo4j database `{dashboard_data.get('database', 'unknown')}`")
        columns = st.columns(5)
        columns[0].metric("Unique nodes", dashboard_data.get("total_unique_nodes", 0))
        columns[1].metric("Clinical entities", dashboard_data.get("clinical_entity_nodes", 0))
        columns[2].metric("Structural/chunk nodes", dashboard_data.get("structural_and_chunk_nodes", 0))
        columns[3].metric("Relationships", dashboard_data.get("total_relationships", 0))
        columns[4].metric("Official PDFs", dashboard_data.get("official_pdf_count", 0))
        st.caption(
            f"Missing node provenance: {dashboard_data.get('nodes_missing_source_provenance', 'unknown')} | "
            f"Embedded nodes: {dashboard_data.get('embedded_nodes', 0)} | "
            f"Online indexes: {dashboard_data.get('online_retrieval_indexes', 0)}"
        )
        st.bar_chart(dashboard_data.get("node_count_by_label", {}))
    else:
        st.error(f"Dashboard unavailable. ({dashboard_error})")

with tabs[2]:
    if dashboard_data:
        st.metric("Registered processed official ICMR PDFs", dashboard_data.get("official_pdf_count", 0))
    st.info("The document registry is maintained in `data/registry/documents.json`.")
