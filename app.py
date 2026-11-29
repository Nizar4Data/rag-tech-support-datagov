import hashlib
import os
from typing import Any

import streamlit as st

from src.config import Settings, settings
from src.ingestion import get_chroma_collection, ingest_documents
from src.pipeline import AdaptiveRAGPipeline, PipelineResponse
from src.router import QueryRoute

st.set_page_config(
    page_title="Data.gov Adaptive RAG Support",
    page_icon="🏛️",
    layout="wide",
)


@st.cache_resource
def get_pipeline(_cfg: Settings, _key_fingerprint: str) -> AdaptiveRAGPipeline:
    """Initializes and caches the Adaptive RAG pipeline in Streamlit resource memory."""
    return AdaptiveRAGPipeline(cfg=_cfg)


def _get_indexed_chunk_count(cfg: Settings) -> int:
    """Reads the current number of indexed chunks in ChromaDB without requiring an API key."""
    try:
        collection = get_chroma_collection(
            chroma_dir=cfg.CHROMA_DIR,
            collection_name=cfg.CHROMA_COLLECTION,
            reset=False,
        )
        return int(collection.count())
    except Exception:
        return 0


def _response_to_trace(response: PipelineResponse) -> dict[str, Any]:
    """Serializes PipelineResponse traceability fields for session state persistence."""
    return {
        "route": response.route.value,
        "routing_reason": response.routing_reason,
        "latency_ms": response.latency_ms,
        "model_used": response.model_used,
        "abstained": response.abstained,
        "is_verified": response.is_verified,
        "ticket": response.ticket,
        "citations": response.citations,
        "sources": response.sources,
    }


def _render_trace_panel(trace: dict[str, Any]) -> None:
    """Renders the expandable Adaptive RAG traceability and citation panel."""
    with st.expander("Adaptive RAG Trace & Citations"):
        route_value = str(trace.get("route", QueryRoute.COMPLEX.value))
        latency_ms = float(trace.get("latency_ms", 0.0))
        model_used = str(trace.get("model_used", "none"))
        routing_reason = str(trace.get("routing_reason", ""))

        col1, col2, col3 = st.columns(3)
        col1.metric("Selected Route", route_value)
        col2.metric("End-to-End Latency", f"{latency_ms:.1f} ms")
        col3.metric("Generator Model", model_used)

        if routing_reason:
            st.caption(f"Router Rationale: {routing_reason}")

        abstained = bool(trace.get("abstained", False))
        is_verified = bool(trace.get("is_verified", False))
        ticket = trace.get("ticket")

        if abstained and isinstance(ticket, dict):
            ticket_id = ticket.get("ticket_id", "TKT-UNKNOWN")
            reason = ticket.get("reason", "Escalated by safety policy.")
            st.warning(f"Escalated Ticket: {ticket_id} | Reason: {reason}")
        elif is_verified and not abstained:
            st.success("Verified: Answer passed Self-RAG groundedness and citation checks.")
        else:
            st.error("Verification Failed: Answer could not be verified against context.")

        citations = trace.get("citations") or []
        if citations:
            st.markdown("**Inline Citations Detected:**")
            st.markdown(", ".join(f"`{cite}`" for cite in citations))

        sources = trace.get("sources") or []
        if sources:
            st.markdown("**Top-K Retained Context Chunks:**")
            table_rows = [
                {
                    "Source": src.get("source", "unknown"),
                    "Section": src.get("section", "Unknown Section"),
                    "Rerank Score": src.get("rerank_score", 0.0),
                    "Chunk ID": src.get("chunk_id", ""),
                }
                for src in sources
            ]
            st.dataframe(table_rows, use_container_width=True, hide_index=True)


def _trim_session_history(max_history_turns: int) -> None:
    """Enforces a strict upper bound on stored conversation messages in session state."""
    max_messages = 2 * max_history_turns
    if len(st.session_state.messages) > max_messages:
        st.session_state.messages = st.session_state.messages[-max_messages:]


def main() -> None:
    cfg = settings

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    # --- Sidebar: Security, Indexing Status, and Scientific Parameters ---
    with st.sidebar:
        st.header("Configuration & Security")

        env_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not env_api_key:
            entered_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Stored strictly in memory for the current process; never written to disk.",
            )
            if entered_key and entered_key.strip():
                os.environ["GEMINI_API_KEY"] = entered_key.strip()
                env_api_key = entered_key.strip()
                st.success("API key loaded into process memory.")
        else:
            st.success("GEMINI_API_KEY is active in environment.")

        st.divider()
        st.subheader("Knowledge Base Status")
        chunk_count = _get_indexed_chunk_count(cfg)
        st.metric("ChromaDB Indexed Chunks", chunk_count)
        bm25_ready = cfg.BM25_INDEX_PATH.exists()
        st.caption(f"BM25 Lexical Index: {'Ready' if bm25_ready else 'Not Built'}")

        if st.button("Re-index Knowledge Base", use_container_width=True):
            if not os.getenv("GEMINI_API_KEY", "").strip():
                st.error("Please provide GEMINI_API_KEY before re-indexing.")
            else:
                with st.spinner("Chunking Markdown and building Cosine + BM25 indexes..."):
                    indexed_chunks = ingest_documents(cfg=cfg, reset_index=True)
                    get_pipeline.clear()
                st.success(f"Re-indexed {len(indexed_chunks)} chunks successfully.")
                st.rerun()

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        st.subheader("Active Scientific Parameters")
        st.markdown(
            f"- **Vector Metric:** `hnsw:space: cosine`\n"
            f"- **Hybrid Fusion:** `RRF (k={cfg.RRF_K})`\n"
            f"- **Reranker Context Cap:** `Top-K = {cfg.TOP_K}`\n"
            f"- **CRAG Abstention Threshold:** `tau = {cfg.ABSTENTION_THRESHOLD}`\n"
            f"- **Max History Turns:** `{cfg.MAX_HISTORY_TURNS}`"
        )

    # --- Main Header & Quick Examples ---
    st.title("🏛️ Data.gov Adaptive RAG Support")
    st.markdown(
        "Tier-2 SaaS & Python technical support grounded exclusively in official "
        "Data.gov CKAN / DCAT-US 3.0 documentation, featuring complexity routing, "
        "Hybrid Cosine + BM25 retrieval (RRF), Cross-Encoder Top-K reranking, "
        "CRAG abstention, and Self-RAG verification."
    )

    st.markdown("**Quick Example Queries:**")
    ex_col1, ex_col2, ex_col3 = st.columns(3)
    if ex_col1.button("SIMPLE: package_show Metadata", use_container_width=True):
        st.session_state.pending_prompt = (
            "Which CKAN endpoint and HTTP method should I use to fetch DCAT-US 3.0 "
            "dataset metadata with package_show?"
        )
    if ex_col2.button("COMPLEX: Production Resilience", use_container_width=True):
        st.session_state.pending_prompt = (
            "How do I build a production Python client using requests.Session(), "
            "X-Api-Key, certifi.where(), timeout=10, and retry logic for HTTP 429 and 500?"
        )
    if ex_col3.button("OUT_OF_SCOPE: Kubernetes HPA", use_container_width=True):
        st.session_state.pending_prompt = (
            "How do I configure a Kubernetes HorizontalPodAutoscaler for PostgreSQL?"
        )

    st.divider()

    # --- Render Bounded Chat History ---
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant" and message.get("trace"):
                _render_trace_panel(message["trace"])

    # --- Handle User Input or Quick Example Trigger ---
    chat_input_prompt = st.chat_input("Ask a Data.gov CKAN API or Python SDK question...")
    active_prompt = chat_input_prompt or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if active_prompt:
        active_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not active_key:
            st.warning("Please enter your GEMINI_API_KEY in the sidebar to submit queries.")
            return

        max_history_messages = 2 * cfg.MAX_HISTORY_TURNS
        bounded_history = [
            {"role": str(m["role"]), "content": str(m["content"])}
            for m in st.session_state.messages[-max_history_messages:]
        ]

        st.session_state.messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        key_fingerprint = hashlib.sha256(active_key.encode("utf-8")).hexdigest()[:12]
        pipeline = get_pipeline(cfg, key_fingerprint)

        with st.chat_message("assistant"):
            with st.spinner("Running Adaptive RAG pipeline..."):
                response = pipeline.run(active_prompt, history=bounded_history)
            st.markdown(response.answer)
            trace = _response_to_trace(response)
            _render_trace_panel(trace)

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": response.answer,
                "trace": trace,
            }
        )
        _trim_session_history(cfg.MAX_HISTORY_TURNS)


if __name__ == "__main__":
    main()
