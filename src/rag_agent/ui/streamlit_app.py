"""API-decoupled Streamlit Chat & Document Management UI."""

import os

import httpx
import streamlit as st

from rag_agent.ui.api_client import RagApiClient

st.set_page_config(page_title="Advanced RAG Agent", page_icon="📄", layout="centered")

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
client = RagApiClient(base_url=API_BASE_URL)

if "messages" not in st.session_state:
    st.session_state.messages = []

st.title("Advanced RAG AI Agent")
chat_tab, docs_tab = st.tabs(["Chat", "Documents"])

with docs_tab:
    st.subheader("Upload Document")
    uploaded = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "md", "txt", "csv"],
        accept_multiple_files=False,
    )
    if uploaded is not None and st.button("Ingest Document", type="primary"):
        try:
            res = client.upload_document(uploaded.name, uploaded.getvalue())
            st.success(f"Status: {res.get('status')} (doc_id: {res.get('doc_id')})")
        except httpx.HTTPError as exc:
            st.error(f"Upload failed: {exc}")

    st.divider()
    st.subheader("Indexed Documents")
    try:
        docs = client.list_documents()
    except httpx.HTTPError as exc:
        st.warning(f"Could not reach API at {API_BASE_URL}: {exc}")
        docs = []

    for doc in docs:
        col1, col2 = st.columns([4, 1])
        col1.write(
            f"**{doc.get('source') or doc['doc_id']}** — "
            f"{doc.get('chunk_count', 0)} chunks ({doc.get('status', 'ready')})"
        )
        if col2.button("Delete", key=f"del_{doc['doc_id']}"):
            try:
                client.delete_document(doc["doc_id"])
                st.rerun()
            except httpx.HTTPError as exc:
                st.error(f"Delete failed: {exc}")

with chat_tab:
    doc_options = {d.get("source") or d["doc_id"]: d["doc_id"] for d in docs}
    selected_labels = st.multiselect(
        "Filter by documents (optional)", options=list(doc_options.keys())
    )
    selected_ids = [doc_options[lbl] for lbl in selected_labels] or None
    top_k = st.slider("Top-K chunks", min_value=1, max_value=20, value=5)

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if routing := msg.get("routing"):
                st.caption(
                    f"Routed: {routing.get('provider')} / {routing.get('model')} "
                    f"({routing.get('tier')}: {routing.get('reason')})"
                )
            for cit in msg.get("citations", []):
                page = f"p.{cit['page_number']}" if cit.get("page_number") else ""
                with st.expander(f"Source: {cit['source']} {page}".strip()):
                    st.write(cit["text"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.messages[:-1]
        ]
        try:
            reply = client.chat(
                prompt, top_k=top_k, doc_ids=selected_ids, history=history
            )
            with st.chat_message("assistant"):
                st.markdown(reply["answer"])
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": reply["answer"],
                    "citations": reply["citations"],
                    "routing": reply.get("routing", {}),
                }
            )
        except (httpx.HTTPError, RuntimeError) as exc:
            st.error(f"Chat request failed: {exc}")
