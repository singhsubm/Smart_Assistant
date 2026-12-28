"""Streamlit UI for an evidence-first local document research assistant."""

from __future__ import annotations

import hashlib

import streamlit as st

from qa_engine import answer_question, summarize_pages
from utils import extract_pages

st.set_page_config(
    page_title="Evidence-First Research Assistant",
    page_icon="📚",
    layout="wide",
)
st.title("📚 Evidence-First Research Assistant")
st.caption(
    "Local document extraction · retrieval · extractive QA · visible source passages"
)
st.warning(
    "Experimental research prototype. Model answers may be wrong or incomplete. "
    "Verify every claim against the cited document passage."
)

uploaded_file = st.file_uploader("Upload a PDF or TXT document", type=["pdf", "txt"])

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    file_marker = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state.get("document_marker") != file_marker:
        st.session_state["document_marker"] = file_marker
        st.session_state.pop("document_summary", None)
        st.session_state.pop("last_answer", None)

    try:
        pages = extract_pages(file_bytes, uploaded_file.name)
    except Exception as error:
        st.error(f"Could not read this document: {error}")
        st.stop()

    word_count = sum(len(text.split()) for _, text in pages)
    metric_columns = st.columns(2)
    metric_columns[0].metric("Pages with extractable text", len(pages))
    metric_columns[1].metric("Extracted words", word_count)

    if not pages:
        st.info(
            "No text could be extracted. Scanned PDFs need OCR, "
            "which this prototype does not implement."
        )
        st.stop()

    with st.expander("Inspect extracted text"):
        for page_number, text in pages:
            st.markdown(f"**Page {page_number}**")
            st.write(text[:5000] + ("…" if len(text) > 5000 else ""))

    if st.button("Generate document summary", type="primary"):
        with st.spinner("Loading local models and summarizing document chunks..."):
            try:
                st.session_state["document_summary"] = summarize_pages(pages)
            except Exception as error:
                st.error(f"Summarization failed: {error}")

    if st.session_state.get("document_summary"):
        st.subheader("Summary")
        st.write(st.session_state["document_summary"])

    st.subheader("Ask a question")
    question = st.text_input("Ask something answerable from the uploaded document")
    if st.button("Find evidence") and question.strip():
        with st.spinner("Retrieving relevant passages and checking candidate answers..."):
            try:
                st.session_state["last_answer"] = answer_question(pages, question)
            except Exception as error:
                st.error(f"Question answering failed: {error}")

    result = st.session_state.get("last_answer")
    if result:
        st.markdown("### Answer")
        if result["abstained"]:
            st.info(result["answer"])
        else:
            st.write(result["answer"])
        st.caption(
            "Model confidence score (uncalibrated): "
            f"{result['model_score']}"
        )
        st.markdown("### Evidence")
        if not result["sources"]:
            st.warning("No supporting source passage was retrieved.")
        for source in result["sources"]:
            st.markdown(f"**Page {source['page']}**")
            st.code(source["snippet"])
