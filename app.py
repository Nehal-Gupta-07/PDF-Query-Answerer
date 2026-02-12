import os
import shutil
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from backend import (
    answer_question,
    build_vectorstore,
    load_pdfs,
    require_api_key,
    save_uploads_to_dir,
    split_docs,
)

load_dotenv(override=False)

CHAT_MODEL = os.getenv("CHAT_MODEL")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
TOP_K = 3

st.set_page_config(page_title="PDF Query Answering Chatbot", layout="wide")
st.title("PDF Query Answering Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None

# Get API key
api_key = require_api_key()

if not api_key:
    st.warning("Set `GOOGLE_API_KEY` in your `.env` file to start.")

st.header("Upload PDFs")
uploaded = st.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

build_clicked = st.button("Build / Rebuild Index", type="primary", disabled=not uploaded)

if build_clicked:
    if not api_key:
        st.error("Missing GOOGLE_API_KEY. Add it to your `.env` file.")
    else:
        with st.status("Processing PDFs and building index...", expanded=True) as status:
            if st.session_state.vectorstore is not None:
                try:
                    del st.session_state.vectorstore
                except Exception:
                    pass
                st.session_state.vectorstore = None
                st.session_state.messages = []
            
            tmp_dir = Path(tempfile.mkdtemp(prefix="pdf_uploads_"))
            try:
                saved_paths = save_uploads_to_dir(uploaded, tmp_dir)
                st.write(f"Saved {len(saved_paths)} PDF(s).")

                docs, errors = load_pdfs(saved_paths)
                
                if errors:
                    for filename, error_msg in errors:
                        st.warning(f"Failed to load {filename}: {error_msg}")
                
                if not docs:
                    if errors:
                        error_details = "; ".join([f"{f}: {e}" for f, e in errors])
                        st.error(f"No PDFs could be loaded. Errors: {error_details}")
                    else:
                        st.error("No PDFs could be loaded. Please check that your PDFs are valid and not corrupted.")
                    status.update(label="Error: No PDFs loaded.", state="error", expanded=False)
                else:
                    st.write(f"Loaded {len(docs)} pages from {len(saved_paths) - len(errors)} PDF(s).")

                    splits = split_docs(docs, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
                    st.write(f"Split into {len(splits)} chunks.")

                    st.session_state.vectorstore = build_vectorstore(splits, embedding_model=EMBEDDING_MODEL)
                    status.update(label="Index ready.", state="complete", expanded=False)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

st.divider()

st.subheader("Chat")

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask a question about your PDFs...")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    if not st.session_state.vectorstore:
        with st.chat_message("assistant"):
            st.markdown("Upload PDFs and click **Build / Rebuild Index** first.")
    elif not api_key:
        with st.chat_message("assistant"):
            st.markdown("Missing `GOOGLE_API_KEY`. Add it to your `.env` file.")
    else:
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer, sources = answer_question(
                    llm_model=CHAT_MODEL,
                    vectorstore=st.session_state.vectorstore,
                    question=question,
                    chat_history=st.session_state.messages,
                    k=TOP_K,
                )
            st.markdown(answer)
            if sources:
                with st.expander("Sources (metadata)"):
                    st.write(sources)

        st.session_state.messages.append({"role": "assistant", "content": answer})
