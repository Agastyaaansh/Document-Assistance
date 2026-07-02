"""
app.py
======
GenAI Document Assistant — Streamlit front-end.

A production-style RAG (Retrieval Augmented Generation) application that
lets users upload one or more PDF documents, then ask natural-language
questions answered strictly from the content of those documents, with
full source-chunk attribution and chat history.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import logging
import os
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from utils.pdf_loader import load_multiple_pdfs
from utils.chunking import chunk_documents
from utils.rag_pipeline import RAGPipeline, RAGResponse

# -----------------------------------------------------------------------
# Bootstrap
# -----------------------------------------------------------------------
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("genai_document_assistant")

VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "vector_store")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

st.set_page_config(
    page_title="GenAI Document Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# -----------------------------------------------------------------------
# Session state initialization
# -----------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize all Streamlit session_state keys used across the app."""
    defaults = {
        "pipeline": None,           # RAGPipeline instance
        "chat_messages": [],        # List[dict]: {role, content, sources?}
        "chat_history_pairs": [],   # List[Tuple[str, str]] for LangChain memory
        "processed_files": [],      # Names of files already indexed
        "index_ready": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_pipeline() -> RAGPipeline:
    """Lazily create (or reuse) the RAGPipeline for this session."""
    if st.session_state.pipeline is None:
        st.session_state.pipeline = RAGPipeline(vector_store_dir=VECTOR_STORE_DIR)
        # Attempt to resume a previously persisted index (e.g. after app restart).
        if st.session_state.pipeline.load_vector_store():
            st.session_state.index_ready = True
    return st.session_state.pipeline


# -----------------------------------------------------------------------
# Sidebar: upload + processing + settings
# -----------------------------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        st.title("📄 GenAI Document Assistant")
        st.caption("Retrieval Augmented Generation over your own PDFs")

        st.divider()
        st.subheader("1️⃣ Upload Documents")

        uploaded_files = st.file_uploader(
            "Upload one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            help="Multiple PDFs will be merged into a single searchable index.",
        )

        process_clicked = st.button(
            "🚀 Process Documents", use_container_width=True, type="primary"
        )

        if process_clicked:
            if not uploaded_files:
                st.warning("Please upload at least one PDF file first.")
            elif not os.getenv("OPENAI_API_KEY"):
                st.error(
                    "OPENAI_API_KEY is not set. Add it to your `.env` file "
                    "(see `.env.example`) and restart the app."
                )
            else:
                process_documents(uploaded_files)

        st.divider()
        st.subheader("2️⃣ Indexed Documents")
        if st.session_state.processed_files:
            for fname in st.session_state.processed_files:
                st.markdown(f"- ✅ {fname}")
        else:
            st.caption("No documents indexed yet.")

        st.divider()
        st.subheader("⚙️ Settings")
        st.caption(f"Chat model: `{os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')}`")
        st.caption(f"Embedding model: `{os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')}`")
        st.caption(f"Chunk size / overlap: `{CHUNK_SIZE}` / `{CHUNK_OVERLAP}`")
        st.caption(f"Retrieval top-k: `{os.getenv('RETRIEVAL_TOP_K', 4)}`")

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("🗑️ Clear Chat", use_container_width=True):
                st.session_state.chat_messages = []
                st.session_state.chat_history_pairs = []
                st.rerun()
        with col_b:
            if st.button("♻️ Reset Index", use_container_width=True):
                reset_index()
                st.rerun()


def process_documents(uploaded_files) -> None:
    """Full ingestion pipeline: extract -> chunk -> embed -> index -> persist."""
    pipeline = get_pipeline()

    with st.status("Processing documents...", expanded=True) as status:
        # Step 1: Extract text
        status.write("📖 Extracting text from PDFs...")
        files_payload = [(f, f.name) for f in uploaded_files]
        documents, load_results = load_multiple_pdfs(files_payload)

        for result in load_results:
            if result.success:
                status.write(f"  ✅ {result.source_name}: {result.num_pages} pages extracted")
            else:
                status.write(f"  ⚠️ {result.source_name}: {result.error}")

        if not documents:
            status.update(label="❌ No extractable text found.", state="error")
            st.error(
                "No text could be extracted from the uploaded file(s). "
                "They may be scanned images without OCR text."
            )
            return

        # Step 2: Chunk
        status.write(f"✂️ Splitting into chunks (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})...")
        chunks = chunk_documents(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        status.write(f"  ✅ Created {len(chunks)} chunks")

        # Step 3: Embed + Index
        status.write("🧠 Generating embeddings and building FAISS index...")
        if pipeline.has_vector_store():
            pipeline.add_documents(chunks)
        else:
            pipeline.build_vector_store(chunks)

        # Step 4: Persist
        status.write("💾 Saving vector store to disk...")
        pipeline.save_vector_store()

        # Track processed files
        new_names = [r.source_name for r in load_results if r.success]
        for name in new_names:
            if name not in st.session_state.processed_files:
                st.session_state.processed_files.append(name)

        st.session_state.index_ready = True
        status.update(label="✅ Documents processed and indexed!", state="complete")

    st.success(f"Indexed {len(new_names)} document(s) into {len(chunks)} chunks. Ask away! 👇")


def reset_index() -> None:
    """Clear the in-memory + on-disk vector store and chat state."""
    import shutil
    from pathlib import Path

    st.session_state.pipeline = None
    st.session_state.chat_messages = []
    st.session_state.chat_history_pairs = []
    st.session_state.processed_files = []
    st.session_state.index_ready = False

    vs_path = Path(VECTOR_STORE_DIR)
    if vs_path.exists():
        for f in vs_path.glob(f"index.*"):
            f.unlink(missing_ok=True)
    logger.info("Index and chat state reset.")


# -----------------------------------------------------------------------
# Main chat interface
# -----------------------------------------------------------------------
def render_chat() -> None:
    st.header("💬 Ask Questions About Your Documents")

    if not st.session_state.index_ready:
        st.info(
            "👈 Upload one or more PDF files in the sidebar and click "
            "**Process Documents** to get started."
        )
        render_example_questions(disabled=True)
        return

    render_example_questions(disabled=False)

    # Render existing chat history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])

    # Chat input
    user_question = st.chat_input("Ask a question about your uploaded documents...")
    if user_question:
        handle_user_question(user_question)


def render_example_questions(disabled: bool) -> None:
    with st.expander("💡 Example questions to try", expanded=False):
        examples = [
            "Summarize the main points of this document.",
            "What are the key findings or conclusions?",
            "Are there any dates, figures, or statistics mentioned?",
            "What recommendations does the document make?",
        ]
        cols = st.columns(2)
        for i, ex in enumerate(examples):
            with cols[i % 2]:
                if st.button(ex, disabled=disabled, key=f"example_{i}", use_container_width=True):
                    handle_user_question(ex)


def handle_user_question(question: str) -> None:
    """Process a user question end-to-end and render the response."""
    pipeline = get_pipeline()

    # Show user message immediately
    st.session_state.chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                response: RAGResponse = pipeline.ask(
                    question=question,
                    chat_history=st.session_state.chat_history_pairs,
                )
            except Exception as e:  # noqa: BLE001
                logger.exception("Error while answering question")
                st.error(f"Something went wrong generating the answer: {e}")
                return

        st.markdown(response.answer)
        render_sources(response.source_documents)

        # Persist to session state
        st.session_state.chat_history_pairs.append((question, response.answer))
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": response.answer,
            "sources": response.source_documents,
        })

        render_download_button(question, response.answer)


def render_sources(sources) -> None:
    """Render the retrieved source chunks used to answer a question."""
    if not sources:
        return
    with st.expander(f"📚 View {len(sources)} source chunk(s) used for this answer"):
        for i, doc in enumerate(sources, start=1):
            source_name = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            st.markdown(f"**Source {i}: `{source_name}` — page {page}**")
            st.text(doc.page_content[:800] + ("..." if len(doc.page_content) > 800 else ""))
            st.divider()


def render_download_button(question: str, answer: str) -> None:
    """Allow users to download the Q&A pair as a text file."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    content = f"GenAI Document Assistant — Q&A Export\nGenerated: {timestamp}\n\nQ: {question}\n\nA: {answer}\n"
    st.download_button(
        label="⬇️ Download this answer",
        data=content,
        file_name=f"answer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
        mime="text/plain",
    )


def render_full_chat_download() -> None:
    """Sidebar-level control to download the entire chat history."""
    if not st.session_state.chat_messages:
        return
    lines = ["GenAI Document Assistant — Full Chat History\n"]
    for msg in st.session_state.chat_messages:
        role = "You" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}\n")
    full_text = "\n".join(lines)

    with st.sidebar:
        st.download_button(
            "⬇️ Download Full Chat History",
            data=full_text,
            file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
            mime="text/plain",
            use_container_width=True,
        )


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------
def main() -> None:
    init_session_state()
    render_sidebar()
    render_full_chat_download()
    render_chat()


if __name__ == "__main__":
    main()
