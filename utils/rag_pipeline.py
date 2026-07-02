"""
rag_pipeline.py
================
Core Retrieval Augmented Generation (RAG) orchestration.

Responsibilities
----------------
1. Build / load a FAISS vector store from chunked Document objects.
2. Persist the vector store to disk so it survives app restarts.
3. Run semantic similarity search against the vector store.
4. Feed retrieved chunks + chat history into an OpenAI chat model via a
   `ConversationalRetrievalChain`, producing a grounded answer plus the
   exact source chunks used (for citation display in the UI).

This module is intentionally UI-agnostic — `app.py` (Streamlit) is the
only consumer, but this class could equally be driven by a CLI, a REST
API, or a test suite.

Public API
----------
- RAGPipeline
    .build_vector_store(documents)
    .load_vector_store()
    .save_vector_store()
    .ask(question, chat_history) -> RAGResponse
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.prompts import PromptTemplate

from utils.embeddings import get_embedding_model

logger = logging.getLogger(__name__)

DEFAULT_CHAT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_TOP_K = 4
FAISS_INDEX_NAME = "index"

# -----------------------------------------------------------------------
# Prompt Engineering
# -----------------------------------------------------------------------
# This prompt is the heart of "grounded" answering: it instructs the LLM
# to rely strictly on retrieved context, avoid hallucination, and be
# explicit when the answer isn't contained in the documents.
QA_PROMPT_TEMPLATE = """You are GenAI Document Assistant, a precise and helpful AI assistant \
that answers questions strictly using the provided document context.

Guidelines:
- Answer ONLY using information found in the context below.
- If the answer is not present in the context, clearly say: \
"I couldn't find this information in the uploaded document(s)." Do not guess.
- Be concise, accurate, and well-structured (use bullet points where helpful).
- If relevant, mention which part of the document the information relates to.
- Do not fabricate facts, figures, or citations that are not in the context.

Context:
---------
{context}
---------

Chat History:
{chat_history}

Question: {question}

Answer:"""

QA_PROMPT = PromptTemplate(
    template=QA_PROMPT_TEMPLATE,
    input_variables=["context", "chat_history", "question"],
)


@dataclass
class RAGResponse:
    """Structured result returned from a single RAG query."""
    answer: str
    source_documents: List[Document] = field(default_factory=list)
    question: str = ""


class RAGPipeline:
    """
    Encapsulates the full RAG workflow: vector store lifecycle,
    retrieval, and LLM-based answer generation with conversational
    memory support.
    """

    def __init__(
        self,
        vector_store_dir: str = "vector_store",
        chat_model: str | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
    ) -> None:
        self.vector_store_dir = Path(vector_store_dir)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)

        self.chat_model_name = (
            chat_model or os.getenv("OPENAI_CHAT_MODEL") or DEFAULT_CHAT_MODEL
        )
        self.temperature = (
            temperature
            if temperature is not None
            else float(os.getenv("OPENAI_TEMPERATURE", DEFAULT_TEMPERATURE))
        )
        self.top_k = top_k or int(os.getenv("RETRIEVAL_TOP_K", DEFAULT_TOP_K))

        self.embedding_model = get_embedding_model()
        self.vector_store: FAISS | None = None
        self.chain: ConversationalRetrievalChain | None = None

        logger.info(
            "RAGPipeline initialized (chat_model=%s, temperature=%.2f, top_k=%d)",
            self.chat_model_name, self.temperature, self.top_k,
        )

    # ------------------------------------------------------------------
    # Vector store lifecycle
    # ------------------------------------------------------------------
    def build_vector_store(self, documents: List[Document]) -> None:
        """
        Build a fresh FAISS vector store from chunked documents,
        generating embeddings for each chunk. Overwrites any
        previously loaded in-memory vector store.
        """
        if not documents:
            raise ValueError("Cannot build a vector store from an empty document list.")

        logger.info("Generating embeddings for %d chunks...", len(documents))
        self.vector_store = FAISS.from_documents(documents, self.embedding_model)
        self._build_chain()
        logger.info("FAISS vector store built successfully.")

    def add_documents(self, documents: List[Document]) -> None:
        """
        Incrementally add new document chunks to an existing vector
        store (used for multi-PDF support: uploading additional files
        without rebuilding the whole index from scratch).
        """
        if self.vector_store is None:
            self.build_vector_store(documents)
            return

        logger.info("Adding %d new chunks to existing vector store...", len(documents))
        self.vector_store.add_documents(documents)
        self._build_chain()

    def save_vector_store(self) -> None:
        """Persist the FAISS index + metadata to disk for reuse across sessions."""
        if self.vector_store is None:
            raise RuntimeError("No vector store to save. Build one first.")
        self.vector_store.save_local(str(self.vector_store_dir), index_name=FAISS_INDEX_NAME)
        logger.info("Vector store saved to '%s'.", self.vector_store_dir)

    def load_vector_store(self) -> bool:
        """
        Attempt to load a previously persisted FAISS index from disk.

        Returns
        -------
        bool
            True if an existing index was found and loaded, False otherwise.
        """
        index_file = self.vector_store_dir / f"{FAISS_INDEX_NAME}.faiss"
        if not index_file.exists():
            logger.info("No existing vector store found at '%s'.", self.vector_store_dir)
            return False

        self.vector_store = FAISS.load_local(
            str(self.vector_store_dir),
            self.embedding_model,
            index_name=FAISS_INDEX_NAME,
            # Safe because we only ever load indexes this app itself created.
            allow_dangerous_deserialization=True,
        )
        self._build_chain()
        logger.info("Vector store loaded from '%s'.", self.vector_store_dir)
        return True

    def has_vector_store(self) -> bool:
        """Whether a vector store is currently loaded in memory."""
        return self.vector_store is not None

    # ------------------------------------------------------------------
    # Chain construction
    # ------------------------------------------------------------------
    def _build_chain(self) -> None:
        """
        Build (or rebuild) the ConversationalRetrievalChain on top of the
        current vector store. Rebuilding is cheap relative to embedding
        generation, so we simply call this after any vector store change.
        """
        if self.vector_store is None:
            raise RuntimeError("Vector store must exist before building the chain.")

        llm = ChatOpenAI(
            model=self.chat_model_name,
            temperature=self.temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )

        retriever = self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": self.top_k},
        )

        self.chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=retriever,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": QA_PROMPT},
            # We manage chat history explicitly (passed in per-call) rather
            # than via an internal memory object, so the UI stays in full
            # control of what "conversation so far" means.
        )

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        chat_history: List[Tuple[str, str]] | None = None,
    ) -> RAGResponse:
        """
        Run a single RAG query: retrieve relevant chunks, inject them as
        context, and generate a grounded answer.

        Parameters
        ----------
        question : str
            The user's natural-language question.
        chat_history : List[Tuple[str, str]], optional
            Prior turns as (human, ai) string pairs — enables
            conversational follow-up questions ("what about section 3?").

        Returns
        -------
        RAGResponse
            The generated answer plus the exact source chunks retrieved,
            for transparent citation in the UI.
        """
        if self.chain is None:
            raise RuntimeError(
                "No documents have been indexed yet. Upload and process a "
                "PDF before asking questions."
            )

        chat_history = chat_history or []

        result = self.chain.invoke({
            "question": question,
            "chat_history": chat_history,
        })

        return RAGResponse(
            answer=result["answer"],
            source_documents=result.get("source_documents", []),
            question=question,
        )

    def similarity_search(self, query: str, k: int | None = None) -> List[Document]:
        """
        Raw semantic similarity search against the vector store, useful
        for debugging retrieval quality independent of LLM generation.
        """
        if self.vector_store is None:
            raise RuntimeError("No vector store available. Index documents first.")
        return self.vector_store.similarity_search(query, k=k or self.top_k)
