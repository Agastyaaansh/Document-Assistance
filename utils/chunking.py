"""
chunking.py
===========
Splits extracted PDF documents into smaller, overlapping chunks that
are well-suited for embedding and semantic retrieval.

We use LangChain's `RecursiveCharacterTextSplitter`, which tries to
split on natural language boundaries first (paragraphs -> sentences ->
words -> characters), keeping chunks semantically coherent rather than
cutting text at arbitrary character offsets.

Public API
----------
- chunk_documents(documents, chunk_size, chunk_overlap) -> List[Document]
"""

from __future__ import annotations

import logging
from typing import List

from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

# Separator priority: paragraph breaks first, then lines, then sentences,
# then words, then hard character cut as a last resort.
DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def chunk_documents(
    documents: List[Document],
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Document]:
    """
    Split a list of page-level Documents into smaller retrieval-ready
    chunks, preserving and augmenting metadata (source, page, chunk_id)
    so that each chunk can be traced back to its origin.

    Parameters
    ----------
    documents : List[Document]
        Page-level documents (typically from `pdf_loader.extract_text_from_pdf`).
    chunk_size : int
        Target maximum number of characters per chunk.
    chunk_overlap : int
        Number of overlapping characters between consecutive chunks.
        Overlap helps preserve context that would otherwise be lost
        at chunk boundaries (e.g. a sentence split across two chunks).

    Returns
    -------
    List[Document]
        Chunked documents, each with metadata:
        {source, page, chunk_id, chunk_index}
    """
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be smaller than "
            f"chunk_size ({chunk_size})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=DEFAULT_SEPARATORS,
        length_function=len,
    )

    chunked_docs: List[Document] = []
    global_chunk_counter = 0

    for doc in documents:
        splits = splitter.split_text(doc.page_content)
        for local_idx, split_text in enumerate(splits):
            metadata = dict(doc.metadata)  # copy to avoid mutating shared dict
            metadata["chunk_id"] = f"{metadata.get('source', 'doc')}-p{metadata.get('page', 0)}-c{local_idx}"
            metadata["chunk_index"] = global_chunk_counter

            chunked_docs.append(Document(page_content=split_text, metadata=metadata))
            global_chunk_counter += 1

    logger.info(
        "Chunked %d page-documents into %d chunks (chunk_size=%d, overlap=%d).",
        len(documents), len(chunked_docs), chunk_size, chunk_overlap,
    )

    return chunked_docs
