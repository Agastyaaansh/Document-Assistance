"""
pdf_loader.py
=============
Handles loading of PDF documents and extraction of raw text.

Uses `pdfplumber` as the primary extraction engine (better layout /
table handling) and falls back to `pypdf` if a page fails to parse.
This dual-engine approach makes text extraction more robust across the
wide variety of PDF encodings that exist in the wild (scanned-but-OCR'd
PDFs, multi-column academic papers, form-based PDFs, etc.).

Public API
----------
- extract_text_from_pdf(file_path_or_buffer, source_name) -> List[Document]
- load_multiple_pdfs(files) -> List[Document]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Union, BinaryIO

import pdfplumber
from pypdf import PdfReader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class PDFLoadResult:
    """Simple container summarizing the outcome of a PDF load operation."""
    source_name: str
    num_pages: int
    num_chars: int
    success: bool
    error: str | None = None


def _extract_with_pdfplumber(file_obj: BinaryIO) -> List[str]:
    """Extract per-page text using pdfplumber. Returns a list of page texts."""
    page_texts: List[str] = []
    with pdfplumber.open(file_obj) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            page_texts.append(text)
    return page_texts


def _extract_with_pypdf(file_obj: BinaryIO) -> List[str]:
    """Fallback extraction using pypdf. Returns a list of page texts."""
    reader = PdfReader(file_obj)
    return [page.extract_text() or "" for page in reader.pages]


def extract_text_from_pdf(
    file_obj: Union[str, BinaryIO],
    source_name: str,
) -> tuple[List[Document], PDFLoadResult]:
    """
    Extract text from a single PDF file and wrap each page as a
    LangChain `Document` with useful metadata (source filename, page
    number). This page-level granularity is important because it lets
    the answer UI later cite *which page* an answer came from.

    Parameters
    ----------
    file_obj : str | BinaryIO
        Path to a PDF file, or an in-memory file-like object
        (e.g. a Streamlit `UploadedFile`).
    source_name : str
        Human-readable name of the source document (typically the
        original filename), stored in document metadata for citations.

    Returns
    -------
    (documents, result) : (List[Document], PDFLoadResult)
        `documents` is one LangChain Document per non-empty page.
        `result` summarizes success/failure and basic stats.
    """
    page_texts: List[str] = []
    error: str | None = None

    try:
        # Primary engine: pdfplumber (best general-purpose text layout handling)
        if hasattr(file_obj, "seek"):
            file_obj.seek(0)
        page_texts = _extract_with_pdfplumber(file_obj)
    except Exception as plumber_err:  # noqa: BLE001 - we want a broad fallback
        logger.warning(
            "pdfplumber failed for '%s' (%s). Falling back to pypdf.",
            source_name,
            plumber_err,
        )
        try:
            if hasattr(file_obj, "seek"):
                file_obj.seek(0)
            page_texts = _extract_with_pypdf(file_obj)
        except Exception as pypdf_err:  # noqa: BLE001
            error = f"pdfplumber error: {plumber_err} | pypdf error: {pypdf_err}"
            logger.error("Failed to extract text from '%s': %s", source_name, error)

    documents: List[Document] = []
    total_chars = 0

    for page_num, text in enumerate(page_texts, start=1):
        cleaned = (text or "").strip()
        if not cleaned:
            # Skip blank pages (common for cover pages, scanned images w/o OCR)
            continue
        total_chars += len(cleaned)
        documents.append(
            Document(
                page_content=cleaned,
                metadata={
                    "source": source_name,
                    "page": page_num,
                },
            )
        )

    result = PDFLoadResult(
        source_name=source_name,
        num_pages=len(page_texts),
        num_chars=total_chars,
        success=error is None and len(documents) > 0,
        error=error or ("No extractable text found (possibly a scanned/image PDF)."
                         if not documents else None),
    )

    return documents, result


def load_multiple_pdfs(
    files: List[tuple[Union[str, BinaryIO], str]],
) -> tuple[List[Document], List[PDFLoadResult]]:
    """
    Load and extract text from multiple PDFs in one call.

    Parameters
    ----------
    files : List[Tuple[file_obj, source_name]]
        A list of (file-like object or path, display name) tuples.

    Returns
    -------
    (all_documents, results) : (List[Document], List[PDFLoadResult])
        Combined documents across all files, plus a per-file load report
        (used by the UI to show success/failure per uploaded file).
    """
    all_documents: List[Document] = []
    results: List[PDFLoadResult] = []

    for file_obj, source_name in files:
        docs, result = extract_text_from_pdf(file_obj, source_name)
        all_documents.extend(docs)
        results.append(result)
        logger.info(
            "Loaded '%s': %d pages, %d chars, success=%s",
            source_name, result.num_pages, result.num_chars, result.success,
        )

    return all_documents, results
