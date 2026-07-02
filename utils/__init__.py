"""
utils
=====
Utility package for the GenAI Document Assistant.

Modules
-------
pdf_loader     : Extracts raw text from uploaded PDF files.
chunking       : Splits raw text into overlapping, retrieval-friendly chunks.
embeddings     : Wraps OpenAI embedding model configuration.
rag_pipeline   : Builds and runs the end-to-end RAG (Retrieval Augmented
                 Generation) pipeline using LangChain + FAISS + OpenAI.
"""
