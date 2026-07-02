"""
embeddings.py
=============
Wraps configuration and instantiation of the OpenAI embedding model
used to vectorize document chunks and user queries.

Centralizing this in one place means the rest of the app never needs
to know which embedding model or provider is in use — swapping to a
different embedding backend later only requires changes here.

Public API
----------
- get_embedding_model(model_name) -> OpenAIEmbeddings
"""

from __future__ import annotations

import logging
import os

from langchain_openai import OpenAIEmbeddings

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def get_embedding_model(model_name: str | None = None) -> OpenAIEmbeddings:
    """
    Instantiate the OpenAI embeddings client.

    Parameters
    ----------
    model_name : str, optional
        Name of the OpenAI embedding model to use. Falls back to the
        `OPENAI_EMBEDDING_MODEL` environment variable, then to
        `DEFAULT_EMBEDDING_MODEL` if neither is set.

    Returns
    -------
    OpenAIEmbeddings
        A configured LangChain embeddings client ready to embed text.

    Raises
    ------
    ValueError
        If no OpenAI API key is found in the environment.
    """
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is not set. Please add it to your .env file "
            "(see .env.example) before running the app."
        )

    resolved_model = (
        model_name
        or os.getenv("OPENAI_EMBEDDING_MODEL")
        or DEFAULT_EMBEDDING_MODEL
    )

    logger.info("Initializing OpenAI embedding model: %s", resolved_model)

    return OpenAIEmbeddings(
        model=resolved_model,
        openai_api_key=api_key,
    )
