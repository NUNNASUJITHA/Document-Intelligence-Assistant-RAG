"""Embedding provider abstraction supporting HuggingFace and OpenAI via LangChain."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from langchain_core.embeddings import Embeddings

from .config import RAGConfig, get_config


class CachedBatchEmbeddings(Embeddings):
    """In-memory text->vector cache that avoids re-embedding identical chunks or questions
    across Chunking Lab and 20-Question Gold Set benchmark configs."""

    def __init__(self, base: Embeddings) -> None:
        self._base = base
        self._cache: dict[str, list[float]] = {}

    def precompute(self, texts: list[str]) -> None:
        """Batch-embed all unseen texts in a single forward pass."""
        missing = list(dict.fromkeys(t for t in texts if t not in self._cache))
        if not missing:
            return
        vectors = self._base.embed_documents(missing)
        for txt, vec in zip(missing, vectors):
            self._cache[txt] = vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.precompute(texts)
        return [self._cache[t] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = self._base.embed_query(text)
        return self._cache[text]


@lru_cache(maxsize=4)
def _load_hf_embeddings(model_name: str) -> Embeddings:
    """Cache local HuggingFace sentence-transformer embeddings for fast reuse.

    Attempts offline local cache first (`local_files_only=True`) to avoid
    unnecessary HuggingFace Hub network round-trips on startup/first query.
    """
    from langchain_huggingface import HuggingFaceEmbeddings

    try:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu", "local_files_only": True},
            encode_kwargs={"normalize_embeddings": True},
        )
    except Exception:
        return HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )


def get_embeddings(
    provider: Literal["huggingface", "openai"] | None = None,
    model_name: str | None = None,
    openai_api_key: str | None = None,
    config: RAGConfig | None = None,
) -> tuple[Embeddings, str, str]:
    """Return (LangChain Embeddings instance, resolved_provider, resolved_model_name).

    All vectors are L2-normalized (either natively or in our FAISS store) so inner product
    equals exact cosine similarity.
    """
    cfg = config or get_config()
    chosen_provider = (provider or cfg.embedding_provider).lower()
    api_key = openai_api_key or cfg.openai_api_key

    if chosen_provider == "openai":
        if not api_key:
            raise ValueError(
                "OpenAI embeddings selected, but OPENAI_API_KEY is not configured. "
                "Provide an API key or switch to HuggingFace embeddings."
            )
        from langchain_openai import OpenAIEmbeddings

        resolved_model = model_name or cfg.openai_embedding_model
        embeddings = OpenAIEmbeddings(model=resolved_model, api_key=api_key)
        return embeddings, "openai", resolved_model

    # Default: local HuggingFace sentence-transformers
    resolved_model = model_name or cfg.hf_embedding_model
    embeddings = _load_hf_embeddings(resolved_model)
    return embeddings, "huggingface", resolved_model
