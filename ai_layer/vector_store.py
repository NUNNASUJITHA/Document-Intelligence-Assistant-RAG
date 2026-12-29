"""FAISS vector store wrapper built on LangChain with exact cosine similarity scoring."""

from __future__ import annotations

from pathlib import Path
import re

import faiss
import numpy as np
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from .generator import STOPWORDS, _is_pure_heading_line
from .models import RetrievedChunk

# Matches alphanumeric codes/IDs like FINDING-H01, E204, SEC-014, NC-2026-8841, APEX-HB-2026
CODE_TOKEN_PATTERN = re.compile(r"\b[a-zA-Z]+[-_]?\d+[a-zA-Z0-9\-_]*\b")

# Generic question-framing words that should not dilute topic/section matching
QUERY_FILLER_WORDS = STOPWORDS | {
    "detail", "details", "key", "main", "point", "points", "summarize", "summary",
    "covered", "cover", "say", "says", "explain", "describe", "list", "show",
    "tell", "give", "section", "information", "info", "overview", "topics", "topic",
}


def _compute_hybrid_lexical_boost(query: str, chunk_text: str, section: str = "") -> float:
    """Compute a calibrated lexical, section-heading, and exact-code boost for hybrid FAISS retrieval.

    Solves dense-embedding blind spots on:
      1. Exact alphanumeric IDs / codes (FINDING-H01, Error E204, SEC-014)
      2. Section/heading queries on resumes, manuals, and policies (even inside 512t/1024t chunks)
      3. High-overlap factual queries
    without inflating unrelated out-of-scope queries.
    """
    q_lower = query.lower()
    c_lower = chunk_text.lower()
    boost = 0.0

    # 1. Exact alphanumeric identifier / error code match (strong positive signal)
    q_codes = {m.group(0).lower() for m in CODE_TOKEN_PATTERN.finditer(query)}
    if q_codes:
        matched_codes = sum(1 for code in q_codes if code in c_lower)
        if matched_codes > 0:
            boost += 0.38 * (matched_codes / len(q_codes))

    # 2. Substantive content-word overlap (filtering generic question-framing words)
    q_terms = {
        t
        for t in re.findall(r"[a-z0-9]{3,}", q_lower)
        if t not in QUERY_FILLER_WORDS
    }
    if q_terms:
        # 2a. Match against both chunk's primary section AND any heading lines inside the chunk
        heading_candidates = [section] if section else []
        for ln in chunk_text.split("\n"):
            if _is_pure_heading_line(ln):
                heading_candidates.append(ln)

        best_sec_overlap = 0.0
        for cand in heading_candidates:
            sec_terms = {
                t for t in re.findall(r"[a-z0-9]{3,}", cand.lower()) if t not in QUERY_FILLER_WORDS
            }
            if sec_terms:
                ov = len(q_terms & sec_terms) / len(q_terms)
                if ov > best_sec_overlap:
                    best_sec_overlap = ov

        if best_sec_overlap >= 0.5:
            boost += 0.34 * best_sec_overlap

        # 2b. Chunk body term overlap (only activates when >= 35% of query terms match)
        c_terms = set(re.findall(r"[a-z0-9]{3,}", c_lower))
        overlap_ratio = len(q_terms & c_terms) / len(q_terms)
        if overlap_ratio >= 0.35:
            boost += 0.22 * overlap_ratio

    return boost


class _NormalizedEmbeddingsWrapper(Embeddings):
    """Ensures every vector is unit L2-normalized so FAISS IndexFlatIP == cosine similarity."""

    def __init__(self, base: Embeddings) -> None:
        self._base = base

    @staticmethod
    def _normalize(vec: list[float]) -> list[float]:
        arr = np.asarray(vec, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
        return arr.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raw = self._base.embed_documents(texts)
        return [self._normalize(v) for v in raw]

    def embed_query(self, text: str) -> list[float]:
        return self._normalize(self._base.embed_query(text))


class FAISSVectorIndex:
    """Manages a cosine-similarity FAISS index backed by LangChain FAISS."""

    def __init__(self, embeddings: Embeddings, vector_store: FAISS | None = None) -> None:
        self._embeddings = _NormalizedEmbeddingsWrapper(embeddings)
        self._store = vector_store

    @classmethod
    def from_documents(
        cls,
        documents: list[Document],
        embeddings: Embeddings,
    ) -> "FAISSVectorIndex":
        """Embed documents and build an exact-cosine FAISS IndexFlatIP store."""
        if not documents:
            raise ValueError("Cannot build FAISS index from an empty document list.")

        norm_embeddings = _NormalizedEmbeddingsWrapper(embeddings)
        texts = [doc.page_content for doc in documents]
        vectors = norm_embeddings.embed_documents(texts)
        dim = len(vectors[0])

        index = faiss.IndexFlatIP(dim)
        matrix = np.asarray(vectors, dtype=np.float32)
        index.add(matrix)

        docstore_dict: dict[str, Document] = {}
        index_to_docstore_id: dict[int, str] = {}
        for idx, doc in enumerate(documents):
            chunk_id = str(doc.metadata.get("chunk_id", f"chunk_{idx}"))
            docstore_dict[chunk_id] = doc
            index_to_docstore_id[idx] = chunk_id

        store = FAISS(
            embedding_function=norm_embeddings,
            index=index,
            docstore=InMemoryDocstore(docstore_dict),
            index_to_docstore_id=index_to_docstore_id,
            distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT,
        )
        return cls(embeddings=embeddings, vector_store=store)

    def save(self, folder_path: str | Path) -> None:
        """Persist FAISS index and metadata docstore to disk."""
        if self._store is None:
            raise RuntimeError("No FAISS store initialized to save.")
        path = Path(folder_path)
        path.mkdir(parents=True, exist_ok=True)
        self._store.save_local(str(path))

    @classmethod
    def load(cls, folder_path: str | Path, embeddings: Embeddings) -> "FAISSVectorIndex":
        """Load a previously saved FAISS index from disk."""
        norm_embeddings = _NormalizedEmbeddingsWrapper(embeddings)
        store = FAISS.load_local(
            str(folder_path),
            embeddings=norm_embeddings,
            allow_dangerous_deserialization=True,
        )
        return cls(embeddings=embeddings, vector_store=store)

    def search(
        self,
        query: str,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks with cosine similarity clamped to [0.0, 1.0].

        Also supports metadata-aware page lookups when the user explicitly asks
        about a specific page number (e.g., 'what is in page number 4?').
        """
        if self._store is None:
            raise RuntimeError("FAISS vector index is not loaded.")

        # Detect explicit page-number requests like "page 4", "page number 4", "pg. 4"
        page_match = re.search(
            r"\b(?:page|pg\.?|p\.)\s*(?:number|no\.?|#)?\s*(\d+)\b",
            query,
            flags=re.IGNORECASE,
        )
        if page_match:
            requested_page = int(page_match.group(1))
            all_docs = list(getattr(self._store.docstore, "_dict", {}).values())
            page_docs = [
                d for d in all_docs if int((d.metadata or {}).get("page_number", -1)) == requested_page
            ]
            if page_docs:
                # Check if the query is a general page lookup vs a specific topic query on that page
                remainder = re.sub(
                    r"\b(?:what|is|are|in|on|of|the|tell|me|about|summarize|summary|explain|show|describe|content|contents|details|say|says|does|page|pg\.?|p\.|number|no\.?|#|\d+)\b",
                    "",
                    query.lower(),
                )
                remainder = re.sub(r"[^a-z0-9]+", "", remainder)
                is_pure_page_lookup = len(remainder) < 3

                page_docs.sort(key=lambda d: int((d.metadata or {}).get("chunk_index", 0)))
                query_vec = np.asarray(self._embeddings.embed_query(query), dtype=np.float32)

                scored_page_chunks: list[RetrievedChunk] = []
                for idx, doc in enumerate(page_docs, start=1):
                    meta = doc.metadata or {}
                    if is_pure_page_lookup:
                        score = 1.0
                    else:
                        doc_vec = np.asarray(
                            self._embeddings.embed_query(doc.page_content), dtype=np.float32
                        )
                        raw_sim = float(np.dot(query_vec, doc_vec))
                        score = max(0.0, min(1.0, raw_sim))
                    scored_page_chunks.append(
                        RetrievedChunk(
                            chunk_id=str(meta.get("chunk_id", f"p{requested_page}_c{idx}")),
                            text=doc.page_content,
                            page_number=requested_page,
                            section=str(meta.get("section", "General")),
                            similarity_score=round(score, 4),
                            passed_threshold=score >= similarity_threshold,
                            token_count=int(meta.get("token_count", 0)),
                            rank=idx,
                            source_file=str(meta.get("source_file", "")),
                        )
                    )

                if not is_pure_page_lookup:
                    scored_page_chunks.sort(key=lambda c: c.similarity_score, reverse=True)
                result_chunks = scored_page_chunks[:top_k]
                for rank, chunk in enumerate(result_chunks, start=1):
                    chunk.rank = rank
                return result_chunks

            # Requested page does not exist in this document -> return empty so pipeline refuses
            return []

        # Fetch a wider dense candidate pool so hybrid lexical/ID reranking never misses
        # exact codes (e.g., FINDING-H01, Error E204) that dense embeddings under-score.
        total_indexed = int(getattr(self._store.index, "ntotal", top_k))
        fetch_k = min(total_indexed, max(top_k * 5, 25)) if total_indexed > 0 else top_k
        raw_results = self._store.similarity_search_with_score(query, k=fetch_k)
        retrieved: list[RetrievedChunk] = []

        for rank, (doc, raw_score) in enumerate(raw_results, start=1):
            # With L2-normalized vectors + IndexFlatIP, raw_score is cosine similarity in [-1, 1]
            dense_cosine = max(0.0, min(1.0, float(raw_score)))
            meta = doc.metadata or {}
            sec_str = str(meta.get("section", "General"))
            lexical_boost = _compute_hybrid_lexical_boost(query, doc.page_content, section=sec_str)
            hybrid_score = max(0.0, min(1.0, dense_cosine + lexical_boost))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(meta.get("chunk_id", f"chunk_{rank}")),
                    text=doc.page_content,
                    page_number=int(meta.get("page_number", 1)),
                    section=sec_str,
                    similarity_score=round(hybrid_score, 4),
                    passed_threshold=hybrid_score >= similarity_threshold,
                    token_count=int(meta.get("token_count", 0)),
                    rank=rank,
                    source_file=str(meta.get("source_file", "")),
                )
            )

        # Keep top_k in strictly descending hybrid score order
        retrieved.sort(key=lambda c: c.similarity_score, reverse=True)
        retrieved = retrieved[:top_k]
        for idx, chunk in enumerate(retrieved, start=1):
            chunk.rank = idx

        return retrieved
