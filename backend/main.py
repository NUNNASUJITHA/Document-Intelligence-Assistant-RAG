"""FastAPI application entry point for Document Intelligence Assistant — RAG."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from ai_layer.config import get_config
from ai_layer.embeddings import get_embeddings
from backend.routers import documents, evaluation, lab, query
from backend.schemas import HealthResponse
from backend.service import get_document_service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-warm the local HuggingFace embedding model at startup so first query is instant."""
    cfg = get_config()
    if cfg.embedding_provider == "huggingface":
        try:
            get_embeddings(provider="huggingface", config=cfg)
        except Exception:
            pass
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Document Intelligence Assistant — RAG API",
        description=(
            "Backend API for Use Case 03: PDF ingestion (PyMuPDF), structure-aware chunking, "
            "HuggingFace/OpenAI embeddings, FAISS vector search, grounded Q&A with inline page "
            "citations & threshold refusal, Chunking Lab, and 20-Question Gold Set Evaluation."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(documents.router)
    app.include_router(query.router)
    app.include_router(lab.router)
    app.include_router(evaluation.router)

    @app.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check() -> HealthResponse:
        cfg = get_config()
        service = get_document_service()
        emb_model = (
            cfg.openai_embedding_model
            if cfg.embedding_provider == "openai"
            else cfg.hf_embedding_model
        )
        llm_mode = service.pipeline.generator.resolve_mode()
        return HealthResponse(
            status="ok",
            embedding_provider=cfg.embedding_provider,
            embedding_model=emb_model,
            llm_mode=llm_mode,
            indexed_documents=len(service.list_documents()),
        )

    return app


app = create_app()
