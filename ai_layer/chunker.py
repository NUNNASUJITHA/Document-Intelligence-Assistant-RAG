"""Token-aware, structure-aware chunking built on LangChain text splitters + tiktoken."""

from __future__ import annotations

import re

import tiktoken
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .models import ParsedPage


class StructureAwareChunker:
    """Splits parsed PDF pages into token-bounded, structure-aware LangChain Documents.

    Preserves exact page numbers and section headings so every retrieved chunk can be
    traced back to its exact page for inline citations and the source panel.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        overlap_pct: int = 10,
        encoding_name: str = "cl100k_base",
    ) -> None:
        if chunk_size < 64:
            raise ValueError("chunk_size must be at least 64 tokens.")
        if not (0 <= overlap_pct <= 50):
            raise ValueError("overlap_pct must be between 0 and 50.")

        self.chunk_size = chunk_size
        self.overlap_pct = overlap_pct
        self.chunk_overlap = int(round(chunk_size * (overlap_pct / 100.0)))
        self._encoding = tiktoken.get_encoding(encoding_name)

        # Structure-aware separators: headings -> paragraphs -> newlines -> sentences -> words
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=self.count_tokens,
            separators=[
                "\n## ",
                "\n\n",
                "\n• ",
                "\n- ",
                "\n",
                ". ",
                "? ",
                "! ",
                "; ",
                " ",
                "",
            ],
            keep_separator=True,
        )

    def count_tokens(self, text: str) -> int:
        """Exact token count using tiktoken cl100k_base."""
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))

    @staticmethod
    def _extract_chunk_section(chunk_text: str, fallback_section: str) -> str:
        """If the chunk begins with or contains a markdown heading, use it as section."""
        match = re.search(r"^##\s+(.+)$", chunk_text, flags=re.MULTILINE)
        if match:
            return match.group(1).strip()
        return fallback_section

    def chunk_pages(
        self,
        pages: list[ParsedPage],
        doc_id: str,
        source_file: str,
    ) -> list[Document]:
        """Chunk all pages while keeping strict 1-page provenance per chunk for exact citations."""
        documents: list[Document] = []
        global_chunk_idx = 0
        running_section = "Introduction"

        for page in pages:
            if not page.text.strip():
                continue

            page_section = page.section or running_section
            raw_chunks = self._splitter.split_text(page.text)

            cursor = 0
            for raw_chunk in raw_chunks:
                cleaned = raw_chunk.strip()
                if not cleaned:
                    continue

                section = self._extract_chunk_section(cleaned, page_section)
                running_section = section

                # Strip markdown heading prefix for clean display in source panel
                display_text = re.sub(r"^##\s+", "", cleaned, flags=re.MULTILINE).strip()
                token_count = self.count_tokens(display_text)

                char_start = page.text.find(cleaned[:40], cursor)
                if char_start == -1:
                    char_start = cursor
                char_end = char_start + len(cleaned)
                cursor = max(cursor, char_start)

                chunk_id = f"{doc_id}_p{page.page_number}_c{global_chunk_idx}"
                metadata = {
                    "chunk_id": chunk_id,
                    "doc_id": doc_id,
                    "source_file": source_file,
                    "page_number": page.page_number,
                    "section": section,
                    "chunk_index": global_chunk_idx,
                    "token_count": token_count,
                    "chunk_size_config": self.chunk_size,
                    "overlap_pct_config": self.overlap_pct,
                    "char_start": char_start,
                    "char_end": char_end,
                }
                documents.append(Document(page_content=display_text, metadata=metadata))
                global_chunk_idx += 1

        return documents
