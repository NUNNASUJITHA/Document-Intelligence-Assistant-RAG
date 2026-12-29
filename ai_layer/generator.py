"""Grounded answer generation with strict inline [Page X] citations.

Supports:
1. OpenAI via LangChain (`ChatOpenAI`) when `OPENAI_API_KEY` is provided.
2. Deterministic Local Grounded Synthesizer (`local_extractive`) when no API key is configured,
   ensuring zero hallucination and strict inline `[Page X]` citations out of the box.
"""

from __future__ import annotations

import hashlib
import re
import time
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate

from .config import RAGConfig, get_config
from .models import RetrievedChunk

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "get", "had", "has", "have",
    "how", "i", "if", "in", "into", "is", "it", "its", "many", "may", "me",
    "much", "my", "of", "on", "or", "our", "should", "so", "than", "that",
    "the", "their", "them", "there", "these", "they", "this", "to", "under",
    "us", "was", "we", "were", "what", "when", "where", "which", "who", "why",
    "will", "with", "would", "you", "your", "policy", "document", "company",
    "employees", "employee", "must", "shall", "within", "about", "after",
}

PAGE_CITATION_PATTERN = re.compile(r"\[Page\s+(\d+)\]", re.IGNORECASE)

GROUNDED_SYSTEM_PROMPT = """You are a strict Document Intelligence Assistant.
You MUST follow these rules without exception:
1. Answer ONLY using facts explicitly stated in the provided CONTEXT PASSAGES.
2. NEVER use outside knowledge, assumptions, or extrapolations.
3. Cite the exact page number inline as [Page X] immediately after every factual statement or bullet point.
4. Only cite page numbers that appear in the provided CONTEXT PASSAGES.
5. If the provided passages do not contain enough information to answer the question, respond ONLY with:
   "I don't know based on the provided document."
6. Be concise, precise, and preserve exact numbers, dates, dollar amounts, and policy rules verbatim."""


def extract_cited_pages(answer: str) -> list[int]:
    """Extract sorted unique page numbers cited inline as [Page X]."""
    matches = PAGE_CITATION_PATTERN.findall(answer)
    return sorted({int(m) for m in matches})


def _tokenize_content(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9%$]+", text.lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def _is_pure_heading_line(line: str) -> bool:
    """Identify standalone headings (numbered or ALL-CAPS) so they aren't emitted as lone sentences."""
    s = line.strip()
    if not s or s.endswith((".", "!", "?", ";")):
        return False
    if re.match(r"^(\d+(\.\d+)*\.?\s+|#{1,3}\s+)", s) and len(s.split()) <= 14:
        return True
    if re.search(
        r"\b(COLLEGE|SCHOOL|UNIVERSITY|INSTITUTE|CGPA|GPA|LIMITED|PVT|INC|LLC|PROJECT|PLATFORM|WEBSITE)\b",
        s,
        re.I,
    ):
        return False
    alpha = [c for c in s if c.isalpha()]
    if len(alpha) >= 4 and all(c.isupper() for c in alpha) and len(s.split()) <= 4 and not s.endswith(":"):
        return True
    return False


def _extract_matching_section_points(
    question: str,
    chunks: list[RetrievedChunk],
) -> list[tuple[int, str]]:
    """If the user asks about a specific document section (e.g., 'Experience', 'Technical Skills',
    'Projects', 'Education', 'Certifications'), extract all exact points belonging to that section."""
    # Identity / profile questions like "who is Sujitha?" need a profile overview (objective +
    # education + role + contact), not just the single contact line under the person's name heading.
    is_who_is_query = bool(re.match(r"^\s*(who\s+is|tell\s+me\s+about|about)\b", question, re.I))

    q_terms = _tokenize_content(question) - {
        "list", "show", "tell", "give", "detail", "details", "all", "points", "about", "section"
    }
    if not q_terms or len(q_terms) > 4:
        return []

    matched_points: list[tuple[int, str]] = []
    seen: set[str] = set()

    def _add_point(page_num: int, line_text: str) -> None:
        cleaned = line_text.lstrip("•-*–▪◦●‣ ").strip()
        if len(cleaned) < 4:
            return
        key = re.sub(r"\W+", "", cleaned.lower())[:90]
        if key and key not in seen:
            seen.add(key)
            matched_points.append((page_num, cleaned))

    for chunk in chunks:
        sec_terms = _tokenize_content(chunk.section)
        sec_matches = bool(sec_terms and (len(q_terms & sec_terms) / len(q_terms)) >= 0.5)

        paragraphs = [p.strip() for p in chunk.text.split("\n\n") if p.strip()]
        in_target_section = sec_matches
        profile_mode = False

        for para in paragraphs:
            lines = [ln.strip() for ln in para.split("\n") if ln.strip()]
            if not lines:
                continue

            first_line = lines[0]
            if _is_pure_heading_line(first_line):
                h_terms = _tokenize_content(first_line)
                h_low = first_line.lower()
                if h_terms and (len(q_terms & h_terms) / len(q_terms)) >= 0.5:
                    in_target_section = True
                    if is_who_is_query:
                        profile_mode = True
                    lines = lines[1:]
                elif profile_mode and any(
                    k in h_low for k in ("objective", "summary", "profile", "about", "education", "experience")
                ):
                    # For "who is <Name>?", include their objective, education, and current role
                    in_target_section = True
                    lines = lines[1:]
                elif in_target_section:
                    # Hit the next unrelated section heading -> stop collecting
                    in_target_section = False
                    if profile_mode and len(matched_points) >= 6:
                        profile_mode = False
                    continue
                else:
                    continue

            if not in_target_section:
                continue

            for ln in lines:
                if re.search(r"\bpage\s+\d+\s+of\s+\d+\b", ln, re.IGNORECASE):
                    continue
                if "|" in ln and sum(1 for c in ln if c.isupper()) > max(15, int(len(ln) * 0.55)):
                    continue
                _add_point(chunk.page_number, ln)
                if profile_mode and len(matched_points) >= 8:
                    return matched_points

    # If a heading matched ONLY a contact line (email/phone), enrich with the opening profile lines
    if (
        len(matched_points) == 1
        and ("@" in matched_points[0][1] or re.search(r"\+\d{1,3}[\s-]?\d{6,}", matched_points[0][1]))
        and chunks
    ):
        for s in _split_into_sentences(chunks[0].text)[:4]:
            _add_point(chunks[0].page_number, s)

    return matched_points


def _split_into_sentences(text: str) -> list[str]:
    """Split a chunk into clean, self-contained sentences, bullets, or key-value entries.

    Respects paragraph breaks (`\\n\\n`) so distinct sections or resume entries are never
    merged into a single run-on string.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    sentences: list[str] = []

    for para in paragraphs:
        lines = [line.strip() for line in para.split("\n") if line.strip()]
        for line in lines:
            if re.search(r"\bpage\s+\d+\s+of\s+\d+\b", line, re.IGNORECASE):
                continue
            if "|" in line and sum(1 for c in line if c.isupper()) > max(15, int(len(line) * 0.55)):
                continue
            if _is_pure_heading_line(line):
                continue
            if line.startswith(("•", "-", "*", "–", "▪", "◦", "●", "‣")):
                cleaned = line.lstrip("•-*–▪◦●‣ ").strip()
                if len(cleaned) >= 6:
                    sentences.append(cleaned)
                continue
            # Preserve structured key-value lines (e.g., "Programming Languages: Java, SQL, Python")
            if re.match(r"^[A-Za-z][A-Za-z0-9 /&()-]{1,35}:\s+\S+", line):
                sentences.append(line)
                continue
            parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9$])", line)
            for p in parts:
                p = p.strip()
                if len(p) >= 16:
                    sentences.append(p)
    return sentences


class GroundedGenerator:
    """Generates strictly grounded answers with inline [Page X] citations."""

    # Per-key cooldown (seconds) when OpenAI returns 429 insufficient_quota / 401 invalid_key
    # so batch benchmarks (Chunking Lab / 20-Q eval) don't repeat 135 doomed network retries.
    _quota_cooldown_until: dict[str, float] = {}
    _COOLDOWN_SECONDS: float = 300.0

    def __init__(self, config: RAGConfig | None = None) -> None:
        self.config = config or get_config()

    @staticmethod
    def _key_fingerprint(api_key: str) -> str:
        return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]

    def _is_key_in_cooldown(self, api_key: str | None) -> bool:
        if not api_key:
            return False
        fp = self._key_fingerprint(api_key)
        until = self._quota_cooldown_until.get(fp, 0.0)
        return time.monotonic() < until

    def _mark_key_cooldown(self, api_key: str) -> None:
        fp = self._key_fingerprint(api_key)
        self._quota_cooldown_until[fp] = time.monotonic() + self._COOLDOWN_SECONDS

    def resolve_mode(
        self,
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
    ) -> Literal["openai", "local_extractive"]:
        provider = (llm_provider or self.config.llm_provider).lower()
        api_key = openai_api_key or self.config.openai_api_key
        if provider == "openai":
            if not api_key:
                raise ValueError(
                    "OpenAI LLM mode selected, but OPENAI_API_KEY is not configured."
                )
            return "openai"
        if provider == "auto" and api_key and not self._is_key_in_cooldown(api_key):
            return "openai"
        return "local_extractive"

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        llm_provider: Literal["auto", "openai", "local_extractive"] | None = None,
        openai_api_key: str | None = None,
        openai_model: str | None = None,
    ) -> tuple[str, list[int], bool, str]:
        """Generate a grounded answer from qualifying retrieved chunks.

        Returns:
            (answer_text, cited_pages, model_refused, generation_mode)
        """
        if not chunks:
            return self.config.refusal_message, [], True, "threshold_refusal"

        resolved_key = openai_api_key or self.config.openai_api_key or ""
        requested = (llm_provider or self.config.llm_provider).lower()
        mode = self.resolve_mode(llm_provider=llm_provider, openai_api_key=openai_api_key)
        if mode == "openai":
            try:
                return self._generate_with_openai(
                    question=question,
                    chunks=chunks,
                    api_key=resolved_key,
                    model_name=openai_model or self.config.openai_chat_model,
                )
            except Exception as exc:
                err_txt = str(exc).lower()
                is_quota_or_auth = any(
                    k in err_txt
                    for k in ("429", "insufficient_quota", "no credits", "rate_limit", "401", "invalid_api_key")
                )
                if requested == "auto" and is_quota_or_auth:
                    if resolved_key:
                        self._mark_key_cooldown(resolved_key)
                    ans, cited, refused, _ = self._generate_local_grounded(
                        question=question, chunks=chunks
                    )
                    return ans, cited, refused, "local_extractive (openai_quota_fallback)"
                raise
        return self._generate_local_grounded(question=question, chunks=chunks)

    def _generate_with_openai(
        self,
        question: str,
        chunks: list[RetrievedChunk],
        api_key: str,
        model_name: str,
    ) -> tuple[str, list[int], bool, str]:
        from langchain_openai import ChatOpenAI

        context_blocks = []
        valid_pages = {c.page_number for c in chunks}
        for c in chunks:
            context_blocks.append(
                f"[Source {c.rank} | Page {c.page_number} | Section: {c.section} | "
                f"Similarity: {c.similarity_score:.3f}]\n{c.text}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", GROUNDED_SYSTEM_PROMPT),
                (
                    "human",
                    "CONTEXT PASSAGES:\n{context}\n\nQUESTION: {question}\n\n"
                    "Provide a direct, grounded answer with inline [Page X] citations:",
                ),
            ]
        )

        llm = ChatOpenAI(
            model=model_name,
            api_key=api_key,
            temperature=0.0,
            max_retries=0,
            timeout=15.0,
        )
        chain = prompt | llm
        ai_msg = chain.invoke({"context": context_str, "question": question})
        answer = str(ai_msg.content).strip()

        lowered = answer.lower()
        if "i don't know" in lowered or "cannot be answered from" in lowered:
            return answer, [], True, f"openai:{model_name}"

        cited_pages = [p for p in extract_cited_pages(answer) if p in valid_pages]
        # Safety net: guarantee inline page citation if LLM omitted brackets despite valid retrieval
        if not cited_pages:
            top_page = chunks[0].page_number
            answer = f"{answer} [Page {top_page}]"
            cited_pages = [top_page]

        return answer, cited_pages, False, f"openai:{model_name}"

    def _generate_local_grounded(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, list[int], bool, str]:
        """Deterministic grounded synthesis extracting exact section points or top sentences with [Page X]."""
        # 1. Section-targeted extraction (e.g., "Experience", "Projects", "Technical skills", "Education")
        section_points = _extract_matching_section_points(question, chunks)
        if section_points:
            bullet_lines = []
            for page_num, pt in section_points[:16]:
                clean_pt = pt.strip()
                bullet_lines.append(f"• {clean_pt} [Page {page_num}]")
            answer = "\n".join(bullet_lines)
            cited_pages = extract_cited_pages(answer)
            return answer, cited_pages, False, "local_extractive"

        q_tokens = _tokenize_content(question) - {"page", "pg", "number", "no", "content", "contents", "summarize", "summary"}
        q_bigrams = set()
        q_words = re.findall(r"[a-z0-9]+", question.lower())
        for i in range(len(q_words) - 1):
            q_bigrams.add(f"{q_words[i]} {q_words[i + 1]}")

        scored_sentences: list[tuple[float, int, str, str]] = []
        seen_normalized: set[str] = set()

        for chunk in chunks:
            sentences = _split_into_sentences(chunk.text)
            if not sentences:
                sentences = [chunk.text.strip()]

            for sent_idx, sent in enumerate(sentences):
                norm_key = re.sub(r"\W+", "", sent.lower())[:90]
                if not norm_key or norm_key in seen_normalized:
                    continue
                # Skip bare headings (no period/verb and very short)
                if len(sent.split()) <= 5 and not any(ch.isdigit() for ch in sent):
                    continue

                s_tokens = _tokenize_content(sent)
                if not s_tokens:
                    continue

                overlap = len(q_tokens & s_tokens)
                token_recall = overlap / max(1, len(q_tokens))

                s_lower = sent.lower()
                bigram_hits = sum(1 for bg in q_bigrams if bg in s_lower)

                # Slight boost for sentences containing concrete policy facts (numbers, $, %, days)
                fact_boost = 0.08 if re.search(r"(\d+|%|\$|days?|hours?|months?|years?)", s_lower) else 0.0
                # Prefer sentences from higher-ranked chunks
                rank_weight = max(0.65, 1.0 - 0.12 * (chunk.rank - 1))
                # Combine FAISS semantic similarity with sentence-level lexical relevance
                score = (
                    (0.50 * chunk.similarity_score * rank_weight)
                    + (0.38 * token_recall)
                    + (0.12 * min(1.0, bigram_hits / 2.0))
                    + fact_boost
                    - (0.01 * min(sent_idx, 5))
                )
                scored_sentences.append((score, chunk.page_number, sent, chunk.section))
                seen_normalized.add(norm_key)

        if not scored_sentences:
            top = chunks[0]
            snippet = top.text.strip().rstrip(".")
            answer = f"{snippet}. [Page {top.page_number}]"
            return answer, [top.page_number], False, "local_extractive"

        scored_sentences.sort(key=lambda item: item[0], reverse=True)

        # Select top 2-3 high-signal grounded sentences
        selected = scored_sentences[:3]
        top_score = selected[0][0]
        filtered = [s for s in selected if s[0] >= top_score * 0.72][:3]
        if not filtered:
            filtered = [selected[0]]

        formatted_lines: list[str] = []
        for _, page_num, sent, _ in filtered:
            clean_sent = sent.strip()
            if not clean_sent.endswith((".", "!", "?")):
                clean_sent += "."
            formatted_lines.append(f"{clean_sent} [Page {page_num}]")

        answer = " ".join(formatted_lines)
        cited_pages = extract_cited_pages(answer)
        return answer, cited_pages, False, "local_extractive"
