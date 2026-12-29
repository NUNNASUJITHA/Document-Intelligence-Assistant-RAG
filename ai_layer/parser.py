"""Structure-aware PDF parser powered by PyMuPDF (pymupdf).

Handles both formal multi-section documents (HR handbooks, manuals, policies, audit reports)
and dense layout PDFs (resumes, invoices, spec sheets) by performing line-level heading
detection, bullet reconstruction, and clean paragraph unwrapping.
"""

from __future__ import annotations

import re
from pathlib import Path

import pymupdf

from .models import ParsedBlock, ParsedPage

BULLET_PREFIXES = ("•", "-", "*", "▪", "–", "◦", "●", "‣", "▪")
ICON_FONT_MARKERS = (
    "fontawesome",
    "fa5",
    "fa6",
    "wingding",
    "webding",
    "dingbat",
    "marvosym",
    "icomoon",
    "glyphicons",
    "materialicons",
    "materialsymbols",
    "octicons",
)


def _is_icon_font(font_name: str) -> bool:
    low = font_name.lower()
    return any(marker in low for marker in ICON_FONT_MARKERS)


def _estimate_tokens(text: str) -> int:
    return max(1, int(len(text.split()) * 1.33)) if text.strip() else 0


def _clean_line(text: str) -> str:
    """Clean control/icon artifacts and normalize internal spaces on a single visual line."""
    # Remove C1 control characters (e.g. \x87 from icon fonts) and private-use Unicode glyphs
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ue000-\uf8ff]", " ", text)
    text = re.sub(r"[ \t]+", " ", text).strip()
    return text


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_clean_line(line) for line in text.split("\n")]
    merged: list[str] = []
    for line in lines:
        if not line:
            if merged and merged[-1] != "":
                merged.append("")
            continue
        if merged and merged[-1].endswith("-") and line and line[0].islower():
            merged[-1] = merged[-1][:-1] + line
        else:
            merged.append(line)
    return "\n".join(merged).strip()


def _is_heading_line(
    text: str,
    avg_size: float,
    is_bold: bool,
    median_font: float,
    heading_threshold: float,
) -> bool:
    """Detect section headings across formal manuals, reports, and resumes."""
    if not text or len(text) > 120:
        return False
    if text.startswith(BULLET_PREFIXES):
        return False
    # Ignore pure page numbers / footers / contact lines with email or phone
    if re.fullmatch(r"(page\s*\d+(\s*(of|/)\s*\d+)?|\d+)", text.lower()):
        return False
    if "@" in text or re.search(r"\+\d{1,3}[\s-]?\d{6,}", text):
        return False
    # Running ALL-CAPS document banner with pipes (e.g. "APEXCLOUD ... | 2026 HANDBOOK")
    if "|" in text and len(text) > 55:
        return False
    # Sentences ending in a period are body prose, not headings (unless numbered like "1. Overview")
    if text.endswith((".", "!", "?", ";")):
        return False

    words = text.split()
    alpha_chars = [c for c in text if c.isalpha()]
    # Institution / project / metric lines inside a section are sub-entries, not top-level section headings
    non_heading_markers = re.search(
        r"\b(COLLEGE|SCHOOL|UNIVERSITY|INSTITUTE|CGPA|GPA|LIMITED|PVT|INC|LLC|PROJECT|PLATFORM|WEBSITE)\b",
        text,
        re.I,
    )
    is_all_caps = (
        len(alpha_chars) >= 4
        and all(c.isupper() for c in alpha_chars)
        and len(words) <= 4
        and not text.endswith(":")
        and not non_heading_markers
    )
    looks_numbered = bool(
        re.match(r"^(\d+(\.\d+)*\.?\s+|SECTION\s+\d+|CHAPTER\s+\d+)", text, re.I)
    )

    if avg_size >= heading_threshold and len(words) <= 16 and not non_heading_markers:
        return True
    if is_bold and looks_numbered:
        return True
    if is_all_caps and (is_bold or avg_size >= median_font * 1.04):
        return True
    return False


class PDFParser:
    """Extracts page-indexed, structure-aware text and section headings using PyMuPDF."""

    def __init__(self, heading_font_ratio: float = 1.12) -> None:
        self.heading_font_ratio = heading_font_ratio

    def parse_pdf(self, file_path: str | Path) -> list[ParsedPage]:
        """Parse a PDF into a list of 1-indexed ParsedPage objects with section tracking."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        pages: list[ParsedPage] = []
        current_section = "Introduction"

        with pymupdf.open(str(path)) as doc:
            if doc.page_count == 0:
                raise ValueError("Uploaded PDF contains zero pages.")

            # First pass: estimate median body font size across the document
            font_sizes: list[float] = []
            for page in doc:
                page_dict = page.get_text("dict")
                for block in page_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            if span.get("text", "").strip():
                                font_sizes.append(float(span.get("size", 11.0)))

            font_sizes.sort()
            median_font = font_sizes[len(font_sizes) // 2] if font_sizes else 11.0
            heading_threshold = median_font * self.heading_font_ratio

            # Second pass: extract structured lines & blocks per page
            for page_idx in range(doc.page_count):
                page = doc.load_page(page_idx)
                page_number = page_idx + 1
                page_dict = page.get_text("dict")

                blocks: list[ParsedBlock] = []
                headings: list[str] = []
                structured_segments: list[str] = []

                for block in page_dict.get("blocks", []):
                    if block.get("type") != 0:
                        continue

                    # Extract each visual line with its own font size & bold metadata
                    visual_lines: list[tuple[str, float, bool]] = []
                    for line in block.get("lines", []):
                        spans_text: list[str] = []
                        span_sizes: list[float] = []
                        bold_chars = 0
                        total_chars = 0
                        for span in line.get("spans", []):
                            txt = span.get("text", "")
                            if not txt.strip():
                                continue
                            font_name = str(span.get("font", ""))
                            # Skip icon-font glyphs (e.g., FontAwesome phone/email/GitHub icons
                            # that otherwise extract as gibberish letters like Ó, R, °, Ã)
                            if _is_icon_font(font_name):
                                continue
                            spans_text.append(txt)
                            span_sizes.append(float(span.get("size", median_font)))
                            flags = int(span.get("flags", 0))
                            is_span_bold = bool(flags & 16) or ("bold" in font_name.lower())
                            total_chars += len(txt.strip())
                            if is_span_bold:
                                bold_chars += len(txt.strip())

                        line_str = _clean_line(" ".join(spans_text))
                        if not line_str:
                            continue
                        avg_sz = sum(span_sizes) / len(span_sizes) if span_sizes else median_font
                        is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
                        visual_lines.append((line_str, avg_sz, is_bold))

                    if not visual_lines:
                        continue

                    # Re-attach standalone bullet glyphs (e.g. "•" on its own line before bullet text)
                    normalized_lines: list[tuple[str, float, bool]] = []
                    pending_bullet = False
                    for line_str, avg_sz, is_bold in visual_lines:
                        if line_str in BULLET_PREFIXES:
                            pending_bullet = True
                            continue
                        if pending_bullet:
                            line_str = f"• {line_str}"
                            pending_bullet = False
                        normalized_lines.append((line_str, avg_sz, is_bold))

                    # Walk visual lines: split out headings, bullets, key-value lines, and paragraphs
                    para_buffer: list[str] = []
                    para_sizes: list[float] = []
                    para_bolds: list[bool] = []

                    def _flush_para() -> None:
                        if not para_buffer:
                            return
                        joined = _clean_text("\n".join(para_buffer))
                        if joined and not re.fullmatch(
                            r"(page\s*\d+(\s*(of|/)\s*\d+)?|\d+)", joined.lower()
                        ):
                            btype = (
                                "list"
                                if any(joined.lstrip().startswith(p) for p in BULLET_PREFIXES)
                                else "paragraph"
                            )
                            structured_segments.append(joined)
                            blocks.append(
                                ParsedBlock(
                                    text=joined,
                                    block_type=btype,  # type: ignore[arg-type]
                                    font_size=round(sum(para_sizes) / len(para_sizes), 2),
                                    is_bold=all(para_bolds),
                                    bbox=[round(float(x), 1) for x in block.get("bbox", [])],
                                )
                            )
                        para_buffer.clear()
                        para_sizes.clear()
                        para_bolds.clear()

                    for idx_l, (line_str, avg_sz, is_bold) in enumerate(normalized_lines):
                        if re.fullmatch(
                            r"(page\s*\d+(\s*(of|/)\s*\d+)?|\d+)", line_str.lower()
                        ):
                            continue

                        # 1. Line-level section heading detection
                        if _is_heading_line(line_str, avg_sz, is_bold, median_font, heading_threshold):
                            _flush_para()
                            headings.append(line_str)
                            current_section = line_str
                            structured_segments.append(f"## {line_str}")
                            blocks.append(
                                ParsedBlock(
                                    text=line_str,
                                    block_type="heading",
                                    font_size=round(avg_sz, 2),
                                    is_bold=is_bold,
                                    bbox=[round(float(x), 1) for x in block.get("bbox", [])],
                                )
                            )
                            continue

                        # 2. Explicit bullet line starts a new line in the buffer
                        if line_str.startswith(BULLET_PREFIXES):
                            para_buffer.append(line_str)
                            para_sizes.append(avg_sz)
                            para_bolds.append(is_bold)
                            continue

                        # 3. Key-value label line (e.g., "Programming Languages:") -> pair with next line
                        if line_str.endswith(":") and len(line_str.split()) <= 5:
                            para_buffer.append(line_str)
                            para_sizes.append(avg_sz)
                            para_bolds.append(is_bold)
                            continue

                        # 4. Short standalone metadata/header lines (bold title, date range, role)
                        prev_is_label = bool(para_buffer and para_buffer[-1].endswith(":"))
                        if prev_is_label:
                            para_buffer[-1] = f"{para_buffer[-1]} {line_str}"
                            para_sizes.append(avg_sz)
                            para_bolds.append(is_bold)
                            continue

                        is_short_entry_meta = (
                            len(line_str) <= 68
                            and not line_str.endswith((".", "!", "?", ","))
                            and (
                                is_bold
                                or bool(
                                    re.search(
                                        r"\b(19|20)\d{2}\b|\bPresent\b|CGPA|Intern|Engineer|Trainee|Developer",
                                        line_str,
                                        re.I,
                                    )
                                )
                            )
                        )
                        if is_short_entry_meta and para_buffer:
                            # Keep resume/entry sub-header lines clearly separated (not run-on)
                            para_buffer.append(line_str)
                            para_sizes.append(avg_sz)
                            para_bolds.append(is_bold)
                            continue

                        # 5. Otherwise unwrap soft-wrapped prose onto the previous line
                        if not para_buffer:
                            para_buffer.append(line_str)
                        elif para_buffer[-1].endswith("-") and line_str and line_str[0].islower():
                            para_buffer[-1] = para_buffer[-1][:-1] + line_str
                        elif (
                            para_buffer[-1].startswith(BULLET_PREFIXES)
                            or len(para_buffer[-1]) > 45
                            or not para_buffer[-1].endswith((".", "!", "?"))
                        ):
                            # Check if previous line was a short bold/date header; if so don't glue prose onto it
                            prev_was_short_meta = (
                                len(para_buffer[-1]) <= 68
                                and not para_buffer[-1].startswith(BULLET_PREFIXES)
                                and para_bolds
                                and para_bolds[-1]
                                and not is_bold
                            )
                            if prev_was_short_meta:
                                para_buffer.append(line_str)
                            else:
                                para_buffer[-1] = f"{para_buffer[-1]} {line_str}"
                        else:
                            para_buffer.append(line_str)

                        para_sizes.append(avg_sz)
                        para_bolds.append(is_bold)

                    _flush_para()

                page_text = "\n\n".join(structured_segments).strip()
                if not page_text:
                    page_text = _clean_text(page.get_text("text"))

                pages.append(
                    ParsedPage(
                        page_number=page_number,
                        text=page_text,
                        headings=headings,
                        section=headings[0] if headings else current_section,
                        blocks=blocks,
                        char_count=len(page_text),
                        token_estimate=_estimate_tokens(page_text),
                    )
                )

        return pages
