"""PyMuPDF-based PDF text extraction with multi-page header/footer cleanup and OCR detection."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import BinaryIO, Union


@dataclass
class PDFExtractionResult:
    """Structured outcome of extracting text from a PDF document."""

    full_text: str = ""
    pages: list[str] = field(default_factory=list)
    page_count: int = 0
    removed_headers_footers: list[str] = field(default_factory=list)
    requires_ocr: bool = False
    ocr_available: bool = False
    ocr_attempted: bool = False
    warnings: list[str] = field(default_factory=list)
    engine_used: str = "PyMuPDF"


_PAGE_NUMBER_RE = re.compile(
    r"^(?:page\s*\d+(?:\s*(?:of|/)\s*\d+)?|\d+\s*/\s*\d+|[-–—]\s*\d+\s*[-–—]|p\.?\s*t\.?\s*o\.?|turn\s+over|\d{1,3})$",
    re.IGNORECASE,
)


def _check_ocr_available() -> bool:
    """Return True only if pytesseract and Tesseract binary are both available."""
    try:
        import pytesseract  # type: ignore

        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _detect_repeated_margin_lines(page_lines: list[list[str]]) -> set[str]:
    """Identify lines that repeat in the top/bottom 3 lines across multiple pages."""
    if len(page_lines) < 2:
        return set()

    candidate_counts: Counter[str] = Counter()
    for lines in page_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if not non_empty:
            continue
        margin_slice = set(non_empty[:3] + non_empty[-3:])
        for ln in margin_slice:
            # Never treat actual numbered questions as headers/footers
            if re.match(r"^(?:Q(?:uestion)?\s*\.?\s*\d+|\d+\s*[\.\):])", ln, re.IGNORECASE):
                continue
            if len(ln) <= 120:
                candidate_counts[ln] += 1

    threshold = max(2, (len(page_lines) + 1) // 2)
    return {ln for ln, cnt in candidate_counts.items() if cnt >= threshold}


def _clean_page_lines(lines: list[str], repeated_margins: set[str]) -> tuple[list[str], list[str]]:
    """Strip page-number lines and repeated headers/footers from a page."""
    kept: list[str] = []
    removed: list[str] = []
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        if not stripped:
            kept.append("")
            continue
        is_edge = idx < 3 or idx >= max(0, len(lines) - 3)
        if stripped in repeated_margins or (is_edge and _PAGE_NUMBER_RE.match(stripped)):
            removed.append(stripped)
            continue
        kept.append(raw.rstrip())
    return kept, removed


def extract_pdf_text(
    file_input: Union[bytes, bytearray, BinaryIO, str],
    try_ocr_if_scanned: bool = False,
) -> PDFExtractionResult:
    """
    Extract text from a multi-page PDF using PyMuPDF.
    Detects scanned/image-only PDFs and cleans repeated headers/footers/page numbers.
    """
    result = PDFExtractionResult()
    ocr_avail = _check_ocr_available()
    result.ocr_available = ocr_avail

    try:
        import pymupdf  # PyMuPDF
    except ImportError:
        result.warnings.append("PyMuPDF is not installed. Falling back to pypdf.")
        return _fallback_pypdf_extract(file_input, result)

    try:
        if isinstance(file_input, str):
            doc = pymupdf.open(file_input)
        elif isinstance(file_input, (bytes, bytearray)):
            doc = pymupdf.open(stream=bytes(file_input), filetype="pdf")
        else:
            if hasattr(file_input, "seek"):
                file_input.seek(0)
            raw_bytes = file_input.read()
            doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
    except Exception as exc:
        result.warnings.append(f"Unable to open PDF with PyMuPDF: {exc}")
        return result

    result.page_count = len(doc)
    raw_pages_lines: list[list[str]] = []
    image_pages = 0
    total_chars = 0

    for page in doc:
        text = page.get_text("text") or ""
        total_chars += len(text.strip())
        if len(text.strip()) < 30 and len(page.get_images()) > 0:
            image_pages += 1
        raw_pages_lines.append(text.splitlines())

    # Detect scanned PDF
    if result.page_count > 0 and (total_chars < 40 * result.page_count or image_pages == result.page_count):
        if total_chars < 50:
            result.requires_ocr = True
            if try_ocr_if_scanned and ocr_avail:
                result.ocr_attempted = True
                ocr_pages = _run_ocr_on_doc(doc)
                if any(p.strip() for p in ocr_pages):
                    result.pages = ocr_pages
                    result.full_text = "\n\n".join(ocr_pages)
                    result.warnings.append("Scanned PDF detected: text extracted via optional OCR.")
                    doc.close()
                    return result
                result.warnings.append("OCR attempted on scanned PDF, but readable text could not be recovered.")
            else:
                msg = (
                    "This PDF appears to be scanned or image-based (very little selectable text detected). "
                    + (
                        "Enable optional OCR to process it."
                        if ocr_avail
                        else "Optional OCR (Tesseract) is not installed on this system, so please run OCR externally or paste the question text directly."
                    )
                )
                result.warnings.append(msg)
            doc.close()
            return result

    doc.close()

    repeated_margins = _detect_repeated_margin_lines(raw_pages_lines)
    cleaned_pages: list[str] = []
    removed_all: list[str] = []

    for lines in raw_pages_lines:
        kept_lines, removed = _clean_page_lines(lines, repeated_margins)
        removed_all.extend(removed)
        page_str = "\n".join(kept_lines).strip()
        if page_str:
            cleaned_pages.append(page_str)

    result.pages = cleaned_pages
    result.full_text = "\n\n".join(cleaned_pages)
    result.removed_headers_footers = sorted(set(removed_all))
    return result


def _run_ocr_on_doc(doc) -> list[str]:
    """Optional OCR extraction using PyMuPDF pixmap + pytesseract."""
    import io
    from PIL import Image
    import pytesseract  # type: ignore

    pages_text: list[str] = []
    for page in doc:
        pix = page.get_pixmap(dpi=220)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        pages_text.append(pytesseract.image_to_string(img) or "")
    return pages_text


def _fallback_pypdf_extract(file_input: Union[bytes, bytearray, BinaryIO, str], result: PDFExtractionResult) -> PDFExtractionResult:
    """Fallback extractor if PyMuPDF is unavailable."""
    result.engine_used = "pypdf (fallback)"
    try:
        from pypdf import PdfReader
        import io

        if isinstance(file_input, (bytes, bytearray)):
            reader = PdfReader(io.BytesIO(file_input))
        else:
            if hasattr(file_input, "seek"):
                file_input.seek(0)
            reader = PdfReader(file_input)
        pages = [(p.extract_text() or "").strip() for p in reader.pages]
        result.page_count = len(pages)
        result.pages = [p for p in pages if p]
        result.full_text = "\n\n".join(result.pages)
        if not result.full_text.strip():
            result.requires_ocr = True
            result.warnings.append("No selectable text extracted from PDF; OCR may be required.")
    except Exception as exc:
        result.warnings.append(f"PDF extraction failed: {exc}")
    return result


def extract_reference_pages(file_input: Union[bytes, bytearray, BinaryIO, str], filename: str = "") -> tuple[str, int, list[str]]:
    """
    Extract text from uploaded study/reference material (PDF or plain text/markdown).
    Returns (text_with_page_markers, page_count, warnings).
    """
    lower = filename.lower()
    if lower.endswith((".txt", ".md")):
        if isinstance(file_input, (bytes, bytearray)):
            text = bytes(file_input).decode("utf-8", errors="ignore")
        elif isinstance(file_input, str):
            text = file_input
        else:
            if hasattr(file_input, "seek"):
                file_input.seek(0)
            raw = file_input.read()
            text = raw.decode("utf-8", errors="ignore") if isinstance(raw, (bytes, bytearray)) else str(raw)
        return text.strip(), 1, []

    res = extract_pdf_text(file_input)
    if res.requires_ocr and not res.full_text.strip():
        return "", res.page_count, res.warnings
    marked = "\n\n".join(f"[Section {i + 1}]\n{pg}" for i, pg in enumerate(res.pages))
    return marked or res.full_text, res.page_count, res.warnings
