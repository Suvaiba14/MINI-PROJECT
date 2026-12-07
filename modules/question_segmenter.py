"""Question segmentation engine preserving question numbers, marks, units, and uncertain segments."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Recognise Unit / Module section headings
_UNIT_HEADING_RE = re.compile(
    r"^\s*(?:PART\s*[-–—:]?\s*[A-Z0-9]+\s*[-–—:]?\s*)?"
    r"((?:UNIT|MODULE|CHAPTER|SECTION)\s*[-–—:]?\s*(?:[IVX]+|\d+|[A-Z]))"
    r"(?:\s*[-–—:]\s*(.+))?\s*$",
    re.IGNORECASE,
)

# Recognise question starters: Q1., Q.1, Q1(a), Question 1:, 1., 1), 1(a), (a), (i), [1]
_QUESTION_START_RE = re.compile(
    r"^\s*("
    r"Q(?:uestion)?\s*\.?\s*\d+(?:\s*\([a-zA-Z0-9]+\)|[a-zA-Z])?\s*[\.:\-\)]?"
    r"|\d+\s*\([a-zA-Z0-9]+\)\s*[\.:\-\)]?"
    r"|\d+\s*[\.\)]\s+"
    r"|\[\d+\]\s+"
    r"|\([a-zA-Z]\)\s+"
    r"|\([ivxIVX]+\)\s+"
    r"|[a-zA-Z]\)\s+"
    r")(.+)$"
)

# Extract marks annotations: [5 Marks], (10M), (5 marks), [8], (06 Marks), Marks: 10
_MARKS_PATTERNS = [
    re.compile(r"[\(\[]\s*(\d+(?:\.\d+)?)\s*(?:marks?|m|pts?|points?)\s*[\)\]]", re.IGNORECASE),
    re.compile(r"\b(?:marks?|max\.?\s*marks?)\s*[:\-]\s*(\d+(?:\.\d+)?)\b", re.IGNORECASE),
    re.compile(r"\s[\(\[]\s*(\d{1,2})\s*[\)\]]\s*$"),
    re.compile(r"\s[-–—]\s*(\d{1,2})\s*(?:marks?|m)\s*$", re.IGNORECASE),
]

# Lines that are clearly exam-paper boilerplate rather than questions
_BOILERPLATE_RE = re.compile(
    r"^(?:time\s*:\s*|max\.?\s*marks\s*[:\-]|note\s*:\s*answer|instructions?\s*:|usn\b|reg\.?\s*no|semester\b|b\.?e\.?/|answer\s+any\s+|all\s+questions\s+carry|or$)",
    re.IGNORECASE,
)


@dataclass
class SegmentedQuestion:
    """Single extracted question candidate with metadata and uncertainty flag."""

    question_number: str
    original_text: str
    marks: Optional[float] = None
    unit: Optional[str] = None
    uncertain: bool = False
    uncertainty_note: str = ""


def _normalize_question_number(raw_num: str) -> str:
    cleaned = re.sub(r"\s+", "", raw_num).rstrip(".:-")
    if cleaned.endswith(")") and "(" not in cleaned:
        cleaned = cleaned[:-1]
    if cleaned.lower().startswith("question"):
        cleaned = "Q" + cleaned[8:]
    return cleaned or ""


def _extract_marks_and_clean_text(text: str) -> tuple[str, Optional[float]]:
    """Extract numeric marks if present and preserve clean question wording."""
    marks: Optional[float] = None
    working = text.strip()

    for pat in _MARKS_PATTERNS:
        match = pat.search(working)
        if match:
            try:
                val = float(match.group(1))
                if 0.5 <= val <= 100:
                    marks = val
                    working = (working[: match.start()] + " " + working[match.end() :]).strip()
                    break
            except ValueError:
                pass

    # Clean stray trailing separators after marks removal
    working = re.sub(r"\s+", " ", working).strip(" -–—\t")
    return working, marks


def _looks_like_question(text: str) -> bool:
    """Heuristic check for unnumbered lines that may still be questions."""
    if len(text.strip()) < 10:
        return False
    if _BOILERPLATE_RE.match(text.strip()):
        return False
    if "?" in text:
        return True
    first_words = text.lower().split()[:4]
    cues = {
        "define", "list", "state", "name", "identify", "explain", "describe",
        "discuss", "summarize", "summarise", "illustrate", "solve", "calculate",
        "demonstrate", "implement", "write", "compare", "differentiate",
        "distinguish", "analyze", "analyse", "examine", "evaluate", "justify",
        "assess", "critique", "design", "develop", "propose", "construct",
        "formulate", "what", "why", "how", "derive", "prove", "sketch",
    }
    return any(w.strip(",.:;?") in cues for w in first_words)


def segment_questions(raw_text: str) -> list[SegmentedQuestion]:
    """
    Segment raw paper text into individual questions.
    Preserves question numbers, marks, unit/module context, and flags uncertain lines
    rather than silently discarding them.
    """
    if not raw_text or not raw_text.strip():
        return []

    normalized_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [ln.strip() for ln in normalized_text.split("\n")]

    results: list[SegmentedQuestion] = []
    current_unit: Optional[str] = None
    current_num: Optional[str] = None
    current_buf: list[str] = []

    def flush_current() -> None:
        nonlocal current_num, current_buf
        if not current_buf:
            current_num = None
            return
        joined = re.sub(r"\s+", " ", " ".join(current_buf)).strip()
        clean_q, marks = _extract_marks_and_clean_text(joined)
        if len(clean_q) >= 4:
            uncertain = len(clean_q.split()) < 3 and "?" not in clean_q
            note = "Short segment — please verify completeness." if uncertain else ""
            results.append(
                SegmentedQuestion(
                    question_number=current_num or str(len(results) + 1),
                    original_text=clean_q,
                    marks=marks,
                    unit=current_unit,
                    uncertain=uncertain,
                    uncertainty_note=note,
                )
            )
        current_num = None
        current_buf = []

    unnumbered_candidates: list[tuple[str, Optional[str]]] = []

    for line in lines:
        if not line:
            continue

        # Check for Unit / Module heading
        unit_match = _UNIT_HEADING_RE.match(line)
        if unit_match and len(line) < 90:
            flush_current()
            unit_label = re.sub(r"\s+", " ", unit_match.group(1)).strip().title()
            # Preserve Roman numerals uppercase if e.g. Unit Ii -> Unit II
            unit_label = re.sub(
                r"\b([ivx]+)\b",
                lambda m: m.group(1).upper(),
                unit_label,
                flags=re.IGNORECASE,
            )
            current_unit = unit_label
            continue

        # Skip pure OR divider between choice questions
        if re.fullmatch(r"or", line, flags=re.IGNORECASE):
            flush_current()
            continue

        q_match = _QUESTION_START_RE.match(line)
        if q_match:
            flush_current()
            current_num = _normalize_question_number(q_match.group(1))
            current_buf = [q_match.group(2).strip()]
            continue

        if current_buf:
            # Continuation line unless it's clearly boilerplate
            if _BOILERPLATE_RE.match(line):
                flush_current()
            else:
                current_buf.append(line)
        else:
            if not _BOILERPLATE_RE.match(line) and len(line) >= 8:
                unnumbered_candidates.append((line, current_unit))

    flush_current()

    # If numbered patterns found nothing, or there are unnumbered question-like lines
    if not results:
        for idx, (cand, unit_ctx) in enumerate(unnumbered_candidates, start=1):
            clean_q, marks = _extract_marks_and_clean_text(cand)
            if len(clean_q) >= 6:
                is_q = _looks_like_question(clean_q)
                results.append(
                    SegmentedQuestion(
                        question_number=str(idx),
                        original_text=clean_q,
                        marks=marks,
                        unit=unit_ctx,
                        uncertain=not is_q,
                        uncertainty_note="" if is_q else "Unnumbered line — verify whether this is a question or header.",
                    )
                )
    else:
        # Preserve any unnumbered lines that clearly look like questions so nothing is silently lost
        existing_texts = {r.original_text.lower() for r in results}
        for cand, unit_ctx in unnumbered_candidates:
            clean_q, marks = _extract_marks_and_clean_text(cand)
            if _looks_like_question(clean_q) and clean_q.lower() not in existing_texts:
                results.append(
                    SegmentedQuestion(
                        question_number=f"U{len(results) + 1}",
                        original_text=clean_q,
                        marks=marks,
                        unit=unit_ctx,
                        uncertain=True,
                        uncertainty_note="Detected without explicit question number — please review.",
                    )
                )

    return results
