"""Shared helper utilities for text formatting and safe conversions."""

from __future__ import annotations

import re
from typing import Any, Optional


def clean_whitespace(text: str) -> str:
    """Collapse excessive whitespace while preserving single spaces."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def truncate_text(text: str, max_len: int = 90) -> str:
    """Truncate text cleanly at word boundary if longer than max_len."""
    if not text or len(text) <= max_len:
        return text or ""
    clipped = text[: max_len - 1].rsplit(" ", 1)[0]
    return (clipped or text[: max_len - 1]) + "…"


def safe_float(value: Any, default: Optional[float] = None) -> Optional[float]:
    """Convert a value to float safely, returning default if invalid or NaN."""
    if value is None or value == "":
        return default
    try:
        num = float(value)
        if num != num:  # NaN check
            return default
        return num
    except (TypeError, ValueError):
        return default


def format_marks_label(marks: Optional[float]) -> str:
    """Render marks cleanly (e.g., 5 instead of 5.0, or 'Not specified')."""
    if marks is None:
        return "Not specified"
    try:
        m = float(marks)
        if m != m:
            return "Not specified"
        return f"{int(m)} Marks" if m.is_integer() else f"{m:g} Marks"
    except (TypeError, ValueError):
        return "Not specified"
