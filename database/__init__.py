"""Database package for Question Paper Analyser with lazy submodule resolution."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "PaperRecord",
    "QuestionRecord",
    "SavedAnswerRecord",
    "RevisionItemRecord",
    "ReferenceDocumentRecord",
    "DatabaseManager",
    "compute_content_hash",
]

_MODEL_EXPORTS = {
    "PaperRecord",
    "QuestionRecord",
    "SavedAnswerRecord",
    "RevisionItemRecord",
    "ReferenceDocumentRecord",
}
_DB_EXPORTS = {"DatabaseManager", "compute_content_hash"}


def __getattr__(name: str) -> Any:
    if name in _MODEL_EXPORTS:
        module = import_module("database.models")
        return getattr(module, name)
    if name in _DB_EXPORTS:
        module = import_module("database.database")
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
