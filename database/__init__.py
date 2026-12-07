"""Database package for Question Paper Analyser."""

from database.models import (
    PaperRecord,
    QuestionRecord,
    SavedAnswerRecord,
    RevisionItemRecord,
    ReferenceDocumentRecord,
)
from database.database import DatabaseManager

__all__ = [
    "PaperRecord",
    "QuestionRecord",
    "SavedAnswerRecord",
    "RevisionItemRecord",
    "ReferenceDocumentRecord",
    "DatabaseManager",
]
