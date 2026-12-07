"""Typed data models for the Question Paper Analyser database."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PaperRecord:
    paper_id: Optional[int] = None
    paper_name: str = ""
    file_hash: str = ""
    source_type: str = "pdf"
    subject: str = ""
    page_count: int = 1
    extraction_warnings: str = ""
    uploaded_at: str = ""


@dataclass
class QuestionRecord:
    question_id: Optional[int] = None
    paper_id: int = 0
    paper_name: str = ""
    question_number: str = ""
    original_text: str = ""
    cleaned_text: str = ""
    marks: Optional[float] = None
    unit: Optional[str] = None
    topic: str = "General / Unmapped"
    concept: str = ""
    keywords: str = ""
    bloom_level: str = "Understand"
    bloom_confidence: float = 0.5
    detected_verbs: str = ""
    bloom_reason: str = ""
    difficulty_score: float = 4.0
    difficulty_category: str = "Moderate"
    difficulty_reason: str = ""
    similarity_group_id: Optional[str] = None
    similarity_score: Optional[float] = None
    similarity_type: str = "Unique"
    review_status: str = "Auto"
    created_at: str = ""


@dataclass
class SavedAnswerRecord:
    answer_id: Optional[int] = None
    question_id: Optional[int] = None
    question_text: str = ""
    subject: str = ""
    topic: str = ""
    paper_name: str = ""
    selected_marks: str = "5"
    answer_format: str = "5 marks"
    answer_style: str = "Exam-oriented"
    generated_answer: str = ""
    reference_source: str = "General Academic Knowledge"
    personal_notes: str = ""
    creation_timestamp: str = ""


@dataclass
class RevisionItemRecord:
    revision_id: Optional[int] = None
    question_id: int = 0
    reviewed: bool = False
    added_at: str = ""
    reviewed_at: Optional[str] = None


@dataclass
class ReferenceDocumentRecord:
    doc_id: Optional[int] = None
    doc_name: str = ""
    file_hash: str = ""
    doc_type: str = "notes"
    extracted_text: str = ""
    chunk_count: int = 0
    uploaded_at: str = ""
