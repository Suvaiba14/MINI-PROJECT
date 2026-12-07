"""Unit tests for PyMuPDF extraction, question segmentation, and NLP preprocessing."""

from __future__ import annotations

import pymupdf

from modules.pdf_extractor import extract_pdf_text
from modules.preprocessor import preprocess_question
from modules.question_segmenter import segment_questions


def _build_multipage_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text(
        (50, 50),
        "UNIVERSITY EXAMINATION - DBMS\n"
        "UNIT I\n"
        "Q1. Define normalization in DBMS. (2 Marks)\n"
        "Q2. Explain the difference between clustered and non-clustered indexes. [6 Marks]\n"
        "Page 1 of 2",
    )
    p2 = doc.new_page()
    p2.insert_text(
        (50, 50),
        "UNIVERSITY EXAMINATION - DBMS\n"
        "UNIT II\n"
        "3. Compare 2NF and 3NF with suitable examples. (8 Marks)\n"
        "4(a) Design an ER diagram for a hospital management system. (10 Marks)\n"
        "Page 2 of 2",
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_pymupdf_multipage_and_header_footer_cleanup():
    pdf_bytes = _build_multipage_sample_pdf_bytes()
    res = extract_pdf_text(pdf_bytes)
    assert res.page_count == 2
    assert not res.requires_ocr
    assert "UNIVERSITY EXAMINATION - DBMS" in res.removed_headers_footers
    assert "Define normalization in DBMS" in res.full_text
    assert "Design an ER diagram" in res.full_text


def test_question_segmentation_numbers_marks_units():
    pdf_bytes = _build_multipage_sample_pdf_bytes()
    res = extract_pdf_text(pdf_bytes)
    segs = segment_questions(res.full_text)
    assert len(segs) == 4
    assert segs[0].question_number == "Q1"
    assert segs[0].marks == 2.0
    assert segs[0].unit == "Unit I"
    assert segs[2].question_number == "3"
    assert segs[2].marks == 8.0
    assert segs[2].unit == "Unit II"
    assert segs[3].question_number == "4(a)"
    assert segs[3].marks == 10.0


def test_scanned_pdf_detection():
    doc = pymupdf.open()
    doc.new_page()  # blank/image-only page with 0 text
    raw = doc.tobytes()
    doc.close()
    res = extract_pdf_text(raw)
    assert res.requires_ocr is True
    assert len(res.warnings) > 0


def test_preprocessor_preserves_original_and_lemmatizes():
    q = "Analyzing the functional dependencies in Databases!"
    prep = preprocess_question(q)
    assert prep.original_text == q
    assert prep.lowercased_text == q.lower()
    assert "database" in prep.lemmas
    assert "dependency" in prep.lemmas
    assert "the" not in prep.filtered_tokens
    assert "in" not in prep.filtered_tokens
