"""Unit tests for concept extraction, Bloom classifier, difficulty model, similarity, and pattern analysis."""

from __future__ import annotations

import pandas as pd

from modules.bloom_classifier import BLOOM_LEVELS, classify_bloom_question
from modules.concept_extractor import extract_concepts_batch, parse_syllabus_text
from modules.difficulty_estimator import estimate_question_difficulty
from modules.pattern_analyzer import compute_pattern_analysis
from modules.similarity_detector import detect_repeated_questions


def test_bloom_classifier_all_six_levels_and_conflict():
    samples = {
        "Define primary key in DBMS.": "Remember",
        "Explain the working of a B-tree index.": "Understand",
        "Calculate the average waiting time using FCFS scheduling.": "Apply",
        "Compare and contrast 2NF and 3NF normalization.": "Analyze",
        "Evaluate whether NoSQL is suitable for a banking transaction system and justify.": "Evaluate",
        "Design a normalized relational database schema for an e-commerce platform.": "Create",
    }
    for q, expected in samples.items():
        res = classify_bloom_question(q)
        assert res.bloom_level == expected
        assert 0.0 <= res.confidence <= 1.0

    # Noun compound 'database design' must NOT misclassify 'Define database design.' as Create
    noun_res = classify_bloom_question("Define database design.")
    assert noun_res.bloom_level == "Remember"

    # Compound conflict: 'Define X and design Y' resolves to higher cognitive demand (Create)
    comp_res = classify_bloom_question("Define normalization and design a normalized schema for a library.")
    assert comp_res.bloom_level == "Create"
    assert len(comp_res.detected_verbs) >= 2


def test_difficulty_model_formula_with_and_without_marks():
    # With marks
    d_with = estimate_question_difficulty(
        "Design a distributed database architecture and justify trade-offs.",
        bloom_level="Create",
        marks=10.0,
        wb=0.5,
        wl=0.3,
        wm=0.2,
    )
    assert 1.0 <= d_with.score <= 10.0
    assert d_with.marks_used is True
    assert d_with.bloom_component == 1.0
    assert d_with.marks_component == 1.0
    assert d_with.effective_weights == {"wb": 0.5, "wl": 0.3, "wm": 0.2}

    # Without marks: wm excluded and wb, wl proportionally rescaled (0.5/0.8=0.625, 0.3/0.8=0.375)
    d_no_marks = estimate_question_difficulty(
        "Define DBMS.",
        bloom_level="Remember",
        marks=None,
        wb=0.5,
        wl=0.3,
        wm=0.2,
    )
    assert 1.0 <= d_no_marks.score <= 10.0
    assert d_no_marks.marks_used is False
    assert d_no_marks.marks_component is None
    assert abs(d_no_marks.effective_weights["wb"] - 0.625) < 1e-3
    assert abs(d_no_marks.effective_weights["wl"] - 0.375) < 1e-3


def test_concept_and_syllabus_mapping():
    syllabus = parse_syllabus_text("Unit 1: Database Normalization - 1nf, 2nf, 3nf, bcnf\nUnit 2: CPU Scheduling - fcfs, round robin")
    assert len(syllabus) == 2
    res = extract_concepts_batch(
        [
            {"original_text": "Apply 2NF and 3NF to decompose the relation."},
            {"original_text": "Calculate waiting time for Round Robin CPU scheduling."},
        ],
        syllabus_entries=syllabus,
    )
    assert res[0].unit == "Unit 1"
    assert "Normalization" in res[0].topic
    assert res[1].unit == "Unit 2"


def test_repeated_question_three_tiers():
    qs = [
        {"question_id": 1, "paper_name": "P1", "original_text": "List the ACID properties of a database transaction."},
        {"question_id": 2, "paper_name": "P2", "original_text": "List the ACID properties of a database transaction"},
        {"question_id": 3, "paper_name": "P2", "original_text": "Explain the ACID properties of a transaction in DBMS."},
        {"question_id": 4, "paper_name": "P2", "original_text": "Design a neural network architecture for image classification."},
    ]
    out = detect_repeated_questions(qs, similarity_threshold=0.55)
    assert len(out.groups) >= 1
    assert out.question_annotations[1][2] == "Exact Duplicate"
    assert out.question_annotations[2][2] == "Exact Duplicate"
    assert out.question_annotations[4][2] == "Unique"


def test_pattern_analysis_does_not_fabricate_missing_metadata():
    df = pd.DataFrame([
        {
            "paper_name": "P1",
            "original_text": "Define SQL.",
            "topic": "SQL & Queries",
            "unit": None,
            "marks": None,
            "bloom_level": "Remember",
            "difficulty_score": 2.0,
            "difficulty_category": "Easy",
            "similarity_type": "Unique",
            "similarity_group_id": None,
        }
    ])
    pa = compute_pattern_analysis(df)
    assert pa["has_marks_data"] is False
    assert pa["has_unit_data"] is False
    assert pa["marks_summary"].empty
