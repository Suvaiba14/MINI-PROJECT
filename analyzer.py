"""
analyzer.py
Backward-compatible analytical facade delegating to the modular NLP pipeline in modules/.
Preserves existing function signatures and curated DEMO_QUESTIONS while upgrading internals
to PyMuPDF, NLTK preprocessing, multi-verb Bloom classification, and D = 1 + 9(wbB + wlL + wmM).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from modules.bloom_classifier import BLOOM_LEVELS, BLOOM_PHRASES, BLOOM_VERBS, classify_bloom_question
from modules.concept_extractor import DEFAULT_TOPIC_KEYWORDS, extract_concepts_batch
from modules.difficulty_estimator import estimate_question_difficulty
from modules.pattern_analyzer import calculate_cognitive_balance, compute_pattern_analysis
from modules.pdf_extractor import extract_pdf_text
from modules.preprocessor import preprocess_question
from modules.question_segmenter import segment_questions

BLOOM_KEYWORDS = BLOOM_VERBS
TOPIC_KEYWORDS = DEFAULT_TOPIC_KEYWORDS

DEMO_QUESTIONS = [
    "Define normalization in DBMS and state its primary objectives.",
    "List the ACID properties of a database transaction.",
    "Explain the difference between clustered and non-clustered indexes with suitable examples.",
    "Describe how a foreign key maintains referential integrity between tables.",
    "Write an SQL query using an INNER JOIN to retrieve customer names and total order amounts for orders placed in 2024.",
    "Apply first and second normal forms to decompose a student registration table containing repeating groups.",
    "Compare normalization and denormalization strategies for a high-traffic analytical data warehouse.",
    "Analyze the execution plan of a slow-running SQL query and identify the performance bottleneck.",
    "Evaluate whether a NoSQL document database or a relational database is more suitable for a real-time hospital management system.",
    "Assess whether the given transaction schedule is safe for concurrent execution and justify your conclusion.",
    "Design a normalized relational database schema for an e-commerce platform including user orders, inventory, and payment tracking.",
    "Develop a disaster recovery and distributed transaction management strategy for an online banking system.",
]


def get_demo_questions() -> list[str]:
    """Returns the 12 curated realistic DBMS/CS questions."""
    return DEMO_QUESTIONS.copy()


def extract_questions(text: str) -> list[str]:
    """Extract question strings using the upgraded question segmenter."""
    return [seg.original_text for seg in segment_questions(text)]


def extract_text_from_pdf(file_obj: Any) -> str:
    """Extract text from PDF using PyMuPDF."""
    res = extract_pdf_text(file_obj)
    return res.full_text


def classify_bloom(question_text: str) -> tuple[str, str, str]:
    """Classify a question into Bloom's Taxonomy and return (level, detected_verb, reason)."""
    res = classify_bloom_question(question_text)
    verb_str = ", ".join(res.detected_verbs[:3]) if res.detected_verbs else "none"
    return res.bloom_level, verb_str, res.reason


def estimate_difficulty(question_text: str, bloom_level: str, marks: float | None = None) -> tuple[str, float, str]:
    """Estimate difficulty on 1-10 using D = 1 + 9(wbB + wlL + wmM)."""
    res = estimate_question_difficulty(question_text, bloom_level, marks=marks)
    return res.category, res.score, res.explanation


def analyze_question(q_num: int, question_text: str, marks: float | None = None) -> dict[str, Any]:
    """Analyze an individual question via the full modular NLP pipeline."""
    prep = preprocess_question(question_text)
    bloom_res = classify_bloom_question(question_text)
    diff_res = estimate_question_difficulty(question_text, bloom_res.bloom_level, marks=marks)
    concept_res = extract_concepts_batch([{"original_text": question_text}])[0]

    overall_reason = f"Bloom: {bloom_res.bloom_level} ({bloom_res.reason}) | Difficulty: {diff_res.category} ({diff_res.explanation})"
    return {
        "number": q_num,
        "question": question_text,
        "cleaned_text": prep.cleaned_text,
        "topic": concept_res.topic,
        "concept": concept_res.concept,
        "keywords": ", ".join(concept_res.keywords),
        "bloom_level": bloom_res.bloom_level,
        "bloom_confidence": bloom_res.confidence,
        "difficulty": diff_res.category,
        "difficulty_score": diff_res.score,
        "detected_verb": ", ".join(bloom_res.detected_verbs[:3]) or "none",
        "bloom_reason": bloom_res.reason,
        "difficulty_reason": diff_res.explanation,
        "overall_reason": overall_reason,
    }


def analyze_paper(questions: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Analyze a list of questions and return (DataFrame, summary_stats)."""
    if not questions:
        return pd.DataFrame(), {}
    rows = [analyze_question(i, q) for i, q in enumerate(questions, start=1)]
    df = pd.DataFrame(rows)
    df_pattern = df.rename(columns={"question": "original_text", "difficulty": "difficulty_category"})
    df_pattern["paper_name"] = "Analyzed Paper"
    df_pattern["marks"] = None
    df_pattern["unit"] = None
    summary = compute_pattern_analysis(df_pattern)
    stats = {
        "total_questions": summary["total_questions"],
        "avg_difficulty": summary["avg_difficulty"],
        "easy_pct": summary["diff_pct"]["Easy"],
        "mod_pct": summary["diff_pct"]["Moderate"],
        "hard_pct": summary["diff_pct"]["Hard"],
        "diff_counts": summary["diff_counts"],
        "bloom_counts": summary["bloom_counts"],
        "bloom_pct": summary["bloom_pct"],
        "topic_counts": df["topic"].value_counts().to_dict(),
    }
    return df, stats


def calculate_balance_score(df: pd.DataFrame, stats: dict[str, Any]) -> tuple[int, str, float, float]:
    """Compute Cognitive Balance Score (0-100) using bloom counts."""
    if df is None or df.empty or not stats:
        return 0, "No questions analyzed.", 0.0, 0.0
    bal = calculate_cognitive_balance(stats["bloom_counts"], stats["total_questions"])
    return bal["score"], bal["explanation"], bal["lots_pct"], bal["hots_pct"]


def generate_recommendations(
    df: pd.DataFrame, stats: dict[str, Any], balance_score: int, lots_pct: float, hots_pct: float
) -> list[dict[str, str]]:
    """Generate dynamic rule-based pedagogical recommendations."""
    if df is None or df.empty or not stats:
        return []
    recs: list[dict[str, str]] = []
    bloom_counts = stats["bloom_counts"]
    if lots_pct > 60:
        recs.append({
            "type": "warning",
            "title": "High Concentration of Recall / Conceptual Questions",
            "detail": f"{lots_pct}% of questions are at Remember/Understand levels. Practice Apply and Analyze problems as well.",
        })
    if bloom_counts.get("Create", 0) == 0 and bloom_counts.get("Evaluate", 0) == 0:
        recs.append({
            "type": "info",
            "title": "Limited Higher-Order Synthesis (Evaluate & Create)",
            "detail": "No Evaluate or Create questions detected in this paper.",
        })
    if stats.get("hard_pct", 0) > 45:
        recs.append({
            "type": "caution",
            "title": "High Proportion of Difficult Questions",
            "detail": f"Hard questions make up {stats['hard_pct']}% of this set.",
        })
    if not recs:
        recs.append({
            "type": "success",
            "title": "Balanced Question Distribution",
            "detail": f"Cognitive Balance Score is {balance_score}/100 with a healthy spread across tiers.",
        })
    return recs
