"""Mathematical difficulty estimation module implementing D = 1 + 9(wb*B + wl*L + wm*M)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from modules.bloom_classifier import BLOOM_LEVEL_TO_NUM
from modules.preprocessor import preprocess_question

DEFAULT_WEIGHTS = {
    "wb": 0.5,
    "wl": 0.3,
    "wm": 0.2,
}


@dataclass
class DifficultyResult:
    """Structured difficulty estimate (strictly labeled as an estimate)."""

    score: float
    category: str
    bloom_component: float
    length_component: float
    marks_component: Optional[float]
    effective_weights: dict[str, float]
    marks_used: bool
    explanation: str


def normalize_weights(wb: float, wl: float, wm: float) -> tuple[float, float, float]:
    """Ensure configurable weights are positive and sum strictly to 1.0."""
    wb = max(0.0, float(wb))
    wl = max(0.0, float(wl))
    wm = max(0.0, float(wm))
    total = wb + wl + wm
    if total <= 0:
        return 0.5, 0.3, 0.2
    return round(wb / total, 4), round(wl / total, 4), round(wm / total, 4)


def categorize_difficulty(score: float) -> str:
    """Map numeric estimated difficulty (1-10) to Easy / Moderate / Hard."""
    if score <= 3.5:
        return "Easy"
    if score <= 6.5:
        return "Moderate"
    return "Hard"


def estimate_question_difficulty(
    question_text: str,
    bloom_level: str,
    marks: Optional[float] = None,
    wb: float = 0.5,
    wl: float = 0.3,
    wm: float = 0.2,
    max_marks_reference: float = 10.0,
) -> DifficultyResult:
    """
    Calculate estimated difficulty on [1, 10] using:
        D = 1 + 9 * (wb * B + wl * L + wm * M)
    where:
      - B = (Bloom_level - 1) / 5 in [0, 1]
      - L = normalized question length & clause count in [0, 1]
      - M = normalized marks in [0, 1]
    If marks are unavailable, M is excluded and (wb, wl) are rescaled proportionally.
    """
    wb_n, wl_n, wm_n = normalize_weights(wb, wl, wm)

    # 1. Normalized Bloom component B in [0, 1]
    bloom_num = BLOOM_LEVEL_TO_NUM.get(bloom_level, 2)
    b_val = (bloom_num - 1) / 5.0

    # 2. Normalized length and clause count L in [0, 1]
    prep = preprocess_question(question_text)
    word_norm = min(prep.word_count / 35.0, 1.0)
    clause_norm = min(max(0, prep.clause_count - 1) / 4.0, 1.0)
    l_val = round(0.6 * word_norm + 0.4 * clause_norm, 4)

    # 3. Normalized marks M in [0, 1] (or rescale wb, wl when marks unavailable)
    marks_used = marks is not None and marks > 0
    if marks_used:
        denom = max(float(max_marks_reference), float(marks), 10.0)
        m_val: Optional[float] = round(min(float(marks) / denom, 1.0), 4)
        eff_wb, eff_wl, eff_wm = wb_n, wl_n, wm_n
        weighted_sum = eff_wb * b_val + eff_wl * l_val + eff_wm * m_val
    else:
        m_val = None
        denom_w = wb_n + wl_n
        if denom_w <= 0:
            eff_wb, eff_wl = 0.625, 0.375
        else:
            eff_wb = round(wb_n / denom_w, 4)
            eff_wl = round(wl_n / denom_w, 4)
        eff_wm = 0.0
        weighted_sum = eff_wb * b_val + eff_wl * l_val

    raw_score = 1.0 + 9.0 * weighted_sum
    score = round(max(1.0, min(10.0, raw_score)), 2)
    category = categorize_difficulty(score)

    if marks_used:
        factor_text = (
            f"B={b_val:.2f} ({bloom_level}, w={eff_wb:.2f}), "
            f"L={l_val:.2f} ({prep.word_count} words, {prep.clause_count} clause(s), w={eff_wl:.2f}), "
            f"M={m_val:.2f} ({marks:g} marks, w={eff_wm:.2f})"
        )
    else:
        factor_text = (
            f"B={b_val:.2f} ({bloom_level}, rescaled w={eff_wb:.3f}), "
            f"L={l_val:.2f} ({prep.word_count} words, {prep.clause_count} clause(s), rescaled w={eff_wl:.3f}); "
            "marks unavailable so wm excluded and remaining weights rescaled proportionally"
        )

    explanation = f"Estimated Difficulty: {score}/10 ({category}) via D = 1 + 9(wb*B + wl*L + wm*M) using {factor_text}."

    return DifficultyResult(
        score=score,
        category=category,
        bloom_component=round(b_val, 4),
        length_component=l_val,
        marks_component=m_val,
        effective_weights={"wb": eff_wb, "wl": eff_wl, "wm": eff_wm},
        marks_used=marks_used,
        explanation=explanation,
    )
