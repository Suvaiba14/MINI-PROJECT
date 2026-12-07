"""Academic validation framework: Precision, Recall, F1, Accuracy, Cohen's Kappa, Spearman rho, and timing."""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, precision_score, recall_score

from modules.bloom_classifier import BLOOM_LEVELS, classify_bloom_question
from modules.difficulty_estimator import estimate_question_difficulty
from modules.preprocessor import preprocess_question
from modules.question_segmenter import segment_questions
from modules.similarity_detector import detect_repeated_questions, normalize_for_exact_match


def evaluate_question_extraction(predicted_texts: list[str], gold_texts: list[str]) -> dict[str, Any]:
    """
    Compare automatically extracted questions against manually segmented ground-truth questions.
    Uses normalized exact/high token-overlap matching to compute Precision, Recall, and F1.
    """
    pred_norm = [normalize_for_exact_match(t) for t in predicted_texts if t.strip()]
    gold_norm = [normalize_for_exact_match(t) for t in gold_texts if t.strip()]
    if not pred_norm or not gold_norm:
        return {"sample_count": len(gold_norm), "predicted_count": len(pred_norm), "precision": 0.0, "recall": 0.0, "f1": 0.0}

    matched_gold: set[int] = set()
    true_positives = 0
    for p in pred_norm:
        p_toks = set(p.split())
        best_idx = -1
        best_jaccard = 0.0
        for gi, g in enumerate(gold_norm):
            if gi in matched_gold:
                continue
            if p == g:
                best_idx = gi
                best_jaccard = 1.0
                break
            g_toks = set(g.split())
            union = p_toks | g_toks
            jacc = len(p_toks & g_toks) / len(union) if union else 0.0
            if jacc > best_jaccard:
                best_jaccard = jacc
                best_idx = gi
        if best_idx != -1 and best_jaccard >= 0.75:
            matched_gold.add(best_idx)
            true_positives += 1

    precision = true_positives / len(pred_norm)
    recall = true_positives / len(gold_norm)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "sample_count": len(gold_norm),
        "predicted_count": len(pred_norm),
        "true_positives": true_positives,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def evaluate_bloom_and_difficulty_on_csv(
    csv_path: str | Path,
    wb: float = 0.5,
    wl: float = 0.3,
    wm: float = 0.2,
    save_output_path: Optional[str | Path] = None,
) -> dict[str, Any]:
    """
    Evaluate Bloom classification (Accuracy, Cohen's Kappa, Macro-F1) and
    Difficulty estimation (Spearman correlation) on labeled benchmark CSV (e.g., benchmark_questions_100.csv).
    Never invents or alters benchmark labels.
    """
    df = pd.read_csv(csv_path)
    if df.empty:
        return {"error": "Benchmark CSV is empty."}

    t0 = time.perf_counter()
    y_true_bloom: list[str] = []
    y_pred_bloom: list[str] = []
    true_diff_scores: list[float] = []
    pred_diff_scores: list[float] = []
    pred_details: list[dict[str, Any]] = []

    for _, row in df.iterrows():
        q_text = str(row["Question"])
        true_bloom = str(row["Bloom Level"]).strip()
        true_diff = float(row["Difficulty Score"])

        # Preprocess + Bloom + Difficulty
        _ = preprocess_question(q_text)
        bloom_res = classify_bloom_question(q_text)
        diff_res = estimate_question_difficulty(
            question_text=q_text,
            bloom_level=bloom_res.bloom_level,
            marks=None,  # Benchmark CSV has no marks column; uses rescaled weights honestly
            wb=wb,
            wl=wl,
            wm=wm,
        )

        y_true_bloom.append(true_bloom)
        y_pred_bloom.append(bloom_res.bloom_level)
        true_diff_scores.append(true_diff)
        pred_diff_scores.append(diff_res.score)

        pred_details.append(
            {
                "Question": q_text,
                "True_Bloom": true_bloom,
                "Predicted_Bloom": bloom_res.bloom_level,
                "Bloom_Match": true_bloom == bloom_res.bloom_level,
                "Bloom_Confidence": bloom_res.confidence,
                "True_Difficulty_Score": true_diff,
                "Predicted_Difficulty_Score": diff_res.score,
            }
        )

    elapsed_sec = round(time.perf_counter() - t0, 4)

    acc = float(accuracy_score(y_true_bloom, y_pred_bloom))
    kappa = float(cohen_kappa_score(y_true_bloom, y_pred_bloom, labels=BLOOM_LEVELS))
    macro_f1 = float(f1_score(y_true_bloom, y_pred_bloom, labels=BLOOM_LEVELS, average="macro", zero_division=0))

    rho, p_val = spearmanr(true_diff_scores, pred_diff_scores)
    mae = float(sum(abs(a - b) for a, b in zip(true_diff_scores, pred_diff_scores)) / len(true_diff_scores))

    metrics_summary = {
        "Status": "Preliminary Benchmark Validation (Not final multi-university human study)",
        "Evaluated_Samples": len(df),
        "Bloom_Accuracy": round(acc, 4),
        "Bloom_Cohens_Kappa": round(kappa, 4),
        "Bloom_Macro_F1": round(macro_f1, 4),
        "Difficulty_Spearman_Rho": round(float(rho), 4),
        "Difficulty_Spearman_PValue": round(float(p_val), 6),
        "Difficulty_MAE": round(mae, 4),
        "Processing_Time_Seconds": elapsed_sec,
        "Throughput_Questions_Per_Sec": round(len(df) / elapsed_sec, 2) if elapsed_sec > 0 else 0.0,
    }

    if save_output_path:
        out_path = Path(save_output_path)
        os.makedirs(out_path.parent, exist_ok=True)
        pd.DataFrame([metrics_summary]).to_csv(out_path, index=False)
        detail_path = out_path.with_name(out_path.stem + "_details.csv")
        pd.DataFrame(pred_details).to_csv(detail_path, index=False)

    return {
        "summary": metrics_summary,
        "details_df": pd.DataFrame(pred_details),
    }


def evaluate_repeated_question_pairs(
    questions: list[dict[str, Any]],
    labeled_positive_pairs: set[tuple[int, int]],
    similarity_threshold: float = 0.70,
    use_semantic: bool = False,
) -> dict[str, Any]:
    """
    Evaluate repeated-question detector against manually labeled positive (duplicate/similar) index pairs.
    labeled_positive_pairs contains sorted (idx_a, idx_b) tuples.
    """
    t0 = time.perf_counter()
    indexed = [{**q, "question_id": idx} for idx, q in enumerate(questions)]
    sim_out = detect_repeated_questions(
        indexed,
        similarity_threshold=similarity_threshold,
        use_semantic=use_semantic,
    )
    elapsed = round(time.perf_counter() - t0, 4)

    pred_pairs: set[tuple[int, int]] = set()
    for p in sim_out.pairs:
        a, b = int(p.question_id_a), int(p.question_id_b)
        pred_pairs.add((min(a, b), max(a, b)))

    n = len(questions)
    all_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    y_true = [1 if pair in labeled_positive_pairs else 0 for pair in all_pairs]
    y_pred = [1 if pair in pred_pairs else 0 for pair in all_pairs]

    return {
        "total_pairs_evaluated": len(all_pairs),
        "labeled_positives": len(labeled_positive_pairs),
        "predicted_positives": len(pred_pairs),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "processing_time_seconds": elapsed,
    }


def evaluate_manual_review_agreement(questions_from_db: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """Compute agreement stats on manually reviewed/corrected questions stored in SQLite."""
    reviewed = [q for q in questions_from_db if q.get("review_status") in {"Verified", "Manually Corrected"}]
    if not reviewed:
        return None
    verified_count = sum(1 for q in reviewed if q.get("review_status") == "Verified")
    corrected_count = sum(1 for q in reviewed if q.get("review_status") == "Manually Corrected")
    return {
        "reviewed_samples": len(reviewed),
        "verified_unchanged": verified_count,
        "manually_corrected": corrected_count,
        "unmodified_agreement_rate": round(verified_count / len(reviewed), 4),
    }
