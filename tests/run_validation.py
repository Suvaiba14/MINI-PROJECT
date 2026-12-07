"""CLI script to execute full preliminary validation on benchmark_questions_100.csv and save metrics."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from modules.question_segmenter import segment_questions
from modules.validation import (
    evaluate_bloom_and_difficulty_on_csv,
    evaluate_question_extraction,
    evaluate_repeated_question_pairs,
)


def main() -> None:
    bench_csv = ROOT / "benchmark_questions_100.csv"
    out_csv = ROOT / "data" / "validation_metrics.csv"

    print("=== 1. Bloom & Difficulty Benchmark Evaluation ===")
    res = evaluate_bloom_and_difficulty_on_csv(bench_csv, save_output_path=out_csv)
    print(json.dumps(res["summary"], indent=2))

    print("\n=== 2. Question Extraction Sanity Validation (Sample Multi-Format Paper) ===")
    sample_paper = """
    UNIT I
    Q1. Define database normalization. (2 Marks)
    Q2. Explain the ACID properties of a transaction. [5 Marks]
    3. Compare 2NF and 3NF with an example. (6 Marks)
    4(a) Design a relational schema for a library system. (10 Marks)
    """
    gold = [
        "Define database normalization.",
        "Explain the ACID properties of a transaction.",
        "Compare 2NF and 3NF with an example.",
        "Design a relational schema for a library system.",
    ]
    preds = [s.original_text for s in segment_questions(sample_paper)]
    ext_metrics = evaluate_question_extraction(preds, gold)
    print(json.dumps(ext_metrics, indent=2))

    print("\n=== 3. Repeated Question Detection Sanity Validation ===")
    sim_qs = [
        {"paper_name": "P1", "original_text": "List the ACID properties of a database transaction."},
        {"paper_name": "P2", "original_text": "List the ACID properties of a database transaction"},
        {"paper_name": "P1", "original_text": "Explain database normalization and its objectives."},
        {"paper_name": "P2", "original_text": "Describe database normalization and state its objectives."},
        {"paper_name": "P2", "original_text": "Calculate average waiting time using FCFS CPU scheduling."},
    ]
    sim_metrics = evaluate_repeated_question_pairs(sim_qs, labeled_positive_pairs={(0, 1), (2, 3)}, similarity_threshold=0.55)
    print(json.dumps(sim_metrics, indent=2))


if __name__ == "__main__":
    main()
