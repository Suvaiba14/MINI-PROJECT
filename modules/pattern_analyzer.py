"""Topic-wise, unit-wise, marks-wise, paper-wise, Bloom, and difficulty pattern analysis."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from modules.bloom_classifier import BLOOM_LEVELS


def filter_questions_df(
    df: pd.DataFrame,
    papers: list[str] | None = None,
    topics: list[str] | None = None,
    units: list[str] | None = None,
    marks: list[str] | None = None,
    difficulties: list[str] | None = None,
    bloom_levels: list[str] | None = None,
    search_query: str = "",
) -> pd.DataFrame:
    """Apply interactive multi-facet filters to a questions DataFrame."""
    if df.empty:
        return df.copy()

    filtered = df.copy()
    if papers:
        filtered = filtered[filtered["paper_name"].isin(papers)]
    if topics:
        filtered = filtered[filtered["topic"].isin(topics)]
    if units:
        unit_series = filtered["unit"].fillna("Unassigned").astype(str)
        filtered = filtered[unit_series.isin(units)]
    if marks:
        marks_labels = filtered["marks"].apply(
            lambda m: f"{int(m)} Marks" if pd.notna(m) and float(m).is_integer() else (f"{m} Marks" if pd.notna(m) else "Not specified")
        )
        filtered = filtered[marks_labels.isin(marks)]
    if difficulties:
        filtered = filtered[filtered["difficulty_category"].isin(difficulties)]
    if bloom_levels:
        filtered = filtered[filtered["bloom_level"].isin(bloom_levels)]
    if search_query and search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["original_text"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["topic"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["concept"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["keywords"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["paper_name"].fillna("").str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]
    return filtered


def calculate_cognitive_balance(bloom_counts: dict[str, int], total_q: int) -> dict[str, Any]:
    """
    Compute prototype Cognitive Balance Score (0-100) via normalized Shannon entropy,
    LOTS/HOTS ratio, and active Bloom tier coverage.
    """
    if total_q <= 0:
        return {"score": 0, "explanation": "No questions available.", "lots_pct": 0.0, "hots_pct": 0.0}

    lots_count = bloom_counts.get("Remember", 0) + bloom_counts.get("Understand", 0)
    hots_count = sum(bloom_counts.get(lvl, 0) for lvl in ["Apply", "Analyze", "Evaluate", "Create"])
    lots_pct = round((lots_count / total_q) * 100.0, 1)
    hots_pct = round((hots_count / total_q) * 100.0, 1)

    entropy = 0.0
    for cnt in bloom_counts.values():
        if cnt > 0:
            p = cnt / total_q
            entropy -= p * math.log(p)
    max_entropy = math.log(len(BLOOM_LEVELS))
    norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

    lots_ratio = lots_count / total_q
    if 0.25 <= lots_ratio <= 0.45:
        ratio_score = 1.0
    elif 0.15 <= lots_ratio <= 0.60:
        ratio_score = 0.8
    elif 0.10 <= lots_ratio <= 0.75:
        ratio_score = 0.6
    else:
        ratio_score = 0.35

    active_tiers = sum(1 for c in bloom_counts.values() if c > 0)
    tier_coverage = active_tiers / 6.0

    score = int(round((norm_entropy * 40.0) + (ratio_score * 40.0) + (tier_coverage * 20.0)))
    score = max(10, min(98, score))

    if score >= 80:
        explanation = "Well-balanced cognitive spread across foundational recall/understanding and higher-order problem solving."
    elif score >= 65:
        explanation = f"Moderate cognitive spread ({lots_pct}% LOTS, {hots_pct}% HOTS) across {active_tiers}/6 Bloom tiers."
    elif lots_pct > 65:
        explanation = f"Skewed toward lower-order recall and explanation ({lots_pct}% LOTS). Adding Apply/Analyze tasks improves balance."
    else:
        explanation = f"Uneven distribution across {active_tiers}/6 active Bloom levels."

    return {
        "score": score,
        "explanation": explanation,
        "lots_pct": lots_pct,
        "hots_pct": hots_pct,
        "active_tiers": active_tiers,
    }


def compute_pattern_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """
    Compute comprehensive pattern metrics strictly from actual question records.
    Clearly marks missing unit/marks metadata rather than fabricating values.
    """
    if df.empty:
        return {
            "total_questions": 0,
            "total_papers": 0,
            "avg_difficulty": 0.0,
            "diff_counts": {"Easy": 0, "Moderate": 0, "Hard": 0},
            "diff_pct": {"Easy": 0.0, "Moderate": 0.0, "Hard": 0.0},
            "bloom_counts": {lvl: 0 for lvl in BLOOM_LEVELS},
            "bloom_pct": {lvl: 0.0 for lvl in BLOOM_LEVELS},
            "balance": {"score": 0, "explanation": "No questions analyzed.", "lots_pct": 0.0, "hots_pct": 0.0, "active_tiers": 0},
            "topic_summary": pd.DataFrame(),
            "unit_summary": pd.DataFrame(),
            "marks_summary": pd.DataFrame(),
            "paper_summary": pd.DataFrame(),
            "has_marks_data": False,
            "has_unit_data": False,
            "repeated_stats": {"repeated_questions": 0, "exact_duplicates": 0, "highly_similar": 0, "groups": 0},
            "study_insights": [],
        }

    total_q = len(df)
    total_papers = int(df["paper_name"].nunique())
    avg_diff = round(float(df["difficulty_score"].astype(float).mean()), 2)

    diff_counts = {cat: int((df["difficulty_category"] == cat).sum()) for cat in ["Easy", "Moderate", "Hard"]}
    diff_pct = {cat: round((cnt / total_q) * 100.0, 1) for cat, cnt in diff_counts.items()}

    bloom_counts = {lvl: int((df["bloom_level"] == lvl).sum()) for lvl in BLOOM_LEVELS}
    bloom_pct = {lvl: round((cnt / total_q) * 100.0, 1) for lvl, cnt in bloom_counts.items()}
    balance = calculate_cognitive_balance(bloom_counts, total_q)

    # Marks availability check
    marks_numeric = pd.to_numeric(df["marks"], errors="coerce")
    has_marks_data = bool(marks_numeric.notna().any())
    df_calc = df.copy()
    df_calc["_marks_num"] = marks_numeric

    # Topic-wise summary
    topic_grp = (
        df_calc.groupby("topic", dropna=False)
        .agg(
            question_count=("original_text", "count"),
            avg_difficulty=("difficulty_score", "mean"),
            total_marks=("_marks_num", "sum"),
            marks_known_count=("_marks_num", "count"),
            papers_appeared=("paper_name", "nunique"),
        )
        .reset_index()
        .sort_values(["question_count", "total_marks"], ascending=[False, False])
    )
    topic_grp["avg_difficulty"] = topic_grp["avg_difficulty"].round(2)
    topic_grp["share_pct"] = ((topic_grp["question_count"] / total_q) * 100.0).round(1)

    # Unit-wise summary (only genuine units; unmapped clearly labeled)
    unit_series = df_calc["unit"].replace("", pd.NA)
    has_unit_data = bool(unit_series.notna().any())
    df_calc["_unit_label"] = unit_series.fillna("Not Specified")
    unit_grp = (
        df_calc.groupby("_unit_label")
        .agg(
            question_count=("original_text", "count"),
            avg_difficulty=("difficulty_score", "mean"),
            total_marks=("_marks_num", "sum"),
            marks_known_count=("_marks_num", "count"),
        )
        .reset_index()
        .rename(columns={"_unit_label": "unit"})
        .sort_values("question_count", ascending=False)
    )
    unit_grp["avg_difficulty"] = unit_grp["avg_difficulty"].round(2)

    # Marks-wise summary
    if has_marks_data:
        marks_known = df_calc[df_calc["_marks_num"].notna()].copy()
        marks_known["marks_bucket"] = marks_known["_marks_num"].apply(
            lambda m: f"{int(m)} Marks" if float(m).is_integer() else f"{m:g} Marks"
        )
        marks_grp = (
            marks_known.groupby(["_marks_num", "marks_bucket"])
            .agg(
                question_count=("original_text", "count"),
                avg_difficulty=("difficulty_score", "mean"),
            )
            .reset_index()
            .sort_values("_marks_num")
        )
        marks_grp["total_marks"] = marks_grp["_marks_num"] * marks_grp["question_count"]
        marks_grp["avg_difficulty"] = marks_grp["avg_difficulty"].round(2)
    else:
        marks_grp = pd.DataFrame()

    # Paper-wise comparison
    paper_rows = []
    for p_name, p_df in df_calc.groupby("paper_name", sort=False):
        p_total = len(p_df)
        p_hots = int(p_df["bloom_level"].isin(["Apply", "Analyze", "Evaluate", "Create"]).sum())
        p_marks = float(p_df["_marks_num"].sum()) if p_df["_marks_num"].notna().any() else None
        paper_rows.append(
            {
                "paper_name": p_name,
                "question_count": p_total,
                "avg_difficulty": round(float(p_df["difficulty_score"].mean()), 2),
                "hots_pct": round((p_hots / p_total) * 100.0, 1) if p_total else 0.0,
                "total_marks": round(p_marks, 1) if p_marks is not None else None,
                "repeated_count": int(p_df["similarity_type"].isin(["Exact Duplicate", "Highly Similar"]).sum())
                if "similarity_type" in p_df.columns
                else 0,
            }
        )
    paper_summary = pd.DataFrame(paper_rows)

    # Repeated question statistics
    sim_types = df["similarity_type"] if "similarity_type" in df.columns else pd.Series(["Unique"] * total_q)
    sim_groups = df["similarity_group_id"] if "similarity_group_id" in df.columns else pd.Series([None] * total_q)
    exact_cnt = int((sim_types == "Exact Duplicate").sum())
    high_sim_cnt = int((sim_types == "Highly Similar").sum())
    group_cnt = int(sim_groups.dropna().nunique())
    repeated_stats = {
        "repeated_questions": exact_cnt + high_sim_cnt,
        "exact_duplicates": exact_cnt,
        "highly_similar": high_sim_cnt,
        "groups": group_cnt,
    }

    # Data-driven study insights (honest historical observations)
    insights: list[str] = []
    if not topic_grp.empty:
        top_row = topic_grp.iloc[0]
        insights.append(
            f"Historically most frequent topic: **{top_row['topic']}** ({int(top_row['question_count'])} question(s), {top_row['share_pct']}% of analyzed items across {int(top_row['papers_appeared'])} paper(s))."
        )
    dominant_bloom = max(bloom_counts.items(), key=lambda x: x[1])
    if dominant_bloom[1] > 0:
        insights.append(
            f"Most common Bloom cognitive level: **{dominant_bloom[0]}** ({dominant_bloom[1]} question(s), {bloom_pct[dominant_bloom[0]]}%)."
        )
    insights.append(
        f"Overall estimated difficulty averages **{avg_diff}/10** ({diff_pct['Easy']}% Easy, {diff_pct['Moderate']}% Moderate, {diff_pct['Hard']}% Hard)."
    )
    if group_cnt > 0:
        insights.append(
            f"Detected **{group_cnt} repeated-question group(s)** involving {exact_cnt + high_sim_cnt} question(s) ({exact_cnt} exact, {high_sim_cnt} highly similar)."
        )
    if not has_marks_data:
        insights.append("Marks were not specified in the uploaded questions; difficulty weights automatically rescaled Bloom & length components.")
    if not has_unit_data:
        insights.append("Unit/module labels were not present in the papers or syllabus mapping; upload a syllabus or add unit tags to unlock unit-wise trends.")

    return {
        "total_questions": total_q,
        "total_papers": total_papers,
        "avg_difficulty": avg_diff,
        "diff_counts": diff_counts,
        "diff_pct": diff_pct,
        "bloom_counts": bloom_counts,
        "bloom_pct": bloom_pct,
        "balance": balance,
        "topic_summary": topic_grp,
        "unit_summary": unit_grp,
        "marks_summary": marks_grp,
        "paper_summary": paper_summary,
        "has_marks_data": has_marks_data,
        "has_unit_data": has_unit_data,
        "repeated_stats": repeated_stats,
        "study_insights": insights,
    }
