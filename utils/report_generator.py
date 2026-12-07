"""Download and report generator for CSV, Excel (.xlsx), Markdown, and ReportLab PDF exports."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from modules.bloom_classifier import BLOOM_LEVELS


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes."""
    if df is None or df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8")


def build_excel_workbook_bytes(
    questions_df: pd.DataFrame,
    analysis: dict[str, Any],
    groups: list[Any] | None = None,
) -> bytes:
    """Build a multi-sheet Excel (.xlsx) workbook using openpyxl."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        # Sheet 1: Overview KPIs
        kpi_rows = [
            {"Metric": "Total Papers Analyzed", "Value": analysis.get("total_papers", 0)},
            {"Metric": "Total Extracted Questions", "Value": analysis.get("total_questions", 0)},
            {"Metric": "Average Estimated Difficulty (1-10)", "Value": analysis.get("avg_difficulty", 0.0)},
            {"Metric": "Cognitive Balance Score (0-100)", "Value": analysis.get("balance", {}).get("score", 0)},
            {"Metric": "LOTS % (Remember + Understand)", "Value": analysis.get("balance", {}).get("lots_pct", 0.0)},
            {"Metric": "HOTS % (Apply + Analyze + Evaluate + Create)", "Value": analysis.get("balance", {}).get("hots_pct", 0.0)},
            {"Metric": "Repeated Question Groups", "Value": analysis.get("repeated_stats", {}).get("groups", 0)},
        ]
        pd.DataFrame(kpi_rows).to_excel(writer, sheet_name="Overview", index=False)

        # Sheet 2: Full Question Analysis
        if not questions_df.empty:
            export_cols = [
                c
                for c in [
                    "question_id",
                    "paper_name",
                    "question_number",
                    "original_text",
                    "cleaned_text",
                    "marks",
                    "unit",
                    "topic",
                    "concept",
                    "keywords",
                    "bloom_level",
                    "bloom_confidence",
                    "detected_verbs",
                    "difficulty_score",
                    "difficulty_category",
                    "similarity_group_id",
                    "similarity_score",
                    "similarity_type",
                    "review_status",
                ]
                if c in questions_df.columns
            ]
            questions_df[export_cols].to_excel(writer, sheet_name="Question Analysis", index=False)

        # Sheet 3: Bloom Summary
        bloom_rows = [
            {
                "Bloom Level": lvl,
                "Question Count": analysis.get("bloom_counts", {}).get(lvl, 0),
                "Percentage (%)": analysis.get("bloom_pct", {}).get(lvl, 0.0),
            }
            for lvl in BLOOM_LEVELS
        ]
        pd.DataFrame(bloom_rows).to_excel(writer, sheet_name="Bloom Taxonomy", index=False)

        # Sheet 4: Topic Summary
        topic_df = analysis.get("topic_summary", pd.DataFrame())
        if isinstance(topic_df, pd.DataFrame) and not topic_df.empty:
            topic_df.to_excel(writer, sheet_name="Topic Analysis", index=False)

        # Sheet 5: Unit Summary
        unit_df = analysis.get("unit_summary", pd.DataFrame())
        if isinstance(unit_df, pd.DataFrame) and not unit_df.empty:
            unit_df.to_excel(writer, sheet_name="Unit Analysis", index=False)

        # Sheet 6: Repeated Questions
        if groups:
            grp_rows = [
                {
                    "Group ID": g.group_id,
                    "Category": g.category,
                    "Occurrences": g.occurrence_count,
                    "Max Similarity (%)": g.max_similarity_pct,
                    "Source Papers": ", ".join(g.source_papers),
                    "Verification Status": g.verification_status,
                    "Sample Question": g.questions[0].get("original_text", "") if g.questions else "",
                }
                for g in groups
            ]
            pd.DataFrame(grp_rows).to_excel(writer, sheet_name="Repeated Questions", index=False)

    buf.seek(0)
    return buf.getvalue()


def build_markdown_report(
    questions_df: pd.DataFrame,
    analysis: dict[str, Any],
    groups: list[Any] | None = None,
    validation_summary: Optional[dict[str, Any]] = None,
) -> bytes:
    """Create a comprehensive Markdown analysis report."""
    papers = sorted(questions_df["paper_name"].unique().tolist()) if not questions_df.empty else []
    bal = analysis.get("balance", {})
    rep = analysis.get("repeated_stats", {})

    lines: list[str] = [
        "# AI-Based Question Paper Analyser — Complete Analysis Report",
        f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"**Source Papers ({len(papers)}):** {', '.join(papers) if papers else 'None'}",
        f"**Total Extracted Questions:** {analysis.get('total_questions', 0)}",
        "",
        "## 1. Executive Summary",
        f"- **Average Estimated Difficulty:** {analysis.get('avg_difficulty', 0)} / 10",
        f"- **Difficulty Breakdown:** Easy {analysis.get('diff_pct', {}).get('Easy', 0)}% | Moderate {analysis.get('diff_pct', {}).get('Moderate', 0)}% | Hard {analysis.get('diff_pct', {}).get('Hard', 0)}%",
        f"- **Cognitive Balance Score (Prototype):** {bal.get('score', 0)} / 100 — {bal.get('explanation', '')}",
        f"- **LOTS vs HOTS:** {bal.get('lots_pct', 0)}% LOTS vs {bal.get('hots_pct', 0)}% HOTS",
        f"- **Repeated Question Findings:** {rep.get('groups', 0)} group(s) covering {rep.get('repeated_questions', 0)} question(s) ({rep.get('exact_duplicates', 0)} exact, {rep.get('highly_similar', 0)} highly similar)",
        "",
        "## 2. Bloom's Taxonomy Distribution",
    ]
    for lvl in BLOOM_LEVELS:
        cnt = analysis.get("bloom_counts", {}).get(lvl, 0)
        pct = analysis.get("bloom_pct", {}).get(lvl, 0.0)
        lines.append(f"- **{lvl}:** {cnt} ({pct}%)")

    topic_df = analysis.get("topic_summary", pd.DataFrame())
    if isinstance(topic_df, pd.DataFrame) and not topic_df.empty:
        lines.append("\n## 3. Topic-Wise Breakdown (Historical Frequency)")
        for _, row in topic_df.head(15).iterrows():
            marks_txt = f", Marks: {row['total_marks']:g}" if analysis.get("has_marks_data") and row["marks_known_count"] > 0 else ""
            lines.append(
                f"- **{row['topic']}**: {int(row['question_count'])} question(s) ({row['share_pct']}%), Avg Est. Difficulty {row['avg_difficulty']}/10{marks_txt}"
            )

    if groups:
        lines.append("\n## 4. Repeated Question Groups")
        for g in groups:
            lines.append(
                f"- **{g.group_id}** [{g.category} | {g.max_similarity_pct}% | {g.occurrence_count}x | Status: {g.verification_status}] — Papers: {', '.join(g.source_papers)}"
            )

    if validation_summary:
        lines.append("\n## 5. Preliminary Benchmark Validation Results")
        for k, v in validation_summary.items():
            lines.append(f"- **{k}:** {v}")

    return "\n".join(lines).encode("utf-8")


def build_pdf_report(
    questions_df: pd.DataFrame,
    analysis: dict[str, Any],
    groups: list[Any] | None = None,
    validation_summary: Optional[dict[str, Any]] = None,
) -> bytes:
    """Generate a clean, vector-formatted academic PDF report using ReportLab."""
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    from reportlab.graphics.shapes import Drawing
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="AI-Based Question Paper Analyser Report",
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AppTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#4C1D95"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionH2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#5B21B6"),
        spaceBefore=12,
        spaceAfter=6,
    )
    body_style = ParagraphStyle("BodyCustom", parent=styles["BodyText"], fontSize=9.5, leading=13)

    papers = sorted(questions_df["paper_name"].unique().tolist()) if not questions_df.empty else []
    bal = analysis.get("balance", {})
    rep = analysis.get("repeated_stats", {})

    story: list[Any] = [
        Paragraph("AI-Based Question Paper Analyser", title_style),
        Paragraph(
            f"Comprehensive NLP Analysis Report &nbsp;|&nbsp; Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Normal"],
        ),
        Spacer(1, 10),
        Paragraph(f"<b>Source Papers ({len(papers)}):</b> {', '.join(papers) if papers else 'None'}", body_style),
        Paragraph(f"<b>Total Extracted Questions:</b> {analysis.get('total_questions', 0)}", body_style),
        Spacer(1, 10),
    ]

    # Summary KPI Table
    story.append(Paragraph("1. Analysis Summary", h2_style))
    summary_data = [
        ["Metric", "Measured Value"],
        ["Total Questions Analyzed", str(analysis.get("total_questions", 0))],
        ["Average Estimated Difficulty", f"{analysis.get('avg_difficulty', 0)} / 10"],
        [
            "Difficulty Distribution",
            f"Easy: {analysis.get('diff_pct', {}).get('Easy', 0)}% | "
            f"Moderate: {analysis.get('diff_pct', {}).get('Moderate', 0)}% | "
            f"Hard: {analysis.get('diff_pct', {}).get('Hard', 0)}%",
        ],
        ["Cognitive Balance Score (Prototype)", f"{bal.get('score', 0)} / 100 (LOTS {bal.get('lots_pct', 0)}% / HOTS {bal.get('hots_pct', 0)}%)"],
        [
            "Repeated Question Findings",
            f"{rep.get('groups', 0)} group(s) ({rep.get('exact_duplicates', 0)} exact, {rep.get('highly_similar', 0)} highly similar)",
        ],
    ]
    t_sum = Table(summary_data, colWidths=[6.2 * cm, 11.0 * cm])
    t_sum.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#7C3AED")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDD6FE")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#FAF8FF")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(t_sum)
    story.append(Spacer(1, 10))

    # Bloom Vector Bar Chart
    story.append(Paragraph("2. Bloom's Taxonomy Distribution", h2_style))
    bloom_vals = [analysis.get("bloom_counts", {}).get(lvl, 0) for lvl in BLOOM_LEVELS]
    if any(bloom_vals):
        drawing = Drawing(440, 155)
        bc = VerticalBarChart()
        bc.x = 40
        bc.y = 28
        bc.height = 105
        bc.width = 380
        bc.data = [bloom_vals]
        bc.categoryAxis.categoryNames = BLOOM_LEVELS
        bc.valueAxis.valueMin = 0
        bc.valueAxis.valueMax = max(bloom_vals) + 2
        bc.bars[0].fillColor = colors.HexColor("#7C3AED")
        drawing.add(bc)
        story.append(drawing)

    bloom_rows = [["Bloom Level", "Question Count", "Percentage"]]
    for lvl in BLOOM_LEVELS:
        bloom_rows.append(
            [
                lvl,
                str(analysis.get("bloom_counts", {}).get(lvl, 0)),
                f"{analysis.get('bloom_pct', {}).get(lvl, 0.0)}%",
            ]
        )
    t_bloom = Table(bloom_rows, colWidths=[6.0 * cm, 5.5 * cm, 5.7 * cm])
    t_bloom.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#6D28D9")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDD6FE")),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(t_bloom)

    # Top Topics
    topic_df = analysis.get("topic_summary", pd.DataFrame())
    if isinstance(topic_df, pd.DataFrame) and not topic_df.empty:
        story.append(Paragraph("3. Historically Frequent Topics", h2_style))
        topic_rows = [["Topic", "Questions", "Share", "Avg Est. Difficulty"]]
        for _, r in topic_df.head(10).iterrows():
            topic_rows.append(
                [
                    Paragraph(str(r["topic"]), body_style),
                    str(int(r["question_count"])),
                    f"{r['share_pct']}%",
                    f"{r['avg_difficulty']}/10",
                ]
            )
        t_top = Table(topic_rows, colWidths=[8.0 * cm, 3.0 * cm, 3.0 * cm, 3.2 * cm])
        t_top.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5B21B6")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#DDD6FE")),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(t_top)

    # Repeated Question Groups
    if groups:
        story.append(Paragraph("4. Repeated Question Findings", h2_style))
        for g in groups[:10]:
            sample = g.questions[0].get("original_text", "") if g.questions else ""
            story.append(
                Paragraph(
                    f"<b>{g.group_id}</b> ({g.category}, {g.max_similarity_pct}%, {g.occurrence_count} occurrences, "
                    f"Papers: {', '.join(g.source_papers)}) — {sample[:140]}",
                    body_style,
                )
            )

    # Validation results if available
    if validation_summary:
        story.append(Paragraph("5. Benchmark Validation Summary (Preliminary)", h2_style))
        for k, v in validation_summary.items():
            story.append(Paragraph(f"<b>{k}:</b> {v}", body_style))

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
