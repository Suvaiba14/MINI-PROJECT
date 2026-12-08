"""
AI-Based Question Paper Analyser — Student-Friendly Academic Workspace
Implements all 12 navigation views, 5 persistent themes, PyMuPDF extraction,
NLTK preprocessing, concept & syllabus mapping, multi-verb Bloom classification,
mathematical difficulty estimation, 3-level repeated question detection,
marks-calibrated Answer Support with reference retrieval, and academic validation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import re
from dotenv import load_dotenv

def clean_gemini_markdown(text):
    if not text:
        return ""

    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Repair common malformed inline LaTeX delimiters
    text = text.replace(r"\(", "$")
    text = text.replace(r"\)", "$")
    text = text.replace(r"\[", "$$")
    text = text.replace(r"\]", "$$")

    return text.strip()


load_dotenv(override=True)

from database.database import DatabaseManager, compute_content_hash
from modules.answer_generator import (
    ANSWER_FORMATS,
    ANSWER_STYLES,
    generate_question_answer,
    resolve_llm_config,
)
from modules.bloom_classifier import BLOOM_LEVELS, classify_bloom_question
from modules.concept_extractor import extract_concepts_batch, parse_syllabus_text
from modules.difficulty_estimator import estimate_question_difficulty, normalize_weights
from modules.pattern_analyzer import compute_pattern_analysis, filter_questions_df
from modules.pdf_extractor import extract_pdf_text, extract_reference_pages
from modules.preprocessor import preprocess_question
from modules.question_segmenter import SegmentedQuestion, segment_questions
from modules.similarity_detector import (
    detect_repeated_questions,
    is_sentence_transformers_available,
)
from modules.validation import (
    evaluate_bloom_and_difficulty_on_csv,
    evaluate_manual_review_agreement,
)
from utils.helpers import format_marks_label, truncate_text
from utils.report_generator import (
    build_excel_workbook_bytes,
    build_markdown_report,
    build_pdf_report,
    df_to_csv_bytes,
)
from utils.theme_manager import (
    DEFAULT_THEME,
    THEMES,
    get_theme,
    inject_theme_css,
    style_plotly_figure,
)

# =====================================================================
# PAGE CONFIG & DATABASE INITIALIZATION
# =====================================================================
st.set_page_config(
    page_title="AI-Based Question Paper Analyser",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES = [
    ("Home", "🏠"),
    ("Upload Papers", "📤"),
    ("My Question Bank", "📚"),
    ("Question Analysis", "🔬"),
    ("Bloom's Taxonomy", "🧠"),
    ("Difficulty Analysis", "⚖️"),
    ("Repeated Questions", "🔁"),
    ("Topic & Unit Analysis", "🗂️"),
    ("Answer Support", "✍️"),
    ("My Saved Answers", "🔖"),
    ("Reports & Downloads", "📥"),
    ("Settings", "⚙️"),
]
NAV_LABELS = [name for name, _ in NAV_PAGES]


@st.cache_resource
def get_db() -> DatabaseManager:
    return DatabaseManager()


db = get_db()


def init_session_state() -> None:
    saved_theme = db.get_setting("theme", DEFAULT_THEME)
    if saved_theme not in THEMES:
        saved_theme = DEFAULT_THEME

    resolved_cfg = resolve_llm_config()
    defaults = {
        "current_page": "Home",
        "theme_name": saved_theme,
        "user_name": db.get_setting("user_name", "Student"),
        "wb": float(db.get_setting("wb", 0.5)),
        "wl": float(db.get_setting("wl", 0.3)),
        "wm": float(db.get_setting("wm", 0.2)),
        "similarity_threshold": float(db.get_setting("similarity_threshold", 0.70)),
        "use_semantic": bool(db.get_setting("use_semantic", False)),
        "pending_extractions": [],  # Staging list before saving to DB
        "selected_answer_qid": None,
        "generated_answers_by_qid": {},  # Strictly keyed by question_id so answers never leak across questions
        "llm_api_key": "",
        "llm_model": db.get_setting("llm_model", None) or resolved_cfg["model"],
        "validation_result": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    # Sync model if session previously held default gpt-4o-mini while .env or Streamlit Secrets specifies Gemini/another model
    if db.get_setting("llm_model", None) is None and st.session_state.llm_model == "gpt-4o-mini" and resolved_cfg["model"] != "gpt-4o-mini":
        st.session_state.llm_model = resolved_cfg["model"]


init_session_state()
active_theme = inject_theme_css(st.session_state.theme_name)


# =====================================================================
# SHARED PIPELINE & DATA LOADING HELPERS
# =====================================================================
def refresh_similarity_in_db() -> Any:
    """Re-run 3-level repeated-question detection across all stored questions and persist annotations."""
    all_qs = db.list_questions()
    if not all_qs:
        return None
    verifications = db.get_similarity_verifications()
    sim_out = detect_repeated_questions(
        all_qs,
        similarity_threshold=st.session_state.similarity_threshold,
        use_semantic=st.session_state.use_semantic,
        verifications=verifications,
    )
    updates = []
    for q in all_qs:
        qid = q["question_id"]
        gid, score_pct, stype = sim_out.question_annotations.get(qid, (None, None, "Unique"))
        updates.append((qid, gid, score_pct, stype))
    db.bulk_update_similarity(updates)
    return sim_out


def analyze_and_save_paper(
    paper_name: str,
    file_hash: str,
    source_type: str,
    subject: str,
    page_count: int,
    warnings_str: str,
    segmented_rows: list[dict[str, Any]],
) -> tuple[bool, str]:
    """Run preprocessing, concept extraction, Bloom, difficulty, save to SQLite, and update similarity."""
    paper_id, is_new = db.create_paper(
        paper_name=paper_name,
        file_hash=file_hash,
        source_type=source_type,
        subject=subject,
        page_count=page_count,
        extraction_warnings=warnings_str,
    )
    if not is_new:
        return False, f"'{paper_name}' was already imported previously (duplicate import prevented)."

    syllabus_entries = db.list_syllabus()
    concepts = extract_concepts_batch(segmented_rows, syllabus_entries=syllabus_entries)
    wb, wl, wm = st.session_state.wb, st.session_state.wl, st.session_state.wm

    # Compute max marks scale across paper if marks are present
    marks_vals = [float(r["marks"]) for r in segmented_rows if r.get("marks") is not None and float(r["marks"]) > 0]
    max_marks_ref = max(marks_vals) if marks_vals else 10.0

    to_insert: list[dict[str, Any]] = []
    for row, c_res in zip(segmented_rows, concepts):
        orig_text = str(row["original_text"]).strip()
        if not orig_text:
            continue
        prep = preprocess_question(orig_text)
        bloom_res = classify_bloom_question(orig_text)
        marks_val = row.get("marks")
        diff_res = estimate_question_difficulty(
            question_text=orig_text,
            bloom_level=bloom_res.bloom_level,
            marks=marks_val,
            wb=wb,
            wl=wl,
            wm=wm,
            max_marks_reference=max_marks_ref,
        )
        unit_val = (str(row.get("unit") or "").strip() or c_res.unit) or None
        review_status = "Needs Review" if (bloom_res.needs_review or row.get("uncertain")) else "Auto"

        to_insert.append(
            {
                "paper_id": paper_id,
                "paper_name": paper_name,
                "question_number": str(row.get("question_number", "")).strip(),
                "original_text": orig_text,
                "cleaned_text": prep.cleaned_text,
                "marks": marks_val,
                "unit": unit_val,
                "topic": c_res.topic,
                "concept": c_res.concept,
                "keywords": ", ".join(c_res.keywords),
                "bloom_level": bloom_res.bloom_level,
                "bloom_confidence": bloom_res.confidence,
                "detected_verbs": ", ".join(bloom_res.detected_verbs),
                "bloom_reason": bloom_res.reason,
                "difficulty_score": diff_res.score,
                "difficulty_category": diff_res.category,
                "difficulty_reason": diff_res.explanation,
                "review_status": review_status,
            }
        )

    db.add_questions(to_insert)
    refresh_similarity_in_db()
    return True, f"Saved and analyzed {len(to_insert)} question(s) from '{paper_name}'."


def load_demo_papers() -> tuple[int, str]:
    """Load 2 realistic sample DBMS/CS question papers with repeated & overlapping questions for demonstration."""
    demo_p1 = """UNIT I - Database Fundamentals & Normalization
Q1. Define normalization in DBMS and state its primary objectives. (2 Marks)
Q2. List the ACID properties of a database transaction. (2 Marks)
Q3. Explain the difference between clustered and non-clustered indexes with suitable examples. (6 Marks)
Q4. Write an SQL query using an INNER JOIN to retrieve customer names and total order amounts for orders placed in 2024. (5 Marks)
Q5. Compare normalization and denormalization strategies for a high-traffic analytical data warehouse. (8 Marks)
Q6. Design a normalized relational database schema for an e-commerce platform including user orders, inventory, and payment tracking. (10 Marks)
"""
    demo_p2 = """UNIT II - Indexing, Transactions & Optimization
1. Explain normalization in DBMS and list its main goals. (2 Marks)
2. List the ACID properties of a database transaction. (2 Marks)
3. Describe how a foreign key maintains referential integrity between tables. (5 Marks)
4. Apply first and second normal forms to decompose a student registration table containing repeating groups. (6 Marks)
5. Analyze the execution plan of a slow-running SQL query and identify the performance bottleneck. (8 Marks)
6. Evaluate whether a NoSQL document database or a relational database is more suitable for a real-time hospital management system. (10 Marks)
"""
    added_count = 0
    for name, txt in [("Demo_DBMS_MidSem_2024", demo_p1), ("Demo_DBMS_EndSem_2025", demo_p2)]:
        segs = segment_questions(txt)
        rows = [
            {
                "question_number": s.question_number,
                "original_text": s.original_text,
                "marks": s.marks,
                "unit": s.unit,
                "uncertain": s.uncertain,
            }
            for s in segs
        ]
        ok, _ = analyze_and_save_paper(
            paper_name=name,
            file_hash=compute_content_hash(name + txt),
            source_type="demo",
            subject="Database Management Systems",
            page_count=1,
            warnings_str="",
            segmented_rows=rows,
        )
        if ok:
            added_count += 1
    return added_count, "Loaded demo sample papers." if added_count else "Demo papers are already in your Question Bank."


def get_questions_df() -> pd.DataFrame:
    rows = db.list_questions()
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def render_filter_bar(df: pd.DataFrame, key_prefix: str) -> pd.DataFrame:
    """Reusable multi-facet filter bar that updates all downstream charts and tables."""
    if df.empty:
        return df

    papers_opts = sorted(df["paper_name"].dropna().unique().tolist())
    topics_opts = sorted(df["topic"].dropna().unique().tolist())
    units_opts = sorted(df["unit"].fillna("Unassigned").astype(str).unique().tolist())
    marks_opts = sorted(
        df["marks"]
        .apply(lambda m: f"{int(m)} Marks" if pd.notna(m) and float(m).is_integer() else (f"{m} Marks" if pd.notna(m) else "Not specified"))
        .unique()
        .tolist()
    )
    diff_opts = ["Easy", "Moderate", "Hard"]
    bloom_opts = BLOOM_LEVELS

    with st.expander("🔍 Filter Questions (Updates Charts & Tables)", expanded=False):
        c1, c2, c3 = st.columns(3)
        with c1:
            sel_papers = st.multiselect("Paper", papers_opts, key=f"{key_prefix}_paper")
            sel_topics = st.multiselect("Topic", topics_opts, key=f"{key_prefix}_topic")
        with c2:
            sel_units = st.multiselect("Unit", units_opts, key=f"{key_prefix}_unit")
            sel_marks = st.multiselect("Marks", marks_opts, key=f"{key_prefix}_marks")
        with c3:
            sel_diff = st.multiselect("Difficulty", diff_opts, key=f"{key_prefix}_diff")
            sel_bloom = st.multiselect("Bloom Level", bloom_opts, key=f"{key_prefix}_bloom")

    return filter_questions_df(
        df,
        papers=sel_papers,
        topics=sel_topics,
        units=sel_units,
        marks=sel_marks,
        difficulties=sel_diff,
        bloom_levels=sel_bloom,
    )


def navigate_to(page_name: str) -> None:
    st.session_state.current_page = page_name
    st.rerun()


# =====================================================================
# SIDEBAR NAVIGATION
# =====================================================================
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding: 0.4rem 0.2rem 0.8rem 0.2rem;">
            <div style="font-size: 1.25rem; font-weight: 800; color: {active_theme['accent']};">🎓 StudyLens AI</div>
            <div style="font-size: 0.82rem; color: {active_theme['text_muted']};">Question Paper Analyser & Exam Companion</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for page_name, icon in NAV_PAGES:
        is_active = st.session_state.current_page == page_name
        btn_type = "primary" if is_active else "secondary"
        if st.button(f"{icon}  {page_name}", key=f"nav_{page_name}", use_container_width=True, type=btn_type):
            st.session_state.current_page = page_name
            st.rerun()

    st.markdown("---")
    all_papers_sb = db.list_papers()
    all_qs_sb = db.list_questions()
    saved_sb = db.list_saved_answers()
    st.caption(f"Theme: **{st.session_state.theme_name}**")
    st.caption(f"Papers: **{len(all_papers_sb)}** | Questions: **{len(all_qs_sb)}** | Saved Answers: **{len(saved_sb)}**")


# =====================================================================
# PAGE 1: HOME
# =====================================================================
def page_home() -> None:
    papers = db.list_papers()
    df = get_questions_df()
    saved_answers = db.list_saved_answers()
    recent_history = db.list_answer_history(limit=5)
    revision_items = db.list_revision_items()

    st.markdown(
        f"""
        <div class="hero-banner">
            <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:12px;">
                <div>
                    <div style="font-size:0.85rem; font-weight:700; color:{active_theme['accent']}; text-transform:uppercase; letter-spacing:0.06em;">
                        Intelligent Academic Study Workspace
                    </div>
                    <h1 style="margin:0.2rem 0 0.35rem 0; font-size:2rem;">Welcome back, {st.session_state.user_name}</h1>
                    <p style="margin:0; font-size:0.98rem; color:{active_theme['text_muted']}; max-width:740px;">
                        Analyse previous examination papers, spot repeated questions, understand Bloom's cognitive depth and estimated difficulty,
                        and generate marks-calibrated exam answers from your study notes.
                    </p>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    act1, act2, act3 = st.columns([1.3, 1.3, 1.2])
    with act1:
        if st.button("📤 Upload Question Papers", type="primary", use_container_width=True):
            navigate_to("Upload Papers")
    with act2:
        if st.button("✍️ Open Answer Support", use_container_width=True):
            navigate_to("Answer Support")
    with act3:
        if st.button("🚀 Load Sample Demo Papers", use_container_width=True):
            cnt, msg = load_demo_papers()
            if cnt > 0:
                st.success(msg)
            else:
                st.info(msg)
            st.rerun()

    if df.empty:
        st.markdown(
            f"""
            <div class="study-card" style="text-align:center; padding:2.4rem 1.5rem; margin-top:1rem;">
                <h3 style="margin-bottom:0.4rem;">Your Study Workspace is Ready</h3>
                <p style="color:{active_theme['text_muted']}; max-width:560px; margin:0 auto 1rem auto;">
                    No question papers have been uploaded yet. Upload one or more PDF question papers, paste questions,
                    or load the sample DBMS demo papers above to see real Bloom's Taxonomy, difficulty, and repeated-question analytics.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Real statistics from database
    analysis = compute_pattern_analysis(df)
    rep = analysis["repeated_stats"]

    st.markdown("### 📊 Study Snapshot")
    k1, k2, k3, k4, k5 = st.columns(5)
    cards = [
        (k1, len(papers), "Uploaded Papers", "Stored in SQLite"),
        (k2, analysis["total_questions"], "Extracted Questions", "Verified & indexed"),
        (k3, rep["groups"], "Repeated Groups", f"{rep['exact_duplicates']} exact • {rep['highly_similar']} similar"),
        (k4, f"{analysis['avg_difficulty']}/10", "Avg Est. Difficulty", f"Balance {analysis['balance']['score']}/100"),
        (k5, len(saved_answers), "Saved Answers", f"{len(revision_items)} in revision list"),
    ]
    for col, val, lbl, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-label">{lbl}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts Row
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("#### 🧠 Bloom's Taxonomy Overview")
        bloom_df = pd.DataFrame({
            "Bloom Level": BLOOM_LEVELS,
            "Count": [analysis["bloom_counts"][lvl] for lvl in BLOOM_LEVELS],
        })
        fig_b = px.bar(
            bloom_df,
            x="Bloom Level",
            y="Count",
            text="Count",
            color="Bloom Level",
            color_discrete_map=active_theme["bloom_colors"],
        )
        fig_b.update_traces(textposition="outside")
        fig_b.update_layout(showlegend=False)
        style_plotly_figure(fig_b, st.session_state.theme_name, height=320)
        st.plotly_chart(fig_b, use_container_width=True)

    with c_right:
        st.markdown("#### ⚖️ Estimated Difficulty Distribution")
        diff_df = pd.DataFrame({
            "Difficulty": ["Easy", "Moderate", "Hard"],
            "Count": [analysis["diff_counts"]["Easy"], analysis["diff_counts"]["Moderate"], analysis["diff_counts"]["Hard"]],
        })
        fig_d = px.pie(
            diff_df,
            names="Difficulty",
            values="Count",
            hole=0.5,
            color="Difficulty",
            color_discrete_map=active_theme["diff_colors"],
        )
        fig_d.update_traces(textinfo="percent+label")
        style_plotly_figure(fig_d, st.session_state.theme_name, height=320)
        st.plotly_chart(fig_d, use_container_width=True)

    # Frequent Topics + Recent Papers + Recent Answers
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.markdown("#### 🔥 Frequently Occurring Topics")
        st.caption("Based strictly on historical frequency in uploaded papers (not future exam predictions).")
        top_df = analysis["topic_summary"]
        if not top_df.empty:
            for _, r in top_df.head(6).iterrows():
                st.markdown(
                    f"""
                    <div class="study-card-soft" style="padding:0.65rem 0.9rem; margin-bottom:0.5rem;">
                        <strong>{r['topic']}</strong><br>
                        <span style="font-size:0.82rem; color:{active_theme['text_muted']};">
                            {int(r['question_count'])} question(s) ({r['share_pct']}%) • {int(r['papers_appeared'])} paper(s)
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_b:
        st.markdown("#### 📄 Recently Analysed Papers")
        for p in papers[:5]:
            st.markdown(
                f"""
                <div class="study-card-soft" style="padding:0.65rem 0.9rem; margin-bottom:0.5rem;">
                    <strong>{p['paper_name']}</strong><br>
                    <span style="font-size:0.82rem; color:{active_theme['text_muted']};">
                        {p['question_count']} questions • {p['source_type'].upper()} • {p['uploaded_at']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with col_c:
        st.markdown("#### ✍️ Recently Generated Answers")
        if recent_history:
            for h in recent_history[:5]:
                st.markdown(
                    f"""
                    <div class="study-card-soft" style="padding:0.65rem 0.9rem; margin-bottom:0.5rem;">
                        <strong>{truncate_text(h['question_text'], 68)}</strong><br>
                        <span style="font-size:0.82rem; color:{active_theme['text_muted']};">
                            {h['answer_format']} • {h['answer_style']} • {h['creation_timestamp']}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No answers generated yet. Select any question in **Answer Support** to generate a tailored exam answer.")


# =====================================================================
# PAGE 2: UPLOAD PAPERS
# =====================================================================
def page_upload_papers() -> None:
    st.title("📤 Upload Question Papers")
    st.caption("Upload one or multiple PDF question papers, or paste raw question text. Verify and edit extracted questions before saving.")

    with st.expander("📘 Optional: Upload or Update Course Syllabus for Topic & Unit Mapping", expanded=False):
        syl_text = st.text_area(
            "Paste syllabus (e.g., 'Unit 1: Database Normalization - 1NF, 2NF, 3NF, BCNF' or 'Unit | Topic | Keywords'):",
            height=120,
            key="upload_syllabus_box",
        )
        col_s1, col_s2 = st.columns(2)
        with col_s1:
            if st.button("Save Syllabus Mapping"):
                entries = parse_syllabus_text(syl_text)
                if entries:
                    db.replace_syllabus(entries)
                    st.success(f"Saved {len(entries)} syllabus topic(s). Future uploads and re-analysis can map units automatically.")
                else:
                    st.warning("Could not parse any syllabus topics. Check formatting.")
        with col_s2:
            existing_syl = db.list_syllabus()
            st.info(f"Currently stored syllabus entries: **{len(existing_syl)}**")

    tab_pdf, tab_paste = st.tabs(["📄 Upload PDF Papers (Multi-file)", "📝 Paste Question Text"])

    with tab_pdf:
        uploaded_files = st.file_uploader(
            "Choose one or more PDF question papers",
            type=["pdf"],
            accept_multiple_files=True,
        )
        col_opt1, col_opt2 = st.columns(2)
        with col_opt1:
            subject_pdf = st.text_input("Subject / Course Name (optional):", key="pdf_subject")
        with col_opt2:
            try_ocr = st.checkbox("Attempt optional OCR if PDF is scanned (requires Tesseract)", value=False)

        if uploaded_files and st.button("Extract Questions from Uploaded PDF(s)", type="primary"):
            staged: list[dict[str, Any]] = []
            for up in uploaded_files:
                raw_bytes = up.getvalue()
                with st.spinner(f"Extracting '{up.name}' with PyMuPDF..."):
                    res = extract_pdf_text(raw_bytes, try_ocr_if_scanned=try_ocr)

                for w in res.warnings:
                    st.warning(f"**{up.name}**: {w}")

                if res.requires_ocr and not res.full_text.strip():
                    st.error(f"**{up.name}** appears to be scanned and no readable text was recovered. Please paste text or run OCR externally.")
                    continue

                segs = segment_questions(res.full_text)
                if not segs:
                    st.warning(f"Text extracted from **{up.name}** ({res.page_count} page(s)), but no question boundaries matched automatically.")
                    continue

                staged.append(
                    {
                        "paper_name": Path(up.name).stem,
                        "file_hash": compute_content_hash(raw_bytes),
                        "source_type": "pdf",
                        "subject": subject_pdf.strip(),
                        "page_count": res.page_count,
                        "warnings": "; ".join(res.warnings),
                        "removed_headers": res.removed_headers_footers,
                        "rows": [
                            {
                                "keep": True,
                                "question_number": s.question_number,
                                "original_text": s.original_text,
                                "marks": s.marks,
                                "unit": s.unit or "",
                                "uncertain": s.uncertain,
                                "note": s.uncertainty_note,
                            }
                            for s in segs
                        ],
                    }
                )
            st.session_state.pending_extractions = staged
            if staged:
                st.success(f"Extracted candidate questions from {len(staged)} PDF(s). Review and edit below before saving!")

    with tab_paste:
        p_name = st.text_input("Paper Name / Year Label:", value="Custom_Paper_1", key="paste_paper_name")
        p_subj = st.text_input("Subject (optional):", key="paste_subject")
        p_text = st.text_area(
            "Paste full question paper text:",
            height=220,
            placeholder="Unit I\nQ1. Define database normalization. (2 Marks)\nQ2. Compare 2NF and 3NF with suitable examples. (6 Marks)",
        )
        if st.button("Extract Questions from Pasted Text", type="primary"):
            if not p_text.strip():
                st.warning("Please paste question text first.")
            else:
                segs = segment_questions(p_text)
                if not segs:
                    st.warning("Could not detect any question segments.")
                else:
                    st.session_state.pending_extractions = [
                        {
                            "paper_name": p_name.strip() or "Pasted_Paper",
                            "file_hash": compute_content_hash(p_name.strip() + p_text.strip()),
                            "source_type": "text",
                            "subject": p_subj.strip(),
                            "page_count": 1,
                            "warnings": "",
                            "removed_headers": [],
                            "rows": [
                                {
                                    "keep": True,
                                    "question_number": s.question_number,
                                    "original_text": s.original_text,
                                    "marks": s.marks,
                                    "unit": s.unit or "",
                                    "uncertain": s.uncertain,
                                    "note": s.uncertainty_note,
                                }
                                for s in segs
                            ],
                        }
                    ]
                    st.success(f"Segmented {len(segs)} question(s). Review and edit below before saving!")

    # Verification & Manual Editing Staging Area
    pending = st.session_state.pending_extractions
    if pending:
        st.markdown("---")
        st.subheader("📝 Verify, Edit & Confirm Extracted Questions")
        st.caption("Edit question wording, numbers, marks, or units directly. Uncheck 'keep' to remove non-question noise.")

        edited_batches: list[tuple[dict[str, Any], pd.DataFrame]] = []
        for idx, batch in enumerate(pending):
            st.markdown(f"#### Paper: `{batch['paper_name']}` ({batch['page_count']} page(s))")
            if batch["removed_headers"]:
                with st.expander("🧹 Cleaned repeated headers/footers/page numbers"):
                    st.write(batch["removed_headers"])

            stage_df = pd.DataFrame(batch["rows"])
            edited_df = st.data_editor(
                stage_df,
                key=f"stage_editor_{idx}",
                use_container_width=True,
                num_rows="dynamic",
                column_config={
                    "keep": st.column_config.CheckboxColumn("Keep", default=True),
                    "question_number": st.column_config.TextColumn("Q#", width="small"),
                    "original_text": st.column_config.TextColumn("Question Text", width="large"),
                    "marks": st.column_config.NumberColumn("Marks", min_value=0.0, max_value=100.0, step=1.0),
                    "unit": st.column_config.TextColumn("Unit / Module", width="small"),
                    "uncertain": st.column_config.CheckboxColumn("Uncertain", disabled=True),
                    "note": st.column_config.TextColumn("Extraction Note", disabled=True),
                },
            )
            edited_batches.append((batch, edited_df))

        col_save, col_discard = st.columns([2, 1])
        with col_save:
            if st.button("✅ Confirm & Run Full NLP Analysis", type="primary", use_container_width=True):
                msgs = []
                for batch, ed_df in edited_batches:
                    kept_rows = []
                    for _, r in ed_df.iterrows():
                        if r.get("keep", True) and str(r.get("original_text", "")).strip():
                            m_val = r.get("marks")
                            marks_clean = None if pd.isna(m_val) else float(m_val)
                            kept_rows.append(
                                {
                                    "question_number": str(r.get("question_number", "")),
                                    "original_text": str(r.get("original_text", "")).strip(),
                                    "marks": marks_clean,
                                    "unit": str(r.get("unit", "")).strip() or None,
                                    "uncertain": bool(r.get("uncertain", False)),
                                }
                            )
                    if kept_rows:
                        ok, msg = analyze_and_save_paper(
                            paper_name=batch["paper_name"],
                            file_hash=batch["file_hash"],
                            source_type=batch["source_type"],
                            subject=batch["subject"],
                            page_count=batch["page_count"],
                            warnings_str=batch["warnings"],
                            segmented_rows=kept_rows,
                        )
                        msgs.append((ok, msg))
                st.session_state.pending_extractions = []
                for ok, msg in msgs:
                    if ok:
                        st.success(msg)
                    else:
                        st.warning(msg)
        with col_discard:
            if st.button("🗑️ Discard Staged Extraction", use_container_width=True):
                st.session_state.pending_extractions = []
                st.rerun()

    # Stored Papers Management
    st.markdown("---")
    st.subheader("📚 Uploaded Papers in Database")
    papers = db.list_papers()
    if not papers:
        st.info("No papers stored yet.")
    else:
        for p in papers:
            c1, c2 = st.columns([4, 1])
            with c1:
                st.markdown(
                    f"**{p['paper_name']}** — {p['question_count']} question(s) | "
                    f"Type: `{p['source_type'].upper()}` | Subject: `{p['subject'] or 'Not set'}` | Uploaded: `{p['uploaded_at']}`"
                )
            with c2:
                if st.button("Delete Paper", key=f"del_paper_{p['paper_id']}"):
                    db.delete_paper(p["paper_id"])
                    refresh_similarity_in_db()
                    st.rerun()


# =====================================================================
# PAGE 3: MY QUESTION BANK (+ QUICK REVISION)
# =====================================================================
def page_question_bank() -> None:
    st.title("📚 My Question Bank & Quick Revision")
    df = get_questions_df()
    if df.empty:
        st.info("Your question bank is empty. Upload question papers first.")
        if st.button("Go to Upload Papers", type="primary"):
            navigate_to("Upload Papers")
        return

    tab_bank, tab_rev = st.tabs(["🗂️ All Extracted Questions", "⭐ Quick Revision List"])

    with tab_bank:
        c_search, c_sort = st.columns([2.2, 1])
        with c_search:
            q_search = st.text_input("🔎 Search questions, topics, concepts, or keywords:", key="qb_search")
        with c_sort:
            sort_opt = st.selectbox(
                "Sort by:",
                ["Newest Paper First", "Difficulty (High → Low)", "Difficulty (Low → High)", "Marks (High → Low)", "Bloom Level"],
            )

        filtered = render_filter_bar(df, "qb")
        filtered = filter_questions_df(filtered, search_query=q_search)

        if sort_opt == "Difficulty (High → Low)":
            filtered = filtered.sort_values("difficulty_score", ascending=False)
        elif sort_opt == "Difficulty (Low → High)":
            filtered = filtered.sort_values("difficulty_score", ascending=True)
        elif sort_opt == "Marks (High → Low)":
            filtered = filtered.sort_values("marks", ascending=False, na_position="last")
        elif sort_opt == "Bloom Level":
            order_map = {lvl: i for i, lvl in enumerate(BLOOM_LEVELS)}
            filtered = filtered.assign(_bo=filtered["bloom_level"].map(order_map)).sort_values("_bo").drop(columns=["_bo"])

        st.caption(f"Showing **{len(filtered)}** of **{len(df)}** questions.")
        if not filtered.empty:
            disp = filtered[
                [
                    "question_id",
                    "paper_name",
                    "question_number",
                    "original_text",
                    "marks",
                    "unit",
                    "topic",
                    "bloom_level",
                    "difficulty_score",
                    "similarity_type",
                ]
            ].rename(
                columns={
                    "question_id": "ID",
                    "paper_name": "Paper",
                    "question_number": "Q#",
                    "original_text": "Question",
                    "marks": "Marks",
                    "unit": "Unit",
                    "topic": "Topic",
                    "bloom_level": "Bloom",
                    "difficulty_score": "Est. Diff",
                    "similarity_type": "Similarity",
                }
            )
            st.dataframe(disp, use_container_width=True, hide_index=True)

            st.markdown("---")
            st.markdown("#### 🛠️ Question Actions (Edit, Delete, Revision, Answer Support)")
            q_options = {
                int(r["question_id"]): f"[{r['paper_name']} • Q{r['question_number']}] {truncate_text(r['original_text'], 85)}"
                for _, r in filtered.iterrows()
            }
            sel_qid = st.selectbox("Select a question:", list(q_options.keys()), format_func=lambda k: q_options[k], key="qb_action_sel")
            sel_row = db.get_question(sel_qid)
            if sel_row:
                b1, b2, b3 = st.columns(3)
                with b1:
                    if st.button("✍️ Generate Answer for This Question", type="primary", use_container_width=True):
                        st.session_state.selected_answer_qid = sel_qid
                        navigate_to("Answer Support")
                with b2:
                    if st.button("⭐ Add to Quick Revision", use_container_width=True):
                        db.add_to_revision(sel_qid)
                        st.success("Added to Quick Revision list!")
                with b3:
                    if st.button("🗑️ Delete Question", use_container_width=True):
                        db.delete_question(sel_qid)
                        refresh_similarity_in_db()
                        st.rerun()

                with st.expander("✏️ Edit Question Metadata & Recompute Difficulty"):
                    new_text = st.text_area("Original Text", value=sel_row["original_text"], key=f"edit_txt_{sel_qid}")
                    ec1, ec2, ec3, ec4 = st.columns(4)
                    with ec1:
                        new_qnum = st.text_input("Q#", value=sel_row.get("question_number") or "", key=f"edit_qn_{sel_qid}")
                    with ec2:
                        curr_m = sel_row.get("marks")
                        new_marks_str = st.text_input("Marks (blank if none)", value="" if curr_m is None else str(curr_m), key=f"edit_m_{sel_qid}")
                    with ec3:
                        new_unit = st.text_input("Unit", value=sel_row.get("unit") or "", key=f"edit_u_{sel_qid}")
                    with ec4:
                        new_topic = st.text_input("Topic", value=sel_row.get("topic") or "", key=f"edit_t_{sel_qid}")

                    new_bloom = st.selectbox(
                        "Bloom Level",
                        BLOOM_LEVELS,
                        index=BLOOM_LEVELS.index(sel_row["bloom_level"]) if sel_row["bloom_level"] in BLOOM_LEVELS else 1,
                        key=f"edit_b_{sel_qid}",
                    )
                    if st.button("Save Changes", key=f"save_edit_{sel_qid}"):
                        parsed_marks = float(new_marks_str.strip()) if new_marks_str.strip() else None
                        prep = preprocess_question(new_text)
                        diff_res = estimate_question_difficulty(
                            new_text, new_bloom, marks=parsed_marks, wb=st.session_state.wb, wl=st.session_state.wl, wm=st.session_state.wm
                        )
                        db.update_question(
                            sel_qid,
                            {
                                "question_number": new_qnum.strip(),
                                "original_text": new_text.strip(),
                                "cleaned_text": prep.cleaned_text,
                                "marks": parsed_marks,
                                "unit": new_unit.strip() or None,
                                "topic": new_topic.strip() or "General / Unmapped",
                                "bloom_level": new_bloom,
                                "difficulty_score": diff_res.score,
                                "difficulty_category": diff_res.category,
                                "difficulty_reason": diff_res.explanation,
                                "review_status": "Manually Corrected",
                            },
                        )
                        refresh_similarity_in_db()
                        st.success("Question updated and difficulty recalculated!")
                        st.rerun()

    with tab_rev:
        rev_items = db.list_revision_items()
        if not rev_items:
            st.info("Your Quick Revision list is empty. Add questions from the Question Bank tab.")
        else:
            reviewed_cnt = sum(1 for item in rev_items if item["reviewed"])
            st.markdown(f"**Revision Progress:** {reviewed_cnt} / {len(rev_items)} reviewed")
            for item in rev_items:
                qid = item["question_id"]
                with st.container():
                    st.markdown(
                        f"""
                        <div class="study-card-soft">
                            <span class="pill-badge">{item['paper_name']} • Q{item['question_number']}</span>
                            <span class="pill-badge">{item['bloom_level']}</span>
                            <span class="pill-badge">{format_marks_label(item.get('marks'))}</span>
                            <div style="margin-top:0.45rem; font-weight:600;">{item['original_text']}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    rc1, rc2, rc3 = st.columns([1.2, 1.5, 1])
                    with rc1:
                        is_done = bool(item["reviewed"])
                        lbl = "✅ Marked Reviewed (Undo)" if is_done else "☑️ Mark as Reviewed"
                        if st.button(lbl, key=f"rev_tog_{qid}"):
                            db.toggle_revision_reviewed(qid, not is_done)
                            st.rerun()
                    with rc2:
                        if st.button("✍️ Answer Support", key=f"rev_ans_{qid}"):
                            st.session_state.selected_answer_qid = qid
                            navigate_to("Answer Support")
                    with rc3:
                        if st.button("Remove", key=f"rev_rem_{qid}"):
                            db.remove_from_revision(qid)
                            st.rerun()


# =====================================================================
# PAGE 4: QUESTION ANALYSIS (NLP PREPROCESSING & CONCEPT INSPECTION)
# =====================================================================
def page_question_analysis() -> None:
    st.title("🔬 Question Analysis & NLP Pipeline Inspector")
    st.caption("Inspect preprocessing (normalization, tokenization, stop-word removal, NLTK lemmatization), concepts, Bloom cues, and difficulty factors.")

    df = get_questions_df()
    if df.empty:
        st.info("No questions available. Upload question papers first.")
        return

    filtered = render_filter_bar(df, "qa")
    if filtered.empty:
        st.warning("No questions match the current filters.")
        return

    q_map = {
        int(r["question_id"]): f"[{r['paper_name']} • Q{r['question_number']}] {truncate_text(r['original_text'], 90)}"
        for _, r in filtered.iterrows()
    }
    sel_qid = st.selectbox("Select question to inspect:", list(q_map.keys()), format_func=lambda k: q_map[k])
    q_row = db.get_question(sel_qid)
    if not q_row:
        return

    prep = preprocess_question(q_row["original_text"])
    bloom_live = classify_bloom_question(q_row["original_text"])

    st.markdown(
        f"""
        <div class="study-card">
            <div style="font-size:0.82rem; color:{active_theme['text_muted']};">
                {q_row['paper_name']} • Question {q_row['question_number']} • {format_marks_label(q_row.get('marks'))}
            </div>
            <h3 style="margin-top:0.3rem;">{q_row['original_text']}</h3>
            <span class="pill-badge">Topic: {q_row['topic']}</span>
            <span class="pill-badge">Concept: {q_row['concept']}</span>
            <span class="pill-badge">Unit: {q_row['unit'] or 'Not specified'}</span>
            <span class="pill-badge">Bloom: {q_row['bloom_level']} ({int(round(q_row['bloom_confidence']*100))}%)</span>
            <span class="pill-badge">Est. Difficulty: {q_row['difficulty_score']}/10 ({q_row['difficulty_category']})</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 🧹 NLP Preprocessing Stages")
        st.markdown(f"- **Original Question (preserved):** {prep.original_text}")
        st.markdown(f"- **Normalized & Lowercased:** `{prep.lowercased_text}`")
        st.markdown(f"- **Tokens ({len(prep.tokens)}):** `{', '.join(prep.tokens)}`")
        st.markdown(f"- **After Stop-word Removal:** `{', '.join(prep.filtered_tokens)}`")
        st.markdown(f"- **Lemmatized / Cleaned Text ({prep.engine.upper()}):** `{prep.cleaned_text}`")
        st.markdown(f"- **Keywords:** `{q_row['keywords']}`")

    with c2:
        st.markdown("#### 🧠 Bloom & Difficulty Reasoning")
        st.markdown(f"- **Predicted Bloom Level:** `{q_row['bloom_level']}` (Confidence: `{q_row['bloom_confidence']:.2f}`)")
        st.markdown(f"- **Detected Action Verbs / Cues:** `{q_row['detected_verbs'] or 'None'}`")
        st.markdown(f"- **Bloom Rationale:** {q_row['bloom_reason']}")
        if bloom_live.needs_review:
            st.warning("Review Recommended: Ambiguous or weak action verb cues detected.")
        st.markdown(f"- **Estimated Difficulty:** `{q_row['difficulty_score']}/10` (`{q_row['difficulty_category']}`)")
        st.markdown(f"- **Factor Breakdown:** {q_row['difficulty_reason']}")


# =====================================================================
# PAGE 5: BLOOM'S TAXONOMY
# =====================================================================
def page_bloom_taxonomy() -> None:
    st.title("🧠 Bloom's Taxonomy Analysis")
    df = get_questions_df()
    if df.empty:
        st.info("Upload question papers to view Bloom's Taxonomy analytics.")
        return

    filtered = render_filter_bar(df, "bloom")
    analysis = compute_pattern_analysis(filtered)
    if filtered.empty:
        st.warning("No questions match the selected filters.")
        return

    bal = analysis["balance"]
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">{bal["score"]}/100</div><div class="kpi-label">Cognitive Balance Score</div><div class="kpi-sub">Prototype analytical indicator</div></div>', unsafe_allow_html=True)
    with m2:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">{bal["lots_pct"]}%</div><div class="kpi-label">LOTS (Remember & Understand)</div><div class="kpi-sub">Foundational cognitive load</div></div>', unsafe_allow_html=True)
    with m3:
        st.markdown(f'<div class="kpi-card"><div class="kpi-value">{bal["hots_pct"]}%</div><div class="kpi-label">HOTS (Apply → Create)</div><div class="kpi-sub">Higher-order problem solving</div></div>', unsafe_allow_html=True)

    st.info(bal["explanation"])

    c1, c2 = st.columns(2)
    with c1:
        bloom_df = pd.DataFrame({
            "Bloom Level": BLOOM_LEVELS,
            "Questions": [analysis["bloom_counts"][l] for l in BLOOM_LEVELS],
            "Percentage": [analysis["bloom_pct"][l] for l in BLOOM_LEVELS],
        })
        fig = px.bar(
            bloom_df,
            x="Bloom Level",
            y="Questions",
            text="Questions",
            color="Bloom Level",
            color_discrete_map=active_theme["bloom_colors"],
            title="Question Count by Bloom Level",
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(showlegend=False)
        style_plotly_figure(fig, st.session_state.theme_name)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        lh_df = pd.DataFrame({
            "Order": ["LOTS (Remember, Understand)", "HOTS (Apply, Analyze, Evaluate, Create)"],
            "Percentage": [bal["lots_pct"], bal["hots_pct"]],
        })
        fig_lh = px.pie(
            lh_df,
            names="Order",
            values="Percentage",
            hole=0.5,
            color_discrete_sequence=[active_theme["secondary_accent"], active_theme["accent"]],
            title="LOTS vs HOTS Balance",
        )
        style_plotly_figure(fig_lh, st.session_state.theme_name)
        st.plotly_chart(fig_lh, use_container_width=True)

    # Review & Manual Override Section
    st.markdown("---")
    st.subheader("🔎 Review & Correct Bloom Classifications")
    needs_rev = filtered[(filtered["bloom_confidence"] < 0.65) | (filtered["review_status"] == "Needs Review")]
    st.caption(f"Questions flagged for low confidence / overlapping verbs: **{len(needs_rev)}** (all {len(filtered)} filtered questions editable below).")

    target_df = needs_rev if not needs_rev.empty else filtered
    q_choices = {
        int(r["question_id"]): f"[{r['bloom_level']} | conf {r['bloom_confidence']:.2f}] {truncate_text(r['original_text'], 85)}"
        for _, r in target_df.iterrows()
    }
    sel_id = st.selectbox("Select question to verify/correct Bloom label:", list(q_choices.keys()), format_func=lambda k: q_choices[k])
    row = db.get_question(sel_id)
    if row:
        col_b1, col_b2, col_b3 = st.columns([2, 1, 1])
        with col_b1:
            new_lvl = st.selectbox("Correct Bloom Level:", BLOOM_LEVELS, index=BLOOM_LEVELS.index(row["bloom_level"]))
        with col_b2:
            if st.button("Save Correction", type="primary", use_container_width=True):
                diff_res = estimate_question_difficulty(
                    row["original_text"], new_lvl, marks=row.get("marks"), wb=st.session_state.wb, wl=st.session_state.wl, wm=st.session_state.wm
                )
                db.update_question(
                    sel_id,
                    {
                        "bloom_level": new_lvl,
                        "bloom_confidence": 1.0,
                        "bloom_reason": f"Manually corrected by reviewer to {new_lvl}.",
                        "difficulty_score": diff_res.score,
                        "difficulty_category": diff_res.category,
                        "difficulty_reason": diff_res.explanation,
                        "review_status": "Manually Corrected",
                    },
                )
                st.success("Saved manual Bloom label!")
                st.rerun()
        with col_b3:
            if st.button("Mark Verified", use_container_width=True):
                db.update_question(sel_id, {"review_status": "Verified"})
                st.success("Marked as Verified.")
                st.rerun()


# =====================================================================
# PAGE 6: DIFFICULTY ANALYSIS
# =====================================================================
def page_difficulty_analysis() -> None:
    st.title("⚖️ Estimated Difficulty Analysis")
    st.markdown(
        f"""
        <div class="study-card-soft">
            <strong>Mathematical Model:</strong>
            <code>D = 1 + 9 × (wb·B + wl·L + wm·M)</code>
            &nbsp;|&nbsp; Active Weights: <code>wb={st.session_state.wb:.2f}</code>, <code>wl={st.session_state.wl:.2f}</code>, <code>wm={st.session_state.wm:.2f}</code>
            <br><span style="font-size:0.85rem; color:{active_theme['text_muted']};">
                Note: Scores on 1–10 represent <em>estimated difficulty</em> derived from Bloom depth (B), question length & clauses (L), and marks (M).
                When marks are unavailable for a question, wm is excluded and wb & wl are rescaled proportionally.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    df = get_questions_df()
    if df.empty:
        st.info("Upload question papers to view difficulty distributions.")
        return

    filtered = render_filter_bar(df, "diff")
    if filtered.empty:
        st.warning("No questions match the selected filters.")
        return

    analysis = compute_pattern_analysis(filtered)
    c1, c2 = st.columns(2)
    with c1:
        fig_hist = px.histogram(
            filtered,
            x="difficulty_score",
            nbins=10,
            color="difficulty_category",
            color_discrete_map=active_theme["diff_colors"],
            title="Estimated Difficulty Score Distribution (1–10)",
            labels={"difficulty_score": "Estimated Difficulty (1–10)"},
        )
        style_plotly_figure(fig_hist, st.session_state.theme_name)
        st.plotly_chart(fig_hist, use_container_width=True)

    with c2:
        diff_df = pd.DataFrame({
            "Category": ["Easy", "Moderate", "Hard"],
            "Count": [analysis["diff_counts"]["Easy"], analysis["diff_counts"]["Moderate"], analysis["diff_counts"]["Hard"]],
        })
        fig_pie = px.pie(
            diff_df,
            names="Category",
            values="Count",
            hole=0.45,
            color="Category",
            color_discrete_map=active_theme["diff_colors"],
            title="Difficulty Category Breakdown",
        )
        style_plotly_figure(fig_pie, st.session_state.theme_name)
        st.plotly_chart(fig_pie, use_container_width=True)

    st.subheader("Factor Breakdown by Question")
    disp = filtered[
        ["paper_name", "question_number", "original_text", "bloom_level", "marks", "difficulty_score", "difficulty_category", "difficulty_reason"]
    ].sort_values("difficulty_score", ascending=False)
    st.dataframe(disp, use_container_width=True, hide_index=True)


# =====================================================================
# PAGE 7: REPEATED QUESTIONS
# =====================================================================
def page_repeated_questions() -> None:
    st.title("🔁 Repeated Question Detection")
    st.caption("Three-level similarity engine: Exact normalized matching, TF-IDF + Cosine similarity, and optional Sentence Transformers.")

    all_qs = db.list_questions()
    if len(all_qs) < 2:
        st.info("Upload at least 2 questions (ideally across 2+ papers) to detect repeated or similar questions.")
        return

    c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.2, 1])
    with c1:
        thresh = st.slider("Similarity Threshold", min_value=0.45, max_value=0.95, value=float(st.session_state.similarity_threshold), step=0.05)
    with c2:
        sem_avail = is_sentence_transformers_available()
        use_sem = st.checkbox(
            "Semantic Similarity (Sentence Transformers)",
            value=st.session_state.use_semantic and sem_avail,
            disabled=not sem_avail,
            help="Install sentence-transformers to enable neural semantic embeddings." if not sem_avail else "Combines TF-IDF + all-MiniLM-L6-v2 cosine similarity.",
        )
    with c3:
        cross_only = st.checkbox("Cross-paper matches only", value=False)
    with c4:
        if st.button("Re-scan Similarity", type="primary", use_container_width=True):
            st.session_state.similarity_threshold = thresh
            st.session_state.use_semantic = use_sem
            db.set_setting("similarity_threshold", thresh)
            db.set_setting("use_semantic", use_sem)
            refresh_similarity_in_db()
            st.rerun()

    verifications = db.get_similarity_verifications()
    sim_out = detect_repeated_questions(
        all_qs,
        similarity_threshold=thresh,
        use_semantic=use_sem,
        cross_paper_only=cross_only,
        verifications=verifications,
    )
    st.caption(f"Engine status: {sim_out.semantic_note}")

    tab_grp, tab_rel = st.tabs([f"📦 Repeated & Highly Similar Groups ({len(sim_out.groups)})", f"🔗 Related Question Pairs ({len(sim_out.related_pairs)})"])

    with tab_grp:
        if not sim_out.groups:
            st.success("No exact duplicates or highly similar questions crossed the threshold.")
        else:
            for grp in sim_out.groups:
                with st.expander(
                    f"**{grp.group_id}** | `{grp.category}` | Max Similarity: **{grp.max_similarity_pct}%** | "
                    f"Occurrences: **{grp.occurrence_count}** | Papers: {', '.join(grp.source_papers)} | Status: `{grp.verification_status}`",
                    expanded=True,
                ):
                    for q in grp.questions:
                        st.markdown(
                            f"- **[{q['paper_name']} • Q{q['question_number']}]** ({format_marks_label(q.get('marks'))}, `{q['bloom_level']}`): {q['original_text']}"
                        )
                    vc1, vc2 = st.columns([2, 1])
                    with vc1:
                        new_status = st.selectbox(
                            "Manual Verification Status",
                            ["Pending Review", "Confirmed Duplicate", "Confirmed Paraphrase", "Marked Distinct"],
                            index=["Pending Review", "Confirmed Duplicate", "Confirmed Paraphrase", "Marked Distinct"].index(grp.verification_status)
                            if grp.verification_status in ["Pending Review", "Confirmed Duplicate", "Confirmed Paraphrase", "Marked Distinct"]
                            else 0,
                            key=f"ver_sel_{grp.group_id}",
                        )
                    with vc2:
                        if st.button("Save Status", key=f"ver_btn_{grp.group_id}"):
                            db.set_similarity_verification(grp.group_id, new_status)
                            st.success(f"Updated {grp.group_id} -> {new_status}")
                            st.rerun()

    with tab_rel:
        st.caption("Related questions share thematic overlap (45% up to threshold) without being merged as duplicates.")
        if not sim_out.related_pairs:
            st.info("No related pairs found in the 45%–threshold band.")
        else:
            rel_rows = [
                {
                    "Similarity %": p.combined_score,
                    "Category": p.category,
                    "Paper A": p.paper_a,
                    "Question A": p.question_a,
                    "Paper B": p.paper_b,
                    "Question B": p.question_b,
                }
                for p in sim_out.related_pairs[:40]
            ]
            st.dataframe(pd.DataFrame(rel_rows), use_container_width=True, hide_index=True)


# =====================================================================
# PAGE 8: TOPIC & UNIT ANALYSIS
# =====================================================================
def page_topic_unit_analysis() -> None:
    st.title("🗂️ Topic, Unit & Marks-Wise Analysis")
    df = get_questions_df()
    if df.empty:
        st.info("Upload question papers to explore topic, unit, and marks distributions.")
        return

    filtered = render_filter_bar(df, "tua")
    if filtered.empty:
        st.warning("No questions match the selected filters.")
        return

    analysis = compute_pattern_analysis(filtered)
    st.caption("Note: Topic frequencies reflect historical appearances in uploaded papers, not guaranteed future examination questions.")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Topic-Wise Question Count")
        top_df = analysis["topic_summary"]
        fig_t = px.bar(
            top_df.head(12),
            x="question_count",
            y="topic",
            orientation="h",
            text="question_count",
            color="avg_difficulty",
            color_continuous_scale="Purples",
        )
        fig_t.update_layout(yaxis={"categoryorder": "total ascending"})
        style_plotly_figure(fig_t, st.session_state.theme_name)
        st.plotly_chart(fig_t, use_container_width=True)

    with c2:
        st.markdown("#### Topic-Wise Marks Distribution")
        if analysis["has_marks_data"]:
            marks_top = top_df[top_df["total_marks"] > 0].head(12)
            fig_tm = px.bar(
                marks_top,
                x="total_marks",
                y="topic",
                orientation="h",
                text="total_marks",
                color_discrete_sequence=[active_theme["accent"]],
            )
            fig_tm.update_layout(yaxis={"categoryorder": "total ascending"})
            style_plotly_figure(fig_tm, st.session_state.theme_name)
            st.plotly_chart(fig_tm, use_container_width=True)
        else:
            st.info("Marks information is unavailable in the filtered questions. Edit questions or upload papers with marks (e.g., `(5 Marks)`) to view marks-wise breakdowns.")

    st.markdown("---")
    u1, u2 = st.columns(2)
    with u1:
        st.markdown("#### Unit-Wise Question & Marks Breakdown")
        if analysis["has_unit_data"]:
            unit_df = analysis["unit_summary"]
            fig_u = px.bar(unit_df, x="unit", y="question_count", text="question_count", color_discrete_sequence=[active_theme["secondary_accent"]])
            style_plotly_figure(fig_u, st.session_state.theme_name, height=300)
            st.plotly_chart(fig_u, use_container_width=True)
            st.dataframe(unit_df, use_container_width=True, hide_index=True)
        else:
            st.info("Unit/module metadata is unavailable for these questions. Upload a syllabus in **Upload Papers** or edit unit labels in **My Question Bank**.")

    with u2:
        st.markdown("#### Paper-Wise Comparison")
        paper_df = analysis["paper_summary"]
        st.dataframe(paper_df, use_container_width=True, hide_index=True)
        if not analysis["marks_summary"].empty:
            st.markdown("#### Marks Distribution")
            fig_m = px.bar(
                analysis["marks_summary"],
                x="marks_bucket",
                y="question_count",
                text="question_count",
                color_discrete_sequence=[active_theme["accent"]],
            )
            style_plotly_figure(fig_m, st.session_state.theme_name, height=260)
            st.plotly_chart(fig_m, use_container_width=True)

    st.markdown("#### 💡 Data-Driven Study Insights")
    for ins in analysis["study_insights"]:
        st.markdown(f"- {ins}")


# =====================================================================
# PAGE 9: ANSWER SUPPORT
# =====================================================================
def page_answer_support() -> None:
    st.title("✍️ Answer Support")
    st.caption("Select an individual question, choose target marks and style, optionally upload reference notes, and generate a tailored exam answer.")

    df = get_questions_df()
    if df.empty:
        st.info("Upload question papers first so you can select questions from your Question Bank.")
        if st.button("Upload Papers", type="primary"):
            navigate_to("Upload Papers")
        return

    # Filters + Searchable selection
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        search_q = st.text_input("🔎 Search question text or topic:", key="ans_search")
    with col_f2:
        paper_filter = st.multiselect("Filter by Paper:", sorted(df["paper_name"].unique().tolist()), key="ans_paper_f")

    filtered = filter_questions_df(df, papers=paper_filter, search_query=search_q)
    if filtered.empty:
        st.warning("No questions match your search/filter.")
        return

    q_ids = [int(x) for x in filtered["question_id"].tolist()]
    q_labels = {
        int(r["question_id"]): f"[{r['paper_name']} • Q{r['question_number']} | {r['topic']} | {r['bloom_level']}] {truncate_text(r['original_text'], 85)}"
        for _, r in filtered.iterrows()
    }

    default_idx = 0
    if st.session_state.selected_answer_qid in q_ids:
        default_idx = q_ids.index(st.session_state.selected_answer_qid)

    selected_qid = st.selectbox(
        "Select Individual Question:",
        q_ids,
        index=default_idx,
        format_func=lambda k: q_labels[k],
        key="ans_question_dropdown",
    )
    # Keep strict binding with active question ID
    st.session_state.selected_answer_qid = selected_qid
    sel_q = db.get_question(selected_qid)
    if not sel_q:
        return

    # Display selected question + its analysis clearly
    st.markdown(
        f"""
        <div class="study-card">
            <div style="font-size:0.82rem; font-weight:700; color:{active_theme['accent']};">SELECTED QUESTION CONTEXT</div>
            <h3 style="margin:0.35rem 0 0.6rem 0;">{sel_q['original_text']}</h3>
            <span class="pill-badge">Paper: {sel_q['paper_name']}</span>
            <span class="pill-badge">Topic: {sel_q['topic']}</span>
            <span class="pill-badge">Unit: {sel_q['unit'] or 'Not specified'}</span>
            <span class="pill-badge">Paper Marks: {format_marks_label(sel_q.get('marks'))}</span>
            <span class="pill-badge">Bloom: {sel_q['bloom_level']}</span>
            <span class="pill-badge">Est. Difficulty: {sel_q['difficulty_score']}/10</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Reference Materials Section
    with st.expander("📚 Reference Materials (Optional PDF Notes / Textbooks)", expanded=False):
        ref_files = st.file_uploader("Upload module notes or textbook PDFs/TXT:", type=["pdf", "txt", "md"], accept_multiple_files=True, key="ref_uploader")
        if ref_files and st.button("Process & Save Reference Materials"):
            for rf in ref_files:
                txt, pg_cnt, warns = extract_reference_pages(rf.getvalue(), rf.name)
                for w in warns:
                    st.warning(f"{rf.name}: {w}")
                if txt.strip():
                    _, is_new = db.add_reference_document(rf.name, txt, doc_type="pdf" if rf.name.lower().endswith(".pdf") else "notes", chunk_count=pg_cnt)
                    st.success(f"Saved '{rf.name}' ({pg_cnt} section(s))." if is_new else f"'{rf.name}' is already stored.")

        stored_refs = db.list_reference_documents()
        if stored_refs:
            st.markdown("**Available Reference Documents:**")
            for doc in stored_refs:
                rc1, rc2 = st.columns([4, 1])
                with rc1:
                    st.caption(f"📄 {doc['doc_name']} ({doc['chunk_count']} section(s), {doc['char_length']} chars)")
                with rc2:
                    if st.button("Remove", key=f"del_ref_{doc['doc_id']}"):
                        db.delete_reference_document(doc["doc_id"])
                        st.rerun()
        else:
            st.caption("No reference documents uploaded yet. Answers will use general academic knowledge clearly labeled.")

    # Answer Configuration Controls
    c_fmt, c_sty, c_len = st.columns([1.2, 1.4, 1])
    with c_fmt:
        # Pre-suggest paper marks format if matching
        default_fmt_idx = 1
        if sel_q.get("marks") is not None:
            m_lbl = f"{int(sel_q['marks'])} marks" if float(sel_q["marks"]).is_integer() else ""
            if m_lbl in ANSWER_FORMATS:
                default_fmt_idx = ANSWER_FORMATS.index(m_lbl)
        ans_format = st.selectbox("Select Marks / Answer Format:", ANSWER_FORMATS, index=default_fmt_idx, key="ans_fmt_sel")
    with c_sty:
        ans_style = st.selectbox("Presentation Style:", ANSWER_STYLES, index=0, key="ans_style_sel")
    with c_len:
        use_custom_len = st.checkbox("Custom Max Word Guidance", value=False)
        custom_words = st.number_input(
            "Max Words (up to 3,500)",
            min_value=30,
            max_value=3500,
            value=300,
            step=50,
            disabled=not use_custom_len,
            help="Optional upper word guidance (hard maximum: 3,500 words; actual length scales to question complexity).",
        )

    llm_cfg = resolve_llm_config(
        api_key=st.session_state.llm_api_key.strip() or None,
        model_name=st.session_state.llm_model,
    )
    eff_key = llm_cfg["api_key"]
    eff_base_url = llm_cfg["base_url"] or ""
    provider_name = llm_cfg["provider"]
    if eff_key:
        st.caption(f"Generation Engine: **{provider_name} Connected (`{llm_cfg['model']}`)**")
    else:
        st.warning("No `GEMINI_API_KEY` or `OPENAI_API_KEY` detected in `.env` or Streamlit Secrets. Answers will use the local structured engine.")

    btn_gen, btn_regen = st.columns([1.3, 1.3])
    trigger_gen = btn_gen.button("✨ Generate Answer", type="primary", use_container_width=True)
    trigger_regen = btn_regen.button("🔄 Regenerate Answer", use_container_width=True)

    if trigger_gen or trigger_regen:
        ref_docs = db.get_all_reference_texts()
        ref_sig = ",".join(str(d.get("doc_id", "")) for d in ref_docs)
        req_sig = f"{selected_qid}|{ans_format}|{ans_style}|{int(custom_words) if use_custom_len else 'default'}|{ref_sig}|{llm_cfg['model']}|{bool(eff_key)}"
        existing_res = st.session_state.generated_answers_by_qid.get(selected_qid)

        if (
            trigger_gen
            and not trigger_regen
            and existing_res is not None
            and getattr(existing_res, "request_signature", "") == req_sig
            and existing_res.mode_used != "offline-fallback"
        ):
            st.info("Showing existing answer for these exact settings. Click **Regenerate Answer** for a new variation.")
        else:
            spinner_msg = f"Generating {ans_format} answer via {provider_name}..." if eff_key else "Retrieving relevant reference passages and structuring answer..."
            with st.spinner(spinner_msg):
                result = generate_question_answer(
                    question_dict=sel_q,
                    answer_format=ans_format,
                    answer_style=ans_style,
                    reference_docs=ref_docs,
                    api_key=eff_key or None,
                    model_name=llm_cfg["model"],
                    base_url=eff_base_url or None,
                    custom_word_target=int(custom_words) if use_custom_len else None,
                )
                result.request_signature = req_sig
                st.session_state.generated_answers_by_qid[selected_qid] = result
                db.add_answer_history(
                    question_id=selected_qid,
                    question_text=sel_q["original_text"],
                    selected_marks=result.selected_marks,
                    answer_format=result.answer_format,
                    answer_style=result.answer_style,
                    generated_answer=result.answer_text,
                    reference_source=result.reference_source,
                )

        # Display ONLY the answer belonging strictly to the currently selected_qid
    current_res = st.session_state.generated_answers_by_qid.get(selected_qid)

    if current_res is not None and current_res.question_text == sel_q["original_text"]:
        st.markdown("---")
        st.subheader("📝 Generated Answer")

        if current_res.fallback_reason:
            if current_res.mode_used == "offline-fallback":
                if getattr(current_res, "error_category", "") in (
                    "authentication_error",
                    "bad_request",
                    "model_not_found",
                    "safety_blocked",
                ):
                    st.error(current_res.fallback_reason)
                else:
                    st.warning(current_res.fallback_reason)
            else:
                st.info(current_res.fallback_reason)

        if current_res.mode_used.startswith(("gemini", "openai", "llm")):
            engine_badge = f"✨ Generated by **{current_res.mode_used}**"
        elif current_res.mode_used == "offline-fallback":
            engine_badge = "🛡️ Generated by **Local Structured Fallback Engine**"
        else:
            engine_badge = "📘 Generated by **Local Structured Engine**"

        word_count_disp = len(current_res.answer_text.split())

        st.caption(
            f"{engine_badge} • Bound to Q{sel_q['question_number']} ({sel_q['paper_name']}) • "
            f"Format: **{current_res.answer_format}** • Style: **{current_res.answer_style}** • "
            f"Length: **{word_count_disp:,} words** (max 3,500) • "
            f"Source: **{current_res.reference_source}**"
        )

        if current_res.insufficient_reference_notice:
            st.info(current_res.insufficient_reference_notice)

        with st.container(border=True):
            cleaned_answer = clean_gemini_markdown(current_res.answer_text)
            st.markdown(cleaned_answer)

        if current_res.retrieved_passages:
            with st.expander(
                f"🔎 Retrieved Reference Passages ({len(current_res.retrieved_passages)})"
            ):
                for p in current_res.retrieved_passages:
                    st.markdown(
                        f"- **{p.doc_name} ({p.section_label})** "
                        f"[Relevance `{p.score}`]: {p.text}"
                    )

        if current_res.retrieved_passages:
            with st.expander(f"🔎 Retrieved Reference Passages ({len(current_res.retrieved_passages)})"):
                for p in current_res.retrieved_passages:
                    st.markdown(f"- **{p.doc_name} ({p.section_label})** [Relevance `{p.score}`]: {p.text}")

        # Save, Copy, Download controls
        notes_input = st.text_input("Optional Personal Study Note (before saving):", key=f"note_for_{selected_qid}")
        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            if st.button("🔖 Save Answer to My Saved Answers", type="primary", use_container_width=True):
                db.save_answer(
                    question_id=selected_qid,
                    question_text=sel_q["original_text"],
                    subject=sel_q.get("topic", ""),
                    topic=sel_q.get("topic", ""),
                    paper_name=sel_q.get("paper_name", ""),
                    selected_marks=current_res.selected_marks,
                    answer_format=current_res.answer_format,
                    answer_style=current_res.answer_style,
                    generated_answer=current_res.answer_text,
                    reference_source=current_res.reference_source,
                    personal_notes=notes_input,
                )
                st.success("Answer saved to **My Saved Answers**!")
        with ac2:
            md_dl = f"# Question\n{sel_q['original_text']}\n\n**Format:** {current_res.answer_format} | **Style:** {current_res.answer_style}\n\n{current_res.answer_text}".encode("utf-8")
            st.download_button(
                "📥 Download Answer (.md)",
                data=md_dl,
                file_name=f"answer_Q{selected_qid}_{current_res.selected_marks}M.md",
                mime="text/markdown",
                use_container_width=True,
            )
        with ac3:
            with st.popover("📋 Copy Answer Text", use_container_width=True):
                st.caption("Use the copy icon at the top-right of the code box:")
                st.code(current_res.answer_text, language="markdown")

    # Previous generated answers for this specific question
    prev_hist = db.list_answer_history(question_id=selected_qid, limit=10)
    if prev_hist:
        with st.expander(f"🕘 Previous Generated Answers for This Question ({len(prev_hist)})"):
            for item in prev_hist:
                st.markdown(f"**{item['answer_format']} • {item['answer_style']}** ({item['creation_timestamp']})")
                st.markdown(item["generated_answer"])
                st.markdown("---")


# =====================================================================
# PAGE 10: MY SAVED ANSWERS
# =====================================================================
def page_saved_answers() -> None:
    st.title("🔖 My Saved Answers")
    saved = db.list_saved_answers()
    if not saved:
        st.info("You have not saved any answers yet. Generate an answer in **Answer Support** and click **Save Answer**.")
        if st.button("Open Answer Support", type="primary"):
            navigate_to("Answer Support")
        return

    sdf = pd.DataFrame(saved)
    fc1, fc2, fc3, fc4 = st.columns(4)
    with fc1:
        search_txt = st.text_input("Search saved answers:")
    with fc2:
        sel_topics = st.multiselect("Topic / Subject", sorted(sdf["topic"].dropna().unique().tolist()))
    with fc3:
        sel_papers = st.multiselect("Paper", sorted(sdf["paper_name"].dropna().unique().tolist()))
    with fc4:
        sel_marks = st.multiselect("Format / Marks", sorted(sdf["answer_format"].dropna().unique().tolist()))

    filtered = sdf.copy()
    if search_txt.strip():
        q = search_txt.strip().lower()
        filtered = filtered[
            filtered["question_text"].str.lower().str.contains(q, regex=False)
            | filtered["generated_answer"].str.lower().str.contains(q, regex=False)
            | filtered["personal_notes"].fillna("").str.lower().str.contains(q, regex=False)
        ]
    if sel_topics:
        filtered = filtered[filtered["topic"].isin(sel_topics)]
    if sel_papers:
        filtered = filtered[filtered["paper_name"].isin(sel_papers)]
    if sel_marks:
        filtered = filtered[filtered["answer_format"].isin(sel_marks)]

    st.caption(f"Showing **{len(filtered)}** saved answer(s).")
    for _, row in filtered.iterrows():
        aid = int(row["answer_id"])
        with st.expander(
            f"**[{row['answer_format']} • {row['answer_style']}]** {truncate_text(row['question_text'], 95)} — *{row['topic'] or 'General'}*",
            expanded=False,
        ):
            st.markdown(f"**Question:** {row['question_text']}")
            saved_wc = len(str(row["generated_answer"]).split())
            st.caption(f"Paper: {row['paper_name'] or 'N/A'} | Length: {saved_wc:,} words | Reference: {row['reference_source']} | Saved: {row['creation_timestamp']}")
            with st.container(border=True):
                st.markdown(row["generated_answer"])

            updated_note = st.text_area("Personal Study Notes:", value=row.get("personal_notes") or "", key=f"saved_note_{aid}")
            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                if st.button("💾 Update Notes", key=f"upd_note_{aid}", use_container_width=True):
                    db.update_saved_answer_notes(aid, updated_note)
                    st.success("Notes updated!")
            with sc2:
                dl_bytes = f"# {row['question_text']}\n\n**{row['answer_format']} ({row['answer_style']})**\n\n{row['generated_answer']}\n\n## Personal Notes\n{updated_note}".encode("utf-8")
                st.download_button("📥 Download (.md)", data=dl_bytes, file_name=f"saved_answer_{aid}.md", mime="text/markdown", key=f"dl_saved_{aid}", use_container_width=True)
            with sc3:
                if st.button("🗑️ Delete Saved Answer", key=f"del_saved_{aid}", use_container_width=True):
                    db.delete_saved_answer(aid)
                    st.rerun()


# =====================================================================
# PAGE 11: REPORTS & DOWNLOADS (+ ACADEMIC VALIDATION)
# =====================================================================
def page_reports_downloads() -> None:
    st.title("📥 Reports, Downloads & Academic Validation")
    df = get_questions_df()
    all_qs = db.list_questions()

    if df.empty:
        st.info("Upload and analyze question papers first to export reports.")
    else:
        analysis = compute_pattern_analysis(df)
        sim_out = detect_repeated_questions(
            all_qs,
            similarity_threshold=st.session_state.similarity_threshold,
            use_semantic=st.session_state.use_semantic,
            verifications=db.get_similarity_verifications(),
        )
        val_summary = st.session_state.validation_result["summary"] if st.session_state.validation_result else None

        st.subheader("📊 Complete Reports")
        rc1, rc2, rc3 = st.columns(3)
        with rc1:
            pdf_bytes = build_pdf_report(df, analysis, groups=sim_out.groups, validation_summary=val_summary)
            st.download_button(
                "📑 Download Complete PDF Report",
                data=pdf_bytes,
                file_name="question_paper_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                type="primary",
            )
        with rc2:
            xlsx_bytes = build_excel_workbook_bytes(df, analysis, groups=sim_out.groups)
            st.download_button(
                "📗 Download Excel Workbook (.xlsx)",
                data=xlsx_bytes,
                file_name="question_paper_analysis.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        with rc3:
            md_bytes = build_markdown_report(df, analysis, groups=sim_out.groups, validation_summary=val_summary)
            st.download_button(
                "📝 Download Markdown Report (.md)",
                data=md_bytes,
                file_name="question_paper_analysis_report.md",
                mime="text/markdown",
                use_container_width=True,
            )

        st.markdown("---")
        st.subheader("📁 Dataset-Specific CSV Exports")
        d1, d2, d3 = st.columns(3)
        with d1:
            st.download_button("Extracted Questions (CSV)", df_to_csv_bytes(df[["question_id", "paper_name", "question_number", "original_text", "marks", "unit"]]), "extracted_questions.csv", "text/csv", use_container_width=True)
            st.download_button("Bloom Classification (CSV)", df_to_csv_bytes(df[["question_id", "paper_name", "original_text", "bloom_level", "bloom_confidence", "detected_verbs", "review_status"]]), "bloom_classification.csv", "text/csv", use_container_width=True)
        with d2:
            st.download_button("Difficulty Results (CSV)", df_to_csv_bytes(df[["question_id", "paper_name", "original_text", "marks", "bloom_level", "difficulty_score", "difficulty_category", "difficulty_reason"]]), "difficulty_results.csv", "text/csv", use_container_width=True)
            rep_df = pd.DataFrame([{"Group ID": g.group_id, "Category": g.category, "Occurrences": g.occurrence_count, "Max Similarity %": g.max_similarity_pct, "Papers": ", ".join(g.source_papers), "Verification": g.verification_status} for g in sim_out.groups])
            st.download_button("Repeated Groups (CSV)", df_to_csv_bytes(rep_df) if not rep_df.empty else b"Group ID,Category\n", "repeated_question_groups.csv", "text/csv", use_container_width=True)
        with d3:
            st.download_button("Topic-Wise Analysis (CSV)", df_to_csv_bytes(analysis["topic_summary"]), "topic_wise_analysis.csv", "text/csv", use_container_width=True)
            st.download_button("Unit-Wise Analysis (CSV)", df_to_csv_bytes(analysis["unit_summary"]), "unit_wise_analysis.csv", "text/csv", use_container_width=True)

    # Academic Validation Runner
    st.markdown("---")
    st.subheader("🧪 Research Paper Benchmark Validation (`benchmark_questions_100.csv`)")
    st.caption("Evaluates actual system performance without modifying or inventing labels. Metrics are saved to `data/validation_metrics.csv`.")
    bench_path = Path(__file__).resolve().parent / "benchmark_questions_100.csv"
    if bench_path.exists():
        if st.button("▶️ Run Benchmark Validation Suite", type="primary"):
            out_csv = Path(__file__).resolve().parent / "data" / "validation_metrics.csv"
            res = evaluate_bloom_and_difficulty_on_csv(
                bench_path, wb=st.session_state.wb, wl=st.session_state.wl, wm=st.session_state.wm, save_output_path=out_csv
            )
            st.session_state.validation_result = res

        if st.session_state.validation_result:
            summ = st.session_state.validation_result["summary"]
            v1, v2, v3, v4 = st.columns(4)
            v1.metric("Evaluated Samples", summ["Evaluated_Samples"])
            v2.metric("Bloom Accuracy", f"{summ['Bloom_Accuracy']*100:.1f}%")
            v3.metric("Cohen's Kappa", f"{summ['Bloom_Cohens_Kappa']:.3f}")
            v4.metric("Difficulty Spearman ρ", f"{summ['Difficulty_Spearman_Rho']:.3f}")
            st.caption(f"{summ['Status']} | Processing time: {summ['Processing_Time_Seconds']}s ({summ['Throughput_Questions_Per_Sec']} q/s)")

        manual_stats = evaluate_manual_review_agreement(all_qs)
        if manual_stats:
            st.info(f"Manual Review Agreement on Stored Papers ({manual_stats['reviewed_samples']} reviewed): {manual_stats['unmodified_agreement_rate']*100:.1f}% unchanged.")
    else:
        st.warning("`benchmark_questions_100.csv` not found in project root.")


# =====================================================================
# PAGE 12: SETTINGS
# =====================================================================
def page_settings() -> None:
    st.title("⚙️ Settings & Appearance")

    st.subheader("🎨 Study Workspace Theme")
    st.caption("All 5 themes style cards, menus, buttons, inputs, tables, and charts consistently and persist across launches.")

    theme_names = list(THEMES.keys())
    cols = st.columns(5)
    for idx, tname in enumerate(theme_names):
        td = THEMES[tname]
        with cols[idx]:
            is_curr = st.session_state.theme_name == tname
            border_style = f"3px solid {td['accent']}" if is_curr else f"1px solid {td['border']}"
            st.markdown(
                f"""
                <div style="background:{td['bg']}; border:{border_style}; border-radius:14px; padding:12px; margin-bottom:8px;">
                    <div style="background:{td['card_bg']}; border-radius:10px; padding:10px; border:1px solid {td['border']};">
                        <div style="font-weight:700; font-size:0.9rem; color:{td['text']};">{tname}</div>
                        <div style="font-size:0.75rem; color:{td['text_muted']}; margin:4px 0 8px 0;">{td['tagline']}</div>
                        <div style="display:flex; gap:6px;">
                            <span style="width:18px; height:18px; border-radius:50%; background:{td['accent']}; display:inline-block;"></span>
                            <span style="width:18px; height:18px; border-radius:50%; background:{td['secondary_accent']}; display:inline-block;"></span>
                            <span style="width:18px; height:18px; border-radius:50%; background:{td['sidebar_bg']}; border:1px solid {td['border']}; display:inline-block;"></span>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button("Selected ✓" if is_curr else f"Use {tname}", key=f"theme_btn_{tname}", type="primary" if is_curr else "secondary", use_container_width=True):
                st.session_state.theme_name = tname
                db.set_setting("theme", tname)
                st.rerun()

    st.markdown("---")
    st.subheader("👤 Personalisation & Model Configuration")
    sc1, sc2 = st.columns(2)
    with sc1:
        new_name = st.text_input("Your Name (for Home greeting):", value=st.session_state.user_name)
        if st.button("Save Name"):
            st.session_state.user_name = new_name.strip() or "Student"
            db.set_setting("user_name", st.session_state.user_name)
            st.success("Profile updated!")

        st.markdown("#### ⚖️ Difficulty Formula Weights (`D = 1 + 9(wb·B + wl·L + wm·M)`)")
        w1, w2, w3 = st.columns(3)
        wb_in = w1.number_input("wb (Bloom)", min_value=0.0, max_value=1.0, value=float(st.session_state.wb), step=0.05)
        wl_in = w2.number_input("wl (Length)", min_value=0.0, max_value=1.0, value=float(st.session_state.wl), step=0.05)
        wm_in = w3.number_input("wm (Marks)", min_value=0.0, max_value=1.0, value=float(st.session_state.wm), step=0.05)
        wc1, wc2 = st.columns(2)
        if wc1.button("Apply & Recalculate Scores", type="primary"):
            wb_n, wl_n, wm_n = normalize_weights(wb_in, wl_in, wm_in)
            st.session_state.wb, st.session_state.wl, st.session_state.wm = wb_n, wl_n, wm_n
            db.set_setting("wb", wb_n)
            db.set_setting("wl", wl_n)
            db.set_setting("wm", wm_n)
            for q in db.list_questions():
                d_res = estimate_question_difficulty(q["original_text"], q["bloom_level"], marks=q.get("marks"), wb=wb_n, wl=wl_n, wm=wm_n)
                db.update_question(q["question_id"], {"difficulty_score": d_res.score, "difficulty_category": d_res.category, "difficulty_reason": d_res.explanation})
            st.success(f"Saved normalized weights ({wb_n:.2f}, {wl_n:.2f}, {wm_n:.2f}) and recalculated stored questions.")
        if wc2.button("Reset Defaults (0.5, 0.3, 0.2)"):
            st.session_state.wb, st.session_state.wl, st.session_state.wm = 0.5, 0.3, 0.2
            db.set_setting("wb", 0.5)
            db.set_setting("wl", 0.3)
            db.set_setting("wm", 0.2)
            st.rerun()

    with sc2:
        st.markdown("#### 🤖 Optional LLM Integration (Answer Support)")
        st.caption("Never mandatory. Leave blank to use the built-in offline structured answer generator + reference retriever.")
        api_key_in = st.text_input("OpenAI-Compatible API Key (Session Only):", type="password", value=st.session_state.llm_api_key, placeholder="sk-...")
        model_in = st.text_input("Model Name:", value=st.session_state.llm_model)
        if st.button("Save AI Settings"):
            st.session_state.llm_api_key = api_key_in.strip()
            st.session_state.llm_model = model_in.strip() or "gpt-4o-mini"
            db.set_setting("llm_model", st.session_state.llm_model)
            st.success("AI settings updated!")


# =====================================================================
# ROUTER
# =====================================================================
PAGE_DISPATCH = {
    "Home": page_home,
    "Upload Papers": page_upload_papers,
    "My Question Bank": page_question_bank,
    "Question Analysis": page_question_analysis,
    "Bloom's Taxonomy": page_bloom_taxonomy,
    "Difficulty Analysis": page_difficulty_analysis,
    "Repeated Questions": page_repeated_questions,
    "Topic & Unit Analysis": page_topic_unit_analysis,
    "Answer Support": page_answer_support,
    "My Saved Answers": page_saved_answers,
    "Reports & Downloads": page_reports_downloads,
    "Settings": page_settings,
}

PAGE_DISPATCH.get(st.session_state.current_page, page_home)()
