# AI-Based Question Paper Analyser

**An NLP Approach to Bloom's Taxonomy Classification, Difficulty Estimation, Repeated-Question Detection, and Exam Answer Support**

---

## 1. Project Overview

**AI-Based Question Paper Analyser** is a student-friendly academic workspace and research prototype designed for analyzing previous examination question papers, spotting repeated questions, understanding Bloom's cognitive levels, estimating question difficulty mathematically, and generating marks-calibrated exam answers from uploaded study materials.

### Core Capabilities
1. **Multi-Paper PDF & Text Ingestion (`modules/pdf_extractor.py`, `modules/question_segmenter.py`)**
   - Multi-page text extraction using **PyMuPDF**, repeated header/footer/page-number cleanup, scanned-PDF detection (with optional Tesseract OCR warning/support), and interactive verification/editing before storage.
   - Preserves question numbers (`Q1`, `1.`, `4(a)`), marks (`(5 Marks)`, `[10M]`), and unit/module headers without silently dropping uncertain lines.
2. **NLP Preprocessing & Concept Extraction (`modules/preprocessor.py`, `modules/concept_extractor.py`)**
   - Unicode normalization, lowercase processing, symbol cleaning, tokenization, stop-word removal, and POS-aware NLTK lemmatization while preserving original question wording.
   - TF-IDF keyword extraction, noun-phrase detection, and optional user syllabus/unit mapping.
3. **Bloom's Taxonomy Classifier (`modules/bloom_classifier.py`)**
   - Full-question multi-verb scoring across all 6 tiers (*Remember, Understand, Apply, Analyze, Evaluate, Create*), noun-compound disambiguation, conflict resolution, confidence indicator, and manual override persistence.
4. **Mathematical Difficulty Estimation (`modules/difficulty_estimator.py`)**
   - Implements $D = 1 + 9(w_b B + w_l L + w_m M)$ with configurable weights ($w_b=0.5, w_l=0.3, w_m=0.2$) and automatic proportional rescaling when marks are unavailable. Labels all outputs as *estimated difficulty*.
5. **Three-Level Repeated Question Detection (`modules/similarity_detector.py`)**
   - Level A: Normalized exact duplicate matching.
   - Level B: Concept + surface TF-IDF Cosine similarity with configurable threshold.
   - Level C: Optional Sentence Transformers semantic similarity (`all-MiniLM-L6-v2` when installed).
   - Clearly separates *Exact Duplicate*, *Highly Similar*, *Related*, and *Unique* items with manual verification statuses.
6. **Pattern Analysis & Study Insights (`modules/pattern_analyzer.py`)**
   - Topic-wise, unit-wise, marks-wise, paper-wise, Bloom, and difficulty analytics with interactive multi-facet filters.
7. **Marks-Calibrated Answer Support (`modules/answer_generator.py`)**
   - Individual question selection, marks/format selector (`2, 5, 6, 8, 10 marks`, `Short answer`, `Detailed explanation`, `Step-by-step solution`), 5 presentation styles, TF-IDF reference passage retrieval from uploaded PDFs/notes, and dual LLM / offline structured generation.
8. **Student-Friendly Dashboard & 5 Persistent Themes (`app.py`, `utils/theme_manager.py`)**
   - 12-page workspace with **Lavender Study** (default), **Sage & Cream**, **Peach Blossom**, **Midnight Focus**, and **Ocean Breeze** themes persisted in SQLite (`database/database.py`).
9. **Reports & Academic Validation (`utils/report_generator.py`, `modules/validation.py`)**
   - Export to CSV, multi-sheet Excel (`.xlsx`), Markdown, and vector PDF (ReportLab).
   - Validation suite computing Precision, Recall, F1, Accuracy, Cohen's Kappa, Spearman's $\rho$, and processing throughput.

---

## 2. System Architecture

```text
question-paper-analyzer (MP)/
├── app.py                      # 12-page Streamlit workspace
├── analyzer.py                 # Backward-compatible analytical facade
├── chatbot.py                  # Legacy teacher Q&A module (preserved)
├── benchmark_questions_100.csv # 110 labeled benchmark questions
├── database/
│   ├── models.py               # Typed dataclasses
│   └── database.py             # SQLite CRUD, SHA-256 duplicate prevention, theme/settings persistence
├── modules/
│   ├── pdf_extractor.py        # PyMuPDF extraction + header/footer cleanup + OCR check
│   ├── question_segmenter.py   # Question number, marks, unit & uncertainty segmentation
│   ├── preprocessor.py         # NLTK normalization, tokenization, stop-words, lemmatization
│   ├── concept_extractor.py    # TF-IDF, noun phrases & syllabus/unit mapping
│   ├── bloom_classifier.py     # Multi-verb Bloom classifier with conflict resolution
│   ├── difficulty_estimator.py # Mathematical model D = 1 + 9(wb*B + wl*L + wm*M)
│   ├── similarity_detector.py  # Exact + TF-IDF Cosine + optional Sentence Transformers
│   ├── pattern_analyzer.py     # Topic/unit/marks/paper/Bloom/difficulty analytics
│   ├── answer_generator.py     # Reference retrieval + marks-calibrated answer engine
│   └── validation.py           # Precision, Recall, F1, Accuracy, Kappa, Spearman rho
├── utils/
│   ├── helpers.py              # Formatting & safe parsing helpers
│   ├── theme_manager.py        # Centralized 5-theme CSS & Plotly styling
│   └── report_generator.py     # CSV, Excel, Markdown, and ReportLab PDF exports
├── data/                       # Runtime SQLite DB & validation CSV outputs
└── tests/                      # Pytest unit/integration tests & validation CLI
```

---

## 3. Running Locally (Windows)

```powershell
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK corpora (recommended)
python -c "import nltk; [nltk.download(p) for p in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger_eng']]"

# 3. Launch Streamlit application
streamlit run app.py
```

### Running Tests & Preliminary Validation
```powershell
pytest -v tests/
python tests/run_validation.py
```

---

## 4. Limitations & Future Scope
- **Estimated vs. Empirical Difficulty**: Difficulty scores ($1$–$10$) are mathematical estimates derived from Bloom depth, length/clauses, and marks; empirical validation requires student score/IRT data.
- **Scanned PDFs**: Image-only PDFs require Tesseract OCR installed locally; without it, the app clearly warns the user instead of returning corrupted text.
- **Optional Neural Embeddings**: `sentence-transformers` is optional; if uninstalled, repeated-question detection runs via Exact + TF-IDF Cosine similarity.
- **Future Work**: Fine-tuned transformer Bloom classifiers (DeBERTa/BERT), automated Course Outcome (CO) mapping, and multi-cohort student usability studies.
