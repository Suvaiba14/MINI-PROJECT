"""Integration tests for SQLite persistence, Answer Support, themes, and report exports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from database.database import DatabaseManager, compute_content_hash
from modules.answer_generator import generate_question_answer
from modules.pattern_analyzer import compute_pattern_analysis
from modules.validation import evaluate_bloom_and_difficulty_on_csv
from utils.report_generator import (
    build_excel_workbook_bytes,
    build_markdown_report,
    build_pdf_report,
)
from utils.theme_manager import THEMES


def test_database_persistence_and_duplicate_prevention(tmp_path):
    db_file = tmp_path / "test.db"
    db = DatabaseManager(db_path=db_file)

    # Theme persistence across DB reconnect
    assert set(THEMES.keys()) == {
        "Lavender Study",
        "Sage & Cream",
        "Peach Blossom",
        "Midnight Focus",
        "Ocean Breeze",
    }
    db.set_setting("theme", "Midnight Focus")
    db2 = DatabaseManager(db_path=db_file)
    assert db2.get_setting("theme") == "Midnight Focus"

    # Duplicate paper prevention
    h = compute_content_hash("Sample Paper 2024")
    pid1, is_new1 = db2.create_paper("Sample_2024", h, source_type="text", subject="DBMS")
    pid2, is_new2 = db2.create_paper("Sample_2024", h, source_type="text", subject="DBMS")
    assert is_new1 is True
    assert is_new2 is False
    assert pid1 == pid2

    qids = db2.add_questions([
        {
            "paper_id": pid1,
            "paper_name": "Sample_2024",
            "question_number": "Q1",
            "original_text": "Explain the architecture of a Database Management System.",
            "cleaned_text": "explain architecture database management system",
            "marks": 8.0,
            "unit": "Unit I",
            "topic": "Database Design & Architecture",
            "concept": "DBMS Architecture",
            "keywords": "architecture, dbms",
            "bloom_level": "Understand",
            "bloom_confidence": 0.88,
            "detected_verbs": "explain",
            "bloom_reason": "Explains architecture",
            "difficulty_score": 5.2,
            "difficulty_category": "Moderate",
            "difficulty_reason": "Model D",
        }
    ])
    assert len(qids) == 1

    # Revision list & Saved Answers persistence
    db2.add_to_revision(qids[0])
    assert len(db2.list_revision_items()) == 1
    db2.toggle_revision_reviewed(qids[0], True)
    assert db2.list_revision_items()[0]["reviewed"] == 1

    aid = db2.save_answer(
        question_id=qids[0],
        question_text="Explain the architecture of a Database Management System.",
        subject="DBMS",
        topic="Database Design & Architecture",
        paper_name="Sample_2024",
        selected_marks="8",
        answer_format="8 marks",
        answer_style="Exam-oriented",
        generated_answer="Structured 8-mark answer...",
        personal_notes="Revise 3-schema diagram",
    )
    saved = db2.list_saved_answers()
    assert len(saved) == 1
    assert saved[0]["answer_id"] == aid
    db2.update_saved_answer_notes(aid, "Updated study note")
    assert db2.list_saved_answers()[0]["personal_notes"] == "Updated study note"


def test_answer_generator_marks_calibration_and_reference_retrieval(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    q_dict = {
        "question_id": 10,
        "original_text": "Explain the architecture of a Database Management System.",
        "topic": "Database Design & Architecture",
        "concept": "DBMS Architecture",
        "bloom_level": "Understand",
        "keywords": "dbms, architecture, schema",
    }
    ref_docs = [
        {
            "doc_name": "DBMS_Unit1_Notes.pdf",
            "extracted_text": "[Section 1]\nDBMS follows the ANSI/SPARC three-level schema architecture separating external, conceptual, and internal views for data independence.",
        }
    ]
    ans_2 = generate_question_answer(q_dict, answer_format="2 marks", answer_style="Exam-oriented", reference_docs=ref_docs)
    ans_8 = generate_question_answer(q_dict, answer_format="8 marks", answer_style="Exam-oriented", reference_docs=ref_docs)

    assert len(ans_8.answer_text) > len(ans_2.answer_text)
    assert "DBMS_Unit1_Notes.pdf" in ans_8.reference_source
    assert len(ans_8.retrieved_passages) >= 1
    assert ans_8.mode_used == "offline-structured"
    assert "no api key" in ans_8.fallback_reason.lower()


def test_credential_resolution_env_and_streamlit_secrets(monkeypatch):
    import sys
    import types
    from modules.answer_generator import (
        DEFAULT_GEMINI_MODEL,
        DEFAULT_OPENAI_MODEL,
        GEMINI_OPENAI_BASE_URL,
        resolve_llm_config,
    )

    for var in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL", "GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    # 1. Missing credentials
    empty_st = types.SimpleNamespace(secrets={})
    monkeypatch.setitem(sys.modules, "streamlit", empty_st)
    cfg_none = resolve_llm_config()
    assert cfg_none["api_key"] == ""

    # 2. GEMINI_API_KEY via Streamlit Secrets (simulates Streamlit Cloud)
    fake_secrets_st = types.SimpleNamespace(secrets={"GEMINI_API_KEY": "AIzaFakeSecretTest123"})
    monkeypatch.setitem(sys.modules, "streamlit", fake_secrets_st)
    cfg_gem_sec = resolve_llm_config(model_name="gpt-4o-mini")
    assert cfg_gem_sec["api_key"] == "AIzaFakeSecretTest123"
    assert cfg_gem_sec["key_source"] == "GEMINI_API_KEY"
    assert cfg_gem_sec["base_url"] == GEMINI_OPENAI_BASE_URL
    assert cfg_gem_sec["model"] == DEFAULT_GEMINI_MODEL
    assert cfg_gem_sec["is_gemini"] is True

    # 3. GEMINI_API_KEY via .env / os.environ
    monkeypatch.setitem(sys.modules, "streamlit", empty_st)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaEnvTest456")
    cfg_gem_env = resolve_llm_config()
    assert cfg_gem_env["api_key"] == "AIzaEnvTest456"
    assert cfg_gem_env["base_url"] == GEMINI_OPENAI_BASE_URL
    assert cfg_gem_env["model"] == DEFAULT_GEMINI_MODEL

    # 4. OpenAI API support preserved
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-test-789")
    cfg_oai = resolve_llm_config()
    assert cfg_oai["api_key"] == "sk-openai-test-789"
    assert cfg_oai["key_source"] == "OPENAI_API_KEY"
    assert cfg_oai["base_url"] is None
    assert cfg_oai["model"] == DEFAULT_OPENAI_MODEL
    assert cfg_oai["is_gemini"] is False


def test_gemini_client_config_and_fallback_scenarios(monkeypatch):
    import types
    import openai

    fake_secret = "FAKE_SECRET_KEY_DO_NOT_LEAK_12345"
    monkeypatch.setenv("OPENAI_API_KEY", fake_secret)
    monkeypatch.setenv("OPENAI_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")

    q_dict = {
        "question_id": 11,
        "original_text": "Compare 2NF and 3NF with examples.",
        "topic": "Database Normalization",
        "concept": "Normalization",
        "bloom_level": "Analyze",
        "keywords": "2nf, 3nf, functional dependency",
    }
    captured_calls = []

    class FakeStatusError(Exception):
        def __init__(self, status_code, message):
            super().__init__(message)
            self.status_code = status_code

    class FakeCompletions:
        def __init__(self, mode):
            self.mode = mode

        def create(self, **kwargs):
            captured_calls.append(kwargs)
            if self.mode == "ok":
                msg = types.SimpleNamespace(content="### 2NF vs 3NF\nStructured Gemini response.")
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
            if self.mode == "failover_503_to_flash":
                if kwargs["model"] == "gemini-3.5-flash-lite":
                    raise FakeStatusError(503, "High demand temporary error")
                msg = types.SimpleNamespace(content="### 2NF vs 3NF\nFailover Gemini response.")
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
            if self.mode == "empty":
                msg = types.SimpleNamespace(content="   ")
                return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])
            if self.mode == "invalid_key":
                raise FakeStatusError(401, f"invalid api key {fake_secret}")
            if self.mode == "not_found":
                raise FakeStatusError(404, "model not found")
            if self.mode == "bad_request":
                raise FakeStatusError(400, "unsupported parameter max_tokens")
            if self.mode == "server_503":
                raise FakeStatusError(503, "This model is currently experiencing high demand")
            if self.mode == "quota":
                raise FakeStatusError(429, "ResourceExhausted quota exceeded")
            if self.mode == "timeout":
                raise TimeoutError("Request timed out")
            raise ConnectionError("Network connection failed")

    def make_fake_openai(mode):
        class FakeOpenAI:
            def __init__(self, **kwargs):
                self.init_kwargs = kwargs
                assert kwargs["api_key"] == fake_secret
                assert kwargs["base_url"] == "https://generativelanguage.googleapis.com/v1beta/openai/"
                assert kwargs["timeout"] == 35.0
                self.chat = types.SimpleNamespace(completions=FakeCompletions(mode))

        return FakeOpenAI

    # 1. Successful Gemini call across marks & style
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("ok"))
    res_ok = generate_question_answer(q_dict, answer_format="10 marks", answer_style="Point-wise")
    assert res_ok.mode_used == "gemini ai (gemini-3.5-flash-lite)"
    assert res_ok.fallback_reason == ""
    assert captured_calls[-1]["model"] == "gemini-3.5-flash-lite"
    assert captured_calls[-1]["max_tokens"] >= 6000
    assert "10 marks" in captured_calls[-1]["messages"][0]["content"]
    assert "Point-wise" in captured_calls[-1]["messages"][0]["content"]

    # 1b. Automatic failover from 503 on gemini-3.5-flash-lite to gemini-3.5-flash
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("failover_503_to_flash"))
    res_failover = generate_question_answer(q_dict, answer_format="8 marks", answer_style="Exam-oriented")
    assert res_failover.mode_used == "gemini ai (gemini-3.5-flash)"
    assert res_failover.fallback_reason == ""
    assert "Failover Gemini response" in res_failover.answer_text

    # 2. Invalid key (401) -> authentication_error without key exposure
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("invalid_key"))
    res_auth = generate_question_answer(q_dict, answer_format="5 marks", answer_style="Exam-oriented")
    assert res_auth.mode_used == "offline-fallback"
    assert res_auth.error_category == "authentication_error"
    assert "authentication error" in res_auth.fallback_reason.lower()
    assert fake_secret not in res_auth.fallback_reason
    assert fake_secret not in res_auth.answer_text

    # 3. Quota exceeded (429) -> rate_limit
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("quota"))
    res_quota = generate_question_answer(q_dict, answer_format="6 marks", answer_style="Simple student-friendly language")
    assert res_quota.mode_used == "offline-fallback"
    assert res_quota.error_category == "rate_limit"
    assert "quota" in res_quota.fallback_reason.lower()

    # 4. Bad request (400) -> bad_request (not mislabeled as overloaded)
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("bad_request"))
    res_bad = generate_question_answer(q_dict, answer_format="5 marks")
    assert res_bad.error_category == "bad_request"
    assert "http 400" in res_bad.fallback_reason.lower()

    # 5. Model not found (404) -> model_not_found
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("not_found"))
    res_404 = generate_question_answer(q_dict, answer_format="5 marks")
    assert res_404.error_category == "model_not_found"
    assert "http 404" in res_404.fallback_reason.lower()

    # 6. Server 503 across all fallback models -> server_error listing tried models
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("server_503"))
    res_503 = generate_question_answer(q_dict, answer_format="5 marks")
    assert res_503.error_category == "server_error"
    assert "http 503" in res_503.fallback_reason.lower()
    assert "gemini-3.5-flash" in res_503.fallback_reason

    # 7. Timeout error -> timeout
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("timeout"))
    res_to = generate_question_answer(q_dict, answer_format="5 marks")
    assert res_to.error_category == "timeout"
    assert "timeout" in res_to.fallback_reason.lower()

    # 8. Network error -> network_error
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("network"))
    res_net = generate_question_answer(q_dict, answer_format="2 marks")
    assert res_net.mode_used == "offline-fallback"
    assert res_net.error_category == "network_error"
    assert "network" in res_net.fallback_reason.lower()

    # 9. Empty response -> empty_response
    monkeypatch.setattr(openai, "OpenAI", make_fake_openai("empty"))
    res_empty = generate_question_answer(q_dict, answer_format="8 marks")
    assert res_empty.mode_used == "offline-fallback"
    assert res_empty.error_category == "empty_response"
    assert "empty response" in res_empty.fallback_reason.lower()


def test_long_answer_scaling_3500_cap_and_db_persistence(monkeypatch, tmp_path):
    import types
    import openai
    from modules.answer_generator import MAX_ANSWER_WORDS, MAX_OUTPUT_TOKENS, _compute_token_budget, _enforce_hard_word_limit

    assert MAX_ANSWER_WORDS == 3500
    assert MAX_OUTPUT_TOKENS >= 6000

    # Token budget stays concise for 2 marks, scales high for 10 marks and 3,500-word custom max
    simple_q = {"original_text": "Define primary key.", "bloom_level": "Remember"}
    complex_q = {
        "original_text": "Design a distributed database architecture with replication, sharding, B+ tree indexing, and compare trade-offs with SQL examples.",
        "bloom_level": "Create",
    }
    assert _compute_token_budget(simple_q, "2 marks", None) <= 600
    assert _compute_token_budget(complex_q, "10 marks", None) == MAX_OUTPUT_TOKENS
    assert _compute_token_budget(complex_q, "8 marks", 3500) >= 6000

    # 2,475-word answer passes through without 900-word truncation
    long_sample = ("Database indexing uses balanced trees for logarithmic lookup performance. " * 275).strip()
    assert len(long_sample.split()) == 2475
    kept, capped_sample = _enforce_hard_word_limit(long_sample)
    assert capped_sample is False
    assert len(kept.split()) == 2475

    # 3,800-word answer is cleanly capped <= 3,500 words at sentence boundary
    long_3800 = ("Concurrency control preserves serializability across interleaved schedules. " * 543).strip()
    assert len(long_3800.split()) > 3500
    trimmed, capped_3800 = _enforce_hard_word_limit(long_3800)
    assert capped_3800 is True
    assert len(trimmed.split()) <= 3500
    assert trimmed.endswith(".")

    # Mock Gemini returning 2,475 words and persist to SQLite without truncation
    monkeypatch.setenv("OPENAI_API_KEY", "TEST_LONG_KEY")
    monkeypatch.setenv("OPENAI_MODEL", "gemini-3.5-flash-lite")

    class FakeLongCompletions:
        def create(self, **kwargs):
            assert kwargs["max_tokens"] >= 6000
            msg = types.SimpleNamespace(content=long_sample)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

    class FakeLongOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FakeLongCompletions())

    monkeypatch.setattr(openai, "OpenAI", FakeLongOpenAI)
    res_long = generate_question_answer(complex_q, answer_format="10 marks", answer_style="Detailed technical explanation")
    assert len(res_long.answer_text.split()) == 2475

    db = DatabaseManager(db_path=tmp_path / "long_ans.db")
    pid, _ = db.create_paper("Long_Test_Paper", "hash_long_test")
    qids = db.add_questions([{"paper_id": pid, "paper_name": "Long_Test_Paper", "original_text": complex_q["original_text"]}])
    aid = db.save_answer(
        question_id=qids[0],
        question_text=complex_q["original_text"],
        subject="DBMS",
        topic="Database Design",
        paper_name="Long_Test_Paper",
        selected_marks="10",
        answer_format="10 marks",
        answer_style="Detailed technical explanation",
        generated_answer=res_long.answer_text,
    )
    saved = db.list_saved_answers()
    assert len(saved) == 1
    assert saved[0]["answer_id"] == aid
    assert len(saved[0]["generated_answer"].split()) == 2475


def test_database_import_isolation_and_streamlit_reload_resilience(monkeypatch):
    import importlib
    import sys

    # Remove any cached database modules to simulate cold start / Streamlit module eviction
    for mod_name in [k for k in list(sys.modules) if k == "database" or k.startswith("database.")]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)

    # Importing database.database must not eagerly trigger database.models or re-entrant package loads
    db_mod = importlib.import_module("database.database")
    assert hasattr(db_mod, "DatabaseManager")
    assert hasattr(db_mod, "compute_content_hash")
    assert "database.models" not in sys.modules

    # Package-level lazy exports must still resolve both DatabaseManager and dataclass models
    pkg = importlib.import_module("database")
    assert pkg.DatabaseManager is db_mod.DatabaseManager
    assert pkg.PaperRecord.__name__ == "PaperRecord"
    assert "database.models" in sys.modules

    # Simulate partial sys.modules eviction (Streamlit LocalSourcesWatcher hot reload)
    sys.modules.pop("database.models", None)
    sys.modules.pop("database.database", None)
    reimported = importlib.import_module("database.database")
    assert hasattr(reimported, "DatabaseManager")

    sys.modules.pop("database", None)
    reimported_pkg = importlib.import_module("database")
    assert reimported_pkg.QuestionRecord.__name__ == "QuestionRecord"


def test_reports_and_benchmark_validation(tmp_path):
    df = pd.DataFrame([
        {
            "question_id": 1,
            "paper_name": "Demo_1",
            "question_number": "Q1",
            "original_text": "Define normalization in DBMS.",
            "cleaned_text": "define normalization dbms",
            "marks": 2.0,
            "unit": "Unit I",
            "topic": "Database Normalization",
            "concept": "Normalization",
            "keywords": "normalization, dbms",
            "bloom_level": "Remember",
            "bloom_confidence": 0.9,
            "detected_verbs": "define",
            "difficulty_score": 1.6,
            "difficulty_category": "Easy",
            "similarity_group_id": None,
            "similarity_score": None,
            "similarity_type": "Unique",
            "review_status": "Auto",
        }
    ])
    analysis = compute_pattern_analysis(df)
    xlsx = build_excel_workbook_bytes(df, analysis)
    md = build_markdown_report(df, analysis)
    pdf = build_pdf_report(df, analysis)
    assert xlsx[:2] == b"PK"  # ZIP-based .xlsx
    assert b"AI-Based Question Paper Analyser" in md
    assert pdf[:4] == b"%PDF"

    bench_csv = Path(__file__).resolve().parent.parent / "benchmark_questions_100.csv"
    out_csv = tmp_path / "val.csv"
    res = evaluate_bloom_and_difficulty_on_csv(bench_csv, save_output_path=out_csv)
    assert res["summary"]["Evaluated_Samples"] == 110
    assert out_csv.exists()
