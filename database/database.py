"""SQLite persistence layer for papers, questions, answers, revision lists, and settings."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "question_analyzer.db"


def compute_content_hash(content: str | bytes) -> str:
    """Compute SHA-256 hash for duplicate import prevention."""
    if isinstance(content, str):
        content = content.encode("utf-8", errors="ignore")
    return hashlib.sha256(content).hexdigest()


class DatabaseManager:
    """Manages SQLite database schema, transactions, and CRUD operations."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        os.makedirs(self.db_path.parent, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    paper_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_name TEXT NOT NULL,
                    file_hash TEXT UNIQUE NOT NULL,
                    source_type TEXT NOT NULL DEFAULT 'pdf',
                    subject TEXT DEFAULT '',
                    page_count INTEGER DEFAULT 1,
                    extraction_warnings TEXT DEFAULT '',
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS questions (
                    question_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id INTEGER NOT NULL,
                    paper_name TEXT NOT NULL,
                    question_number TEXT DEFAULT '',
                    original_text TEXT NOT NULL,
                    cleaned_text TEXT DEFAULT '',
                    marks REAL,
                    unit TEXT,
                    topic TEXT DEFAULT 'General / Unmapped',
                    concept TEXT DEFAULT '',
                    keywords TEXT DEFAULT '',
                    bloom_level TEXT NOT NULL DEFAULT 'Understand',
                    bloom_confidence REAL DEFAULT 0.5,
                    detected_verbs TEXT DEFAULT '',
                    bloom_reason TEXT DEFAULT '',
                    difficulty_score REAL DEFAULT 4.0,
                    difficulty_category TEXT DEFAULT 'Moderate',
                    difficulty_reason TEXT DEFAULT '',
                    similarity_group_id TEXT,
                    similarity_score REAL,
                    similarity_type TEXT DEFAULT 'Unique',
                    review_status TEXT DEFAULT 'Auto',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS saved_answers (
                    answer_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question_id INTEGER,
                    question_text TEXT NOT NULL,
                    subject TEXT DEFAULT '',
                    topic TEXT DEFAULT '',
                    paper_name TEXT DEFAULT '',
                    selected_marks TEXT NOT NULL DEFAULT '5',
                    answer_format TEXT NOT NULL DEFAULT '5 marks',
                    answer_style TEXT NOT NULL DEFAULT 'Exam-oriented',
                    generated_answer TEXT NOT NULL,
                    reference_source TEXT DEFAULT 'General Academic Knowledge',
                    personal_notes TEXT DEFAULT '',
                    creation_timestamp TEXT NOT NULL,
                    FOREIGN KEY (question_id) REFERENCES questions(question_id) ON DELETE SET NULL
                );

                CREATE TABLE IF NOT EXISTS generated_answer_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question_id INTEGER,
                    question_text TEXT NOT NULL,
                    selected_marks TEXT NOT NULL,
                    answer_format TEXT NOT NULL,
                    answer_style TEXT NOT NULL,
                    generated_answer TEXT NOT NULL,
                    reference_source TEXT DEFAULT '',
                    creation_timestamp TEXT NOT NULL,
                    FOREIGN KEY (question_id) REFERENCES questions(question_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS revision_list (
                    revision_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question_id INTEGER UNIQUE NOT NULL,
                    reviewed INTEGER NOT NULL DEFAULT 0,
                    added_at TEXT NOT NULL,
                    reviewed_at TEXT,
                    FOREIGN KEY (question_id) REFERENCES questions(question_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS syllabus_topics (
                    syllabus_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    unit TEXT DEFAULT '',
                    topic TEXT NOT NULL,
                    keywords TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS reference_documents (
                    doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    doc_name TEXT NOT NULL,
                    file_hash TEXT UNIQUE NOT NULL,
                    doc_type TEXT DEFAULT 'notes',
                    extracted_text TEXT NOT NULL,
                    chunk_count INTEGER DEFAULT 0,
                    uploaded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS similarity_verifications (
                    group_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL DEFAULT 'Pending Review',
                    notes TEXT DEFAULT '',
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS activity_log (
                    activity_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    activity_type TEXT NOT NULL,
                    description TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _now_iso() -> str:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ------------------------------------------------------------------
    # Settings & Theme Persistence
    # ------------------------------------------------------------------
    def get_setting(self, key: str, default: Any = None) -> Any:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
            if row is None:
                return default
            raw = row["value"]
            try:
                return json.loads(raw)
            except (json.JSONDecodeError, TypeError):
                return raw

    def set_setting(self, key: str, value: Any) -> None:
        serialized = json.dumps(value) if not isinstance(value, str) else json.dumps(value)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO settings (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """,
                (key, serialized),
            )

    def get_all_settings(self) -> dict[str, Any]:
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value FROM settings").fetchall()
        result: dict[str, Any] = {}
        for row in rows:
            try:
                result[row["key"]] = json.loads(row["value"])
            except (json.JSONDecodeError, TypeError):
                result[row["key"]] = row["value"]
        return result

    # ------------------------------------------------------------------
    # Activity Logging
    # ------------------------------------------------------------------
    def log_activity(self, activity_type: str, description: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO activity_log (activity_type, description, created_at) VALUES (?, ?, ?)",
                (activity_type, description, self._now_iso()),
            )

    def get_recent_activities(self, limit: int = 12) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM activity_log ORDER BY activity_id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Papers CRUD + Duplicate Import Prevention
    # ------------------------------------------------------------------
    def get_paper_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE file_hash = ?", (file_hash,)).fetchone()
        return dict(row) if row else None

    def create_paper(
        self,
        paper_name: str,
        file_hash: str,
        source_type: str = "pdf",
        subject: str = "",
        page_count: int = 1,
        extraction_warnings: str = "",
    ) -> tuple[int, bool]:
        """Insert a paper if hash doesn't exist. Returns (paper_id, is_new)."""
        existing = self.get_paper_by_hash(file_hash)
        if existing:
            return int(existing["paper_id"]), False

        now = self._now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO papers (paper_name, file_hash, source_type, subject, page_count, extraction_warnings, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (paper_name, file_hash, source_type, subject, page_count, extraction_warnings, now),
            )
            paper_id = int(cursor.lastrowid)
        self.log_activity("upload_paper", f"Uploaded paper '{paper_name}' ({source_type.upper()})")
        return paper_id, True

    def list_papers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT p.*, COUNT(q.question_id) AS question_count
                FROM papers p
                LEFT JOIN questions q ON p.paper_id = q.paper_id
                GROUP BY p.paper_id
                ORDER BY p.paper_id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_paper(self, paper_id: int) -> None:
        with self._connect() as conn:
            row = conn.execute("SELECT paper_name FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()
            conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
        if row:
            self.log_activity("delete_paper", f"Deleted paper '{row['paper_name']}'")

    # ------------------------------------------------------------------
    # Questions CRUD
    # ------------------------------------------------------------------
    def add_questions(self, questions: list[dict[str, Any]]) -> list[int]:
        if not questions:
            return []
        now = self._now_iso()
        inserted_ids: list[int] = []
        with self._connect() as conn:
            for q in questions:
                cursor = conn.execute(
                    """
                    INSERT INTO questions (
                        paper_id, paper_name, question_number, original_text, cleaned_text,
                        marks, unit, topic, concept, keywords,
                        bloom_level, bloom_confidence, detected_verbs, bloom_reason,
                        difficulty_score, difficulty_category, difficulty_reason,
                        similarity_group_id, similarity_score, similarity_type,
                        review_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        q["paper_id"],
                        q["paper_name"],
                        q.get("question_number", ""),
                        q["original_text"],
                        q.get("cleaned_text", ""),
                        q.get("marks"),
                        q.get("unit"),
                        q.get("topic", "General / Unmapped"),
                        q.get("concept", ""),
                        q.get("keywords", ""),
                        q.get("bloom_level", "Understand"),
                        float(q.get("bloom_confidence", 0.5)),
                        q.get("detected_verbs", ""),
                        q.get("bloom_reason", ""),
                        float(q.get("difficulty_score", 4.0)),
                        q.get("difficulty_category", "Moderate"),
                        q.get("difficulty_reason", ""),
                        q.get("similarity_group_id"),
                        q.get("similarity_score"),
                        q.get("similarity_type", "Unique"),
                        q.get("review_status", "Auto"),
                        q.get("created_at", now),
                    ),
                )
                inserted_ids.append(int(cursor.lastrowid))
        self.log_activity("analyze_question", f"Added and analyzed {len(inserted_ids)} question(s)")
        return inserted_ids

    def list_questions(self, paper_id: Optional[int] = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM questions"
        params: tuple[Any, ...] = ()
        if paper_id is not None:
            query += " WHERE paper_id = ?"
            params = (paper_id,)
        query += " ORDER BY paper_id DESC, question_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_question(self, question_id: int) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM questions WHERE question_id = ?", (question_id,)).fetchone()
        return dict(row) if row else None

    def update_question(self, question_id: int, updates: dict[str, Any]) -> None:
        if not updates:
            return
        allowed = {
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
            "bloom_reason",
            "difficulty_score",
            "difficulty_category",
            "difficulty_reason",
            "similarity_group_id",
            "similarity_score",
            "similarity_type",
            "review_status",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed}
        if not filtered:
            return
        assignments = ", ".join(f"{k} = ?" for k in filtered)
        values = list(filtered.values()) + [question_id]
        with self._connect() as conn:
            conn.execute(f"UPDATE questions SET {assignments} WHERE question_id = ?", values)

    def bulk_update_similarity(self, updates: list[tuple[int, Optional[str], Optional[float], str]]) -> None:
        """Update (similarity_group_id, similarity_score, similarity_type) for multiple questions."""
        with self._connect() as conn:
            conn.executemany(
                """
                UPDATE questions
                SET similarity_group_id = ?, similarity_score = ?, similarity_type = ?
                WHERE question_id = ?
                """,
                [(gid, score, stype, qid) for qid, gid, score, stype in updates],
            )

    def delete_question(self, question_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM questions WHERE question_id = ?", (question_id,))

    # ------------------------------------------------------------------
    # Similarity Group Verifications
    # ------------------------------------------------------------------
    def get_similarity_verifications(self) -> dict[str, dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM similarity_verifications").fetchall()
        return {r["group_id"]: dict(r) for r in rows}

    def set_similarity_verification(self, group_id: str, status: str, notes: str = "") -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO similarity_verifications (group_id, status, notes, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(group_id) DO UPDATE SET
                    status = excluded.status,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (group_id, status, notes, self._now_iso()),
            )
        self.log_activity("verify_similarity", f"Marked similarity group {group_id} as {status}")

    # ------------------------------------------------------------------
    # Saved Answers & Generated Answer History
    # ------------------------------------------------------------------
    def add_answer_history(
        self,
        question_id: Optional[int],
        question_text: str,
        selected_marks: str,
        answer_format: str,
        answer_style: str,
        generated_answer: str,
        reference_source: str,
    ) -> int:
        now = self._now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO generated_answer_history (
                    question_id, question_text, selected_marks, answer_format,
                    answer_style, generated_answer, reference_source, creation_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question_id,
                    question_text,
                    selected_marks,
                    answer_format,
                    answer_style,
                    generated_answer,
                    reference_source,
                    now,
                ),
            )
            hid = int(cursor.lastrowid)
        self.log_activity("generate_answer", f"Generated {answer_format} ({answer_style}) answer")
        return hid

    def list_answer_history(self, question_id: Optional[int] = None, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if question_id is not None:
                rows = conn.execute(
                    "SELECT * FROM generated_answer_history WHERE question_id = ? ORDER BY history_id DESC LIMIT ?",
                    (question_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM generated_answer_history ORDER BY history_id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def save_answer(
        self,
        question_id: Optional[int],
        question_text: str,
        subject: str,
        topic: str,
        paper_name: str,
        selected_marks: str,
        answer_format: str,
        answer_style: str,
        generated_answer: str,
        reference_source: str = "General Academic Knowledge",
        personal_notes: str = "",
    ) -> int:
        now = self._now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO saved_answers (
                    question_id, question_text, subject, topic, paper_name,
                    selected_marks, answer_format, answer_style, generated_answer,
                    reference_source, personal_notes, creation_timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    question_id,
                    question_text,
                    subject,
                    topic,
                    paper_name,
                    selected_marks,
                    answer_format,
                    answer_style,
                    generated_answer,
                    reference_source,
                    personal_notes,
                    now,
                ),
            )
            aid = int(cursor.lastrowid)
        self.log_activity("save_answer", f"Saved {answer_format} answer for topic '{topic or 'General'}'")
        return aid

    def list_saved_answers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM saved_answers ORDER BY answer_id DESC").fetchall()
        return [dict(r) for r in rows]

    def update_saved_answer_notes(self, answer_id: int, personal_notes: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE saved_answers SET personal_notes = ? WHERE answer_id = ?",
                (personal_notes, answer_id),
            )

    def delete_saved_answer(self, answer_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM saved_answers WHERE answer_id = ?", (answer_id,))

    # ------------------------------------------------------------------
    # Quick Revision List
    # ------------------------------------------------------------------
    def add_to_revision(self, question_id: int) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO revision_list (question_id, reviewed, added_at)
                VALUES (?, 0, ?)
                """,
                (question_id, self._now_iso()),
            )

    def remove_from_revision(self, question_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM revision_list WHERE question_id = ?", (question_id,))

    def toggle_revision_reviewed(self, question_id: int, reviewed: bool) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE revision_list SET reviewed = ?, reviewed_at = ? WHERE question_id = ?",
                (1 if reviewed else 0, self._now_iso() if reviewed else None, question_id),
            )

    def list_revision_items(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.revision_id, r.reviewed, r.added_at, r.reviewed_at, q.*
                FROM revision_list r
                JOIN questions q ON r.question_id = q.question_id
                ORDER BY r.reviewed ASC, r.revision_id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Syllabus Topics
    # ------------------------------------------------------------------
    def replace_syllabus(self, entries: list[dict[str, str]]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM syllabus_topics")
            conn.executemany(
                "INSERT INTO syllabus_topics (unit, topic, keywords) VALUES (?, ?, ?)",
                [(e.get("unit", ""), e.get("topic", ""), e.get("keywords", "")) for e in entries if e.get("topic")],
            )

    def list_syllabus(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM syllabus_topics ORDER BY unit, syllabus_id").fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Reference Materials
    # ------------------------------------------------------------------
    def add_reference_document(
        self, doc_name: str, extracted_text: str, doc_type: str = "notes", chunk_count: int = 0
    ) -> tuple[int, bool]:
        file_hash = compute_content_hash(extracted_text)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT doc_id FROM reference_documents WHERE file_hash = ?", (file_hash,)
            ).fetchone()
            if existing:
                return int(existing["doc_id"]), False
            cursor = conn.execute(
                """
                INSERT INTO reference_documents (doc_name, file_hash, doc_type, extracted_text, chunk_count, uploaded_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (doc_name, file_hash, doc_type, extracted_text, chunk_count, self._now_iso()),
            )
            return int(cursor.lastrowid), True

    def list_reference_documents(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT doc_id, doc_name, file_hash, doc_type, chunk_count, uploaded_at, LENGTH(extracted_text) AS char_length FROM reference_documents ORDER BY doc_id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_all_reference_texts(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT doc_id, doc_name, doc_type, extracted_text FROM reference_documents").fetchall()
        return [dict(r) for r in rows]

    def delete_reference_document(self, doc_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM reference_documents WHERE doc_id = ?", (doc_id,))
