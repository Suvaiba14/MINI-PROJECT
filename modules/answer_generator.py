"""Marks-calibrated, style-configurable answer generator with reference-document retrieval."""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.preprocessor import preprocess_question

ANSWER_FORMATS = [
    "2 marks",
    "5 marks",
    "6 marks",
    "8 marks",
    "10 marks",
    "Short answer",
    "Detailed explanation",
    "Step-by-step solution",
]

ANSWER_STYLES = [
    "Exam-oriented",
    "Simple student-friendly language",
    "Point-wise",
    "Paragraph format",
    "Detailed technical explanation",
]

MAX_ANSWER_WORDS = 3500
MAX_OUTPUT_TOKENS = 6500
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-flash-lite-latest",
]
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


def _get_secret_or_env(name: str) -> str:
    """Read a configuration value from os.environ first, then Streamlit Secrets if available."""
    val = os.getenv(name, "")
    if val and val.strip():
        return val.strip()
    try:
        import streamlit as st

        if name in st.secrets:
            sec_val = st.secrets[name]
            if sec_val is not None:
                return str(sec_val).strip()
    except Exception:
        pass
    return ""


def resolve_llm_config(
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
) -> dict[str, Any]:
    """
    Resolve LLM credentials and provider routing from explicit arguments, environment variables (.env),
    or Streamlit Secrets. Supports both GEMINI_API_KEY and OPENAI_API_KEY without exposing secrets.
    """
    explicit_key = (api_key or "").strip()
    openai_key = _get_secret_or_env("OPENAI_API_KEY")
    gemini_key = _get_secret_or_env("GEMINI_API_KEY")

    if explicit_key:
        key = explicit_key
        key_source = "session"
    elif openai_key:
        key = openai_key
        key_source = "OPENAI_API_KEY"
    elif gemini_key:
        key = gemini_key
        key_source = "GEMINI_API_KEY"
    else:
        key = ""
        key_source = ""

    raw_base_url = (
        (base_url if base_url is not None else "")
        or _get_secret_or_env("OPENAI_BASE_URL")
        or _get_secret_or_env("GEMINI_BASE_URL")
    ).strip()

    raw_model = (
        (model_name or "").strip()
        or _get_secret_or_env("OPENAI_MODEL")
        or _get_secret_or_env("GEMINI_MODEL")
    )

    looks_like_gemini_key = key_source == "GEMINI_API_KEY" or key.startswith(("AQ.", "AIza"))
    looks_like_gemini_url = "generativelanguage.googleapis.com" in raw_base_url
    looks_like_gemini_model = "gemini" in raw_model.lower()
    is_gemini = bool(looks_like_gemini_key or looks_like_gemini_url or looks_like_gemini_model)

    effective_base_url: Optional[str] = raw_base_url or (GEMINI_OPENAI_BASE_URL if is_gemini else None)

    if raw_model and not (is_gemini and raw_model == DEFAULT_OPENAI_MODEL and not _get_secret_or_env("OPENAI_MODEL")):
        chosen_model = raw_model
    elif is_gemini:
        chosen_model = DEFAULT_GEMINI_MODEL
    else:
        chosen_model = DEFAULT_OPENAI_MODEL

    provider_label = "Gemini AI" if is_gemini else "OpenAI"
    return {
        "api_key": key,
        "key_source": key_source,
        "base_url": effective_base_url,
        "model": chosen_model,
        "is_gemini": is_gemini,
        "provider": provider_label,
    }

# Marks -> target depth specification & token budget
_DEPTH_SPEC: dict[str, dict[str, Any]] = {
    "2 marks": {
        "words": "40–80 words (concise)",
        "points": 2,
        "max_tokens": 500,
        "guidance": "Provide a crisp, direct definition or 2–3 high-yield bullet points and at most one brief example/formula if helpful. Keep it concise.",
        "sections": ["Direct Definition / Core Answer", "Key Example or Formula (if applicable)"],
    },
    "Short answer": {
        "words": "60–140 words (concise)",
        "points": 3,
        "max_tokens": 650,
        "guidance": "Be concise and focused with core concept + 2–3 key points. Avoid unnecessary length.",
        "sections": ["Core Concept", "Key Points"],
    },
    "5 marks": {
        "words": "150–350 words (scaled to question scope)",
        "points": 5,
        "max_tokens": 1400,
        "guidance": "Use clear headings: concise introduction, 4–5 structured points, and a concrete example or derivation where relevant.",
        "sections": ["Introduction / Definition", "Key Explanation & Points", "Example / Application"],
    },
    "6 marks": {
        "words": "200–500 words (scaled to question scope)",
        "points": 6,
        "max_tokens": 1800,
        "guidance": "Provide an introduction, well-organized headings with technical detail, a relevant example/comparison, and a brief summary.",
        "sections": ["Introduction", "Structured Core Concepts", "Illustration / Example", "Summary"],
    },
    "8 marks": {
        "words": "350–1,800 words (scaled dynamically to complexity; hard max 3,500)",
        "points": 7,
        "max_tokens": 4200,
        "guidance": "Write a thorough exam-oriented answer with introduction, core mechanism/components, practical example or walkthrough, advantages/trade-offs (and an ASCII diagram or table ONLY if relevant), and conclusion.",
        "sections": ["Introduction & Definition", "Core Architecture / Mechanism", "Components / Detailed Breakdown", "Practical Example & Trade-offs", "Conclusion"],
    },
    "10 marks": {
        "words": "500–3,500 words max (scaled dynamically to genuine complexity; hard max 3,500)",
        "points": 8,
        "max_tokens": 6500,
        "guidance": "Scale depth dynamically to the question's actual scope. For complex topics, include theoretical foundations, detailed architecture/algorithms, derivations or code walkthroughs, examples, trade-offs, and conclusion—without filler or repetition.",
        "sections": ["Comprehensive Introduction", "Theoretical Foundations", "Detailed Architecture / Methodology", "Step-by-Step Working / Examples", "Advantages, Limitations & Applications", "Conclusion"],
    },
    "Detailed explanation": {
        "words": "400–3,500 words max (scaled dynamically to genuine complexity; hard max 3,500)",
        "points": 7,
        "max_tokens": 6500,
        "guidance": "Provide a deep, rigorous technical explanation scaled to the question's complexity, covering mechanics, examples, derivations/code if relevant, edge cases, and takeaways without filler.",
        "sections": ["Overview", "In-Depth Explanation", "Examples & Edge Cases", "Key Takeaways"],
    },
    "Step-by-step solution": {
        "words": "250–2,500 words max (scaled to problem steps; hard max 3,500)",
        "points": 6,
        "max_tokens": 5200,
        "guidance": "Break the solution into numbered logical steps (Given/Assumptions, Method, Complete Working/Code/Derivation, Final Verification).",
        "sections": ["Problem Understanding", "Given / Assumptions", "Step-by-Step Solution", "Final Verification / Result"],
    },
}

# Built-in domain knowledge summaries for high-accuracy offline student study support
_KNOWLEDGE_BASE: list[tuple[list[str], dict[str, Any]]] = [
    (
        ["dbms architecture", "architecture of a database", "three level architecture", "database management system"],
        {
            "definition": "A Database Management System (DBMS) architecture defines how users, applications, query processors, storage managers, and physical database files interact to store, retrieve, and manage data reliably.",
            "points": [
                "**Three-Schema (ANSI/SPARC) Abstraction**: Separates data into External (user views), Conceptual (logical schema & constraints), and Internal (physical storage & indexes) levels to provide logical and physical data independence.",
                "**Query Processor**: Translates high-level SQL into execution plans via DDL Interpreter, DML Compiler, and Query Optimizer.",
                "**Storage & Buffer Manager**: Allocates disk blocks, caches pages in main memory buffers, and coordinates file organization and B+/hash indexes.",
                "**Transaction & Recovery Manager**: Enforces ACID properties using concurrency control (2PL/timestamps) and write-ahead logging (WAL) for crash recovery.",
            ],
            "diagram": (
                "```text\n"
                "[ Users / Applications ]  (External Level Views)\n"
                "           │\n"
                "           ▼\n"
                "[ Query Processor ] -> DDL/DML Compiler -> Query Optimizer\n"
                "           │\n"
                "           ▼\n"
                "[ Transaction & Concurrency Manager ] <-> [ Recovery / Log Manager ]\n"
                "           │\n"
                "           ▼\n"
                "[ Buffer & Storage Manager ] -> [ Disk Storage (Data + Indexes + Catalog) ]\n"
                "```"
            ),
            "example": "When a student executes `SELECT name FROM Students WHERE id = 101;`, the Query Processor parses and optimizes the lookup using the primary key B+ tree index, the Buffer Manager fetches the page into RAM, and the Transaction Manager guarantees consistent read isolation.",
            "pros_cons": ("Enforces data independence, concurrency safety, and centralized security.", "Higher setup complexity and hardware overhead compared to flat files."),
        },
    ),
    (
        ["normalization", "1nf", "2nf", "3nf", "bcnf", "normal form"],
        {
            "definition": "Database normalization is a systematic schema-decomposition technique that organizes attributes into well-structured tables to eliminate data redundancy and insertion, update, and deletion anomalies while preserving functional dependencies.",
            "points": [
                "**First Normal Form (1NF)**: Requires atomic (indivisible) attribute values with no repeating groups or multi-valued cells.",
                "**Second Normal Form (2NF)**: Must satisfy 1NF and eliminate *partial dependencies* (every non-prime attribute depends on the entire candidate key).",
                "**Third Normal Form (3NF)**: Must satisfy 2NF and eliminate *transitive dependencies* ($X \\to Y \\to Z$ where $Y$ is non-prime).",
                "**Boyce-Codd Normal Form (BCNF)**: Stricter form of 3NF where every determinant in a non-trivial functional dependency $X \\to Y$ must be a superkey.",
            ],
            "example": "Decomposing `StudentCourse(StudentID, CourseID, StudentName, Grade)` removes the partial dependency `StudentID -> StudentName` by splitting into `Student(StudentID, StudentName)` and `Enrollment(StudentID, CourseID, Grade)`.",
            "pros_cons": ("Eliminates update anomalies and reduces duplicate storage.", "Excessive joins across normalized tables can slow read-heavy analytical queries."),
        },
    ),
    (
        ["acid", "transaction", "concurrency", "serializability", "deadlock"],
        {
            "definition": "A database transaction is a logical unit of work consisting of one or more read/write operations that must execute reliably while preserving database consistency.",
            "points": [
                "**Atomicity**: All operations succeed together or roll back completely (all-or-nothing), managed by recovery logs.",
                "**Consistency**: A transaction moves the database from one valid constraint-satisfying state to another.",
                "**Isolation**: Concurrent transactions execute without interfering with each other's intermediate states (enforced via locking/MVCC).",
                "**Durability**: Once committed, changes persist permanently even after power or system failure.",
            ],
            "example": "In a bank transfer of ₹1,000 from Account A to Account B, Atomicity ensures that if debiting A succeeds and crediting B fails, the debit is rolled back so funds are never lost.",
            "pros_cons": ("Guarantees financial and enterprise data integrity under concurrent access.", "Strict serializable isolation reduces throughput due to lock contention."),
        },
    ),
    (
        ["index", "b-tree", "b+ tree", "clustered", "non-clustered"],
        {
            "definition": "An index is an auxiliary disk data structure (commonly a B+ tree or hash table) built on search-key attributes to accelerate record retrieval without scanning the entire table.",
            "points": [
                "**Clustered Index**: Physically orders data rows on disk according to the index key (at most one per table, ideal for range queries).",
                "**Non-Clustered Index**: Maintains a separate sorted pointer structure pointing to physical row locations (multiple allowed per table).",
                "**B+ Tree Balance**: Keeps all leaf nodes at equal depth with linked leaf pointers for fast sequential range scans ($O(\\log n)$ lookup).",
            ],
            "example": "Creating a composite index on `(department_id, salary)` speeds up `WHERE department_id = 5 AND salary > 60000` from an $O(N)$ full table scan to an $O(\\log N)$ index seek.",
            "pros_cons": ("Dramatically speeds up SELECT, JOIN, and ORDER BY queries.", "Consumes extra disk space and adds overhead during INSERT/UPDATE/DELETE."),
        },
    ),
    (
        ["sql", "join", "inner join", "left join", "delete", "truncate", "drop"],
        {
            "definition": "SQL (Structured Query Language) provides declarative DDL, DML, and query constructs to define relational schemas, manipulate tuples, and combine data across normalized tables.",
            "points": [
                "**INNER JOIN**: Returns only rows with matching join keys in both tables.",
                "**LEFT OUTER JOIN**: Returns all rows from the left table and matched rows from the right table (`NULL` when unmatched).",
                "**DELETE vs TRUNCATE vs DROP**: `DELETE` is row-level DML (supports `WHERE` and rollback); `TRUNCATE` is DDL that deallocates all rows quickly; `DROP` removes both data and table definition.",
            ],
            "example": "`SELECT c.name, SUM(o.amount) FROM Customers c INNER JOIN Orders o ON c.id = o.customer_id GROUP BY c.name;`",
            "pros_cons": ("Declarative and standardized across relational engines.", "Poorly indexed joins or correlated subqueries can degrade execution speed."),
        },
    ),
    (
        ["overfitting", "underfitting", "supervised", "unsupervised", "machine learning", "cross-validation", "precision", "recall", "confusion matrix"],
        {
            "definition": "Machine learning generalizes patterns from training data to make accurate predictions on unseen samples, requiring careful control of model complexity and evaluation metrics.",
            "points": [
                "**Bias-Variance Trade-off**: Underfitting (high bias) fails to capture underlying patterns; overfitting (high variance) memorizes training noise and fails on test data.",
                "**Mitigation Techniques**: Regularization (L1/L2), k-fold cross-validation, early stopping, dropout, and gathering more representative training data.",
                "**Evaluation Metrics**: Precision = $TP/(TP+FP)$, Recall = $TP/(TP+FN)$, and F1-Score = harmonic mean of Precision and Recall (essential for imbalanced datasets where raw accuracy misleads).",
            ],
            "example": "In medical disease screening with 1% positive cases, a naive model predicting all negative achieves 99% accuracy yet 0% recall—making Precision-Recall and F1-score critical.",
            "pros_cons": ("Captures complex non-linear relationships from data.", "Requires clean labeled data, careful validation, and monitoring against drift."),
        },
    ),
    (
        ["process", "thread", "scheduling", "fcfs", "round robin", "virtual memory", "paging", "deadlock"],
        {
            "definition": "Operating systems virtualize CPU, memory, and I/O resources across concurrent programs while maintaining isolation, fairness, and deadlock-free execution.",
            "points": [
                "**Process vs Thread**: A process owns an isolated address space and OS resources, whereas threads within the same process share code/heap memory and switch context faster.",
                "**CPU Scheduling**: FCFS executes in arrival order (suffers convoy effect); Round Robin assigns fixed time quanta for responsive interactive multitasking.",
                "**Virtual Memory & Paging**: Maps logical pages to physical frames via page tables and TLB, enabling execution of programs larger than physical RAM via demand paging.",
                "**Deadlock Coffman Conditions**: Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait (all four must hold simultaneously).",
            ],
            "example": "With Round Robin quantum $q=4$ ms, short interactive tasks finish promptly without waiting behind a long CPU-bound batch process.",
            "pros_cons": ("Improves CPU utilization and isolates user applications.", "Context-switching, page faults, and lock overhead reduce raw throughput if poorly tuned."),
        },
    ),
]


@dataclass
class RetrievedPassage:
    doc_name: str
    section_label: str
    text: str
    score: float


@dataclass
class GeneratedAnswerResult:
    question_text: str
    selected_marks: str
    answer_format: str
    answer_style: str
    answer_text: str
    reference_source: str
    retrieved_passages: list[RetrievedPassage] = field(default_factory=list)
    mode_used: str = "offline-structured"
    insufficient_reference_notice: str = ""
    fallback_reason: str = ""
    error_category: str = ""
    request_signature: str = ""


def _scrub_secret(text: str, secret: str = "") -> str:
    """Remove any API key tokens from diagnostic strings."""
    cleaned = text or ""
    if secret and secret.strip():
        cleaned = cleaned.replace(secret.strip(), "[REDACTED]")
    cleaned = re.sub(r"(?:AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_]{20,}|sk-[0-9A-Za-z\-_]{16,})", "[REDACTED]", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _classify_llm_error(exc: Exception, api_key: str = "") -> tuple[str, str]:
    """
    Classify an LLM/Gemini exception into (error_category, safe_diagnostic_message)
    using HTTP status_code and exception type first, without exposing API keys.
    """
    status_code = getattr(exc, "status_code", None)
    exc_name = type(exc).__name__
    raw_msg = _scrub_secret(str(exc), api_key)
    msg = raw_msg.lower()

    if status_code in (401, 403) or exc_name in ("AuthenticationError", "PermissionDeniedError") or any(
        tok in msg for tok in ("api_key_invalid", "invalid api key", "invalid_api_key", "unauthorized", "permission denied")
    ):
        code_lbl = f"HTTP {status_code}" if status_code else "HTTP 401/403"
        return "authentication_error", f"Authentication Error ({code_lbl}): Invalid, expired, or unauthorized API key."

    if status_code == 404 or exc_name == "NotFoundError" or any(
        tok in msg for tok in ("no longer available", "unknown model", "model not found", "not found")
    ):
        return "model_not_found", "Model Not Found (HTTP 404): Configured model or endpoint is not available."

    if status_code == 429 or exc_name == "RateLimitError" or any(
        tok in msg for tok in ("quota", "rate limit", "rate_limit", "resource_exhausted", "too many requests")
    ):
        return "rate_limit", "Rate Limit / Quota Exceeded (HTTP 429): API quota or request rate limit reached."

    if status_code in (400, 422) or exc_name in ("BadRequestError", "UnprocessableEntityError"):
        short_detail = raw_msg[:180] if raw_msg else exc_name
        return "bad_request", f"Bad Request (HTTP {status_code or 400}): Malformed request or unsupported parameter ({short_detail})."

    if status_code in (500, 502, 503, 504) or exc_name == "InternalServerError" or any(
        tok in msg for tok in ("high demand", "overloaded", "service unavailable", "bad gateway", "internal server error")
    ):
        code_lbl = f"HTTP {status_code}" if status_code else "HTTP 5xx"
        return "server_error", f"Server Error ({code_lbl}): Gemini model is temporarily experiencing high demand or server error."

    if exc_name in ("APITimeoutError", "TimeoutError") or any(tok in msg for tok in ("timed out", "timeout", "readtimeout", "connecttimeout")):
        return "timeout", "Timeout Error: AI endpoint did not respond before the timeout limit."

    if exc_name in ("APIConnectionError", "ConnectionError") or any(
        tok in msg for tok in ("connection", "dns", "name resolution", "network", "unreachable", "ssl", "eof", "remoteprotocol")
    ):
        return "network_error", "Network Error: Could not establish a stable connection to the AI endpoint."

    if "empty response" in msg:
        return "empty_response", "Empty Response: AI model returned no answer content."

    if any(tok in msg for tok in ("safety", "blocked", "content_filter")):
        return "safety_blocked", "Safety Filter: Response was blocked by the model's safety policy."

    short_detail = raw_msg[:180] if raw_msg else "Unexpected error"
    return "api_error", f"API Error ({exc_name}): {short_detail}"


def _sanitize_llm_error(exc: Exception) -> str:
    """Backward-compatible wrapper returning safe diagnostic text."""
    return _classify_llm_error(exc)[1]


def _chunk_reference_documents(docs: list[dict[str, Any]], chunk_words: int = 120, overlap: int = 25) -> list[tuple[str, str, str]]:
    """Split stored reference documents into searchable passages preserving section labels."""
    chunks: list[tuple[str, str, str]] = []
    for doc in docs:
        doc_name = str(doc.get("doc_name", "Reference Material"))
        raw = str(doc.get("extracted_text", "") or "").strip()
        if not raw:
            continue
        sections = re.split(r"(\[Section\s+\d+\])", raw)
        current_sec = "Section 1"
        for part in sections:
            part_s = part.strip()
            if not part_s:
                continue
            if re.fullmatch(r"\[Section\s+\d+\]", part_s):
                current_sec = part_s.strip("[]")
                continue
            words = part_s.split()
            if len(words) <= chunk_words:
                chunks.append((doc_name, current_sec, part_s))
            else:
                step = max(40, chunk_words - overlap)
                for start in range(0, len(words), step):
                    slice_txt = " ".join(words[start : start + chunk_words])
                    if len(slice_txt.split()) >= 15:
                        chunks.append((doc_name, current_sec, slice_txt))
                    if start + chunk_words >= len(words):
                        break
    return chunks


def retrieve_relevant_passages(
    question_text: str,
    reference_docs: list[dict[str, Any]],
    top_k: int = 3,
    min_score: float = 0.05,
) -> list[RetrievedPassage]:
    """Retrieve the most relevant passages from uploaded reference PDFs/notes using TF-IDF + token overlap."""
    if not reference_docs or not question_text.strip():
        return []

    chunks = _chunk_reference_documents(reference_docs)
    if not chunks:
        return []

    chunk_texts = [c[2] for c in chunks]
    q_prep = preprocess_question(question_text)
    q_query = f"{question_text} {q_prep.cleaned_text}"
    q_terms = {t for t in (q_prep.lemmas + q_prep.filtered_tokens) if len(t) > 2}

    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vectorizer.fit_transform(chunk_texts + [q_query])
        sims = cosine_similarity(mat[-1:], mat[:-1]).flatten()

        scored: list[tuple[int, float]] = []
        for idx, tf_sc in enumerate(sims):
            c_prep = preprocess_question(chunk_texts[idx])
            c_terms = {t for t in (c_prep.lemmas + c_prep.filtered_tokens) if len(t) > 2}
            overlap = len(q_terms & c_terms) / max(1, len(q_terms)) if q_terms else 0.0
            blended = 0.65 * float(tf_sc) + 0.35 * overlap
            if blended >= min_score:
                scored.append((idx, blended))

        scored.sort(key=lambda item: item[1], reverse=True)
        results: list[RetrievedPassage] = []
        for idx, sc in scored[:top_k]:
            doc_name, sec_lbl, txt = chunks[idx]
            results.append(RetrievedPassage(doc_name=doc_name, section_label=sec_lbl, text=txt, score=round(sc, 3)))
        return results
    except Exception:
        return []


def _match_kb_entry(question_text: str) -> Optional[dict[str, Any]]:
    q_lower = question_text.lower()
    best_entry = None
    best_hits = 0
    for kws, entry in _KNOWLEDGE_BASE:
        hits = sum(1 for kw in kws if kw in q_lower)
        if hits > best_hits:
            best_hits = hits
            best_entry = entry
    return best_entry if best_hits >= 1 else None


def _needs_diagram(question_text: str, answer_format: str) -> bool:
    q_lower = question_text.lower()
    if answer_format in {"2 marks", "Short answer"}:
        return False
    return any(w in q_lower for w in ["architecture", "diagram", "workflow", "pipeline", "three level", "er diagram", "model"])


def _is_comparison_question(question_text: str) -> bool:
    q_lower = question_text.lower()
    return any(w in q_lower for w in ["compare", "difference between", "differentiate", "distinguish", " vs ", "versus"])


def _extract_comparison_subjects(question_text: str) -> tuple[str, str]:
    m = re.search(r"(?:between|compare)\s+(.+?)\s+(?:and|vs\.?|versus)\s+([^\?\.,;]+)", question_text, re.IGNORECASE)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "Approach A", "Approach B"


def _build_offline_answer(
    question_dict: dict[str, Any],
    answer_format: str,
    answer_style: str,
    passages: list[RetrievedPassage],
    custom_word_target: Optional[int] = None,
) -> tuple[str, str, str]:
    """
    Generate a clean, marks-calibrated structured answer locally without external paid APIs.
    Returns (answer_markdown, reference_source_label, insufficient_notice).
    """
    q_text = str(question_dict.get("original_text") or question_dict.get("question") or "").strip()
    topic = str(question_dict.get("topic") or "Core Subject Topic")
    concept = str(question_dict.get("concept") or topic)
    bloom = str(question_dict.get("bloom_level") or "Understand")
    keywords = [k.strip() for k in str(question_dict.get("keywords") or "").split(",") if k.strip()]

    spec = _DEPTH_SPEC.get(answer_format, _DEPTH_SPEC["5 marks"])
    word_guide = f"~{custom_word_target} words" if custom_word_target else spec["words"]

    kb = _match_kb_entry(q_text)
    has_ref = len(passages) > 0
    insufficient_notice = ""

    if has_ref:
        used_docs = sorted({p.doc_name for p in passages})
        ref_source = "Uploaded Reference Material (" + ", ".join(used_docs) + ") + Academic Structuring"
        if passages[0].score < 0.16:
            insufficient_notice = (
                "Uploaded reference material had limited overlap with this question; "
                "relevant excerpts were prioritized and supplemented with general academic knowledge."
            )
    else:
        ref_source = "General Academic Knowledge (No uploaded reference material matched)"

    lines: list[str] = []
    is_short = answer_format in {"2 marks", "Short answer"}
    is_deep = answer_format in {"8 marks", "10 marks", "Detailed explanation"}
    is_step = answer_format == "Step-by-step solution"
    use_paragraph = answer_style == "Paragraph format"
    simple_tone = answer_style == "Simple student-friendly language"

    # Header / Context Tag (minimal, exam-ready)
    if not is_short:
        lines.append(f"### Answer ({answer_format} • {answer_style} | Target: {word_guide})")
        lines.append("")

    # 1. Introduction / Direct Definition
    intro_text = ""
    if kb:
        intro_text = kb["definition"]
    elif has_ref:
        first_excerpt = passages[0].text.strip()
        intro_text = f"Based on **{passages[0].doc_name} ({passages[0].section_label})**, {concept} addresses the following core idea:\n\n> {first_excerpt}"
    else:
        kw_phrase = ", ".join(keywords[:4]) if keywords else concept
        intro_text = (
            f"**{concept}** (under *{topic}*) refers to the fundamental principles, mechanisms, and practical considerations "
            f"involving **{kw_phrase}**."
        )

    if simple_tone and kb:
        intro_text = f"In simple terms, {intro_text[0].lower() + intro_text[1:]}"

    if is_short:
        lines.append(f"**Core Answer ({answer_format}):** {intro_text}")
        if kb and kb.get("points"):
            lines.append("")
            for pt in kb["points"][:2]:
                lines.append(f"- {pt}")
        elif has_ref and not kb:
            lines.append("")
            lines.append(f"- **Key Reference Note ({passages[0].doc_name}):** {passages[0].text[:240].strip()}...")
        if kb and kb.get("example") and answer_format == "Short answer":
            lines.append(f"\n**Example:** {kb['example']}")
        return "\n".join(lines), ref_source, insufficient_notice

    # Multi-section answer for 5, 6, 8, 10 marks, Detailed explanation, Step-by-step
    lines.append("#### 1. Introduction & Core Definition")
    lines.append(intro_text)
    lines.append("")

    # Reference Excerpts section when supplied by student
    if has_ref:
        lines.append("#### 2. Key Points from Uploaded Reference Material")
        for p in passages[:2]:
            lines.append(f"- **{p.doc_name} ({p.section_label})**: {p.text.strip()}")
        lines.append("")
        sec_idx = 3
    else:
        sec_idx = 2

    # Core Explanation / Step-by-step / Comparison
    if is_step:
        lines.append(f"#### {sec_idx}. Step-by-Step Solution Approach")
        steps = [
            f"**Step 1 — Identify Inputs & Goal:** Clarify the problem requirements in *{q_text}* ({', '.join(keywords[:3]) or concept}).",
            f"**Step 2 — Apply Core Rule / Principle:** Select the governing rule or algorithm for *{topic}*.",
        ]
        if kb:
            for i, pt in enumerate(kb["points"][: spec["points"] - 2], start=3):
                steps.append(f"**Step {i} — Execute & Analyze:** {pt}")
        else:
            steps.append(f"**Step 3 — Intermediate Working:** Break down *{concept}* systematically and verify boundary conditions.")
            steps.append("**Step 4 — Final Result & Verification:** Present the final answer cleanly with units/assumptions stated.")
        lines.extend(steps if use_paragraph else [f"{i}. {s}" for i, s in enumerate(steps, start=1)])
        lines.append("")
        sec_idx += 1
    elif _is_comparison_question(q_text):
        subj_a, subj_b = _extract_comparison_subjects(q_text)
        lines.append(f"#### {sec_idx}. Structured Comparison: {subj_a} vs {subj_b}")
        lines.append(f"| Criterion | {subj_a} | {subj_b} |")
        lines.append("| :--- | :--- | :--- |")
        lines.append(f"| **Primary Purpose** | Core mechanism & direct use-case of {subj_a} | Complementary or contrasting approach in {subj_b} |")
        lines.append("| **Performance / Overhead** | Optimized for its primary access/execution pattern | Trades setup or runtime cost for flexibility/safety |")
        lines.append("| **Typical Exam Use Case** | Standard scenarios requiring targeted properties | Scenarios where alternative guarantees are prioritized |")
        lines.append("")
        if kb:
            for pt in kb["points"][: spec["points"] - 1]:
                lines.append(f"- {pt}")
            lines.append("")
        sec_idx += 1
    else:
        lines.append(f"#### {sec_idx}. Detailed Concepts & Key Points")
        if kb:
            pts = kb["points"][: max(3, spec["points"] - 1)]
            if use_paragraph:
                lines.append(" ".join(re.sub(r"\*\*", "", p) for p in pts))
            else:
                for p in pts:
                    lines.append(f"- {p}")
        else:
            focus_items = keywords[:4] if keywords else [concept, topic]
            generic_pts = [
                f"**Core Principle ({concept}):** Explain how *{concept}* operates within *{topic}* and why it is needed.",
                f"**Mechanism / Working:** Detail the sequence of operations involving {', '.join(focus_items)}.",
                f"**Key Factors & Constraints:** Highlight assumptions, edge cases, and practical conditions required for *{bloom}*-level mastery.",
            ]
            if is_deep:
                generic_pts.append("**Design / Analytical Considerations:** Discuss scalability, correctness guarantees, and real-world trade-offs.")
            if use_paragraph:
                lines.append(" ".join(re.sub(r"\*\*", "", p) for p in generic_pts))
            else:
                for p in generic_pts:
                    lines.append(f"- {p}")
        lines.append("")
        sec_idx += 1

    # Appropriate Diagram (only when question actually warrants an architecture/pipeline diagram)
    if kb and kb.get("diagram") and _needs_diagram(q_text, answer_format):
        lines.append(f"#### {sec_idx}. Architecture / Conceptual Diagram")
        lines.append(kb["diagram"])
        lines.append("")
        sec_idx += 1

    # Example
    if kb and kb.get("example") and answer_format in {"5 marks", "6 marks", "8 marks", "10 marks", "Detailed explanation"}:
        lines.append(f"#### {sec_idx}. Illustrative Example")
        lines.append(kb["example"])
        lines.append("")
        sec_idx += 1

    # Advantages / Disadvantages & Conclusion for 6, 8, 10 marks
    if answer_format in {"6 marks", "8 marks", "10 marks", "Detailed explanation"}:
        if kb and kb.get("pros_cons"):
            pro, con = kb["pros_cons"]
            lines.append(f"#### {sec_idx}. Advantages & Limitations")
            lines.append(f"- **Advantages:** {pro}")
            lines.append(f"- **Limitations / Trade-offs:** {con}")
            lines.append("")
            sec_idx += 1

        lines.append(f"#### {sec_idx}. Conclusion")
        lines.append(
            f"In summary, understanding **{concept}** enables solving practical *{topic}* problems accurately "
            f"while balancing correctness, efficiency, and exam-ready clarity."
        )

    return "\n".join(lines).strip(), ref_source, insufficient_notice


def _enforce_hard_word_limit(text: str, max_words: int = MAX_ANSWER_WORDS) -> tuple[str, bool]:
    """
    Enforce max_words as a hard upper bound without touching answers under the limit.
    If exceeded, trims cleanly at the closest preceding paragraph or sentence boundary.
    """
    words = text.split()
    if len(words) <= max_words:
        return text, False

    # Reconstruct character index near max_words
    count = 0
    cut_pos = len(text)
    for match in re.finditer(r"\S+", text):
        count += 1
        if count == max_words:
            cut_pos = match.end()
            break

    candidate = text[:cut_pos]
    # Prefer clean paragraph or sentence boundary in the last 20% of the candidate
    min_keep = int(len(candidate) * 0.8)
    para_break = candidate.rfind("\n\n")
    if para_break >= min_keep:
        trimmed = candidate[:para_break].rstrip()
    else:
        sent_break = max(candidate.rfind(". "), candidate.rfind(".\n"), candidate.rfind("```"))
        if sent_break >= min_keep:
            end_offset = 3 if candidate[sent_break : sent_break + 3] == "```" else 1
            trimmed = candidate[: sent_break + end_offset].rstrip()
        else:
            trimmed = candidate.rstrip()

    return trimmed, True


def _compute_token_budget(
    question_dict: dict[str, Any],
    answer_format: str,
    custom_word_target: Optional[int],
) -> int:
    """
    Compute a generous Gemini output token budget (up to MAX_OUTPUT_TOKENS) accounting
    for token-to-word expansion (~1.6–1.85x with Markdown/code/math formatting).
    """
    if custom_word_target is not None:
        clamped_words = max(30, min(MAX_ANSWER_WORDS, int(custom_word_target)))
        return max(400, min(MAX_OUTPUT_TOKENS, int(clamped_words * 1.85)))

    spec = _DEPTH_SPEC.get(answer_format, _DEPTH_SPEC["5 marks"])
    base_tokens = int(spec.get("max_tokens", 1400))

    # Boost headroom for genuinely complex questions when format allows deeper answers
    if answer_format in {"5 marks", "6 marks", "8 marks", "10 marks", "Detailed explanation", "Step-by-step solution"}:
        q_text = str(question_dict.get("original_text") or question_dict.get("question") or "").lower()
        bloom = str(question_dict.get("bloom_level") or "")
        complex_cues = ("algorithm", "derivation", "derive", "code", "implement", "architecture", "compare", "trade-off", "step by step", "design", "develop")
        is_complex = bloom in {"Analyze", "Evaluate", "Create"} or len(q_text.split()) >= 18 or any(c in q_text for c in complex_cues)
        if is_complex:
            base_tokens = min(MAX_OUTPUT_TOKENS, int(base_tokens * 1.45))

    return min(MAX_OUTPUT_TOKENS, base_tokens)


def generate_question_answer(
    question_dict: dict[str, Any],
    answer_format: str = "5 marks",
    answer_style: str = "Exam-oriented",
    reference_docs: Optional[list[dict[str, Any]]] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    custom_word_target: Optional[int] = None,
    timeout_seconds: float = 35.0,
) -> GeneratedAnswerResult:
    """
    Generate an answer strictly for the selected question, calibrated to selected marks/format,
    presentation style, and uploaded reference materials.
    Uses Gemini/OpenAI-compatible LLM API if configured, otherwise falls back cleanly to the offline engine.
    """
    q_text = str(question_dict.get("original_text") or question_dict.get("question") or "").strip()
    selected_marks = answer_format.replace(" marks", "") if "marks" in answer_format else answer_format
    passages = retrieve_relevant_passages(q_text, reference_docs or [], top_k=3)

    cfg = resolve_llm_config(api_key=api_key, model_name=model_name, base_url=base_url)
    key = cfg["api_key"]
    chosen_model = cfg["model"]
    effective_base_url = cfg["base_url"]
    provider_label = cfg["provider"]

    if key:
        try:
            from openai import OpenAI

            client_kwargs: dict[str, Any] = {
                "api_key": key,
                "timeout": timeout_seconds,
                "max_retries": 1,
            }
            if effective_base_url:
                client_kwargs["base_url"] = effective_base_url
            client = OpenAI(**client_kwargs)

            spec = _DEPTH_SPEC.get(answer_format, _DEPTH_SPEC["5 marks"])
            clamped_custom = max(30, min(MAX_ANSWER_WORDS, int(custom_word_target))) if custom_word_target else None
            target_len = f"up to ~{clamped_custom} words (hard max {MAX_ANSWER_WORDS} words)" if clamped_custom else spec["words"]
            max_tokens = _compute_token_budget(question_dict, answer_format, clamped_custom)

            if passages:
                ref_lines = [f"[{p.doc_name} - {p.section_label}]: {p.text}" for p in passages]
                ref_block = "\n\nSUPPLIED REFERENCE MATERIAL:\n" + "\n".join(ref_lines)
                ref_source = (
                    "Uploaded Reference Material ("
                    + ", ".join(sorted({p.doc_name for p in passages}))
                    + f") + {provider_label}"
                )
                insufficient_notice = (
                    "Uploaded reference passages had partial overlap with this question; "
                    "reference-grounded points and general academic knowledge are separated clearly."
                    if passages[0].score < 0.16
                    else ""
                )
                grounding_instruction = (
                    "Ground your answer primarily in SUPPLIED REFERENCE MATERIAL above and preserve its terminology. "
                    "Cite only the exact provided labels like [DocName - Section]; NEVER invent page numbers or unseen citations. "
                    "If you add explanations beyond the supplied excerpts, place them under a clearly labeled "
                    "'Additional Explanation (General Academic Knowledge)' subsection."
                )
            else:
                ref_block = "\n\nSUPPLIED REFERENCE MATERIAL: None provided or no matching passages found."
                ref_source = f"{provider_label} General Academic Knowledge (No matching reference document)"
                insufficient_notice = (
                    "No uploaded reference material matched this question; generated using general academic knowledge."
                    if reference_docs
                    else ""
                )
                grounding_instruction = (
                    "No reference document matched this question. Answer using accurate academic knowledge, "
                    "and NEVER claim the answer was extracted from a textbook or uploaded notes. "
                    "NEVER invent citations or page numbers."
                )

            system_prompt = (
                "You are QuestionIQ's academic Answer Support tutor helping a university student prepare exam answers. "
                "Generate an answer strictly tailored to the exact selected question, requested marks/format, and presentation style.\n"
                "Rules:\n"
                "1. Directly answer the exact question asked; avoid generic filler, repetition, or padding.\n"
                f"2. Calibrate depth, structure, and length to {answer_format} ({target_len}). {spec.get('guidance', '')}\n"
                f"3. Treat {MAX_ANSWER_WORDS:,} words as a HARD MAXIMUM, NOT a target: keep simple questions concise, and only scale toward 1,500–3,500 words when a complex question genuinely requires detailed derivations, algorithms, code walkthroughs, examples, or structured subsections.\n"
                f"4. Follow the requested presentation style: {answer_style}.\n"
                f"5. {grounding_instruction}\n"
                "6. Include headings, bullet points, formulas, tables, or a clean ASCII diagram ONLY when genuinely helpful for the question."
            )
            user_prompt = (
                f"Question: {q_text}\n"
                f"Topic: {question_dict.get('topic', 'General')}\n"
                f"Unit: {question_dict.get('unit') or 'Not specified'}\n"
                f"Bloom Cognitive Level: {question_dict.get('bloom_level', 'Understand')}\n"
                f"Requested Marks / Format: {answer_format} (Guidance: {target_len})\n"
                f"Presentation Style: {answer_style}\n"
                f"{ref_block}"
            )

            models_to_try = [chosen_model]
            if cfg["is_gemini"]:
                for fallback_m in GEMINI_FALLBACK_MODELS:
                    if fallback_m not in models_to_try:
                        models_to_try.append(fallback_m)

            last_err_cat = "api_error"
            last_err_msg = ""
            tried_models: list[str] = []

            for idx_m, candidate_model in enumerate(models_to_try):
                tried_models.append(candidate_model)
                try:
                    resp = client.chat.completions.create(
                        model=candidate_model,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        temperature=0.3,
                        max_tokens=max_tokens,
                    )
                    ans_text = ""
                    finish_reason = None
                    if getattr(resp, "choices", None):
                        ans_text = (resp.choices[0].message.content or "").strip()
                        finish_reason = getattr(resp.choices[0], "finish_reason", None)
                    if not ans_text:
                        raise ValueError("Empty response from AI model.")

                    ans_text, was_word_capped = _enforce_hard_word_limit(ans_text, MAX_ANSWER_WORDS)
                    if was_word_capped:
                        ans_text += f"\n\n*(Answer capped cleanly at the {MAX_ANSWER_WORDS:,}-word maximum.)*"
                    elif finish_reason == "length":
                        ans_text += "\n\n*(Note: Response reached the configured output token limit.)*"

                    return GeneratedAnswerResult(
                        question_text=q_text,
                        selected_marks=selected_marks,
                        answer_format=answer_format,
                        answer_style=answer_style,
                        answer_text=ans_text,
                        reference_source=ref_source,
                        retrieved_passages=passages,
                        mode_used=f"{provider_label.lower()} ({candidate_model})",
                        insufficient_reference_notice=insufficient_notice,
                    )
                except Exception as exc:
                    err_cat, err_msg = _classify_llm_error(exc, key)
                    last_err_cat, last_err_msg = err_cat, err_msg
                    # Do not retry other models on auth failure, bad request, or quota exhaustion
                    if err_cat in ("authentication_error", "bad_request", "rate_limit", "safety_blocked"):
                        break
                    # For transient 5xx / 404 / timeout / empty response, try next verified Gemini fallback model
                    if idx_m < len(models_to_try) - 1:
                        time.sleep(0.4)
                        continue

            raise RuntimeError(f"{last_err_cat}::{last_err_msg} (tried: {', '.join(tried_models)})")
        except Exception as exc:
            raw_exc = str(exc)
            if "::" in raw_exc:
                err_cat, safe_reason = raw_exc.split("::", 1)
            else:
                err_cat, safe_reason = _classify_llm_error(exc, key)
            offline_text, ref_source, notice = _build_offline_answer(
                question_dict, answer_format, answer_style, passages, custom_word_target
            )
            return GeneratedAnswerResult(
                question_text=q_text,
                selected_marks=selected_marks,
                answer_format=answer_format,
                answer_style=answer_style,
                answer_text=offline_text,
                reference_source=ref_source,
                retrieved_passages=passages,
                mode_used="offline-fallback",
                insufficient_reference_notice=notice,
                fallback_reason=f"{provider_label} failed — {safe_reason} Using local structured fallback engine.",
                error_category=err_cat,
            )

    offline_text, ref_source, notice = _build_offline_answer(
        question_dict, answer_format, answer_style, passages, custom_word_target
    )
    return GeneratedAnswerResult(
        question_text=q_text,
        selected_marks=selected_marks,
        answer_format=answer_format,
        answer_style=answer_style,
        answer_text=offline_text,
        reference_source=ref_source,
        retrieved_passages=passages,
        mode_used="offline-structured",
        insufficient_reference_notice=notice,
        fallback_reason="No API key found in environment variables or Streamlit Secrets (GEMINI_API_KEY / OPENAI_API_KEY) — generated using local structured engine.",
    )
