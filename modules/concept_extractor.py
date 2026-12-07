"""Core concept, TF-IDF keyword, noun-phrase extraction, and syllabus-based topic/unit matching."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.preprocessor import preprocess_question

# Action verbs excluded when extracting subject-matter concepts
_BLOOM_STOP_VERBS = {
    "define", "list", "state", "name", "identify", "recall", "mention", "label",
    "match", "recognize", "specify", "cite", "tabulate", "explain", "describe",
    "summarize", "summarise", "discuss", "illustrate", "clarify", "interpret",
    "outline", "paraphrase", "translate", "rephrase", "review", "calculate",
    "solve", "demonstrate", "implement", "use", "apply", "compute", "execute",
    "operate", "show", "perform", "derive", "employ", "write", "analyze",
    "analyse", "compare", "differentiate", "examine", "investigate", "distinguish",
    "contrast", "inspect", "categorize", "classify", "deconstruct", "evaluate",
    "justify", "critique", "assess", "defend", "validate", "judge", "appraise",
    "prioritize", "recommend", "verify", "rate", "design", "develop", "formulate",
    "construct", "propose", "create", "compose", "synthesize", "architect",
    "invent", "devise", "generate", "give", "what", "why", "how", "suitable",
    "example", "following", "given", "question", "short", "note", "notes",
}

# Reusable domain topic dictionary (extended from original analyzer.py)
DEFAULT_TOPIC_KEYWORDS: dict[str, list[str]] = {
    "Database Normalization": [
        "normalization", "normal form", "1nf", "2nf", "3nf", "bcnf", "4nf",
        "functional dependency", "functional dependencies", "denormalization",
        "lossless", "dependency preserving",
    ],
    "SQL & Queries": [
        "sql", "query", "select", "join", "inner join", "left join", "right join",
        "group by", "order by", "having", "nested query", "subquery", "truncate",
        "drop table", "delete", "aggregate",
    ],
    "Transactions & Concurrency": [
        "transaction", "acid", "concurrency", "serializability", "serializable",
        "deadlock", "commit", "rollback", "2pl", "two phase locking", "isolation level",
        "schedule", "conflict serializable",
    ],
    "Indexing & Optimization": [
        "index", "indexing", "b-tree", "b+ tree", "clustered index", "execution plan",
        "bottleneck", "slow performance", "query optimization", "composite index",
    ],
    "Database Design & Architecture": [
        "er diagram", "entity relationship", "schema", "database design",
        "conceptual model", "relational model", "three level architecture", "nosql",
        "distributed database",
    ],
    "Database Fundamentals": [
        "database", "dbms", "primary key", "foreign key", "candidate key",
        "superkey", "referential integrity", "constraint", "constraints",
    ],
    "Machine Learning": [
        "machine learning", "supervised", "unsupervised", "overfitting", "underfitting",
        "training dataset", "feature scaling", "linear regression", "knn", "k-nearest",
        "logistic regression", "clustering", "k-means", "decision tree", "feature engineering",
        "classification", "regression", "standardization", "spam",
    ],
    "ML Metrics & Evaluation": [
        "confusion matrix", "precision", "recall", "f1-score", "accuracy",
        "cross-validation", "roc", "auc", "model evaluation", "imbalanced dataset",
    ],
    "Deep Learning & Neural Networks": [
        "neural network", "deep learning", "cnn", "rnn", "lstm", "backpropagation",
        "loss function", "activation function", "gradient descent", "dropout",
    ],
    "Operating Systems": [
        "operating system", "process", "thread", "virtual memory", "paging",
        "scheduling", "fcfs", "round robin", "cpu scheduling", "deadlock",
        "semaphore", "mutex", "memory management", "multitasking",
    ],
    "Algorithms & Data Structures": [
        "algorithm", "binary search", "time complexity", "big o", "sorting",
        "merge sort", "quicksort", "stack", "queue", "linked list", "tree", "graph",
        "shortest path", "dijkstra", "dynamic programming", "greedy", "cycle",
    ],
}


@dataclass
class ConceptExtractionResult:
    concept: str
    topic: str
    unit: Optional[str] = None
    keywords: list[str] = field(default_factory=list)
    noun_phrases: list[str] = field(default_factory=list)
    matched_by: str = "keywords"


def parse_syllabus_text(syllabus_text: str) -> list[dict[str, str]]:
    """
    Parse user-supplied syllabus text into structured {unit, topic, keywords} rows.
    Supports formats like:
      - 'Unit 1: Normalization - 1NF, 2NF, 3NF, BCNF'
      - 'Module 2 | Process Scheduling | FCFS, SJF, Round Robin'
      - Plain topic list (one per line, no invented units)
    """
    entries: list[dict[str, str]] = []
    if not syllabus_text or not syllabus_text.strip():
        return entries

    current_unit = ""
    for raw_line in syllabus_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # Pipe or CSV-like delimiter
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            if len(parts) >= 2:
                entries.append(
                    {
                        "unit": parts[0],
                        "topic": parts[1],
                        "keywords": parts[2] if len(parts) >= 3 else parts[1],
                    }
                )
                continue

        # Check leading Unit/Module label
        unit_m = re.match(
            r"^((?:unit|module|chapter)\s*[-–—:]?\s*(?:[IVX]+|\d+))\s*[:\-–—]\s*(.+)$",
            line,
            re.IGNORECASE,
        )
        if unit_m:
            current_unit = re.sub(r"\s+", " ", unit_m.group(1)).strip().title()
            current_unit = re.sub(
                r"\b([ivx]+)\b",
                lambda m: m.group(1).upper(),
                current_unit,
                flags=re.IGNORECASE,
            )
            rest = unit_m.group(2).strip()
            # Split topic vs sub-keywords if ':' or '-' present
            if ":" in rest:
                topic_part, kw_part = rest.split(":", 1)
            elif " - " in rest:
                topic_part, kw_part = rest.split(" - ", 1)
            else:
                topic_part, kw_part = rest, rest
            entries.append({"unit": current_unit, "topic": topic_part.strip(), "keywords": kw_part.strip()})
            continue

        # Standalone unit heading line
        if re.fullmatch(r"(?:unit|module|chapter)\s*[-–—:]?\s*(?:[IVX]+|\d+)", line, re.IGNORECASE):
            current_unit = re.sub(r"\s+", " ", line).strip().title()
            continue

        # Bullet or topic line under current_unit (or unmapped unit)
        clean_topic = re.sub(r"^[-•*\d\.\)]+\s*", "", line).strip()
        if clean_topic:
            if ":" in clean_topic:
                t_part, k_part = clean_topic.split(":", 1)
                entries.append({"unit": current_unit, "topic": t_part.strip(), "keywords": k_part.strip()})
            else:
                entries.append({"unit": current_unit, "topic": clean_topic, "keywords": clean_topic})

    return entries


def extract_noun_phrases(question_text: str) -> list[str]:
    """Identify domain noun phrases using NLTK POS chunking or heuristic multi-word patterns."""
    prep = preprocess_question(question_text)
    tokens = [t for t in prep.tokens if t not in _BLOOM_STOP_VERBS]

    phrases: list[str] = []
    try:
        import nltk  # type: ignore

        tagged = nltk.pos_tag(prep.tokens)
        current: list[str] = []
        for word, pos in tagged:
            if word in _BLOOM_STOP_VERBS:
                if len(current) >= 2:
                    phrases.append(" ".join(current))
                current = []
                continue
            if pos.startswith(("JJ", "NN")) and len(word) > 1:
                current.append(word)
            else:
                if len(current) >= 2 or (len(current) == 1 and len(current[0]) > 3):
                    phrases.append(" ".join(current))
                current = []
        if len(current) >= 2 or (len(current) == 1 and len(current[0]) > 3):
            phrases.append(" ".join(current))
    except Exception:
        # Fallback: extract meaningful 2-word & 1-word non-stopword sequences
        filtered = [t for t in prep.filtered_tokens if t not in _BLOOM_STOP_VERBS]
        for i in range(len(filtered) - 1):
            phrases.append(f"{filtered[i]} {filtered[i + 1]}")
        phrases.extend(filtered[:4])

    # Deduplicate while preserving order
    seen: set[str] = set()
    unique: list[str] = []
    for p in phrases:
        p_clean = p.strip()
        if p_clean and p_clean not in seen and p_clean not in _BLOOM_STOP_VERBS:
            seen.add(p_clean)
            unique.append(p_clean)
    return unique[:6]


def _match_syllabus(
    question_text: str,
    cleaned_text: str,
    syllabus_entries: list[dict[str, Any]],
) -> Optional[tuple[str, Optional[str], str]]:
    """Match a question against user-provided syllabus entries. Returns (topic, unit, reason) or None."""
    if not syllabus_entries:
        return None

    q_lower = question_text.lower()
    best_score = 0.0
    best_entry: Optional[dict[str, Any]] = None

    # 1. Direct keyword overlap scoring
    q_tokens = set(cleaned_text.split()) | set(re.findall(r"[a-z0-9\+\#\-]{2,}", q_lower))
    for entry in syllabus_entries:
        topic = str(entry.get("topic", "")).strip()
        kw_raw = str(entry.get("keywords", "") or topic)
        kw_items = [k.strip().lower() for k in re.split(r"[,;/]+", kw_raw) if k.strip()]
        if topic.lower() not in kw_items:
            kw_items.append(topic.lower())

        score = 0.0
        for kw in kw_items:
            if len(kw) >= 3 and kw in q_lower:
                score += 2.0 if " " in kw else 1.2
            else:
                kw_toks = {t for t in re.findall(r"[a-z0-9]+", kw) if len(t) > 2}
                overlap = len(kw_toks & q_tokens)
                if overlap:
                    score += 0.6 * overlap

        if score > best_score:
            best_score = score
            best_entry = entry

    if best_entry is not None and best_score >= 1.2:
        unit_val = str(best_entry.get("unit") or "").strip() or None
        return str(best_entry["topic"]).strip(), unit_val, "syllabus-keyword"

    # 2. TF-IDF cosine fallback against syllabus entries
    docs = [f"{e.get('topic', '')} {e.get('keywords', '')}" for e in syllabus_entries]
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        matrix = vec.fit_transform(docs + [question_text])
        sims = cosine_similarity(matrix[-1:], matrix[:-1]).flatten()
        best_idx = int(sims.argmax())
        if float(sims[best_idx]) >= 0.18:
            entry = syllabus_entries[best_idx]
            unit_val = str(entry.get("unit") or "").strip() or None
            return str(entry["topic"]).strip(), unit_val, "syllabus-tfidf"
    except Exception:
        pass

    return None


def extract_concepts_batch(
    questions: list[dict[str, Any]],
    syllabus_entries: Optional[list[dict[str, Any]]] = None,
) -> list[ConceptExtractionResult]:
    """
    Extract keywords, TF-IDF salient terms, noun phrases, primary concept, topic,
    and syllabus-mapped unit across a batch of questions.
    Does not invent topics or units when insufficient information exists.
    """
    if not questions:
        return []

    texts = [str(q.get("original_text") or q.get("question") or "") for q in questions]
    preps = [preprocess_question(t) for t in texts]

    # Compute corpus TF-IDF keywords
    corpus_docs = [p.cleaned_text or p.lowercased_text for p in preps]
    tfidf_top_terms: list[list[str]] = [[] for _ in questions]
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=600)
        tfidf_matrix = vectorizer.fit_transform(corpus_docs)
        feature_names = vectorizer.get_feature_names_out()
        for idx in range(len(questions)):
            row = tfidf_matrix[idx].toarray().flatten()
            ranked_idx = row.argsort()[::-1]
            terms: list[str] = []
            for fi in ranked_idx:
                if row[fi] <= 0:
                    break
                term = str(feature_names[fi])
                if all(w not in _BLOOM_STOP_VERBS for w in term.split()):
                    terms.append(term)
                if len(terms) >= 6:
                    break
            tfidf_top_terms[idx] = terms
    except Exception:
        pass

    results: list[ConceptExtractionResult] = []
    for idx, q_dict in enumerate(questions):
        orig_text = texts[idx]
        prep = preps[idx]
        existing_unit = str(q_dict.get("unit") or "").strip() or None
        noun_phrases = extract_noun_phrases(orig_text)

        # Combine TF-IDF terms + non-verb lemmas for keywords
        kw_candidates: list[str] = []
        for term in tfidf_top_terms[idx] + [lm for lm in prep.lemmas if lm not in _BLOOM_STOP_VERBS]:
            if term and term not in kw_candidates:
                kw_candidates.append(term)
        keywords = kw_candidates[:6]

        # Primary concept: prefer informative multi-word noun phrase or top TF-IDF bigram
        concept = ""
        for np_item in noun_phrases:
            if " " in np_item:
                concept = np_item.title()
                break
        if not concept and keywords:
            concept = keywords[0].title()
        elif not concept and noun_phrases:
            concept = noun_phrases[0].title()
        else:
            concept = concept or "Unclassified Concept"

        # Topic & Unit resolution:
        # 1. User syllabus match takes priority
        topic = "General / Unmapped"
        unit = existing_unit
        matched_by = "unmapped"

        if syllabus_entries:
            syl_match = _match_syllabus(orig_text, prep.cleaned_text, syllabus_entries)
            if syl_match is not None:
                topic, syl_unit, matched_by = syl_match
                if unit is None and syl_unit:
                    unit = syl_unit

        # 2. Domain topic dictionary fallback (if syllabus didn't match)
        if matched_by == "unmapped":
            q_lower = orig_text.lower()
            best_topic = ""
            best_hits = 0
            for t_name, t_kws in DEFAULT_TOPIC_KEYWORDS.items():
                hits = sum(2 if " " in kw and kw in q_lower else (1 if kw in q_lower else 0) for kw in t_kws)
                if hits > best_hits:
                    best_hits = hits
                    best_topic = t_name
            if best_hits >= 1:
                topic = best_topic
                matched_by = "domain-keywords"
            elif concept and concept != "Unclassified Concept":
                # Use extracted core concept only if meaningful, never invent unit
                topic = concept
                matched_by = "tfidf-concept"

        results.append(
            ConceptExtractionResult(
                concept=concept,
                topic=topic,
                unit=unit,
                keywords=keywords,
                noun_phrases=noun_phrases,
                matched_by=matched_by,
            )
        )

    return results
