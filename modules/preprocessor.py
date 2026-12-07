"""NLP preprocessing pipeline using NLTK tokenization, stop-word removal, and lemmatization."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Lightweight built-in English stopwords fallback in case NLTK corpora/binary cannot load
_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "for",
    "from", "has", "have", "he", "in", "is", "it", "its", "of", "on", "or",
    "that", "the", "to", "was", "were", "will", "with", "this", "these", "those",
    "into", "your", "their", "them", "they", "which", "who", "whom", "can",
    "could", "should", "would", "may", "might", "must", "do", "does", "did",
    "between", "among", "using", "suitable", "example", "examples", "given",
}

try:
    import nltk  # type: ignore
    from nltk.corpus import stopwords as _nltk_stopwords  # type: ignore
    from nltk.stem import WordNetLemmatizer  # type: ignore
    from nltk.tokenize import word_tokenize as _nltk_word_tokenize  # type: ignore

    _NLTK_IMPORTED = True
except (ImportError, OSError):
    nltk = None  # type: ignore
    _NLTK_IMPORTED = False


def _get_stopwords() -> set[str]:
    if _NLTK_IMPORTED:
        try:
            sw = set(_nltk_stopwords.words("english"))
            return sw
        except (LookupError, PermissionError, OSError):
            pass
    return set(_FALLBACK_STOPWORDS)


def _get_lemmatizer():
    if _NLTK_IMPORTED:
        try:
            lem = WordNetLemmatizer()
            # Trigger corpus load check
            lem.lemmatize("tests", pos="n")
            return lem
        except (LookupError, PermissionError, OSError):
            pass
    return None


def _map_pos_tag(tag: str) -> str:
    if tag.startswith("J"):
        return "a"
    if tag.startswith("V"):
        return "v"
    if tag.startswith("R"):
        return "r"
    return "n"


def _simple_lemmatize(token: str) -> str:
    """Deterministic fallback lemmatizer when WordNet is unavailable."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        stem = token[:-3]
        return stem + "e" if stem.endswith(("iz", "at", "mak", "defin", "analyz", "calculat", "compar")) else stem
    if token.endswith("ed") and len(token) > 4:
        stem = token[:-2]
        return stem + "e" if stem.endswith(("iz", "at", "defin", "analyz", "calculat", "compar")) else stem
    if token.endswith("es") and len(token) > 4:
        if token.endswith(("ches", "shes", "sses", "xes", "zes")):
            return token[:-2]
        return token[:-1]
    if token.endswith("s") and len(token) > 3 and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


@dataclass
class PreprocessResult:
    """Preserves original question alongside every NLP preprocessing stage."""

    original_text: str
    normalized_text: str
    lowercased_text: str
    tokens: list[str] = field(default_factory=list)
    filtered_tokens: list[str] = field(default_factory=list)
    lemmas: list[str] = field(default_factory=list)
    cleaned_text: str = ""
    word_count: int = 0
    clause_count: int = 1
    engine: str = "nltk"


def preprocess_question(question_text: str) -> PreprocessResult:
    """
    Run full NLP preprocessing while preserving original_text untouched:
      1. Unicode normalization & formatting cleanup
      2. Lowercase conversion
      3. Symbol cleaning
      4. Tokenization (NLTK word_tokenize or regex fallback)
      5. Stop-word removal
      6. POS-aware lemmatization (NLTK WordNetLemmatizer or deterministic fallback)
    """
    original = (question_text or "").strip()
    if not original:
        return PreprocessResult(original_text="", normalized_text="", lowercased_text="", word_count=0, clause_count=0)

    # 1. Unicode normalization & formatting cleanup
    normalized = unicodedata.normalize("NFKC", original)
    normalized = normalized.replace("\u2013", "-").replace("\u2014", "-").replace("\u2018", "'").replace("\u2019", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"')
    normalized = re.sub(r"\s+", " ", normalized).strip()

    # Clause count estimation (semicolons, commas, conjunctions, multi-question separators)
    clause_markers = re.findall(r"(?:[,;?]|\b(?:and|or|also|while|whereas|then|with)\b)", normalized, flags=re.IGNORECASE)
    clause_count = max(1, 1 + len(clause_markers))

    # 2. Lowercase & symbol cleaning for NLP processing
    lowercased = normalized.lower()
    symbol_cleaned = re.sub(r"[^a-z0-9\+\#\-\/\s]", " ", lowercased)
    symbol_cleaned = re.sub(r"\s+", " ", symbol_cleaned).strip()

    # 3. Tokenization
    engine_label = "fallback"
    if _NLTK_IMPORTED:
        try:
            raw_tokens = _nltk_word_tokenize(symbol_cleaned)
            engine_label = "nltk"
        except (LookupError, PermissionError, OSError):
            raw_tokens = re.findall(r"[a-z0-9\+\#\-]+", symbol_cleaned)
    else:
        raw_tokens = re.findall(r"[a-z0-9\+\#\-]+", symbol_cleaned)

    tokens = [tok.strip("-/") for tok in raw_tokens if tok.strip("-/") and any(ch.isalnum() for ch in tok)]

    # 4. Stop-word removal
    stop_words = _get_stopwords()
    # Keep short academic acronyms like sql, os, ml, er, ai, b+
    filtered_tokens = [t for t in tokens if t not in stop_words and (len(t) > 1 or t.isdigit())]

    # 5. POS-aware lemmatization
    lemmatizer = _get_lemmatizer()
    lemmas: list[str] = []
    if lemmatizer is not None and filtered_tokens:
        try:
            tagged = nltk.pos_tag(filtered_tokens)
            for tok, pos in tagged:
                lemmas.append(lemmatizer.lemmatize(tok, pos=_map_pos_tag(pos)))
            engine_label = "nltk"
        except (LookupError, PermissionError, OSError):
            lemmas = [lemmatizer.lemmatize(tok) for tok in filtered_tokens]
    else:
        lemmas = [_simple_lemmatize(tok) for tok in filtered_tokens]

    cleaned_text = " ".join(lemmas)

    return PreprocessResult(
        original_text=original,
        normalized_text=normalized,
        lowercased_text=lowercased,
        tokens=tokens,
        filtered_tokens=filtered_tokens,
        lemmas=lemmas,
        cleaned_text=cleaned_text,
        word_count=len(normalized.split()),
        clause_count=clause_count,
        engine=engine_label,
    )
