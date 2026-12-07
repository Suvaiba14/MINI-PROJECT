"""Three-level repeated-question detection: Exact normalization, TF-IDF cosine, and optional Sentence Transformers."""

from __future__ import annotations

import importlib.util
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from modules.preprocessor import preprocess_question


def is_sentence_transformers_available() -> bool:
    """Return True if sentence_transformers is installed in the environment."""
    return importlib.util.find_spec("sentence_transformers") is not None


def normalize_for_exact_match(question_text: str) -> str:
    """Normalize text for exact duplicate comparison (lowercase, strip punctuation & extra spaces)."""
    text = (question_text or "").lower().strip()
    text = re.sub(r"^(?:q(?:uestion)?\s*\.?\s*\d+[\.:\)]|\d+[\.:\)])\s*", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class SimilarityPair:
    question_id_a: Any
    question_id_b: Any
    paper_a: str
    paper_b: str
    question_a: str
    question_b: str
    tfidf_score: float
    semantic_score: Optional[float]
    combined_score: float
    category: str  # Exact Duplicate | Highly Similar | Related | Unrelated


@dataclass
class RepeatedQuestionGroup:
    group_id: str
    category: str  # Exact Duplicate | Highly Similar
    max_similarity_pct: float
    avg_similarity_pct: float
    occurrence_count: int
    source_papers: list[str] = field(default_factory=list)
    questions: list[dict[str, Any]] = field(default_factory=list)
    verification_status: str = "Pending Review"


@dataclass
class SimilarityAnalysisOutput:
    groups: list[RepeatedQuestionGroup] = field(default_factory=list)
    pairs: list[SimilarityPair] = field(default_factory=list)
    related_pairs: list[SimilarityPair] = field(default_factory=list)
    question_annotations: dict[Any, tuple[Optional[str], Optional[float], str]] = field(default_factory=dict)
    semantic_used: bool = False
    semantic_note: str = ""


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def detect_repeated_questions(
    questions: list[dict[str, Any]],
    similarity_threshold: float = 0.70,
    related_threshold: float = 0.45,
    use_semantic: bool = False,
    cross_paper_only: bool = False,
    verifications: Optional[dict[str, dict[str, Any]]] = None,
    semantic_model_name: str = "all-MiniLM-L6-v2",
) -> SimilarityAnalysisOutput:
    """
    Detect exact duplicates, TF-IDF cosine similar questions, and optional Sentence Transformer
    semantic matches across uploaded papers.
    Distinguishes Exact Duplicate, Highly Similar, Related, and Unrelated questions.
    """
    output = SimilarityAnalysisOutput()
    if len(questions) < 2:
        for q in questions:
            qid = q.get("question_id", q.get("number"))
            output.question_annotations[qid] = (None, None, "Unique")
        return output

    verifications = verifications or {}
    n = len(questions)
    orig_texts = [str(q.get("original_text") or q.get("question") or "") for q in questions]
    exact_forms = [normalize_for_exact_match(t) for t in orig_texts]
    cleaned_docs = [
        (str(q.get("cleaned_text") or "").strip() or preprocess_question(t).cleaned_text or exact_forms[i])
        for i, (q, t) in enumerate(zip(questions, orig_texts))
    ]

    # 1. TF-IDF Cosine Matrix (blend concept-lemma similarity and surface wording similarity)
    try:
        vec_concept = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        mat_concept = vec_concept.fit_transform(cleaned_docs)
        sim_concept = cosine_similarity(mat_concept)

        vec_surface = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        mat_surface = vec_surface.fit_transform(exact_forms)
        sim_surface = cosine_similarity(mat_surface)

        tfidf_sim = 0.70 * sim_concept + 0.30 * sim_surface
    except Exception:
        tfidf_sim = np.eye(n)

    # 2. Optional Sentence Transformers Semantic Similarity
    semantic_sim: Optional[np.ndarray] = None
    if use_semantic:
        if is_sentence_transformers_available():
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore

                model = SentenceTransformer(semantic_model_name)
                embs = model.encode(orig_texts, normalize_embeddings=True)
                semantic_sim = np.matmul(embs, embs.T)
                output.semantic_used = True
                output.semantic_note = f"Semantic similarity enabled ({semantic_model_name})."
            except Exception as exc:
                output.semantic_note = f"Sentence Transformers unavailable at runtime ({exc}); used TF-IDF cosine similarity."
        else:
            output.semantic_note = "Sentence Transformers package not installed; used TF-IDF cosine similarity."
    else:
        output.semantic_note = "TF-IDF + Cosine similarity active (optional Sentence Transformers disabled)."

    uf = _UnionFind(n)
    max_q_sim: dict[int, float] = {i: 0.0 for i in range(n)}
    q_match_type: dict[int, str] = {i: "Unique" for i in range(n)}

    for i in range(n):
        for j in range(i + 1, n):
            paper_a = str(questions[i].get("paper_name", ""))
            paper_b = str(questions[j].get("paper_name", ""))
            if cross_paper_only and paper_a == paper_b and paper_a != "":
                continue

            is_exact = bool(exact_forms[i]) and exact_forms[i] == exact_forms[j]
            tf_score = float(max(0.0, min(1.0, tfidf_sim[i, j])))
            sem_score = float(max(0.0, min(1.0, semantic_sim[i, j]))) if semantic_sim is not None else None

            if is_exact:
                combined = 1.0
                category = "Exact Duplicate"
            else:
                if sem_score is not None:
                    combined = round(0.45 * tf_score + 0.55 * sem_score, 4)
                else:
                    combined = round(tf_score, 4)

                if combined >= similarity_threshold:
                    category = "Highly Similar"
                elif combined >= related_threshold:
                    category = "Related"
                else:
                    category = "Unrelated"

            qid_a = questions[i].get("question_id", i + 1)
            qid_b = questions[j].get("question_id", j + 1)

            pair = SimilarityPair(
                question_id_a=qid_a,
                question_id_b=qid_b,
                paper_a=paper_a,
                paper_b=paper_b,
                question_a=orig_texts[i],
                question_b=orig_texts[j],
                tfidf_score=round(tf_score * 100.0, 1),
                semantic_score=round(sem_score * 100.0, 1) if sem_score is not None else None,
                combined_score=round(combined * 100.0, 1),
                category=category,
            )

            if category in ("Exact Duplicate", "Highly Similar"):
                output.pairs.append(pair)
                uf.union(i, j)
                if combined > max_q_sim[i]:
                    max_q_sim[i] = combined
                    q_match_type[i] = category
                elif category == "Exact Duplicate":
                    q_match_type[i] = "Exact Duplicate"

                if combined > max_q_sim[j]:
                    max_q_sim[j] = combined
                    q_match_type[j] = category
                elif category == "Exact Duplicate":
                    q_match_type[j] = "Exact Duplicate"
            elif category == "Related":
                output.related_pairs.append(pair)
                if q_match_type[i] == "Unique":
                    q_match_type[i] = "Related"
                    max_q_sim[i] = max(max_q_sim[i], combined)
                if q_match_type[j] == "Unique":
                    q_match_type[j] = "Related"
                    max_q_sim[j] = max(max_q_sim[j], combined)

    # Build connected components with >= 2 questions
    components: dict[int, list[int]] = {}
    for idx in range(n):
        root = uf.find(idx)
        components.setdefault(root, []).append(idx)

    group_counter = 0
    for indices in components.values():
        if len(indices) < 2:
            continue
        group_counter += 1
        gid = f"GRP-{group_counter:03d}"

        group_questions = [questions[idx] for idx in indices]
        idx_set = set(indices)
        group_pair_scores: list[float] = []
        has_exact = False
        has_non_exact = False

        for p in output.pairs:
            qa = p.question_id_a
            qb = p.question_id_b
            qids_in_grp = {questions[idx].get("question_id", idx + 1) for idx in idx_set}
            if qa in qids_in_grp and qb in qids_in_grp:
                group_pair_scores.append(p.combined_score)
                if p.category == "Exact Duplicate":
                    has_exact = True
                else:
                    has_non_exact = True

        group_cat = "Exact Duplicate" if (has_exact and not has_non_exact) else "Highly Similar"
        max_sim_pct = round(max(group_pair_scores), 1) if group_pair_scores else 100.0
        avg_sim_pct = round(sum(group_pair_scores) / len(group_pair_scores), 1) if group_pair_scores else 100.0
        papers = sorted({str(q.get("paper_name", "Unknown")) for q in group_questions})
        ver_status = verifications.get(gid, {}).get("status", "Pending Review")

        output.groups.append(
            RepeatedQuestionGroup(
                group_id=gid,
                category=group_cat,
                max_similarity_pct=max_sim_pct,
                avg_similarity_pct=avg_sim_pct,
                occurrence_count=len(group_questions),
                source_papers=papers,
                questions=group_questions,
                verification_status=ver_status,
            )
        )

        for idx in indices:
            qid = questions[idx].get("question_id", idx + 1)
            score_pct = round(max_q_sim[idx] * 100.0, 1)
            output.question_annotations[qid] = (gid, score_pct, q_match_type[idx])

    # Annotate remaining ungrouped questions
    for idx in range(n):
        qid = questions[idx].get("question_id", idx + 1)
        if qid not in output.question_annotations:
            score_pct = round(max_q_sim[idx] * 100.0, 1) if max_q_sim[idx] > 0 else None
            output.question_annotations[qid] = (None, score_pct, q_match_type[idx])

    # Sort groups by occurrence count & similarity descending
    output.groups.sort(key=lambda g: (g.occurrence_count, g.max_similarity_pct), reverse=True)
    output.pairs.sort(key=lambda p: p.combined_score, reverse=True)
    output.related_pairs.sort(key=lambda p: p.combined_score, reverse=True)
    return output
