"""Modular Bloom's Taxonomy classifier with multi-verb scoring, conflict resolution, and confidence."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

BLOOM_LEVELS = ["Remember", "Understand", "Apply", "Analyze", "Evaluate", "Create"]

BLOOM_LEVEL_TO_NUM = {lvl: i + 1 for i, lvl in enumerate(BLOOM_LEVELS)}

# High-priority multi-word cognitive phrases
BLOOM_PHRASES: dict[str, list[str]] = {
    "Create": [
        "design and develop", "design and implement", "formulate a", "formulate an",
        "construct an algorithm", "propose a solution", "propose an", "develop a model",
        "architect a", "build a system", "create a schema", "construct a database",
        "develop an er", "design sql tables", "develop a solution", "design a",
        "design an", "develop a", "develop an", "construct a", "propose a",
    ],
    "Evaluate": [
        "critique the", "evaluate whether", "justify the choice", "assess the impact",
        "defend the use", "validate whether", "judge the suitability", "appraise the",
        "assess whether", "evaluate the performance", "justify the use", "evaluate the use",
        "which is better", "is it appropriate", "critically evaluate", "justify your",
    ],
    "Analyze": [
        "compare and contrast", "differentiate between", "distinguish between",
        "analyze the effect", "analyse the effect", "investigate the cause",
        "investigate the effect", "examine the given", "identify the bottleneck",
        "break down", "analyze the functional", "analyze why", "analyse why",
        "compare 2nf and 3nf", "examine the", "compare normalization", "analyze the",
        "analyse the",
    ],
    "Apply": [
        "calculate the", "write an sql query", "write a sql query", "apply the",
        "use an inner join", "implement a", "solve the following", "compute the",
        "demonstrate how", "write a query", "convert the given", "apply first",
        "calculate the total", "apply standardization", "write a program", "write an algorithm",
    ],
    "Understand": [
        "explain the difference", "explain the concept", "describe how",
        "discuss the advantages", "summarize the", "summarise the",
        "illustrate the working", "how does", "what are the differences",
        "explain how", "describe the", "explain the purpose", "discuss why",
        "summarize the acid", "explain why", "give an example of",
    ],
    "Remember": [
        "what is a", "what is an", "what is", "define the term", "state the purpose",
        "state the acid", "name the", "list the", "recall the", "list three",
        "name the four", "list major", "list the steps", "write short note",
    ],
}

# Action verbs with both American & British spellings
BLOOM_VERBS: dict[str, list[str]] = {
    "Create": [
        "design", "develop", "formulate", "construct", "propose", "create",
        "compose", "synthesize", "synthesise", "architect", "invent", "devise", "generate",
    ],
    "Evaluate": [
        "evaluate", "justify", "critique", "assess", "defend", "validate",
        "judge", "appraise", "prioritize", "prioritise", "recommend", "verify", "rate",
    ],
    "Analyze": [
        "analyze", "analyse", "compare", "differentiate", "examine", "investigate",
        "distinguish", "contrast", "inspect", "categorize", "categorise", "classify", "deconstruct",
    ],
    "Apply": [
        "calculate", "solve", "demonstrate", "implement", "use", "apply",
        "compute", "execute", "operate", "show", "perform", "derive", "employ", "write", "convert",
    ],
    "Understand": [
        "explain", "describe", "summarize", "summarise", "discuss", "illustrate",
        "clarify", "interpret", "outline", "paraphrase", "translate", "rephrase", "review",
    ],
    "Remember": [
        "define", "list", "name", "identify", "state", "recall", "mention",
        "label", "match", "recognize", "recognise", "specify", "cite", "tabulate",
    ],
}

# Contexts where a Bloom keyword is acting as a domain noun, NOT the cognitive task verb
_NOUN_CONTEXT_PATTERNS = [
    re.compile(r"\b(?:database|system|schema|er|software|good)\s+design\b"),
    re.compile(r"\b(?:model|performance)\s+evaluation\b"),
    re.compile(r"\b(?:query|execution|performance)\s+analysis\b"),
    re.compile(r"\b(?:linear|logistic)\s+regression\b"),
    re.compile(r"\b(?:feature|data)\s+(?:engineering|scaling)\b"),
    re.compile(r"\b(?:classification|clustering)\s+(?:model|algorithm|system|problem)\b"),
    re.compile(r"\b(?:normal\s+form|use\s+of)\b"),
]


@dataclass
class BloomClassificationResult:
    bloom_level: str
    bloom_numeric: int
    confidence: float
    needs_review: bool
    detected_verbs: list[str] = field(default_factory=list)
    candidate_scores: dict[str, float] = field(default_factory=dict)
    reason: str = ""
    conflict_note: str = ""


def _mask_noun_compounds(q_lower: str) -> str:
    """Replace domain noun compounds (e.g., 'database design') so nouns aren't misread as action verbs."""
    masked = q_lower
    for pat in _NOUN_CONTEXT_PATTERNS:
        masked = pat.sub(lambda m: m.group(0).replace(" ", "_") + "_np", masked)
    return masked


def classify_bloom_question(question_text: str) -> BloomClassificationResult:
    """
    Classify a question across all 6 Bloom's Taxonomy levels by analyzing the
    complete question, weighting leading/imperative verbs, ignoring noun-phrase
    false positives, and resolving multi-verb conflicts transparently.
    """
    text = (question_text or "").strip()
    if not text:
        return BloomClassificationResult(
            bloom_level="Understand",
            bloom_numeric=2,
            confidence=0.35,
            needs_review=True,
            reason="Empty question defaulted to Understand.",
        )

    q_lower = text.lower()
    masked_q = _mask_noun_compounds(q_lower)
    words = re.findall(r"\b[a-z]+\b", masked_q)
    raw_words = re.findall(r"\b[a-z]+\b", q_lower)

    scores: dict[str, float] = {lvl: 0.0 for lvl in BLOOM_LEVELS}
    matched_cues: dict[str, list[str]] = {lvl: [] for lvl in BLOOM_LEVELS}

    # 1. Multi-word phrase analysis across the entire question
    for lvl in BLOOM_LEVELS:
        for phrase in BLOOM_PHRASES[lvl]:
            if phrase in masked_q:
                # Leading phrase gets stronger weight
                pos_idx = masked_q.find(phrase)
                weight = 3.2 if pos_idx <= 12 else 2.2
                scores[lvl] += weight
                if phrase not in matched_cues[lvl]:
                    matched_cues[lvl].append(phrase)

    # 2. Full-question action verb scoring with positional weighting
    for pos, token in enumerate(words):
        for lvl in BLOOM_LEVELS:
            if token in BLOOM_VERBS[lvl]:
                # Special disambiguation for 'use' (often inside 'justify the use of')
                if token == "use" and pos > 0 and words[pos - 1] in {"the", "to", "of"}:
                    continue
                # Special disambiguation for 'write': 'write short note' vs 'write query/program'
                if token == "write" and any(p in q_lower for p in ["short note", "notes on"]):
                    scores["Understand"] += 2.0
                    matched_cues["Understand"].append("write short note")
                    continue
                # Special disambiguation for 'identify': 'identify bottleneck/cause/problems' -> Analyze
                if token == "identify" and any(w in raw_words for w in ["bottleneck", "cause", "problem", "problems", "weaknesses"]):
                    scores["Analyze"] += 1.6
                    matched_cues["Analyze"].append("identify (analytical)")
                    continue

                if pos == 0:
                    weight = 3.0
                elif pos <= 3:
                    weight = 2.2
                else:
                    weight = 1.25
                scores[lvl] += weight
                if token not in matched_cues[lvl]:
                    matched_cues[lvl].append(token)

    # 3. Interrogative / structural cues when verb signal is weak
    if max(scores.values()) < 1.5:
        if any(q_lower.startswith(p) for p in ["what is", "what are", "who ", "when ", "which of"]):
            scores["Remember"] += 1.8
            matched_cues["Remember"].append("interrogative recall")
        elif any(q_lower.startswith(p) for p in ["why ", "how does", "how do", "how is"]):
            scores["Understand"] += 1.8
            matched_cues["Understand"].append("explanatory inquiry")

    # 4. Conflict resolution across active levels
    active_levels = [(lvl, sc) for lvl, sc in scores.items() if sc > 0]
    if not active_levels:
        return BloomClassificationResult(
            bloom_level="Understand",
            bloom_numeric=2,
            confidence=0.40,
            needs_review=True,
            detected_verbs=[],
            candidate_scores=scores,
            reason="No explicit Bloom action verb detected; defaulted conservatively to Understand (review recommended).",
            conflict_note="No clear taxonomic verb cue.",
        )

    # Sort primarily by score; if close (< 0.45 difference), prefer the higher cognitive tier
    # because compound questions (e.g., "Define X and design Y") require the higher cognitive skill.
    ranked = sorted(
        active_levels,
        key=lambda item: (item[1], BLOOM_LEVEL_TO_NUM[item[0]]),
        reverse=True,
    )
    top_lvl, top_score = ranked[0]
    conflict_note = ""

    if len(ranked) > 1:
        second_lvl, second_score = ranked[1]
        # If two levels are nearly tied, resolve toward the higher cognitive demand unless leading verb strongly dominates
        if (top_score - second_score) <= 0.45 and BLOOM_LEVEL_TO_NUM[second_lvl] > BLOOM_LEVEL_TO_NUM[top_lvl]:
            # Check if top_lvl was only from a late secondary phrase while second_lvl is also strong
            conflict_note = (
                f"Overlapping cues between {top_lvl} ({top_score:.1f}) and {second_lvl} ({second_score:.1f}); "
                f"resolved to {second_lvl} as the higher cognitive requirement."
            )
            top_lvl, top_score = second_lvl, second_score
        elif (top_score - second_score) <= 0.8:
            conflict_note = f"Multiple cognitive cues present ({top_lvl}: {top_score:.1f}, {second_lvl}: {second_score:.1f})."

    # Compute calibrated confidence in [0.40, 0.96]
    total_score = sum(scores.values())
    dominance = (top_score / total_score) if total_score > 0 else 0.5
    strength_bonus = min(0.25, top_score * 0.06)
    confidence = round(max(0.40, min(0.96, 0.45 * dominance + 0.30 + strength_bonus)), 2)

    if conflict_note and confidence > 0.72:
        confidence = round(confidence - 0.12, 2)

    needs_review = confidence < 0.65 or (len(ranked) > 1 and (ranked[0][1] - ranked[1][1]) < 0.6)

    all_cues: list[str] = []
    for lvl in BLOOM_LEVELS:
        for c in matched_cues[lvl]:
            if c not in all_cues:
                all_cues.append(c)

    top_cues = ", ".join(matched_cues[top_lvl][:3]) or "contextual pattern"
    reason = f"Classified as {top_lvl} based on cue(s): {top_cues}."
    if conflict_note:
        reason += f" {conflict_note}"

    return BloomClassificationResult(
        bloom_level=top_lvl,
        bloom_numeric=BLOOM_LEVEL_TO_NUM[top_lvl],
        confidence=confidence,
        needs_review=needs_review,
        detected_verbs=all_cues,
        candidate_scores={k: round(v, 2) for k, v in scores.items() if v > 0},
        reason=reason,
        conflict_note=conflict_note,
    )
