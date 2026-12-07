"""
chatbot.py
Context-Aware AI Assistant & Intelligent Local Rule-Based Fallback.

Supports:
  1. LLM API Mode: Uses OpenAI API or compatible LLM when an API key is provided.
  2. Local Fallback Assistant: Rule-based NLP intent parser that answers questions
     about hardest/easiest questions, cognitive balance, Bloom levels, question-specific
     explanations, dynamic recommendations, and paper summaries without failing.
"""

import os
import re
import json

SYSTEM_INSTRUCTION = """You are an educational assessment analysis assistant.
You are given the results of an AI-assisted question-paper analysis.
Answer questions strictly using the supplied analysis context.
Do not invent question classifications or statistics.
If information is unavailable in the analysis, explicitly say that it is unavailable.
Remember that difficulty predictions are estimates and Bloom classifications are heuristic in this prototype.
You assist teachers; you do not replace their professional judgment."""


def build_analysis_context(questions_data: list[dict], stats: dict, balance_info: dict, recommendations: list[dict]) -> str:
    """
    Constructs a rich, structured text context representing the analyzed question paper.
    Used for both LLM system context injection and local fallback query answering.
    """
    lines = []
    lines.append("=== QUESTION PAPER ASSESSMENT ANALYSIS CONTEXT ===")
    
    # Overall summary metrics
    total_q = stats.get("total_questions", len(questions_data))
    avg_diff = stats.get("avg_difficulty", "N/A")
    easy_pct = stats.get("easy_pct", 0)
    mod_pct = stats.get("mod_pct", 0)
    hard_pct = stats.get("hard_pct", 0)
    
    lines.append(f"Total Questions: {total_q}")
    lines.append(f"Average Estimated Difficulty: {avg_diff}/10")
    lines.append(f"Difficulty Breakdown: Easy: {easy_pct}%, Moderate: {mod_pct}%, Hard: {hard_pct}%")
    
    # Balance score
    bal_score = balance_info.get("score", 0)
    bal_exp = balance_info.get("explanation", "")
    lots_pct = balance_info.get("lots_pct", 0)
    hots_pct = balance_info.get("hots_pct", 0)
    lines.append(f"Cognitive Balance Score: {bal_score}/100 (Prototype Analytical Indicator)")
    lines.append(f"Balance Verdict: {bal_exp}")
    lines.append(f"Lower-Order Thinking (LOTS - Remember/Understand): {lots_pct}%")
    lines.append(f"Higher-Order Thinking (HOTS - Apply/Analyze/Evaluate/Create): {hots_pct}%")
    
    # Bloom distribution
    lines.append("\nBloom Taxonomy Distribution:")
    for lvl, cnt in stats.get("bloom_counts", {}).items():
        pct = stats.get("bloom_pct", {}).get(lvl, 0)
        lines.append(f" - {lvl}: {cnt} questions ({pct}%)")

    # Topic distribution
    lines.append("\nDetected Topics:")
    for topic, cnt in stats.get("topic_counts", {}).items():
        lines.append(f" - {topic}: {cnt} question(s)")

    # Question-wise breakdown
    lines.append("\nDetailed Question-wise Analysis:")
    for q in questions_data:
        num = q.get("number")
        text = q.get("question")
        topic = q.get("topic")
        bloom = q.get("bloom_level")
        diff = q.get("difficulty")
        score = q.get("difficulty_score")
        reason = q.get("overall_reason", q.get("difficulty_reason", ""))
        lines.append(f"Q{num}: \"{text}\" | Topic: {topic} | Bloom: {bloom} | Difficulty: {diff} ({score}/10) | Classification Rationale: {reason}")

    # Recommendations
    lines.append("\nSystem-Generated Pedagogical Recommendations:")
    for r in recommendations:
        lines.append(f" - [{r.get('type', 'info').upper()}] {r.get('title')}: {r.get('detail')}")

    lines.append("==================================================")
    return "\n".join(lines)


def fallback_response(query: str, questions_data: list[dict], stats: dict, balance_info: dict, recommendations: list[dict]) -> str:
    """
    Intelligent local rule-based intent parser.
    Executes if no LLM API key is provided or if network fails.
    Accurately addresses the core questions a teacher will ask.
    """
    if not questions_data:
        return "No question paper data has been analyzed yet. Please paste questions or upload a PDF first."

    q_clean = query.lower().strip()

    # 1. Inquiry about specific Question (e.g. "Why is Q7 hard?", "What is Q3?", "Explain Q5")
    q_match = re.search(r'\b(?:q|question)\s*#?\s*(\d+)\b', q_clean)
    if q_match:
        q_num = int(q_match.group(1))
        target_q = next((q for q in questions_data if q.get("number") == q_num), None)
        if target_q:
            bloom = target_q.get("bloom_level")
            diff = target_q.get("difficulty")
            score = target_q.get("difficulty_score")
            text = target_q.get("question")
            topic = target_q.get("topic")
            bloom_r = target_q.get("bloom_reason", "")
            diff_r = target_q.get("difficulty_reason", "")
            
            # Check if user asked to rephrase or suggest a better version
            if any(w in q_clean for w in ["suggest", "rephrase", "better version", "improve", "convert", "instead of"]):
                return (
                    f"**Suggested Revision for Q{q_num}:**\n\n"
                    f"*Original ({bloom}, {diff}):*\n> \"{text}\"\n\n"
                    f"**To raise it to 'Apply' tier:**\n"
                    f"> \"Given a real-world scenario of {topic}, apply appropriate principles to solve/implement a practical solution.\"\n\n"
                    f"**To raise it to 'Analyze/Evaluate' tier:**\n"
                    f"> \"Compare two alternative approaches to {topic}, analyze the performance trade-offs, and justify which one is optimal under high load.\"\n\n"
                    f"*Note: This heuristic recommendation helps shift questions from passive recall to active critical thinking.*"
                )

            return (
                f"### Analysis Breakdown for Question {q_num}\n\n"
                f"**Question:** *\"{text}\"*\n\n"
                f"- **Topic:** {topic}\n"
                f"- **Cognitive Level:** `{bloom}` — *{bloom_r}*\n"
                f"- **Estimated Difficulty:** `{diff}` ({score}/10) — *{diff_r}*\n\n"
                f"*(Heuristic classification derived from action verbs, question length, and multi-step requirements.)*"
            )
        else:
            return f"Question {q_num} was not found in the analyzed paper (total questions: {len(questions_data)})."

    # 2. Hardest / Highest difficulty questions
    if any(w in q_clean for w in ["hardest", "most difficult", "high difficulty", "hard questions", "maximum score"]):
        hard_qs = [q for q in questions_data if q.get("difficulty") == "Hard"]
        if not hard_qs:
            # Sort top 3 by score
            hard_qs = sorted(questions_data, key=lambda x: x.get("difficulty_score", 0), reverse=True)[:3]
            intro = "No questions were categorized strictly as 'Hard'. Here are the questions with the highest difficulty scores:\n\n"
        else:
            intro = f"The paper contains **{len(hard_qs)} Hard question(s)**:\n\n"

        items = []
        for q in hard_qs:
            items.append(f"- **Q{q['number']}** ({q['bloom_level']}, Score {q['difficulty_score']}/10): *\"{q['question']}\"*\n  *Reason:* {q['difficulty_reason']}")
        return intro + "\n".join(items)

    # 3. Easiest questions
    if any(w in q_clean for w in ["easiest", "least difficult", "low difficulty", "easy questions", "minimum score"]):
        easy_qs = [q for q in questions_data if q.get("difficulty") == "Easy"]
        if not easy_qs:
            easy_qs = sorted(questions_data, key=lambda x: x.get("difficulty_score", 0))[:3]
            intro = "No questions were strictly categorized as 'Easy'. Here are the questions with the lowest difficulty scores:\n\n"
        else:
            intro = f"The paper contains **{len(easy_qs)} Easy question(s)**:\n\n"

        items = []
        for q in easy_qs:
            items.append(f"- **Q{q['number']}** ({q['bloom_level']}, Score {q['difficulty_score']}/10): *\"{q['question']}\"*\n  *Reason:* {q['difficulty_reason']}")
        return intro + "\n".join(items)

    # 4. Cognitive Balance inquiry
    if any(w in q_clean for w in ["balanced", "balance score", "balance", "cognitive balance", "distribution"]):
        score = balance_info.get("score", 0)
        exp = balance_info.get("explanation", "")
        lots = balance_info.get("lots_pct", 0)
        hots = balance_info.get("hots_pct", 0)
        return (
            f"### Cognitive Balance Evaluation\n\n"
            f"- **Cognitive Balance Score:** **{score} / 100** *(Prototype Analytical Metric)*\n"
            f"- **Lower-Order Thinking (LOTS):** `{lots}%` (Remember + Understand)\n"
            f"- **Higher-Order Thinking (HOTS):** `{hots}%` (Apply + Analyze + Evaluate + Create)\n\n"
            f"**Analytical Verdict:**\n{exp}\n\n"
            f"*Tip: High-performing university assessments typically target 60–70% higher-order problem-solving and 30–40% foundational concept validation.*"
        )

    # 5. Higher-order questions (HOTS / Analyze / Evaluate / Create)
    if any(w in q_clean for w in ["higher-order", "higher order", "hots", "analyze and evaluate", "apply, analyze", "create"]):
        hots_qs = [q for q in questions_data if q.get("bloom_level") in ["Apply", "Analyze", "Evaluate", "Create"]]
        if not hots_qs:
            return "The current paper has **0 higher-order cognitive questions** (all questions are Remember or Understand). It is strongly advised to add Apply, Analyze, Evaluate, or Create questions."
        
        items = []
        for q in hots_qs:
            items.append(f"- **Q{q['number']}** [`{q['bloom_level']}` - {q['difficulty']} {q['difficulty_score']}/10]: *\"{q['question']}\"*")
        
        return (
            f"Found **{len(hots_qs)} Higher-Order Cognitive Questions** ({balance_info.get('hots_pct', 0)}% of the paper):\n\n"
            + "\n".join(items)
        )

    # 6. Improvement / Recommendations inquiry
    if any(w in q_clean for w in ["improve", "recommend", "suggestion", "how to improve", "better", "advice"]):
        if not recommendations:
            return "No specific warnings triggered. The question paper maintains a relatively uniform cognitive and difficulty spread."
        
        recs_text = []
        for r in recommendations:
            recs_text.append(f"• **{r['title']}**:\n  {r['detail']}")
        
        return (
            f"### Actionable Recommendations for this Question Paper:\n\n"
            + "\n\n".join(recs_text)
            + "\n\n*(These recommendations were computed automatically from your paper's actual Bloom and difficulty distributions.)*"
        )

    # 7. Summary / Overview inquiry
    if any(w in q_clean for w in ["summarize", "summary", "overview", "brief", "about this paper"]):
        total_q = stats.get("total_questions", len(questions_data))
        avg_diff = stats.get("avg_difficulty", "N/A")
        score = balance_info.get("score", 0)
        lots = balance_info.get("lots_pct", 0)
        hots = balance_info.get("hots_pct", 0)
        topics = ", ".join(list(stats.get("topic_counts", {}).keys())[:4])

        return (
            f"### Question Paper Assessment Summary\n\n"
            f"- **Volume:** {total_q} questions analyzed.\n"
            f"- **Primary Domains:** {topics or 'General'}.\n"
            f"- **Average Estimated Difficulty:** **{avg_diff} / 10** "
            f"({stats.get('easy_pct')}% Easy, {stats.get('mod_pct')}% Moderate, {stats.get('hard_pct')}% Hard).\n"
            f"- **Cognitive Ratio:** {lots}% Lower-Order vs {hots}% Higher-Order thinking skills.\n"
            f"- **Cognitive Balance Score:** **{score} / 100**.\n\n"
            f"**Key Takeaway:** {balance_info.get('explanation', '')}"
        )

    # 8. Topic distribution inquiry
    if any(w in q_clean for w in ["topic", "subject", "topics", "domain"]):
        topics = stats.get("topic_counts", {})
        items = [f"- **{t}**: {cnt} question(s)" for t, cnt in topics.items()]
        return f"### Topic Coverage in this Assessment:\n\n" + "\n".join(items)

    # 9. General fallback with suggested questions
    return (
        "I am your context-aware assessment assistant. Here is what I can answer regarding the current question paper:\n\n"
        "- 📌 *\"Which questions are the hardest?\"*\n"
        "- 📌 *\"Is this paper balanced?\"*\n"
        "- 📌 *\"Why is Q5 classified as hard?\"* (or any Q number)\n"
        "- 📌 *\"Show higher-order questions\"*\n"
        "- 📌 *\"How can I improve this paper?\"*\n"
        "- 📌 *\"Summarize my paper\"*\n\n"
        "*(Running in Local Fallback mode using deterministic analysis context.)*"
    )


def ask_ai_assistant(query: str, history: list[dict], context_str: str, api_key: str = None) -> tuple[str, str]:
    """
    Sends prompt to LLM if API key is provided; otherwise routes seamlessly to local fallback.
    Returns: (response_text, mode_used) where mode_used is 'llm' or 'fallback'.
    """
    key = api_key or os.getenv("OPENAI_API_KEY")
    
    if key and key.strip():
        try:
            from openai import OpenAI
            client = OpenAI(api_key=key.strip())

            messages = [
                {"role": "system", "content": f"{SYSTEM_INSTRUCTION}\n\n{context_str}"}
            ]
            # Add recent conversation turns for context continuity
            for msg in history[-4:]:
                messages.append({"role": msg["role"], "content": msg["content"]})
            messages.append({"role": "user", "content": query})

            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=messages,
                temperature=0.3,
                max_tokens=600
            )
            answer = response.choices[0].message.content
            return answer, "llm"
        except Exception as e:
            # Gracefully inform about LLM error and return fallback
            print(f"LLM API call failed ({e}), falling back to local engine.")

    return "", "fallback"
