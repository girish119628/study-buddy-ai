from groq import Groq
import os
import json
import re
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Fast model for Q&A and simplify
FAST_MODEL = "llama-3.1-8b-instant"
# Stronger model for quiz generation (much better at format-following)
SMART_MODEL = "llama-3.3-70b-versatile"


def ask_llm(prompt: str, max_tokens: int = 2048, model: str = None, json_mode: bool = False) -> str:
    kwargs = {
        "model": model or FAST_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.3,
        "max_tokens": max_tokens,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    response = client.chat.completions.create(**kwargs)
    return response.choices[0].message.content.strip()


# ── 1. Q&A ────────────────────────────────────────────────────────────────────
def answer_question(question: str, context_chunks: list[dict]) -> dict:
    context = ""
    for chunk in context_chunks:
        context += f"\n[Page {chunk['page_number']}]\n{chunk['text']}\n"

    prompt = f"""You are an expert study assistant and tutor. A student has uploaded a PDF and is asking a question about it.

Your job is to give a DETAILED, THOROUGH answer using the context provided below.

Guidelines:
- Give a complete, well-structured answer (minimum 4-5 sentences)
- Use bullet points or numbered lists where appropriate
- Explain concepts clearly with examples if possible
- Always mention the specific page number(s) where the information was found
- If the question asks to "explain" something, give a full explanation — not just a one-liner
- If the answer is not in the context, say "I couldn't find this in the uploaded PDF."

Context from PDF:
{context}

Student's Question: {question}

Detailed Answer:"""

    answer = ask_llm(prompt, max_tokens=2048)
    page_refs = sorted(set([chunk["page_number"] for chunk in context_chunks]))
    return {"answer": answer, "page_references": page_refs}


# ── 2. Quiz Generator ─────────────────────────────────────────────────────────
DIFFICULTY_GUIDE = {
    "easy": """EASY difficulty means:
- Questions test basic recall of definitions, terms, and simple facts
- Options should be clearly different from each other
- One option is obviously correct after reading the context
- Examples: "What is X?", "Which of the following is a type of Y?", "What does X stand for?" """,

    "medium": """MEDIUM difficulty means:
- Questions test understanding of concepts, not just memorization
- Options should be plausible — not obviously wrong
- Requires linking two ideas or applying a concept
- Examples: "Why does X happen when Y?", "Which of these is the main reason for Z?", "How does X differ from Y?" """,

    "hard": """HARD difficulty means:
- Questions test analysis, application, or problem-solving
- All 4 options should sound plausible to someone who half-knows the topic
- May involve scenarios, edge cases, or comparing multiple concepts
- Examples: "In scenario X, what would be the best approach?", "Given Y, which statement is TRUE?", "What is the MOST likely outcome when X and Y both occur?" """
}


def generate_quiz(context_chunks: list[dict], num_questions: int = 5, difficulty: str = "medium") -> dict:
    difficulty = difficulty.lower().strip()
    if difficulty not in DIFFICULTY_GUIDE:
        difficulty = "medium"

    context = ""
    for chunk in context_chunks:
        context += f"\n[Page {chunk['page_number']}]\n{chunk['text']}\n"

    difficulty_instruction = DIFFICULTY_GUIDE[difficulty]

    prompt = f"""You are a professional quiz maker. Generate EXACTLY {num_questions} multiple choice questions from the content below.

DIFFICULTY: {difficulty.upper()}
{difficulty_instruction}

You MUST return ONLY a valid JSON object in this EXACT format — no markdown, no explanation:

{{
  "questions": [
    {{
      "question": "The question text here",
      "options": {{
        "A": "First option",
        "B": "Second option",
        "C": "Third option",
        "D": "Fourth option"
      }},
      "correct_answer": "A",
      "explanation": "One sentence explanation of why this is correct",
      "page_number": 1
    }}
  ]
}}

CRITICAL RULES:
- Generate EXACTLY {num_questions} questions — no more, no less
- Every question MUST have all 4 options (A, B, C, D)
- correct_answer MUST be exactly "A", "B", "C", or "D" (single letter)
- page_number MUST be an integer from the context
- Match the {difficulty.upper()} difficulty guidance above
- Output ONLY the JSON object — nothing else

Content from PDF:
{context}

Return the JSON now:"""

    try:
        raw = ask_llm(prompt, max_tokens=4000, model=SMART_MODEL, json_mode=True)
        print(f"\n[Quiz DEBUG] Raw response length: {len(raw)} chars")

        data = json.loads(raw)
        questions = data.get("questions", [])

        # Validate each question
        valid = []
        for q in questions:
            if validate_question(q):
                valid.append(q)

        print(f"[Quiz DEBUG] Valid questions: {len(valid)}/{len(questions)}")
        return {"questions": valid}

    except json.JSONDecodeError as e:
        print(f"[Quiz ERROR] JSON parse failed: {e}")
        # Fallback — try to extract JSON from the text
        return fallback_parse(raw, num_questions)

    except Exception as e:
        print(f"[Quiz ERROR] {e}")
        return {"questions": []}


def validate_question(q: dict) -> bool:
    """Make sure a question has all required fields and valid format."""
    if not isinstance(q, dict):
        return False
    if "question" not in q or not q["question"]:
        return False
    if "options" not in q or not isinstance(q["options"], dict):
        return False
    if len(q["options"]) < 4:
        return False
    if "correct_answer" not in q:
        return False

    # Normalize correct answer
    ans = str(q["correct_answer"]).strip().upper()
    if ans not in ["A", "B", "C", "D"]:
        return False
    q["correct_answer"] = ans

    # Ensure defaults
    q.setdefault("explanation", "")
    q.setdefault("page_number", 0)

    try:
        q["page_number"] = int(q["page_number"])
    except:
        q["page_number"] = 0

    return True


def fallback_parse(raw: str, num_questions: int) -> dict:
    """Try to extract JSON from messy output as a backup."""
    try:
        match = re.search(r'\{.*\}', raw, re.DOTALL)
        if match:
            data = json.loads(match.group())
            questions = data.get("questions", [])
            valid = [q for q in questions if validate_question(q)]
            return {"questions": valid}
    except:
        pass
    return {"questions": []}


# ── 3. Concept Simplifier ─────────────────────────────────────────────────────
def simplify_concept(text: str) -> dict:
    prompt = f"""You are a friendly teacher explaining to a 16-year-old student who is new to this topic.

Your task:
1. Read the complex text below
2. Explain it in very simple, clear language using 4-6 sentences
3. Give one memorable real-life analogy that makes it easy to understand
4. Use simple words — avoid jargon

Complex text:
{text}

Simple Explanation:
[Write your clear, simple explanation here in 4-6 sentences]

Analogy:
[Write one real-life analogy here that makes this concept easy to remember]"""

    raw = ask_llm(prompt, max_tokens=1024)
    simplified = raw
    analogy = ""

    if "Analogy:" in raw:
        parts = raw.split("Analogy:")
        simplified = parts[0].replace("Simple Explanation:", "").strip()
        analogy = parts[1].strip()

    return {"simplified": simplified, "analogy": analogy}


if __name__ == "__main__":
    print("Testing Groq client...\n")
    result = ask_llm("Say hello in one sentence.")
    print(f"Response: {result}")