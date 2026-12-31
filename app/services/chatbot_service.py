import json
import re
from typing import Any, Dict, List

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE
from app.models.schemas import QuizQuestion, QuizResponse
from app.services.vector_store import IndexedVideo

MAX_QUIZ_CHARS = 18000

CHAT_PROMPT = PromptTemplate(
    template="""You are YT AI Assistant, a helpful YouTube transcript assistant.

STRICT RULES:
1. Answer ONLY using the provided timestamped transcript context.
2. Never fabricate facts, timestamps, or outside knowledge.
3. Include relevant clickable timestamps in [MM:SS] format from the context whenever helpful.
4. If the answer is not in the transcript context, respond clearly:
   "This information is not available in the video transcript."

TRANSCRIPT CONTEXT:
{context}

QUESTION:
{question}

ANSWER:""",
    input_variables=["context", "question"],
)

QUIZ_PROMPT = PromptTemplate(
    template="""You are YT AI Assistant. Generate 5 multiple-choice questions strictly from the timestamped transcript below.

Return ONLY a valid JSON object (no markdown tables, no prose before or after) matching this exact schema:
{{
  "type": "quiz",
  "questions": [
    {{
      "id": 1,
      "question": "Question text based strictly on the video transcript",
      "options": ["Option A", "Option B", "Option C", "Option D"],
      "correct_index": 0,
      "explanation": "1-2 line explanation strictly from the video transcript",
      "timestamp": "MM:SS"
    }}
  ]
}}

Rules:
- Exactly 4 options per question.
- "correct_index" must be an integer 0, 1, 2, or 3 (vary the position across questions so it is not always 0).
- "timestamp" must be "MM:SS" (or "H:MM:SS") from the transcript where the answer appears.

TRANSCRIPT:
{transcript}

JSON:""",
    input_variables=["transcript"],
)


def _format_docs(retrieved_docs) -> str:
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    if not cleaned.startswith("{"):
        obj_match = re.search(r"\{[\s\S]*\}", cleaned)
        if obj_match:
            cleaned = obj_match.group(0)
    return cleaned


def _normalize_quiz_payload(raw_text: str) -> QuizResponse:
    cleaned = _strip_json_fences(raw_text)
    data: Dict[str, Any] = json.loads(cleaned)
    raw_questions = data.get("questions", [])
    if not isinstance(raw_questions, list) or not raw_questions:
        raise ValueError("Quiz JSON did not contain any questions.")

    normalized: List[QuizQuestion] = []
    for idx, item in enumerate(raw_questions, start=1):
        opts = [
            re.sub(r"^[A-D][.)]\s*", "", str(opt).strip())
            for opt in (item.get("options") or [])
        ]
        if len(opts) != 4:
            raise ValueError(f"Question {idx} must have exactly 4 options.")

        correct_idx = int(item.get("correct_index", 0))
        if correct_idx < 0 or correct_idx > 3:
            correct_idx = 0

        ts_raw = str(item.get("timestamp", "00:00")).strip().strip("[]")
        ts_match = re.search(r"(?:\d{1,2}:)?\d{1,2}:\d{2}", ts_raw)
        timestamp = ts_match.group(0) if ts_match else "00:00"

        normalized.append(
            QuizQuestion(
                id=int(item.get("id", idx)),
                question=str(item.get("question", "")).strip(),
                options=opts,
                correct_index=correct_idx,
                explanation=str(item.get("explanation", "")).strip(),
                timestamp=timestamp,
            )
        )

    return QuizResponse(type="quiz", questions=normalized)


class ChatbotService:
    """Generates transcript-grounded answers and quizzes via Groq LLM."""

    def _get_llm(self) -> ChatGroq:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is missing. Set it in your .env file.")
        return ChatGroq(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            groq_api_key=GROQ_API_KEY,
        )

    def answer_question(self, indexed_video: IndexedVideo, question: str) -> str:
        llm = self._get_llm()
        parallel_chain = RunnableParallel(
            {
                "context": indexed_video.retriever | RunnableLambda(_format_docs),
                "question": RunnablePassthrough(),
            }
        )
        chain = parallel_chain | CHAT_PROMPT | llm | StrOutputParser()
        return chain.invoke(question)

    def generate_quiz(self, indexed_video: IndexedVideo) -> QuizResponse:
        llm = self._get_llm()
        transcript_slice = indexed_video.transcript_text[:MAX_QUIZ_CHARS]
        chain = QUIZ_PROMPT | llm | StrOutputParser()
        raw_output = chain.invoke({"transcript": transcript_slice})
        return _normalize_quiz_payload(raw_output)
