from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

from app.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE
from app.services.vector_store import IndexedVideo

MAX_SUMMARY_CHARS = 18000

SHORT_SUMMARY_PROMPT = PromptTemplate(
    template="""You are YT AI Assistant. Summarize the video strictly from the timestamped transcript below.

REQUIRED FORMAT:
- Start with a concise 3-line overview (TL;DR).
- Follow with a bulleted section breakdown using [MM:SS] timestamps from the transcript.
- Never invent timestamps or facts not present in the transcript.

TRANSCRIPT:
{transcript}

SUMMARY:""",
    input_variables=["transcript"],
)

DETAILED_SUMMARY_PROMPT = PromptTemplate(
    template="""You are YT AI Assistant. Create a detailed structured summary strictly from the timestamped transcript below.

REQUIRED FORMAT:
- **TL;DR**: A clear 3-4 sentence overview.
- **Chapters & Breakdown**: Detailed chronological bullet points with [MM:SS] timestamps from the transcript.
- **Key Concepts**: Important terms or steps explained in the video.
- Never invent timestamps or facts not present in the transcript.

TRANSCRIPT:
{transcript}

DETAILED SUMMARY:""",
    input_variables=["transcript"],
)


class SummarizerService:
    """Generates structured short or detailed video summaries with timestamps."""

    def _get_llm(self) -> ChatGroq:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY is missing. Set it in your .env file.")
        return ChatGroq(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            groq_api_key=GROQ_API_KEY,
        )

    def summarize(self, indexed_video: IndexedVideo, style: str = "short") -> str:
        llm = self._get_llm()
        prompt = DETAILED_SUMMARY_PROMPT if style == "detailed" else SHORT_SUMMARY_PROMPT
        transcript_slice = indexed_video.transcript_text[:MAX_SUMMARY_CHARS]
        chain = prompt | llm | StrOutputParser()
        return chain.invoke({"transcript": transcript_slice})
