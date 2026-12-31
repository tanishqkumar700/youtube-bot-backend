import logging
from typing import Union
from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    QuizResponse,
    SummarizeRequest,
    SummarizeResponse,
    VideoProcessRequest,
    VideoProcessResponse,
    VideoStatusResponse,
)
from app.services.chatbot_service import ChatbotService
from app.services.summarizer import SummarizerService
from app.services.transcript_service import (
    CaptionsUnavailableError,
    InvalidVideoIdError,
    TranscriptFetchError,
    TranscriptService,
    VideoUnavailableError,
)
from app.services.vector_store import VectorStoreManager

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api")

transcript_service = TranscriptService()
vector_store_manager = VectorStoreManager()
chatbot_service = ChatbotService()
summarizer_service = SummarizerService()


def _is_rate_limit_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "rate limit" in msg or "too many requests" in msg or "quota" in msg


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    return HealthResponse(status="healthy", service="youtube-bot-backend")


@router.get("/video/{video_id}/status", response_model=VideoStatusResponse)
async def get_video_status(video_id: str) -> VideoStatusResponse:
    entry = vector_store_manager.get_video(video_id)
    if entry:
        return VideoStatusResponse(
            video_id=video_id,
            processed=True,
            status="ready",
            chunk_count=entry.chunk_count,
        )
    return VideoStatusResponse(
        video_id=video_id,
        processed=False,
        status="not_processed",
        chunk_count=0,
    )


@router.post("/video/process", response_model=VideoProcessResponse)
async def process_video(payload: VideoProcessRequest) -> VideoProcessResponse:
    video_id = payload.video_id

    if not payload.force and vector_store_manager.has_video(video_id):
        existing = vector_store_manager.get_video(video_id)
        return VideoProcessResponse(
            status="success",
            video_id=video_id,
            chunk_count=existing.chunk_count,
            source=existing.source,
            message="Video already indexed.",
        )

    try:
        transcript_data = transcript_service.fetch_transcript(video_id)
        entry = vector_store_manager.index_video(
            video_id=video_id,
            transcript_text=transcript_data["text"],
            source=transcript_data.get("source", "youtube"),
        )
        return VideoProcessResponse(
            status="success",
            video_id=video_id,
            chunk_count=entry.chunk_count,
            source=entry.source,
            message="Video transcript indexed successfully.",
        )
    except CaptionsUnavailableError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "CAPTIONS_UNAVAILABLE", "message": str(exc)},
        ) from exc
    except VideoUnavailableError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "VIDEO_UNAVAILABLE", "message": str(exc)},
        ) from exc
    except InvalidVideoIdError as exc:
        raise HTTPException(
            status_code=400,
            detail={"code": "INVALID_VIDEO_ID", "message": str(exc)},
        ) from exc
    except TranscriptFetchError as exc:
        raise HTTPException(
            status_code=502,
            detail={"code": "TRANSCRIPT_FETCH_FAILED", "message": str(exc)},
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected error processing video %s", video_id)
        raise HTTPException(
            status_code=500,
            detail={"code": "PROCESSING_FAILED", "message": "Unable to process this video."},
        ) from exc


@router.post("/chat", response_model=Union[QuizResponse, ChatResponse])
async def chat_with_video(payload: ChatRequest) -> Union[QuizResponse, ChatResponse]:
    entry = vector_store_manager.get_video(payload.video_id)
    if not entry:
        raise HTTPException(
            status_code=400,
            detail={"code": "NOT_INITIALIZED", "message": "Video not processed yet."},
        )

    try:
        if payload.question.strip().lower().startswith("/quiz"):
            return chatbot_service.generate_quiz(entry)
        answer = chatbot_service.answer_question(entry, payload.question)
        return ChatResponse(answer=answer)
    except Exception as exc:
        if _is_rate_limit_error(exc):
            raise HTTPException(
                status_code=429,
                detail={"code": "RATE_LIMIT", "message": "Groq API rate limit reached."},
            ) from exc
        logger.exception("Chat failed for video %s", payload.video_id)
        raise HTTPException(
            status_code=500,
            detail={"code": "CHAT_FAILED", "message": str(exc)},
        ) from exc


@router.post("/video/summarize", response_model=SummarizeResponse)
async def summarize_video(payload: SummarizeRequest) -> SummarizeResponse:
    entry = vector_store_manager.get_video(payload.video_id)
    if not entry:
        raise HTTPException(
            status_code=400,
            detail={"code": "NOT_INITIALIZED", "message": "Video not processed yet."},
        )

    try:
        summary = summarizer_service.summarize(entry, style=payload.style)
        return SummarizeResponse(
            video_id=payload.video_id,
            style=payload.style,
            summary=summary,
        )
    except Exception as exc:
        if _is_rate_limit_error(exc):
            raise HTTPException(
                status_code=429,
                detail={"code": "RATE_LIMIT", "message": "Groq API rate limit reached."},
            ) from exc
        logger.exception("Summarization failed for video %s", payload.video_id)
        raise HTTPException(
            status_code=500,
            detail={"code": "SUMMARIZE_FAILED", "message": str(exc)},
        ) from exc
