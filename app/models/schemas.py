import re
from typing import List, Literal, Optional
from pydantic import BaseModel, Field, field_validator

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")


def _validate_youtube_id(value: str) -> str:
    if not VIDEO_ID_PATTERN.match(value):
        raise ValueError("Invalid YouTube video ID format. Must be 11 characters.")
    return value


class VideoProcessRequest(BaseModel):
    video_id: str = Field(..., min_length=11, max_length=11, description="11-character YouTube video ID")
    force: bool = Field(default=False, description="Force re-fetch and re-index even if cached")

    @field_validator("video_id")
    @classmethod
    def check_video_id(cls, value: str) -> str:
        return _validate_youtube_id(value)


class ChatRequest(BaseModel):
    video_id: str = Field(..., min_length=11, max_length=11, description="11-character YouTube video ID")
    question: str = Field(..., min_length=1, max_length=2000, description="Question or slash command prompt")

    @field_validator("video_id")
    @classmethod
    def check_video_id(cls, value: str) -> str:
        return _validate_youtube_id(value)


class SummarizeRequest(BaseModel):
    video_id: str = Field(..., min_length=11, max_length=11, description="11-character YouTube video ID")
    style: Literal["short", "detailed"] = Field(default="short", description="Summary detail level")

    @field_validator("video_id")
    @classmethod
    def check_video_id(cls, value: str) -> str:
        return _validate_youtube_id(value)


class HealthResponse(BaseModel):
    status: str
    service: str


class VideoStatusResponse(BaseModel):
    video_id: str
    processed: bool
    status: Literal["ready", "not_processed"]
    chunk_count: int = 0


class VideoProcessResponse(BaseModel):
    status: str
    video_id: str
    chunk_count: int
    source: str = "youtube"
    message: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str


class QuizQuestion(BaseModel):
    id: int = Field(..., ge=1)
    question: str
    options: List[str] = Field(..., min_length=4, max_length=4)
    correct_index: int = Field(..., ge=0, le=3)
    explanation: str
    timestamp: str = "00:00"


class QuizResponse(BaseModel):
    type: Literal["quiz"] = "quiz"
    questions: List[QuizQuestion]


class SummarizeResponse(BaseModel):
    video_id: str
    style: str
    summary: str
