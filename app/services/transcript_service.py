from typing import Any, Dict, List
from youtube_transcript_api import (
    YouTubeTranscriptApi,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
    InvalidVideoId,
)
from app.utils.helpers import format_segments_as_transcript


class TranscriptError(Exception):
    """Base exception for transcript retrieval failures."""


class CaptionsUnavailableError(TranscriptError):
    """Raised when YouTube captions are disabled or missing."""


class VideoUnavailableError(TranscriptError):
    """Raised when the YouTube video is unavailable."""


class InvalidVideoIdError(TranscriptError):
    """Raised when the YouTube video ID is invalid."""


class TranscriptFetchError(TranscriptError):
    """Raised when transcript retrieval fails unexpectedly."""


class TranscriptService:
    """Fetches YouTube transcripts with timestamp preservation."""

    def __init__(self) -> None:
        self.api = YouTubeTranscriptApi()

    def fetch_transcript(self, video_id: str) -> Dict[str, Any]:
        try:
            transcript_obj = self.api.fetch(video_id)
            segments: List[Dict[str, Any]] = []

            for block in transcript_obj:
                text = str(getattr(block, "text", "")).strip()
                if not text:
                    continue
                start = float(getattr(block, "start", 0.0))
                duration = float(getattr(block, "duration", 0.0))
                segments.append({
                    "text": text,
                    "start": start,
                    "end": start + duration,
                })

            if not segments:
                raise CaptionsUnavailableError("No transcript segments found for this video.")

            formatted_text = format_segments_as_transcript(segments)
            return {
                "source": "youtube",
                "segments": segments,
                "text": formatted_text,
            }

        except (TranscriptsDisabled, NoTranscriptFound) as exc:
            raise CaptionsUnavailableError(
                "Transcript/captions are unavailable for this video."
            ) from exc
        except VideoUnavailable as exc:
            raise VideoUnavailableError("The YouTube video is unavailable.") from exc
        except InvalidVideoId as exc:
            raise InvalidVideoIdError("The YouTube video ID is invalid.") from exc
        except TranscriptError:
            raise
        except Exception as exc:
            raise TranscriptFetchError(f"Unable to fetch transcript: {exc}") from exc
