from typing import List, Dict, Any


def format_timestamp(seconds: float) -> str:
    """Convert seconds to [MM:SS] or [H:MM:SS] string."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"[{hours}:{minutes:02d}:{secs:02d}]"
    return f"[{minutes:02d}:{secs:02d}]"


def format_segments_as_transcript(segments: List[Dict[str, Any]]) -> str:
    """Format timestamped transcript segments into readable lines with [MM:SS] prefixes."""
    lines = []
    for seg in segments:
        text = str(seg.get("text", "")).strip()
        if not text:
            continue
        ts = format_timestamp(float(seg.get("start", 0)))
        lines.append(f"{ts} {text}")
    return "\n".join(lines)
