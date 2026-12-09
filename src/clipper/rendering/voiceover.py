"""Free neural voiceover synthesis (edge-tts) with exact word-level timestamps for karaoke sync."""

from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts

from clipper.models import WordTimestamp

DEFAULT_VOICES = {
    "tr": "tr-TR-AhmetNeural",
    "en": "en-US-AndrewNeural",
}


async def _synthesize_async(
    text: str,
    output_path: Path,
    voice: str,
    rate: str,
    clip_start_offset: float,
) -> tuple[Path, list[WordTimestamp]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    words: list[WordTimestamp] = []

    with output_path.open("wb") as audio_file:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_file.write(chunk["data"])
            elif ctype == "WordBoundary":
                # edge-tts offset and duration are in 100-nanosecond ticks (1e-7 s)
                start_s = clip_start_offset + float(chunk["offset"]) / 10_000_000.0
                dur_s = max(0.08, float(chunk["duration"]) / 10_000_000.0)
                token = str(chunk.get("text") or "").strip()
                if token:
                    words.append(
                        WordTimestamp(
                            word=token,
                            start=round(start_s, 3),
                            end=round(start_s + dur_s, 3),
                        )
                    )
    return output_path, words


def synthesize_voiceover(
    text: str,
    output_path: Path,
    lang: str = "tr",
    voice: str | None = None,
    rate: str = "+8%",
    clip_start_offset: float = 0.0,
) -> tuple[Path, list[WordTimestamp]]:
    """Synthesize neural narration MP3 and return exact word-level timestamps."""
    chosen_voice = voice or DEFAULT_VOICES.get(lang.lower(), "tr-TR-AhmetNeural")
    return asyncio.run(
        _synthesize_async(
            text=text.strip(),
            output_path=Path(output_path),
            voice=chosen_voice,
            rate=rate,
            clip_start_offset=clip_start_offset,
        )
    )
