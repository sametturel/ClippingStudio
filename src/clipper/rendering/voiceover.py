"""Free neural voiceover synthesis (edge-tts) with exact word-level timestamps for karaoke sync."""

from __future__ import annotations

import asyncio
from pathlib import Path

import edge_tts

from clipper.models import WordTimestamp

DEFAULT_VOICES = {
    "tr": "en-US-AndrewMultilingualNeural",
    "en": "en-US-AndrewMultilingualNeural",
}


async def _synthesize_async(
    text: str,
    output_path: Path,
    voice: str,
    rate: str,
    clip_start_offset: float,
) -> tuple[Path, list[WordTimestamp], float]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    words: list[WordTimestamp] = []
    max_end = 0.0

    with output_path.open("wb") as audio_file:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                audio_file.write(chunk["data"])
            elif ctype == "WordBoundary":
                # edge-tts offset and duration are in 100-nanosecond ticks (1e-7 s)
                rel_start = float(chunk["offset"]) / 10_000_000.0
                dur_s = max(0.08, float(chunk["duration"]) / 10_000_000.0)
                max_end = max(max_end, rel_start + dur_s)
                token = str(chunk.get("text") or "").strip()
                if token:
                    words.append(
                        WordTimestamp(
                            word=token,
                            start=round(clip_start_offset + rel_start, 3),
                            end=round(clip_start_offset + rel_start + dur_s, 3),
                        )
                    )
    return output_path, words, round(max_end, 2)


FALLBACK_VOICES = {
    "tr": [
        "en-US-AndrewMultilingualNeural",
        "en-US-BrianMultilingualNeural",
        "tr-TR-EmelNeural",
    ],
    "en": [
        "en-US-AndrewMultilingualNeural",
        "en-US-BrianMultilingualNeural",
    ],
}


def synthesize_voiceover(
    text: str,
    output_path: Path,
    lang: str = "tr",
    voice: str | None = None,
    rate: str = "+6%",
    clip_start_offset: float = 0.0,
) -> tuple[Path, list[WordTimestamp], float]:
    """Synthesize neural intro narration MP3 with retry & fallback voices."""
    import time

    candidates = [voice] if voice else list(FALLBACK_VOICES.get(lang.lower(), FALLBACK_VOICES["tr"]))
    last_exc: Exception | None = None
    for chosen_voice in candidates:
        for attempt in range(2):
            try:
                return asyncio.run(
                    _synthesize_async(
                        text=text.strip(),
                        output_path=Path(output_path),
                        voice=chosen_voice,
                        rate=rate,
                        clip_start_offset=clip_start_offset,
                    )
                )
            except Exception as exc:
                last_exc = exc
                time.sleep(1.0 + attempt)
    assert last_exc is not None
    raise last_exc
