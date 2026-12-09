"""Local LLM-powered Turkish storytelling & localization engine for short-form clips."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

import httpx

from clipper.config import Settings
from clipper.models import WordTimestamp

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LocalizedClipContent:
    title: str
    description: str
    hashtags: list[str]
    words: list[WordTimestamp]
    narration_script: str = ""


def _extract_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    return json.loads(cleaned)


def _slice_transcript_text(
    words: list[WordTimestamp], start_sec: float, end_sec: float
) -> str:
    return " ".join(
        w.word.strip()
        for w in words
        if w.word.strip() and w.end > start_sec and w.start < end_sec
    )


def _distribute_beats_over_clip(
    beats: list[str],
    start_sec: float,
    end_sec: float,
) -> list[WordTimestamp]:
    """Spread natural storytelling beats evenly across the clip duration with word timings."""
    cleaned_beats = [b.strip() for b in beats if b and b.strip()]
    if not cleaned_beats:
        return []

    total_dur = max(2.0, end_sec - start_sec)
    # Leave tiny 0.4s breathing room at the start & end
    usable_start = start_sec + 0.4
    usable_dur = max(1.5, total_dur - 0.8)

    word_counts = [max(1, len(b.split())) for b in cleaned_beats]
    total_words = sum(word_counts)

    out: list[WordTimestamp] = []
    cursor = usable_start
    for beat, count in zip(cleaned_beats, word_counts, strict=True):
        beat_dur = usable_dur * (count / total_words)
        tokens = beat.split()
        step = beat_dur / max(len(tokens), 1)
        for tok in tokens:
            w_end = min(end_sec, cursor + step)
            out.append(WordTimestamp(word=tok, start=round(cursor, 3), end=round(w_end, 3)))
            cursor = w_end
    return out


def localize_clip(
    settings: Settings,
    title: str,
    description: str,
    hashtags: list[str],
    words: list[WordTimestamp],
    start_sec: float,
    end_sec: float,
    target_lang: str = "tr",
) -> LocalizedClipContent:
    """Create a natural native-language storytelling narrative (NOT literal streamer translation)."""
    spoken_context = _slice_transcript_text(words, start_sec, end_sec)[:1500]
    duration = max(5.0, end_sec - start_sec)

    lang_name = "Turkish" if target_lang.lower() == "tr" else target_lang
    prompt = f"""You are a top {lang_name} viral TikTok & YouTube Shorts storyteller (like major Turkish gaming/facts narrator channels).
DO NOT translate the streamer's chaotic spoken chatter word-for-word!
Instead, understand what is happening in the scene below and write a gripping, natural {lang_name} NARRATOR STORY explaining the moment to viewers.

SCENE CONTEXT:
- Original clip title: {title}
- Original clip summary: {description}
- Clip duration: {duration:.1f} seconds
- Raw streamer dialogue (for context ONLY, do NOT literally translate): {spoken_context}

STRICT RULES FOR {lang_name} STORYTELLING:
1. "title": Punchy 3-5 word {lang_name} top-of-screen hook banner (e.g. "POLİSTEN KAÇMAYA ÇALIŞTI!", "GTA 6'DA İNANILMAZ AN!").
2. "beats": List of 4 to 6 short, natural {lang_name} narrator sentences (5-9 words each) that tell the story from start to finish:
   - Beat 1 MUST hook immediately with natural Turkish storytelling (e.g. "Bu videoda oyuncu GTA 6'da..." or "GTA 6'da bunu deneyince olanlara bakın...").
   - Middle beats build tension describing what happens in the scene.
   - Final beat ends with a punchy payoff or viewer question ("Peki sizce kurtulabilecek mi?").
3. "description": 2 short {lang_name} lines for TikTok/YouTube caption with a comment-bait question.
4. "hashtags": 8 high-discovery tags mixing {lang_name} (#keşfet, #oyun, #gta6, #shorts, #viral) and game/topic tags.
5. Return ONLY valid UTF-8 JSON with exact keys: "title", "beats", "description", "hashtags".
"""

    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.35},
        "messages": [
            {
                "role": "system",
                "content": "You are a native Turkish viral video narrator. Return ONLY valid UTF-8 JSON.",
            },
            {"role": "user", "content": prompt},
        ],
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        content = resp.json()["message"]["content"]

    data = _extract_json(content)
    raw_beats = data.get("beats") or []
    if isinstance(raw_beats, str):
        raw_beats = [s.strip() for s in re.split(r"(?<=[.!?])\s+", raw_beats) if s.strip()]
    # Deduplicate repetitive LLM sentences while preserving order (max 4 crisp beats)
    beats: list[str] = []
    seen_norm: set[str] = set()
    for b in raw_beats:
        cleaned_b = str(b).strip()
        norm_b = re.sub(r"\W+", "", cleaned_b.lower())
        if cleaned_b and norm_b not in seen_norm:
            seen_norm.add(norm_b)
            beats.append(cleaned_b)
        if len(beats) >= 4:
            break

    localized_words = _distribute_beats_over_clip(beats, start_sec, end_sec)
    narration_script = " ".join(beats)

    raw_desc = data.get("description") or description
    if isinstance(raw_desc, list):
        clean_desc = "\n".join(str(x).strip() for x in raw_desc if str(x).strip())
    else:
        clean_desc = str(raw_desc).strip()

    raw_tags = data.get("hashtags") or hashtags
    norm_tags = [
        (str(t).strip() if str(t).strip().startswith("#") else f"#{str(t).strip()}")
        for t in raw_tags
        if str(t).strip()
    ]
    if "#shorts" not in {t.lower() for t in norm_tags}:
        norm_tags.insert(0, "#Shorts")

    return LocalizedClipContent(
        title=str(data.get("title") or title).strip()[:90],
        description=clean_desc,
        hashtags=norm_tags[:10],
        words=localized_words,
        narration_script=narration_script,
    )
