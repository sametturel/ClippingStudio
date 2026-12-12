"""Content-aware Turkish localization engine (action_gaming vs educational_talk vs music_edit)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from enum import StrEnum

import httpx

from clipper.config import Settings
from clipper.models import Campaign, WordTimestamp

logger = logging.getLogger(__name__)

_MUSIC_RE = re.compile(
    r"\b(official audio|official sound|sound campaign|music campaign|no talking|song clip)\b",
    re.IGNORECASE,
)
_GAMING_RE = re.compile(
    r"\b(gta|gta\s*6|gtavi|gameplay|roblox|minecraft|trollheim|ishowspeed|foltyn|gaming|stream|playthrough)\b",
    re.IGNORECASE,
)
_EDUCATIONAL_RE = re.compile(
    r"\b(podcast|coach|mentor|business|funnel|ads|founder|speech|keynote|interview|case stud|marketing|sales|strategy|lesson|tutorial|explain)\b",
    re.IGNORECASE,
)


class ContentStyle(StrEnum):
    ACTION_GAMING = "action_gaming"
    EDUCATIONAL_TALK = "educational_talk"
    MUSIC_EDIT = "music_edit"


@dataclass(frozen=True)
class LocalizedClipContent:
    style: ContentStyle
    title: str
    description: str
    hashtags: list[str]
    words: list[WordTimestamp]
    narration_script: str = ""
    use_intro_voiceover: bool = False


def classify_content_style(
    campaign: Campaign | None,
    title: str,
    description: str,
    spoken_text: str,
) -> ContentStyle:
    """Deterministically classify a clip into action_gaming, educational_talk, or music_edit."""
    meta = " ".join(
        [
            campaign.title if campaign else "",
            campaign.brief if campaign else "",
            campaign.brand if campaign else "",
            title,
            description,
        ]
    )
    if _MUSIC_RE.search(meta):
        return ContentStyle.MUSIC_EDIT
    if _GAMING_RE.search(meta):
        return ContentStyle.ACTION_GAMING
    if _EDUCATIONAL_RE.search(meta) or _EDUCATIONAL_RE.search(spoken_text):
        return ContentStyle.EDUCATIONAL_TALK

    # Fallback heuristic: structured multi-sentence speech -> educational_talk, else action_gaming
    sentence_ends = spoken_text.count(".") + spoken_text.count("?")
    word_count = len(spoken_text.split())
    if word_count >= 45 and sentence_ends >= 3:
        return ContentStyle.EDUCATIONAL_TALK
    return ContentStyle.ACTION_GAMING


def _extract_json(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    return json.loads(cleaned)


def _slice_clip_words(
    words: list[WordTimestamp], start_sec: float, end_sec: float
) -> list[WordTimestamp]:
    return [w for w in words if w.word.strip() and w.end > start_sec and w.start < end_sec]


def _group_into_phrases(
    words: list[WordTimestamp],
    start_sec: float,
    end_sec: float,
    max_words: int = 8,
) -> list[tuple[float, float, str]]:
    """Group spoken words into natural sentence/clause phrases for coherent translation."""
    clipped = _slice_clip_words(words, start_sec, end_sec)
    phrases: list[tuple[float, float, str]] = []
    buf: list[WordTimestamp] = []

    for w in clipped:
        buf.append(w)
        ends_clause = w.word.endswith((".", "?", "!", ",", ";"))
        if len(buf) >= max_words or (ends_clause and len(buf) >= 4):
            g_start = max(start_sec, buf[0].start)
            g_end = min(end_sec, max(buf[-1].end, g_start + 0.4))
            phrases.append((g_start, g_end, " ".join(x.word.strip() for x in buf)))
            buf = []

    if buf:
        g_start = max(start_sec, buf[0].start)
        g_end = min(end_sec, max(buf[-1].end, g_start + 0.4))
        phrases.append((g_start, g_end, " ".join(x.word.strip() for x in buf)))
    return phrases


def _distribute_words_over_interval(
    text: str, start_sec: float, end_sec: float
) -> list[WordTimestamp]:
    tokens = [t.strip() for t in text.split() if t.strip()]
    if not tokens:
        return []
    dur = max(0.25, end_sec - start_sec)
    step = dur / len(tokens)
    out: list[WordTimestamp] = []
    for idx, tok in enumerate(tokens):
        w_start = round(start_sec + idx * step, 3)
        w_end = round(min(end_sec, start_sec + (idx + 1) * step), 3)
        out.append(WordTimestamp(word=tok, start=w_start, end=max(w_end, w_start + 0.05)))
    return out


def _call_ollama_json(settings: Settings, system_msg: str, prompt: str) -> dict:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_text_model or settings.ollama_model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.25},
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt},
        ],
    }
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        content = resp.json()["message"]["content"]
    return _extract_json(content)


def _normalize_metadata(
    data: dict,
    fallback_title: str,
    fallback_desc: str,
    fallback_tags: list[str],
) -> tuple[str, str, list[str]]:
    raw_desc = data.get("description") or fallback_desc
    if isinstance(raw_desc, list):
        clean_desc = "\n".join(str(x).strip() for x in raw_desc if str(x).strip())
    else:
        clean_desc = str(raw_desc).strip()

    raw_tags = data.get("hashtags") or fallback_tags
    norm_tags = [
        (str(t).strip() if str(t).strip().startswith("#") else f"#{str(t).strip()}")
        for t in raw_tags
        if str(t).strip()
    ]
    if "#shorts" not in {t.lower() for t in norm_tags}:
        norm_tags.insert(0, "#Shorts")

    clean_title = str(data.get("title") or fallback_title).strip()[:90]
    return clean_title, clean_desc, norm_tags[:10]


def localize_clip(
    settings: Settings,
    title: str,
    description: str,
    hashtags: list[str],
    words: list[WordTimestamp],
    start_sec: float,
    end_sec: float,
    target_lang: str = "tr",
    campaign: Campaign | None = None,
    style: str = "auto",
    channel_insights: str = "",
) -> LocalizedClipContent:
    """Localize a clip using the optimal editorial strategy for its ContentStyle."""
    clipped_words = _slice_clip_words(words, start_sec, end_sec)
    spoken_context = " ".join(w.word.strip() for w in clipped_words)
    resolved_style = (
        classify_content_style(campaign, title, description, spoken_context)
        if style == "auto"
        else ContentStyle(style)
    )
    logger.info("Localizing clip as style='%s' (lang=%s)", resolved_style.value, target_lang)

    lang_name = "Turkish" if target_lang.lower() == "tr" else target_lang

    # ── Mode 1: Educational / Podcast / Business Talk -> Full-clip coherent Turkish subtitles ──
    if resolved_style == ContentStyle.EDUCATIONAL_TALK:
        phrases = _group_into_phrases(words, start_sec, end_sec, max_words=8)
        numbered = "\n".join(f"{idx}: {text}" for idx, (_s, _e, text) in enumerate(phrases))
        prompt = f"""You are a native {lang_name} business/educational video subtitle editor.
Translate EVERY numbered spoken phrase below into clear, natural, idiomatic {lang_name} so viewers understand the speaker's exact insights while hearing their original voice.

ORIGINAL TITLE: {title}
ORIGINAL SUMMARY: {description}

NUMBERED SPOKEN PHRASES:
{numbered}

STRICT RULES:
1. "title": Punchy 3-5 word {lang_name} top-of-screen hook banner matching the speaker's core insight.
2. "description": 2 short {lang_name} lines (insight hook + engaging question CTA).
3. "hashtags": 8 high-discovery {lang_name} & niche tags strictly relevant to this business/educational topic (NEVER add gaming tags!).
4. "lines": JSON object mapping EVERY string index ("0", "1", ...) to a natural, concise {lang_name} translation of that spoken phrase. Preserve exact meaning and numbers (e.g. $50 -> 50 dolar).
5. Return ONLY valid UTF-8 JSON with keys: "title", "description", "hashtags", "lines".
"""
        data = _call_ollama_json(
            settings,
            f"You are an expert native {lang_name} translator for educational Shorts. Return ONLY valid UTF-8 JSON.",
            prompt,
        )
        lines_map = data.get("lines") or {}
        timed_words: list[WordTimestamp] = []
        full_tr_sentences: list[str] = []
        for idx, (g_start, g_end, orig_phrase) in enumerate(phrases):
            tr_phrase = str(lines_map.get(str(idx)) or orig_phrase).strip()
            full_tr_sentences.append(tr_phrase)
            timed_words.extend(_distribute_words_over_interval(tr_phrase, g_start, g_end))

        clean_title, clean_desc, norm_tags = _normalize_metadata(
            data, title, description, hashtags
        )
        return LocalizedClipContent(
            style=resolved_style,
            title=clean_title,
            description=clean_desc,
            hashtags=norm_tags,
            words=timed_words,
            narration_script=" ".join(full_tr_sentences),
            use_intro_voiceover=False,  # Keep authentic speaker voice + full Turkish karaoke subtitles
        )

    # ── Mode 2: Music / Visual Edit -> Clean Top Hook Banner only (no clutter) ──
    if resolved_style == ContentStyle.MUSIC_EDIT:
        prompt = f"""Write a punchy 3-5 word {lang_name} top-of-screen hook banner, 2-line description, and 8 relevant hashtags for this visual/music edit clip:
Title: {title} | Summary: {description}
Return ONLY valid UTF-8 JSON with keys: "title", "description", "hashtags".
"""
        data = _call_ollama_json(settings, "Return ONLY valid UTF-8 JSON.", prompt)
        clean_title, clean_desc, norm_tags = _normalize_metadata(
            data, title, description, hashtags
        )
        return LocalizedClipContent(
            style=resolved_style,
            title=clean_title,
            description=clean_desc,
            hashtags=norm_tags,
            words=[],
            narration_script="",
            use_intro_voiceover=False,
        )

    # ── Mode 3: Action / Gaming -> Short 3-4s Turkish intro voiceover + 100% original action ──
    insights_note = (
        f"\nPROVEN TOP HOOKS ON THIS CHANNEL:\n{channel_insights.strip()}\n"
        if channel_insights.strip()
        else ""
    )
    prompt = f"""You are a top {lang_name} viral TikTok & YouTube Shorts editor.
DO NOT narrate the whole video! Viewers hate long narrations.
Write ONLY ONE short, punchy 3-4 second {lang_name} INTRO HOOK sentence (8 to 13 words MAX) that sets up the action so the rest of the video plays with its own original sound!

SCENE CONTEXT:
- Original clip title: {title}
- Original clip summary: {description}
- Raw dialogue (context only): {spoken_context[:600]}
{insights_note}
STRICT RULES:
1. "title": Punchy 3-5 word {lang_name} top-of-screen hook banner strictly matching the actual scene.
2. "intro_hook": EXACTLY ONE natural, grammatically perfect spoken {lang_name} sentence (8 to 13 words max, ~3-4 seconds) that introduces the moment.
3. "description": 2 short {lang_name} lines with a comment-bait question.
4. "hashtags": 8 high-discovery tags strictly relevant to THIS video's actual topic.
5. Return ONLY valid UTF-8 JSON with keys: "title", "intro_hook", "description", "hashtags".
"""
    data = _call_ollama_json(
        settings,
        f"You are a native {lang_name} viral short-form hook writer. Return ONLY valid UTF-8 JSON.",
        prompt,
    )
    intro_hook = str(data.get("intro_hook") or "").strip() or str(data.get("title") or title).strip()
    narration_script = " ".join(intro_hook.split()[:15])
    intro_words = _distribute_words_over_interval(
        narration_script, start_sec + 0.2, min(end_sec, start_sec + 4.2)
    )
    clean_title, clean_desc, norm_tags = _normalize_metadata(data, title, description, hashtags)
    return LocalizedClipContent(
        style=resolved_style,
        title=clean_title,
        description=clean_desc,
        hashtags=norm_tags,
        words=intro_words,
        narration_script=narration_script,
        use_intro_voiceover=True,
    )
