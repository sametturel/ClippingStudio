"""LLM-driven viral highlight selector (Gemini, OpenAI-compatible, and heuristic fallback)."""

from __future__ import annotations

import json
import logging
import re

import httpx

from clipper.config import Settings
from clipper.intelligence.compliance import validate_compliance
from clipper.models import Campaign, ClipCandidate, Transcript

logger = logging.getLogger(__name__)


def _format_transcript_for_prompt(transcript: Transcript, max_chars: int = 24_000) -> str:
    """Format transcript into compact timestamped chunks for LLM reasoning."""
    if not transcript.words:
        return transcript.text[:max_chars]

    lines: list[str] = []
    bucket: list[str] = []
    bucket_start = transcript.words[0].start
    for w in transcript.words:
        bucket.append(w.word)
        if w.end - bucket_start >= 5.0 or w.word.endswith((".", "?", "!")):
            lines.append(f"[{bucket_start:06.1f}s - {w.end:06.1f}s] {' '.join(bucket)}")
            bucket = []
            bucket_start = w.end
    if bucket:
        lines.append(
            f"[{bucket_start:06.1f}s - {transcript.words[-1].end:06.1f}s] {' '.join(bucket)}"
        )
    joined = "\n".join(lines)
    return joined[:max_chars]


def _build_prompt(campaign: Campaign, transcript: Transcript, max_clips: int) -> str:
    formatted = _format_transcript_for_prompt(transcript)
    return f"""You are an expert short-form viral video editor for YouTube Shorts, TikTok, and Reels.
Analyze the timestamped transcript below and select up to {max_clips} of the strongest, self-contained clips that match the campaign brief.

CAMPAIGN BRIEF:
- Brand: {campaign.brand}
- Campaign: {campaign.title}
- Brief: {campaign.brief or "Extract high-retention moments with strong hooks."}
- Duration limits: {campaign.min_duration_sec}s to {min(campaign.max_duration_sec, 58)}s
- Required hashtags: {", ".join(campaign.required_hashtags) or "#Shorts"}
- Forbidden terms: {", ".join(campaign.forbidden_terms) or "None"}

RULES:
1. Every clip MUST start with an immediate hook (strong claim, question, or emotional tension) and end on a complete thought.
2. Segments must NOT overlap and must stay strictly within [{campaign.min_duration_sec}, {min(campaign.max_duration_sec, 58)}] seconds.
3. Return ONLY valid JSON with key "clips" containing a list of objects with exact fields:
   - "start_sec": number
   - "end_sec": number
   - "title": string (catchy, <= 80 chars, no clickbait lies)
   - "description": string (1-2 sentences)
   - "hashtags": list of strings
   - "hook_reason": string (why this clip retains viewers)
   - "virality_score": integer 0-100

TRANSCRIPT:
{formatted}
"""


def _extract_json_payload(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    return json.loads(cleaned)


def _snap_to_duration_bounds(
    candidate: ClipCandidate,
    campaign: Campaign,
    transcript: Transcript,
) -> ClipCandidate:
    """Expand overly short LLM windows to the next natural sentence boundary within brief bounds."""
    max_allowed = min(campaign.max_duration_sec, 58)
    total_dur = transcript.duration_sec or (transcript.words[-1].end if transcript.words else 0.0)
    if total_dur <= 0:
        return candidate

    start = max(0.0, min(candidate.start_sec, max(0.0, total_dur - campaign.min_duration_sec)))
    end = candidate.end_sec

    if end - start < campaign.min_duration_sec:
        target_min = min(start + campaign.min_duration_sec, total_dur)
        target_ideal = min(start + min(campaign.min_duration_sec + 12, max_allowed), total_dur)
        snapped = target_ideal
        if transcript.words:
            for w in transcript.words:
                if target_min <= w.end <= min(start + max_allowed, total_dur):
                    if w.word.endswith((".", "?", "!")):
                        snapped = w.end
                        if snapped >= target_ideal - 4.0:
                            break
        end = round(snapped, 2)
    elif end - start > max_allowed:
        end = round(start + max_allowed, 2)

    candidate.start_sec = round(start, 2)
    candidate.end_sec = round(max(end, start + 1.0), 2)
    return candidate


class MomentSelector:
    """Selects viral clip candidates using Gemini, OpenAI-compatible API, or local heuristics."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def select(
        self,
        campaign: Campaign,
        transcript: Transcript,
        max_clips: int = 3,
    ) -> list[ClipCandidate]:
        provider = self.settings.resolved_llm_provider()
        logger.info("Selecting up to %d clips via '%s' provider", max_clips, provider)

        raw_candidates: list[ClipCandidate] = []
        if provider == "ollama":
            raw_candidates = self._select_ollama(campaign, transcript, max_clips)
        elif provider == "gemini":
            raw_candidates = self._select_gemini(campaign, transcript, max_clips)
        elif provider == "openai":
            raw_candidates = self._select_openai(campaign, transcript, max_clips)
        else:
            raw_candidates = self._select_heuristic(campaign, transcript, max_clips)

        snapped = [_snap_to_duration_bounds(c, campaign, transcript) for c in raw_candidates]
        validated = [validate_compliance(c, campaign, transcript) for c in snapped]
        validated.sort(key=lambda c: (c.compliance_passed, c.virality_score), reverse=True)
        return validated[:max_clips]

    def _select_ollama(
        self, campaign: Campaign, transcript: Transcript, max_clips: int
    ) -> list[ClipCandidate]:
        """Run 100% local viral highlight selection via Ollama's native /api/chat JSON mode."""
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.settings.ollama_model,
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.2},
            "messages": [
                {
                    "role": "system",
                    "content": "You are a precise viral video editor. Return ONLY valid JSON matching the requested schema.",
                },
                {"role": "user", "content": _build_prompt(campaign, transcript, max_clips)},
            ],
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
        data = _extract_json_payload(content)
        return [ClipCandidate.model_validate(item) for item in data.get("clips", [])]

    def _select_gemini(
        self, campaign: Campaign, transcript: Transcript, max_clips: int
    ) -> list[ClipCandidate]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key)
        prompt = _build_prompt(campaign, transcript, max_clips)
        response = client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        data = _extract_json_payload(response.text or '{"clips": []}')
        return [ClipCandidate.model_validate(item) for item in data.get("clips", [])]

    def _select_openai(
        self, campaign: Campaign, transcript: Transcript, max_clips: int
    ) -> list[ClipCandidate]:
        url = f"{self.settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.openai_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.settings.openai_model,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Return strict JSON only."},
                {"role": "user", "content": _build_prompt(campaign, transcript, max_clips)},
            ],
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        data = _extract_json_payload(content)
        return [ClipCandidate.model_validate(item) for item in data.get("clips", [])]

    def _select_heuristic(
        self, campaign: Campaign, transcript: Transcript, max_clips: int
    ) -> list[ClipCandidate]:
        """Deterministic offline fallback when no LLM API key is configured."""
        total_dur = transcript.duration_sec or (
            transcript.words[-1].end if transcript.words else 0.0
        )
        if total_dur <= 0:
            return []

        target_len = min(max(campaign.min_duration_sec + 8, 25), min(campaign.max_duration_sec, 55))
        if total_dur <= campaign.max_duration_sec:
            seg_end = min(total_dur, float(campaign.max_duration_sec))
            return [
                ClipCandidate(
                    start_sec=0.0,
                    end_sec=seg_end,
                    title=f"{campaign.brand}: Key Highlight",
                    description=campaign.title,
                    hashtags=list(campaign.required_hashtags),
                    hook_reason="Heuristic full-segment selection (offline mode)",
                    virality_score=72,
                )
            ]

        candidates: list[ClipCandidate] = []
        cursor = 0.0
        idx = 1
        while cursor + campaign.min_duration_sec <= total_dur and len(candidates) < max_clips:
            end = min(cursor + target_len, total_dur)
            # Snap end to nearest sentence-ending word if available
            if transcript.words:
                for w in transcript.words:
                    if cursor + campaign.min_duration_sec <= w.end <= min(cursor + campaign.max_duration_sec, total_dur):
                        if w.word.endswith((".", "?", "!")):
                            end = w.end
            snippet_words = [
                w.word for w in transcript.words if cursor <= w.start <= min(cursor + 8.0, end)
            ]
            lead = " ".join(snippet_words[:8]).strip() or f"Highlight #{idx}"
            title = lead[:75].rstrip(".,;:")
            if len(title) < 4:
                title = f"{campaign.brand} Clip #{idx}"
            candidates.append(
                ClipCandidate(
                    start_sec=round(cursor, 2),
                    end_sec=round(end, 2),
                    title=title,
                    description=f"{campaign.title} — Clip #{idx}",
                    hashtags=list(campaign.required_hashtags),
                    hook_reason="Heuristic high-density speech segment (offline mode)",
                    virality_score=max(65, 80 - idx * 3),
                )
            )
            cursor = end + 1.0
            idx += 1
        return candidates
