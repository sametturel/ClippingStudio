"""LLM-driven viral highlight selector (Gemini, OpenAI-compatible, and heuristic fallback)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import httpx

from clipper.config import Settings
from clipper.intelligence.compliance import validate_compliance
from clipper.intelligence.virality import PeakWindow, extract_peak_windows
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


def _build_peak_windows_prompt(
    campaign: Campaign,
    peaks: list[PeakWindow],
    max_clips: int,
    channel_insights: str = "",
) -> str:
    blocks: list[str] = []
    for idx, p in enumerate(peaks, start=1):
        blocks.append(
            f"CANDIDATE #{idx} [{p.start_sec:.1f}s - {p.end_sec:.1f}s] "
            f"(audio_energy={p.audio_score:.1f}/35, pacing_hook={p.pacing_score:.1f}/25, "
            f"heatmap={p.heatmap_score:.1f}/15, signal={p.signal_total:.1f}/75):\n"
            f"{p.transcript_excerpt}"
        )
    joined = "\n\n".join(blocks)
    insights_block = (
        f"\nPROVEN HIGH-RETENTION PATTERNS FROM THIS CHANNEL:\n{channel_insights.strip()}\n"
        if channel_insights.strip()
        else ""
    )
    return f"""You are an elite viral short-form growth editor (TikTok, YouTube Shorts, Reels).
Our 4-signal detector (audio spikes, pacing/hooks, YouTube Most-Replayed heatmap, and visual checks) already found the {len(peaks)} strongest peak windows across the entire video.
Pick the BEST {max_clips} candidates that maximize 1-3s Scroll-Stop Rate, Completion Rate, Re-watches (Loop), and Comments.

CAMPAIGN BRIEF:
- Brand: {campaign.brand}
- Campaign: {campaign.title}
- Brief: {campaign.brief or "Extract high-retention moments with strong hooks."}
- Required hashtags: {", ".join(campaign.required_hashtags) or "#Shorts"}
{insights_block}
STRICT RULES:
1. Use the EXACT [start_sec, end_sec] timestamps from the candidates below.
2. "title" (Top Viral Hook Banner, 4-7 punchy words): MUST be specific to what ACTUALLY happens in that candidate's transcript! Create an immediate information gap or shock reaction (never write generic or repeated titles across clips).
3. "description" (2 punchy lines): Line 1 = curiosity-driven hook about the clip. Line 2 = comment-bait question CTA to boost comments & shares.
4. "hashtags" (6 to 10 high-discovery tags): Always include all required hashtags PLUS niche & viral discovery tags relevant to the creator, game/topic, and emotion.
5. "narrative_score": integer 0-25 rating first-2s hook punch, story payoff & loopability.
6. Return ONLY valid JSON with key "clips" containing objects with exact fields:
   - "start_sec": number
   - "end_sec": number
   - "title": string
   - "description": string
   - "hashtags": list of strings (6-10 tags)
   - "hook_reason": string
   - "narrative_score": integer 0-25

PRE-SCREENED HIGH-ENERGY CANDIDATES:
{joined}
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
        audio_path: Path | None = None,
        heatmap: list[dict] | None = None,
        source_video_path: Path | None = None,
        channel_insights: str = "",
    ) -> list[ClipCandidate]:
        provider = self.settings.resolved_llm_provider()
        logger.info("Selecting up to %d clips via '%s' provider", max_clips, provider)

        # Pre-screen entire video with 4-signal peak detector (breaks small-LLM primacy bias!)
        peaks = extract_peak_windows(
            transcript=transcript,
            audio_path=audio_path,
            min_duration_sec=campaign.min_duration_sec,
            max_duration_sec=min(campaign.max_duration_sec, 48),
            top_k=max(max_clips * 2, 6),
            heatmap=heatmap,
        )
        if (
            peaks
            and provider == "ollama"
            and self.settings.ollama_vision_enabled
            and source_video_path is not None
            and Path(source_video_path).exists()
        ):
            peaks = self._rerank_peaks_with_vision(peaks, Path(source_video_path))

        prompt = (
            _build_peak_windows_prompt(campaign, peaks, max_clips, channel_insights=channel_insights)
            if peaks
            else _build_prompt(campaign, transcript, max_clips)
        )

        raw_candidates: list[ClipCandidate] = []
        if provider == "ollama":
            raw_candidates = self._select_ollama(prompt, peaks)
        elif provider == "gemini":
            raw_candidates = self._select_gemini(prompt, peaks)
        elif provider == "openai":
            raw_candidates = self._select_openai(prompt, peaks)
        else:
            raw_candidates = self._select_heuristic(campaign, transcript, max_clips, peaks)

        snapped = [_snap_to_duration_bounds(c, campaign, transcript) for c in raw_candidates]
        validated = [validate_compliance(c, campaign, transcript) for c in snapped]
        validated.sort(key=lambda c: (c.compliance_passed, c.virality_score), reverse=True)
        return validated[:max_clips]

    @staticmethod
    def _hydrate_candidates(data: dict, peaks: list[PeakWindow]) -> list[ClipCandidate]:
        candidates: list[ClipCandidate] = []
        for idx, item in enumerate(data.get("clips", [])):
            if not isinstance(item, dict):
                continue
            # Match closest pre-screened peak to compute auditable composite virality_score
            if peaks:
                s = float(item.get("start_sec", 0.0))
                closest = min(peaks, key=lambda p: abs(p.start_sec - s))
                # Guard against LLM hallucinating out-of-range timestamps
                if abs(closest.start_sec - s) > 12.0 and idx < len(peaks):
                    closest = peaks[idx]
                    item["start_sec"] = closest.start_sec
                    item["end_sec"] = closest.end_sec
                narrative = int(item.get("narrative_score", item.get("virality_score", 18)))
                if narrative > 25:
                    narrative = round(narrative * 0.25)
                item["virality_score"] = min(100, max(1, round(closest.signal_total + narrative)))
            candidates.append(ClipCandidate.model_validate(item))
        return candidates

    def _rerank_peaks_with_vision(
        self, peaks: list[PeakWindow], video_path: Path
    ) -> list[PeakWindow]:
        """Use local Ollama vision model (e.g. qwen2.5vl) to score visual action/reaction on top peaks."""
        model_name = self.settings.ollama_model
        if "vl" not in model_name.lower() and "vision" not in model_name.lower():
            return peaks

        import base64
        import subprocess
        from dataclasses import replace

        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"
        scored: list[PeakWindow] = []
        for idx, p in enumerate(peaks):
            # Sample 2 lightweight frames near the opening and midpoint of the window
            if idx >= 6:
                scored.append(p)
                continue
            images_b64: list[str] = []
            for ts in (p.start_sec + 1.5, (p.start_sec + p.end_sec) / 2.0):
                cmd = [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{ts:.2f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale=384:-1",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "pipe:1",
                ]
                try:
                    res = subprocess.run(cmd, capture_output=True, timeout=10)
                    if res.returncode == 0 and len(res.stdout) > 1000:
                        images_b64.append(base64.b64encode(res.stdout).decode("ascii"))
                except Exception:
                    continue

            if not images_b64:
                scored.append(p)
                continue

            try:
                payload = {
                    "model": model_name,
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1},
                    "messages": [
                        {
                            "role": "user",
                            "content": (
                                "Rate visual viral hook potential (intense action, strong facial emotion, "
                                "clear focal subject, high motion) from 0 to 10 for these 2 video frames. "
                                'Return ONLY JSON: {"visual_score": <int 0-10>}.'
                            ),
                            "images": images_b64,
                        }
                    ],
                }
                with httpx.Client(timeout=25.0) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    parsed = _extract_json_payload(resp.json()["message"]["content"])
                v_score = min(10.0, max(0.0, float(parsed.get("visual_score", 5.0))))
                scored.append(replace(p, signal_total=round(p.signal_total + v_score, 2)))
            except Exception as exc:
                logger.debug("Vision scoring skipped for window %.1fs: %s", p.start_sec, exc)
                scored.append(p)

        scored.sort(key=lambda w: w.signal_total, reverse=True)
        return scored

    def _select_ollama(self, prompt: str, peaks: list[PeakWindow]) -> list[ClipCandidate]:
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
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=180.0) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
        return self._hydrate_candidates(_extract_json_payload(content), peaks)

    def _select_gemini(self, prompt: str, peaks: list[PeakWindow]) -> list[ClipCandidate]:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=self.settings.gemini_api_key)
        response = client.models.generate_content(
            model=self.settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        )
        data = _extract_json_payload(response.text or '{"clips": []}')
        return self._hydrate_candidates(data, peaks)

    def _select_openai(self, prompt: str, peaks: list[PeakWindow]) -> list[ClipCandidate]:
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
                {"role": "user", "content": prompt},
            ],
        }
        with httpx.Client(timeout=60.0) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
        return self._hydrate_candidates(_extract_json_payload(content), peaks)

    def _select_heuristic(
        self,
        campaign: Campaign,
        transcript: Transcript,
        max_clips: int,
        peaks: list[PeakWindow] | None = None,
    ) -> list[ClipCandidate]:
        """Deterministic offline fallback powered by 4-signal peak windows when available."""
        if peaks:
            out: list[ClipCandidate] = []
            for idx, p in enumerate(peaks[:max_clips], start=1):
                lead = " ".join(p.transcript_excerpt.split()[:6]).strip(".,;:") or f"{campaign.brand} Moment #{idx}"
                out.append(
                    ClipCandidate(
                        start_sec=p.start_sec,
                        end_sec=p.end_sec,
                        title=lead[:70],
                        description=f"{campaign.title} — Peak #{idx}",
                        hashtags=list(campaign.required_hashtags),
                        hook_reason=f"Audio={p.audio_score}/35, Pacing={p.pacing_score}/25",
                        virality_score=min(100, max(1, round(p.signal_total + 15))),
                    )
                )
            return out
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
