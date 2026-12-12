"""Automatic long-form source video finder for discovered clipping campaigns."""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass

import yt_dlp

from clipper.models import Campaign

logger = logging.getLogger(__name__)

_YT_URL_RE = re.compile(
    r"https?://(?:www\.)?(?:youtube\.com/(?:watch\?v=[A-Za-z0-9_-]{11}|@[A-Za-z0-9_.-]+)|youtu\.be/[A-Za-z0-9_-]{11})"
)
_NOISE_WORDS_RE = re.compile(
    r"\b(youtube|shorts|tiktok|instagram|reels|clipping|campaign|clip|clips|music|sound|rollout|edits?)\b",
    re.IGNORECASE,
)
_HIGH_RETENTION_TITLE_RE = re.compile(
    r"\b(100|24\s*hours?|never|secret|insane|crazy|impossible|vs|every|survive|broke|rich|poor|police|caught|escaped)\b|[?!]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DiscoveredSource:
    url: str
    title: str
    channel: str
    duration_sec: float
    origin: str  # "brief" | "youtube_search"
    view_count: int = 0
    outlier_score: float = 0.0


def build_source_search_query(campaign: Campaign) -> str:
    """Derive a clean YouTube search query from a campaign's title and brand."""
    cleaned_title = _NOISE_WORDS_RE.sub(" ", campaign.title)
    cleaned_title = re.sub(r"[()|\[\]\"'–—-]+", " ", cleaned_title)
    cleaned_title = re.sub(r"\s+", " ", cleaned_title).strip()

    if len(cleaned_title) >= 4:
        return cleaned_title
    return f"{campaign.brand} {campaign.title}".strip()


def _score_source_candidate(title: str, view_count: int, duration_sec: float) -> float:
    """Rank long-form sources by viral proof (views), ideal length (8-28 min), and hookability."""
    view_score = math.log10(max(view_count, 10)) * 10.0  # 10k -> 40, 1M -> 60
    # Sweet spot 8..28 min provides multiple self-contained peak clips without bloated VODs
    if 480 <= duration_sec <= 1680:
        dur_bonus = 12.0
    elif 240 <= duration_sec <= 2700:
        dur_bonus = 6.0
    else:
        dur_bonus = 0.0
    title_bonus = min(10.0, len(_HIGH_RETENTION_TITLE_RE.findall(title)) * 3.5)
    return round(view_score + dur_bonus + title_bonus, 2)


class SourceFinder:
    """Finds high-performing long-form source videos via brief links and ranked YouTube search."""

    def __init__(self, min_duration_sec: int = 180, min_views: int = 10_000) -> None:
        self.min_duration_sec = min_duration_sec
        self.min_views = min_views

    def find_sources(
        self,
        campaign: Campaign,
        limit: int = 5,
        exclude_urls: set[str] | None = None,
    ) -> list[DiscoveredSource]:
        results: list[DiscoveredSource] = []
        seen_urls: set[str] = set(exclude_urls or ())

        # 1. Explicit URLs already in allowed_sources or campaign brief
        for url in [*campaign.allowed_sources, *_YT_URL_RE.findall(campaign.brief)]:
            if url not in seen_urls:
                seen_urls.add(url)
                results.append(
                    DiscoveredSource(
                        url=url,
                        title="Campaign brief source",
                        channel=campaign.brand,
                        duration_sec=0.0,
                        origin="brief",
                        outlier_score=100.0,
                    )
                )

        if len(results) >= limit:
            return results[:limit]

        # 2. Search YouTube with wider candidate pool, then rank by view proof + sweet-spot duration
        query = build_source_search_query(campaign)
        needed = max(limit * 4, 16)
        ydl_opts = {
            "quiet": True,
            "no_warnings": True,
            "extract_flat": True,
            "skip_download": True,
        }
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(f"ytsearch{needed}:{query}", download=False)
                entries = info.get("entries", []) if isinstance(info, dict) else []
        except Exception as exc:
            logger.warning("YouTube source search failed for '%s': %s", query, exc)
            return results[:limit]

        candidates: list[DiscoveredSource] = []
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            vid = entry.get("id")
            if not vid:
                continue
            duration = float(entry.get("duration") or 0.0)
            if duration and duration < self.min_duration_sec:
                continue  # Skip Shorts / overly short clips
            url = f"https://www.youtube.com/watch?v={vid}"
            if url in seen_urls:
                continue
            seen_urls.add(url)

            title = str(entry.get("title") or "Untitled")
            view_count = int(entry.get("view_count") or 0)
            score = _score_source_candidate(title, view_count, duration)
            candidates.append(
                DiscoveredSource(
                    url=url,
                    title=title,
                    channel=str(entry.get("channel") or entry.get("uploader") or "Unknown"),
                    duration_sec=duration,
                    origin="youtube_search",
                    view_count=view_count,
                    outlier_score=score,
                )
            )

        # Prefer proven high-view sources; fall back to lower-view candidates only if needed
        strong = [c for c in candidates if c.view_count >= self.min_views]
        weak = [c for c in candidates if c.view_count < self.min_views]
        strong.sort(key=lambda c: c.outlier_score, reverse=True)
        weak.sort(key=lambda c: c.outlier_score, reverse=True)

        remaining = max(0, limit - len(results))
        results.extend([*strong, *weak][:remaining])
        return results[:limit]
