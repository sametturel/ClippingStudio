"""Automatic long-form source video finder for discovered clipping campaigns."""

from __future__ import annotations

import logging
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


@dataclass(frozen=True)
class DiscoveredSource:
    url: str
    title: str
    channel: str
    duration_sec: float
    origin: str  # "brief" | "youtube_search"


def build_source_search_query(campaign: Campaign) -> str:
    """Derive a clean YouTube search query from a campaign's title and brand."""
    cleaned_title = _NOISE_WORDS_RE.sub(" ", campaign.title)
    cleaned_title = re.sub(r"[()|\[\]\"'–—-]+", " ", cleaned_title)
    cleaned_title = re.sub(r"\s+", " ", cleaned_title).strip()

    if len(cleaned_title) >= 4:
        return cleaned_title
    return f"{campaign.brand} {campaign.title}".strip()


class SourceFinder:
    """Finds long-form source videos for a campaign via brief links and YouTube search."""

    def __init__(self, min_duration_sec: int = 180) -> None:
        self.min_duration_sec = min_duration_sec

    def find_sources(self, campaign: Campaign, limit: int = 5) -> list[DiscoveredSource]:
        results: list[DiscoveredSource] = []
        seen_urls: set[str] = set()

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
                    )
                )

        if len(results) >= limit:
            return results[:limit]

        # 2. Search YouTube for long-form source videos matching the campaign subject
        query = build_source_search_query(campaign)
        needed = max(limit * 2, 8)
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

        for entry in entries:
            if not isinstance(entry, dict):
                continue
            vid = entry.get("id")
            if not vid:
                continue
            duration = float(entry.get("duration") or 0.0)
            if duration and duration < self.min_duration_sec:
                continue  # Skip existing Shorts / very short videos
            url = f"https://www.youtube.com/watch?v={vid}"
            if url in seen_urls:
                continue
            seen_urls.add(url)
            results.append(
                DiscoveredSource(
                    url=url,
                    title=str(entry.get("title") or "Untitled"),
                    channel=str(entry.get("channel") or entry.get("uploader") or "Unknown"),
                    duration_sec=duration,
                    origin="youtube_search",
                )
            )
            if len(results) >= limit:
                break

        return results[:limit]
