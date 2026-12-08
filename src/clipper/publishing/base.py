"""Shared Publisher protocol for YouTube Shorts, TikTok, and Instagram Reels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from clipper.models import ClipRecord, Platform


@dataclass(frozen=True)
class PublishResult:
    platform: Platform
    external_video_id: str
    published_url: str
    privacy_status: str
    dry_run: bool = False


class Publisher(Protocol):
    """Unified interface implemented by every social platform publisher."""

    platform: Platform

    def publish(
        self,
        clip: ClipRecord,
        privacy_status: str | None = None,
        publish_at: str | None = None,
        dry_run: bool = False,
    ) -> PublishResult: ...
