"""Phase-2 publisher interfaces for TikTok Content Posting API and Instagram Graph API."""

from __future__ import annotations

from clipper.models import ClipRecord, Platform
from clipper.publishing.base import PublishResult


class TikTokPublisher:
    """Phase-2 slot for TikTok Content Posting API (Direct Post / Inbox Upload)."""

    platform = Platform.TIKTOK

    def publish(
        self,
        clip: ClipRecord,
        privacy_status: str | None = None,
        publish_at: str | None = None,
        dry_run: bool = False,
    ) -> PublishResult:
        if dry_run:
            return PublishResult(
                platform=Platform.TIKTOK,
                external_video_id=f"dryrun_tiktok_{clip.id}",
                published_url=f"https://www.tiktok.com/@channel/video/dryrun_{clip.id}",
                privacy_status=privacy_status or "private",
                dry_run=True,
            )
        raise NotImplementedError(
            "TikTokPublisher is scheduled for Phase 2 (requires TikTok Content Posting API OAuth app approval)."
        )


class InstagramPublisher:
    """Phase-2 slot for Instagram Graph API Reels publishing."""

    platform = Platform.INSTAGRAM

    def publish(
        self,
        clip: ClipRecord,
        privacy_status: str | None = None,
        publish_at: str | None = None,
        dry_run: bool = False,
    ) -> PublishResult:
        if dry_run:
            return PublishResult(
                platform=Platform.INSTAGRAM,
                external_video_id=f"dryrun_ig_{clip.id}",
                published_url=f"https://www.instagram.com/reel/dryrun_{clip.id}/",
                privacy_status=privacy_status or "public",
                dry_run=True,
            )
        raise NotImplementedError(
            "InstagramPublisher is scheduled for Phase 2 (requires Meta Graph API Business account & public media URL)."
        )
