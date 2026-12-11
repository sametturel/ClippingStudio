"""Pydantic v2 data contracts for the JSON-backed Multi-Account ClipperStudio."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from clipper.models import Platform


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def _utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


class PostStatus(StrEnum):
    DRAFT = "draft"
    SCHEDULED = "scheduled"
    PUBLISHING = "publishing"
    PUBLISHED = "published"
    FAILED = "failed"


class AccountCredentials(BaseModel):
    """Per-account API keys, secrets, OAuth paths, and platform-specific publishing config."""

    client_key: str = ""
    client_secret: str = ""
    public_key: str = ""
    api_key: str = ""
    redirect_uri: str = "https://sametturel.github.io/ClippingStudio/callback.html"
    token_path: str = ""
    client_secrets_path: str = ""
    scopes: str = "user.info.basic,video.upload"
    mode: str = "inbox"  # TikTok: "inbox" | "direct"
    privacy: str = "private"  # YouTube: "public" | "unlisted" | "private"


class Account(BaseModel):
    """A managed TikTok, YouTube, or Instagram account assigned to a content category."""

    id: str = Field(default_factory=lambda: _new_id("acc"))
    name: str
    handle: str = ""
    platform: Platform = Platform.TIKTOK
    category: str = "gaming"
    language: str = "tr"
    content_style: str = "auto"  # auto | action_gaming | educational_talk | music_edit
    daily_limit: int = Field(ge=1, le=100, default=4)
    active: bool = True
    notes: str = ""
    credentials: AccountCredentials = Field(default_factory=AccountCredentials)
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class ManagedSource(BaseModel):
    """A licensed video source or campaign feed routed to specific categories/accounts."""

    id: str = Field(default_factory=lambda: _new_id("src"))
    title: str
    url: str
    category: str = "gaming"
    account_ids: list[str] = Field(default_factory=list)
    campaign_url: str = ""
    notes: str = ""
    status: str = "ready"  # ready | processed | archived
    created_at: str = Field(default_factory=_utc_now_iso)


class ScheduledPost(BaseModel):
    """A clip/video post assigned to an account, optionally scheduled for automatic publishing."""

    id: str = Field(default_factory=lambda: _new_id("post"))
    account_id: str
    platform: Platform = Platform.TIKTOK
    category: str = "gaming"
    clip_id: int | None = None
    video_path: str = ""
    title: str
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    scheduled_at: str | None = None  # ISO-8601 local or UTC datetime string
    status: PostStatus = PostStatus.DRAFT
    published_url: str = ""
    external_id: str = ""
    error: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)
    published_at: str | None = None


class RecurringSchedule(BaseModel):
    """Periodic auto-publish rule for an account (e.g. daily at 13:00 and 19:00)."""

    id: str = Field(default_factory=lambda: _new_id("sch"))
    account_id: str
    name: str = "Günlük Otomatik Akış"
    days_of_week: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])  # 0=Mon..6=Sun
    times_hhmm: list[str] = Field(default_factory=lambda: ["13:00", "19:00"])
    enabled: bool = True
    auto_pick_drafts: bool = True
    last_triggered_slot: str = ""  # e.g. "2026-12-11 13:00"
    created_at: str = Field(default_factory=_utc_now_iso)
