"""Domain models and shared data contracts for the AI Clipping Agent."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class Platform(StrEnum):
    YOUTUBE = "youtube"
    TIKTOK = "tiktok"
    INSTAGRAM = "instagram"


class ClipStatus(StrEnum):
    CANDIDATE = "candidate"
    RENDERED = "rendered"
    PENDING_REVIEW = "pending_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    PUBLISHED = "published"
    FAILED = "failed"


class SourceStatus(StrEnum):
    PENDING = "pending"
    DOWNLOADED = "downloaded"
    TRANSCRIBED = "transcribed"
    PROCESSED = "processed"
    FAILED = "failed"


class Campaign(BaseModel):
    """An active clipping campaign with budget, CPM, and compliance brief."""

    id: int | None = None
    external_id: str
    provider: str = "manual"
    title: str
    brand: str = "Unknown"
    cpm_usd: float = Field(ge=0.0, default=1.0)
    total_budget_usd: float = Field(ge=0.0, default=0.0)
    remaining_budget_usd: float = Field(ge=0.0, default=0.0)
    platforms: list[Platform] = Field(default_factory=lambda: [Platform.YOUTUBE])
    min_duration_sec: int = Field(ge=5, le=180, default=20)
    max_duration_sec: int = Field(ge=10, le=180, default=58)
    required_hashtags: list[str] = Field(default_factory=lambda: ["#Shorts"])
    forbidden_terms: list[str] = Field(default_factory=list)
    brief: str = ""
    allowed_sources: list[str] = Field(default_factory=list)
    campaign_url: str = ""
    opportunity_score: float = Field(ge=0.0, le=100.0, default=0.0)
    active: bool = True
    discovered_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("required_hashtags", mode="before")
    @classmethod
    def _normalize_hashtags(cls, value: list[str] | None) -> list[str]:
        if not value:
            return []
        normalized: list[str] = []
        for tag in value:
            cleaned = tag.strip()
            if not cleaned:
                continue
            normalized.append(cleaned if cleaned.startswith("#") else f"#{cleaned}")
        return normalized


class SourceVideo(BaseModel):
    """A licensed long-form source video linked to a campaign."""

    id: int | None = None
    campaign_id: int
    url: str
    title: str = ""
    duration_sec: float = 0.0
    local_video_path: str = ""
    local_audio_path: str = ""
    transcript_path: str = ""
    status: SourceStatus = SourceStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class WordTimestamp(BaseModel):
    """Single word with precise start/end seconds."""

    word: str
    start: float = Field(ge=0.0)
    end: float = Field(ge=0.0)


class Transcript(BaseModel):
    """Word-level transcript of a source video."""

    language: str = "en"
    duration_sec: float = 0.0
    text: str = ""
    words: list[WordTimestamp] = Field(default_factory=list)


class ClipCandidate(BaseModel):
    """AI-selected viral segment candidate before rendering."""

    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    title: str = Field(min_length=3, max_length=100)
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    hook_reason: str = ""
    virality_score: int = Field(ge=0, le=100, default=70)
    compliance_passed: bool = True
    compliance_notes: str = ""

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)


class ClipRecord(BaseModel):
    """Persisted clip tracked across rendering, review, and publishing."""

    id: int | None = None
    campaign_id: int
    source_id: int
    start_sec: float
    end_sec: float
    title: str
    description: str = ""
    hashtags: list[str] = Field(default_factory=list)
    hook_reason: str = ""
    virality_score: int = 0
    compliance_passed: bool = True
    compliance_notes: str = ""
    output_path: str = ""
    status: ClipStatus = ClipStatus.CANDIDATE
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PublicationRecord(BaseModel):
    """Record of a clip published to a target social platform."""

    id: int | None = None
    clip_id: int
    platform: Platform
    external_video_id: str = ""
    published_url: str = ""
    privacy_status: str = "unlisted"
    status: str = "published"
    error_message: str = ""
    published_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
