"""Idempotent SQLite state store for campaigns, sources, clips, and publications."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from clipper.models import (
    Campaign,
    ClipRecord,
    ClipStatus,
    Platform,
    PublicationRecord,
    SourceStatus,
    SourceVideo,
)

SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS campaigns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    external_id TEXT NOT NULL,
    provider TEXT NOT NULL,
    title TEXT NOT NULL,
    brand TEXT NOT NULL DEFAULT 'Unknown',
    cpm_usd REAL NOT NULL DEFAULT 0.0,
    total_budget_usd REAL NOT NULL DEFAULT 0.0,
    remaining_budget_usd REAL NOT NULL DEFAULT 0.0,
    platforms_json TEXT NOT NULL DEFAULT '["youtube"]',
    min_duration_sec INTEGER NOT NULL DEFAULT 20,
    max_duration_sec INTEGER NOT NULL DEFAULT 58,
    required_hashtags_json TEXT NOT NULL DEFAULT '["#Shorts"]',
    forbidden_terms_json TEXT NOT NULL DEFAULT '[]',
    brief TEXT NOT NULL DEFAULT '',
    allowed_sources_json TEXT NOT NULL DEFAULT '[]',
    campaign_url TEXT NOT NULL DEFAULT '',
    opportunity_score REAL NOT NULL DEFAULT 0.0,
    active INTEGER NOT NULL DEFAULT 1,
    discovered_at TEXT NOT NULL,
    UNIQUE(provider, external_id)
);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    url TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    duration_sec REAL NOT NULL DEFAULT 0.0,
    local_video_path TEXT NOT NULL DEFAULT '',
    local_audio_path TEXT NOT NULL DEFAULT '',
    transcript_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'pending',
    created_at TEXT NOT NULL,
    UNIQUE(campaign_id, url)
);

CREATE TABLE IF NOT EXISTS clips (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    campaign_id INTEGER NOT NULL REFERENCES campaigns(id) ON DELETE CASCADE,
    source_id INTEGER NOT NULL REFERENCES sources(id) ON DELETE CASCADE,
    start_sec REAL NOT NULL,
    end_sec REAL NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    hashtags_json TEXT NOT NULL DEFAULT '[]',
    hook_reason TEXT NOT NULL DEFAULT '',
    virality_score INTEGER NOT NULL DEFAULT 0,
    compliance_passed INTEGER NOT NULL DEFAULT 1,
    compliance_notes TEXT NOT NULL DEFAULT '',
    output_path TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'candidate',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS publications (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_id INTEGER NOT NULL REFERENCES clips(id) ON DELETE CASCADE,
    platform TEXT NOT NULL,
    external_video_id TEXT NOT NULL DEFAULT '',
    published_url TEXT NOT NULL DEFAULT '',
    privacy_status TEXT NOT NULL DEFAULT 'unlisted',
    status TEXT NOT NULL DEFAULT 'published',
    error_message TEXT NOT NULL DEFAULT '',
    published_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_clips_status ON clips(status);
CREATE INDEX IF NOT EXISTS idx_publications_platform_date ON publications(platform, published_at);
"""


def _iso_now() -> str:
    return datetime.now(UTC).isoformat()


class ClipperDB:
    """Thin, deterministic SQLite persistence layer."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    # ── Campaigns ──────────────────────────────────────────────────────────

    def upsert_campaign(self, campaign: Campaign) -> Campaign:
        now = campaign.discovered_at.isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO campaigns (
                    external_id, provider, title, brand, cpm_usd, total_budget_usd,
                    remaining_budget_usd, platforms_json, min_duration_sec, max_duration_sec,
                    required_hashtags_json, forbidden_terms_json, brief, allowed_sources_json,
                    campaign_url, opportunity_score, active, discovered_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(provider, external_id) DO UPDATE SET
                    title = excluded.title,
                    brand = excluded.brand,
                    cpm_usd = excluded.cpm_usd,
                    total_budget_usd = excluded.total_budget_usd,
                    remaining_budget_usd = excluded.remaining_budget_usd,
                    platforms_json = excluded.platforms_json,
                    min_duration_sec = excluded.min_duration_sec,
                    max_duration_sec = excluded.max_duration_sec,
                    required_hashtags_json = excluded.required_hashtags_json,
                    forbidden_terms_json = excluded.forbidden_terms_json,
                    brief = excluded.brief,
                    allowed_sources_json = excluded.allowed_sources_json,
                    campaign_url = excluded.campaign_url,
                    opportunity_score = excluded.opportunity_score,
                    active = excluded.active
                """,
                (
                    campaign.external_id,
                    campaign.provider,
                    campaign.title,
                    campaign.brand,
                    campaign.cpm_usd,
                    campaign.total_budget_usd,
                    campaign.remaining_budget_usd,
                    json.dumps([p.value for p in campaign.platforms]),
                    campaign.min_duration_sec,
                    campaign.max_duration_sec,
                    json.dumps(campaign.required_hashtags),
                    json.dumps(campaign.forbidden_terms),
                    campaign.brief,
                    json.dumps(campaign.allowed_sources),
                    campaign.campaign_url,
                    campaign.opportunity_score,
                    int(campaign.active),
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM campaigns WHERE provider = ? AND external_id = ?",
                (campaign.provider, campaign.external_id),
            ).fetchone()
        return self._row_to_campaign(row)

    def get_campaign(self, campaign_id: int) -> Campaign | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM campaigns WHERE id = ?", (campaign_id,)).fetchone()
        return self._row_to_campaign(row) if row else None

    def list_campaigns(self, active_only: bool = True) -> list[Campaign]:
        query = "SELECT * FROM campaigns"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY opportunity_score DESC, id DESC"
        with self._connect() as conn:
            rows = conn.execute(query).fetchall()
        return [self._row_to_campaign(r) for r in rows]

    @staticmethod
    def _row_to_campaign(row: sqlite3.Row) -> Campaign:
        return Campaign(
            id=row["id"],
            external_id=row["external_id"],
            provider=row["provider"],
            title=row["title"],
            brand=row["brand"],
            cpm_usd=row["cpm_usd"],
            total_budget_usd=row["total_budget_usd"],
            remaining_budget_usd=row["remaining_budget_usd"],
            platforms=[Platform(p) for p in json.loads(row["platforms_json"])],
            min_duration_sec=row["min_duration_sec"],
            max_duration_sec=row["max_duration_sec"],
            required_hashtags=json.loads(row["required_hashtags_json"]),
            forbidden_terms=json.loads(row["forbidden_terms_json"]),
            brief=row["brief"],
            allowed_sources=json.loads(row["allowed_sources_json"]),
            campaign_url=row["campaign_url"],
            opportunity_score=row["opportunity_score"],
            active=bool(row["active"]),
            discovered_at=datetime.fromisoformat(row["discovered_at"]),
        )

    # ── Sources ────────────────────────────────────────────────────────────

    def upsert_source(self, source: SourceVideo) -> SourceVideo:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO sources (
                    campaign_id, url, title, duration_sec, local_video_path,
                    local_audio_path, transcript_path, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(campaign_id, url) DO UPDATE SET
                    title = CASE WHEN excluded.title != '' THEN excluded.title ELSE sources.title END,
                    duration_sec = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE sources.duration_sec END,
                    local_video_path = CASE WHEN excluded.local_video_path != '' THEN excluded.local_video_path ELSE sources.local_video_path END,
                    local_audio_path = CASE WHEN excluded.local_audio_path != '' THEN excluded.local_audio_path ELSE sources.local_audio_path END,
                    transcript_path = CASE WHEN excluded.transcript_path != '' THEN excluded.transcript_path ELSE sources.transcript_path END,
                    status = excluded.status
                """,
                (
                    source.campaign_id,
                    source.url,
                    source.title,
                    source.duration_sec,
                    source.local_video_path,
                    source.local_audio_path,
                    source.transcript_path,
                    source.status.value,
                    source.created_at.isoformat(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM sources WHERE campaign_id = ? AND url = ?",
                (source.campaign_id, source.url),
            ).fetchone()
        return self._row_to_source(row)

    def get_source(self, source_id: int) -> SourceVideo | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM sources WHERE id = ?", (source_id,)).fetchone()
        return self._row_to_source(row) if row else None

    def list_sources(self, campaign_id: int | None = None) -> list[SourceVideo]:
        with self._connect() as conn:
            if campaign_id is not None:
                rows = conn.execute(
                    "SELECT * FROM sources WHERE campaign_id = ? ORDER BY id DESC", (campaign_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM sources ORDER BY id DESC").fetchall()
        return [self._row_to_source(r) for r in rows]

    @staticmethod
    def _row_to_source(row: sqlite3.Row) -> SourceVideo:
        return SourceVideo(
            id=row["id"],
            campaign_id=row["campaign_id"],
            url=row["url"],
            title=row["title"],
            duration_sec=row["duration_sec"],
            local_video_path=row["local_video_path"],
            local_audio_path=row["local_audio_path"],
            transcript_path=row["transcript_path"],
            status=SourceStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )

    # ── Clips ──────────────────────────────────────────────────────────────

    def create_clip(self, clip: ClipRecord) -> ClipRecord:
        now = _iso_now()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO clips (
                    campaign_id, source_id, start_sec, end_sec, title, description,
                    hashtags_json, hook_reason, virality_score, compliance_passed,
                    compliance_notes, output_path, status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clip.campaign_id,
                    clip.source_id,
                    clip.start_sec,
                    clip.end_sec,
                    clip.title,
                    clip.description,
                    json.dumps(clip.hashtags),
                    clip.hook_reason,
                    clip.virality_score,
                    int(clip.compliance_passed),
                    clip.compliance_notes,
                    clip.output_path,
                    clip.status.value,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM clips WHERE id = ?", (cursor.lastrowid,)).fetchone()
        return self._row_to_clip(row)

    def update_clip_status(
        self, clip_id: int, status: ClipStatus, output_path: str | None = None
    ) -> ClipRecord | None:
        now = _iso_now()
        with self._connect() as conn:
            if output_path is not None:
                conn.execute(
                    "UPDATE clips SET status = ?, output_path = ?, updated_at = ? WHERE id = ?",
                    (status.value, output_path, now, clip_id),
                )
            else:
                conn.execute(
                    "UPDATE clips SET status = ?, updated_at = ? WHERE id = ?",
                    (status.value, now, clip_id),
                )
            row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        return self._row_to_clip(row) if row else None

    def get_clip(self, clip_id: int) -> ClipRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM clips WHERE id = ?", (clip_id,)).fetchone()
        return self._row_to_clip(row) if row else None

    def list_clips(
        self,
        status: ClipStatus | None = None,
        campaign_id: int | None = None,
    ) -> list[ClipRecord]:
        clauses: list[str] = []
        params: list[object] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status.value)
        if campaign_id is not None:
            clauses.append("campaign_id = ?")
            params.append(campaign_id)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM clips{where} ORDER BY virality_score DESC, id DESC", params
            ).fetchall()
        return [self._row_to_clip(r) for r in rows]

    @staticmethod
    def _row_to_clip(row: sqlite3.Row) -> ClipRecord:
        return ClipRecord(
            id=row["id"],
            campaign_id=row["campaign_id"],
            source_id=row["source_id"],
            start_sec=row["start_sec"],
            end_sec=row["end_sec"],
            title=row["title"],
            description=row["description"],
            hashtags=json.loads(row["hashtags_json"]),
            hook_reason=row["hook_reason"],
            virality_score=row["virality_score"],
            compliance_passed=bool(row["compliance_passed"]),
            compliance_notes=row["compliance_notes"],
            output_path=row["output_path"],
            status=ClipStatus(row["status"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    # ── Publications & Metrics ─────────────────────────────────────────────

    def record_publication(self, pub: PublicationRecord) -> PublicationRecord:
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO publications (
                    clip_id, platform, external_video_id, published_url,
                    privacy_status, status, error_message, published_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    pub.clip_id,
                    pub.platform.value,
                    pub.external_video_id,
                    pub.published_url,
                    pub.privacy_status,
                    pub.status,
                    pub.error_message,
                    pub.published_at.isoformat(),
                ),
            )
            row = conn.execute(
                "SELECT * FROM publications WHERE id = ?", (cursor.lastrowid,)
            ).fetchone()
        return self._row_to_publication(row)

    def count_publications_today(self, platform: Platform) -> int:
        today_prefix = datetime.now(UTC).strftime("%Y-%m-%d")
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT COUNT(*) AS cnt FROM publications
                WHERE platform = ? AND status = 'published' AND published_at LIKE ?
                """,
                (platform.value, f"{today_prefix}%"),
            ).fetchone()
        return int(row["cnt"]) if row else 0

    def list_publications(self, clip_id: int | None = None) -> list[PublicationRecord]:
        with self._connect() as conn:
            if clip_id is not None:
                rows = conn.execute(
                    "SELECT * FROM publications WHERE clip_id = ? ORDER BY id DESC", (clip_id,)
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM publications ORDER BY id DESC").fetchall()
        return [self._row_to_publication(r) for r in rows]

    @staticmethod
    def _row_to_publication(row: sqlite3.Row) -> PublicationRecord:
        return PublicationRecord(
            id=row["id"],
            clip_id=row["clip_id"],
            platform=Platform(row["platform"]),
            external_video_id=row["external_video_id"],
            published_url=row["published_url"],
            privacy_status=row["privacy_status"],
            status=row["status"],
            error_message=row["error_message"],
            published_at=datetime.fromisoformat(row["published_at"]),
        )

    def get_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            campaigns = conn.execute("SELECT COUNT(*) FROM campaigns WHERE active = 1").fetchone()[0]
            sources = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            clips_total = conn.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
            clips_pending = conn.execute(
                "SELECT COUNT(*) FROM clips WHERE status = 'pending_review'"
            ).fetchone()[0]
            clips_approved = conn.execute(
                "SELECT COUNT(*) FROM clips WHERE status = 'approved'"
            ).fetchone()[0]
            clips_published = conn.execute(
                "SELECT COUNT(*) FROM clips WHERE status = 'published'"
            ).fetchone()[0]
        return {
            "active_campaigns": int(campaigns),
            "sources": int(sources),
            "clips_total": int(clips_total),
            "clips_pending_review": int(clips_pending),
            "clips_approved": int(clips_approved),
            "clips_published": int(clips_published),
        }
