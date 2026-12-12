"""Closed-loop video performance tracker & winning-pattern prompt builder (JSON-backed)."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import httpx
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from clipper.studio.router import MultiAccountPublisher
    from clipper.studio.store import JsonStudioStore

logger = logging.getLogger(__name__)


class VideoMetrics(BaseModel):
    """Observed social performance metrics for one published video."""

    external_id: str
    platform: str
    account_id: str = ""
    post_id: str = ""
    clip_id: int | None = None
    title: str
    duration_sec: float = 0.0
    published_at: str = ""
    views: int = 0
    likes: int = 0
    comments: int = 0
    shares: int = 0
    avg_retention_pct: float = 0.0
    fetched_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def engagement_score(self) -> float:
        """Weighted engagement score favoring high-intent comments & shares alongside views."""
        if self.views <= 0:
            return float(self.likes + self.comments * 3 + self.shares * 5)
        rate = (self.likes + self.comments * 3 + self.shares * 5) / self.views
        return round(self.views * (1.0 + rate * 4.0), 2)


class AnalyticsTracker:
    """Persists per-video metrics to JSON and distills winning patterns into LLM prompt hints."""

    def __init__(self, analytics_path: Path) -> None:
        self.analytics_path = Path(analytics_path)
        self.analytics_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _read_all(self) -> list[VideoMetrics]:
        with self._lock:
            if not self.analytics_path.exists():
                return []
            raw = json.loads(self.analytics_path.read_text(encoding="utf-8") or "[]")
            return [VideoMetrics.model_validate(item) for item in raw]

    def _write_all(self, items: list[VideoMetrics]) -> None:
        with self._lock:
            self.analytics_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.analytics_path.with_suffix(".json.tmp")
            payload = [item.model_dump(mode="json") for item in items]
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.analytics_path)

    def list_metrics(
        self,
        platform: str | None = None,
        account_id: str | None = None,
    ) -> list[VideoMetrics]:
        items = self._read_all()
        if platform:
            items = [m for m in items if m.platform == platform]
        if account_id:
            items = [m for m in items if m.account_id == account_id]
        items.sort(key=lambda m: m.engagement_score, reverse=True)
        return items

    def upsert(self, metric: VideoMetrics) -> VideoMetrics:
        with self._lock:
            items = self._read_all()
            metric.fetched_at = datetime.now(UTC).isoformat()
            for idx, existing in enumerate(items):
                if (
                    existing.platform == metric.platform
                    and existing.external_id == metric.external_id
                ):
                    items[idx] = metric
                    self._write_all(items)
                    return metric
            items.append(metric)
            self._write_all(items)
            return metric

    def refresh_from_studio(
        self,
        store: JsonStudioStore,
        publisher: MultiAccountPublisher,
    ) -> dict[str, int]:
        """Pull live statistics for published YouTube & TikTok Studio posts where API scopes allow."""
        updated = 0
        errors = 0

        # Group published posts by account_id
        by_account: dict[str, list] = {}
        for post in store.list_posts():
            if post.external_id and post.published_at:
                by_account.setdefault(post.account_id, []).append(post)

        for account_id, posts in by_account.items():
            account = store.get_account(account_id)
            if not account:
                continue

            if account.platform.value == "youtube":
                cnt, err = self._refresh_youtube_account(account, posts, publisher)
                updated += cnt
                errors += err
            elif account.platform.value == "tiktok":
                cnt, err = self._refresh_tiktok_account(account, posts, publisher)
                updated += cnt
                errors += err

        return {"updated": updated, "errors": errors}

    def _refresh_youtube_account(
        self,
        account,
        posts: list,
        publisher: MultiAccountPublisher,
    ) -> tuple[int, int]:
        from googleapiclient.discovery import build

        from clipper.publishing import YouTubePublisher

        yt_ids = [
            p.external_id for p in posts if p.external_id and not p.external_id.startswith("dryrun_")
        ]
        if not yt_ids:
            return 0, 0

        try:
            acc_settings = publisher._settings_for_account(account)
            creds = YouTubePublisher(acc_settings, publisher.db)._get_credentials()
            youtube = build("youtube", "v3", credentials=creds)
        except Exception as exc:
            logger.warning("YouTube metrics auth skipped for %s: %s", account.id, exc)
            return 0, 1

        by_ext = {p.external_id: p for p in posts}
        updated = 0
        errors = 0
        for i in range(0, len(yt_ids), 50):
            batch = yt_ids[i : i + 50]
            try:
                resp = youtube.videos().list(part="statistics", id=",".join(batch)).execute()
                for item in resp.get("items", []):
                    vid = str(item.get("id") or "")
                    stats = item.get("statistics") or {}
                    post = by_ext.get(vid)
                    if not post:
                        continue
                    self.upsert(
                        VideoMetrics(
                            external_id=vid,
                            platform="youtube",
                            account_id=account.id,
                            post_id=post.id,
                            clip_id=post.clip_id,
                            title=post.title,
                            published_at=post.published_at or "",
                            views=int(stats.get("viewCount") or 0),
                            likes=int(stats.get("likeCount") or 0),
                            comments=int(stats.get("commentCount") or 0),
                        )
                    )
                    updated += 1
            except Exception as exc:
                logger.warning("YouTube videos.list failed for %s: %s", account.id, exc)
                errors += 1
        return updated, errors

    def _refresh_tiktok_account(
        self,
        account,
        posts: list,
        publisher: MultiAccountPublisher,
    ) -> tuple[int, int]:
        from clipper.publishing import TikTokPublisher

        # Inbox drafts return v_inbox_file~... rather than public video_ids; only query real video IDs
        video_ids = [
            p.external_id
            for p in posts
            if p.external_id
            and not p.external_id.startswith("v_inbox_")
            and not p.external_id.startswith("dryrun_")
        ]
        if not video_ids:
            return 0, 0

        try:
            acc_settings = publisher._settings_for_account(account)
            token = TikTokPublisher(acc_settings, publisher.db)._get_access_token()
        except Exception:
            return 0, 1

        by_ext = {p.external_id: p for p in posts}
        updated = 0
        for i in range(0, len(video_ids), 20):
            batch = video_ids[i : i + 20]
            try:
                with httpx.Client(timeout=15.0) as client:
                    resp = client.post(
                        "https://open.tiktokapis.com/v2/video/query/",
                        params={"fields": "id,title,like_count,comment_count,share_count,view_count"},
                        headers={
                            "Authorization": f"Bearer {token}",
                            "Content-Type": "application/json",
                        },
                        json={"filters": {"video_ids": batch}},
                    )
                if resp.status_code != 200:
                    continue
                for v in (resp.json().get("data") or {}).get("videos", []):
                    vid = str(v.get("id") or "")
                    post = by_ext.get(vid)
                    if not post:
                        continue
                    self.upsert(
                        VideoMetrics(
                            external_id=vid,
                            platform="tiktok",
                            account_id=account.id,
                            post_id=post.id,
                            clip_id=post.clip_id,
                            title=post.title,
                            published_at=post.published_at or "",
                            views=int(v.get("view_count") or 0),
                            likes=int(v.get("like_count") or 0),
                            comments=int(v.get("comment_count") or 0),
                            shares=int(v.get("share_count") or 0),
                        )
                    )
                    updated += 1
            except Exception:
                continue
        return updated, 0

    def build_insights_prompt(self, top_n: int = 5) -> str:
        """Distill top-performing past clips into concrete pattern guidance for LLM prompts."""
        metrics = [m for m in self.list_metrics() if m.views > 0]
        if not metrics:
            return ""

        top = metrics[:top_n]
        lines = [
            f"- \"{m.title}\" ({m.platform}: {m.views} views, {m.likes} likes, {m.comments} comments)"
            for m in top
        ]
        avg_views = round(sum(m.views for m in metrics) / len(metrics))
        return (
            f"Channel benchmark avg: {avg_views} views across {len(metrics)} tracked videos.\n"
            f"Top performers to emulate (hook curiosity + punchy framing):\n" + "\n".join(lines)
        )
