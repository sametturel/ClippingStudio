"""FastAPI backend for the JSON-backed Multi-Account ClipperStudio Control Panel."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from clipper.analytics import AnalyticsTracker, VideoMetrics
from clipper.config import Settings
from clipper.db import ClipperDB
from clipper.models import Platform
from clipper.studio.models import (
    Account,
    ManagedSource,
    PostStatus,
    RecurringSchedule,
    ScheduledPost,
)
from clipper.studio.router import MultiAccountPublisher
from clipper.studio.scheduler import StudioScheduler
from clipper.studio.store import JsonStudioStore

_UI_HTML_PATH = Path(__file__).parent / "ui.html"


class _OAuthCodePayload(BaseModel):
    code: str


def _mask_secret(value: str) -> str:
    if not value:
        return ""
    if len(value) <= 6:
        return "•" * len(value)
    return f"{value[:3]}{'•' * 6}{value[-3:]}"


def create_studio_app(
    settings: Settings | None = None,
    studio_dir: Path | None = None,
    start_scheduler: bool = True,
) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_dirs()
    store = JsonStudioStore(studio_dir or (cfg.data_dir / "studio"))
    store.bootstrap_defaults(cfg)

    db = ClipperDB(cfg.db_path)
    publisher = MultiAccountPublisher(store=store, base_settings=cfg, db=db)
    scheduler = StudioScheduler(store=store, publisher=publisher, tick_seconds=30.0)
    tracker = AnalyticsTracker(store.studio_dir / "analytics.json")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if start_scheduler:
            scheduler.start()
        try:
            yield
        finally:
            await scheduler.stop()

    app = FastAPI(title="ClipperStudio — Multi-Account Control Panel", lifespan=lifespan)
    # Expose internals for unit testing
    app.state.store = store
    app.state.publisher = publisher
    app.state.scheduler = scheduler

    # ── UI Entry ───────────────────────────────────────────────────────────

    @app.get("/", response_class=HTMLResponse)
    def serve_ui() -> str:
        return _UI_HTML_PATH.read_text(encoding="utf-8")

    # ── Overview & Categories ──────────────────────────────────────────────

    @app.get("/api/overview")
    def get_overview(account_id: str | None = None) -> dict:
        accounts = store.list_accounts()
        posts = store.list_posts(account_id=account_id)
        sources = store.list_sources(account_id=account_id)
        schedules = store.list_schedules(account_id=account_id)
        return {
            "counts": {
                "accounts_total": len(accounts),
                "accounts_active": sum(1 for a in accounts if a.active),
                "sources": len(sources),
                "posts_draft": sum(1 for p in posts if p.status == PostStatus.DRAFT),
                "posts_scheduled": sum(1 for p in posts if p.status == PostStatus.SCHEDULED),
                "posts_published": sum(1 for p in posts if p.status == PostStatus.PUBLISHED),
                "posts_failed": sum(1 for p in posts if p.status == PostStatus.FAILED),
                "schedules_active": sum(1 for s in schedules if s.enabled),
            },
            "categories": store.list_categories(),
            "scheduler": scheduler.status_dict(),
        }

    # ── Accounts CRUD ──────────────────────────────────────────────────────

    @app.get("/api/accounts")
    def list_accounts(
        platform: Platform | None = None,
        category: str | None = None,
        include_secrets: bool = False,
    ) -> list[dict]:
        result: list[dict] = []
        for acc in store.list_accounts(platform=platform, category=category):
            data = acc.model_dump(mode="json")
            data["used_today"] = store.count_published_today(acc.id)
            data["token_connected"] = bool(
                acc.credentials.token_path and Path(acc.credentials.token_path).exists()
            )
            if not include_secrets:
                data["credentials"]["client_secret_masked"] = _mask_secret(
                    acc.credentials.client_secret
                )
                data["credentials"]["api_key_masked"] = _mask_secret(acc.credentials.api_key)
                data["credentials"]["client_secret"] = ""
                data["credentials"]["api_key"] = ""
            result.append(data)
        return result

    @app.get("/api/accounts/{account_id}")
    def get_account(account_id: str) -> dict:
        acc = store.get_account(account_id)
        if not acc:
            raise HTTPException(status_code=404, detail="Account not found")
        data = acc.model_dump(mode="json")
        data["used_today"] = store.count_published_today(acc.id)
        data["token_connected"] = bool(
            acc.credentials.token_path and Path(acc.credentials.token_path).exists()
        )
        data["credentials"]["client_secret_masked"] = _mask_secret(acc.credentials.client_secret)
        data["credentials"]["api_key_masked"] = _mask_secret(acc.credentials.api_key)
        data["credentials"]["client_secret"] = ""
        data["credentials"]["api_key"] = ""
        return data

    @app.post("/api/accounts", status_code=201)
    def create_account(account: Account) -> dict:
        created = store.create_account(account)
        return created.model_dump(mode="json")

    @app.put("/api/accounts/{account_id}")
    def update_account(account_id: str, account: Account) -> dict:
        existing = store.get_account(account_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Account not found")
        # Preserve existing secrets if left blank during edit
        if not account.credentials.client_secret:
            account.credentials.client_secret = existing.credentials.client_secret
        if not account.credentials.api_key:
            account.credentials.api_key = existing.credentials.api_key
        updated = store.update_account(account_id, account)
        assert updated is not None
        return updated.model_dump(mode="json")

    @app.post("/api/accounts/{account_id}/toggle")
    def toggle_account(account_id: str) -> dict:
        existing = store.get_account(account_id)
        if not existing:
            raise HTTPException(status_code=404, detail="Account not found")
        existing.active = not existing.active
        updated = store.update_account(account_id, existing)
        assert updated is not None
        return updated.model_dump(mode="json")

    @app.delete("/api/accounts/{account_id}")
    def delete_account(account_id: str) -> dict:
        if not store.delete_account(account_id):
            raise HTTPException(status_code=404, detail="Account not found")
        return {"deleted": True, "id": account_id}

    @app.get("/api/accounts/{account_id}/oauth-url")
    def get_account_oauth_url(account_id: str) -> dict:
        try:
            url = publisher.start_tiktok_oauth(account_id)
            return {"auth_url": url}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/accounts/{account_id}/oauth-complete")
    def complete_account_oauth(account_id: str, payload: _OAuthCodePayload) -> dict:
        try:
            token_path = publisher.finish_tiktok_oauth(account_id, payload.code)
            return {"connected": True, "token_path": token_path}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/accounts/{account_id}/youtube-oauth")
    def connect_youtube_account(account_id: str) -> dict:
        try:
            token_path = publisher.run_youtube_oauth(account_id)
            return {"connected": True, "token_path": token_path}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/accounts/{account_id}/test")
    def test_account_connection(account_id: str) -> dict:
        import httpx

        from clipper.publishing import TikTokPublisher, YouTubePublisher

        acc = store.get_account(account_id)
        if not acc:
            raise HTTPException(status_code=404, detail="Account not found")
        acc_settings = publisher._settings_for_account(acc)
        try:
            if acc.platform == Platform.TIKTOK:
                tok = TikTokPublisher(acc_settings, db)._get_access_token()
                resp = httpx.get(
                    "https://open.tiktokapis.com/v2/user/info/",
                    params={"fields": "open_id,display_name"},
                    headers={"Authorization": f"Bearer {tok}"},
                    timeout=15.0,
                )
                body = resp.json()
                display_name = (body.get("data") or {}).get("user", {}).get("display_name", "")
                if resp.status_code != 200 or not display_name:
                    raise RuntimeError(f"TikTok API yanıtı: {body}")
                return {"ok": True, "platform": "tiktok", "profile": display_name}
            if acc.platform == Platform.YOUTUBE:
                creds = YouTubePublisher(acc_settings, db)._get_credentials()
                return {
                    "ok": bool(creds and creds.valid),
                    "platform": "youtube",
                    "profile": acc.handle or acc.name,
                }
            return {"ok": False, "platform": acc.platform.value, "profile": "Faz 2"}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── Sources CRUD ───────────────────────────────────────────────────────

    @app.get("/api/sources")
    def list_sources(
        category: str | None = None,
        account_id: str | None = None,
    ) -> list[dict]:
        return [
            s.model_dump(mode="json")
            for s in store.list_sources(category=category, account_id=account_id)
        ]

    @app.post("/api/sources", status_code=201)
    def create_source(source: ManagedSource) -> dict:
        return store.create_source(source).model_dump(mode="json")

    @app.delete("/api/sources/{source_id}")
    def delete_source(source_id: str) -> dict:
        if not store.delete_source(source_id):
            raise HTTPException(status_code=404, detail="Source not found")
        return {"deleted": True, "id": source_id}

    # ── Clip Library (existing rendered MP4s ready to assign to accounts) ──

    @app.get("/api/library")
    def list_library() -> list[dict]:
        items: list[dict] = []
        seen_paths: set[str] = set()
        for clip in db.list_clips():
            if clip.output_path and Path(clip.output_path).exists():
                seen_paths.add(str(Path(clip.output_path).resolve()))
                items.append(
                    {
                        "clip_id": clip.id,
                        "title": clip.title,
                        "description": clip.description,
                        "hashtags": clip.hashtags,
                        "video_path": clip.output_path,
                        "duration_sec": round(clip.end_sec - clip.start_sec, 1),
                        "virality_score": clip.virality_score,
                        "compliance_passed": clip.compliance_passed,
                        "status": clip.status.value,
                    }
                )
        # Also include any standalone MP4s dropped into data/renders/
        if cfg.renders_dir.exists():
            for mp4 in sorted(cfg.renders_dir.glob("*.mp4"), reverse=True):
                resolved = str(mp4.resolve())
                if resolved not in seen_paths:
                    items.append(
                        {
                            "clip_id": None,
                            "title": mp4.stem,
                            "description": "",
                            "hashtags": ["#Shorts", "#keşfet"],
                            "video_path": str(mp4),
                            "duration_sec": 0.0,
                            "virality_score": 0,
                            "compliance_passed": True,
                            "status": "local_file",
                        }
                    )
        return items

    @app.get("/api/media/clip/{clip_id}")
    def serve_clip_media(clip_id: int) -> FileResponse:
        clip = db.get_clip(clip_id)
        if not clip or not clip.output_path or not Path(clip.output_path).exists():
            raise HTTPException(status_code=404, detail="Clip media not found")
        return FileResponse(clip.output_path, media_type="video/mp4")

    @app.get("/api/media/post/{post_id}")
    def serve_post_media(post_id: str) -> FileResponse:
        post = store.get_post(post_id)
        if not post or not post.video_path or not Path(post.video_path).exists():
            raise HTTPException(status_code=404, detail="Post media not found")
        return FileResponse(post.video_path, media_type="video/mp4")

    # ── Posts CRUD & Publish ───────────────────────────────────────────────

    @app.get("/api/posts")
    def list_posts(
        account_id: str | None = None,
        platform: Platform | None = None,
        category: str | None = None,
        status: PostStatus | None = None,
    ) -> list[dict]:
        return [
            p.model_dump(mode="json")
            for p in store.list_posts(
                account_id=account_id,
                platform=platform,
                category=category,
                status=status,
            )
        ]

    @app.post("/api/posts", status_code=201)
    def create_post(post: ScheduledPost) -> dict:
        acc = store.get_account(post.account_id)
        if not acc:
            raise HTTPException(status_code=404, detail="Target account not found")
        post.platform = acc.platform
        if not post.category:
            post.category = acc.category
        if post.scheduled_at and post.status == PostStatus.DRAFT:
            post.status = PostStatus.SCHEDULED
        return store.create_post(post).model_dump(mode="json")

    @app.put("/api/posts/{post_id}")
    def update_post(post_id: str, post: ScheduledPost) -> dict:
        if post.scheduled_at and post.status == PostStatus.DRAFT:
            post.status = PostStatus.SCHEDULED
        updated = store.update_post(post_id, post)
        if not updated:
            raise HTTPException(status_code=404, detail="Post not found")
        return updated.model_dump(mode="json")

    @app.delete("/api/posts/{post_id}")
    def delete_post(post_id: str) -> dict:
        if not store.delete_post(post_id):
            raise HTTPException(status_code=404, detail="Post not found")
        return {"deleted": True, "id": post_id}

    @app.post("/api/posts/{post_id}/publish-now")
    def publish_post_now(post_id: str, dry_run: bool = False) -> dict:
        try:
            updated = publisher.publish_post(post_id, dry_run=dry_run)
            return updated.model_dump(mode="json")
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ── Recurring Schedules CRUD & Scheduler Controls ──────────────────────

    @app.get("/api/schedules")
    def list_schedules(account_id: str | None = None) -> list[dict]:
        return [s.model_dump(mode="json") for s in store.list_schedules(account_id=account_id)]

    @app.post("/api/schedules", status_code=201)
    def create_schedule(schedule: RecurringSchedule) -> dict:
        if not store.get_account(schedule.account_id):
            raise HTTPException(status_code=404, detail="Account not found")
        return store.create_schedule(schedule).model_dump(mode="json")

    @app.put("/api/schedules/{schedule_id}")
    def update_schedule(schedule_id: str, schedule: RecurringSchedule) -> dict:
        updated = store.update_schedule(schedule_id, schedule)
        if not updated:
            raise HTTPException(status_code=404, detail="Schedule not found")
        return updated.model_dump(mode="json")

    @app.delete("/api/schedules/{schedule_id}")
    def delete_schedule(schedule_id: str) -> dict:
        if not store.delete_schedule(schedule_id):
            raise HTTPException(status_code=404, detail="Schedule not found")
        return {"deleted": True, "id": schedule_id}

    @app.post("/api/scheduler/toggle")
    def toggle_scheduler() -> dict:
        scheduler.enabled = not scheduler.enabled
        return scheduler.status_dict()

    @app.post("/api/scheduler/run-now")
    def run_scheduler_now(dry_run: bool = False) -> dict:
        result = scheduler.run_once(dry_run=dry_run)
        return {"result": result, "scheduler": scheduler.status_dict()}

    # ── Closed-Loop Analytics & Clip Sync ──────────────────────────────────

    @app.get("/api/analytics")
    def list_analytics(platform: str | None = None, account_id: str | None = None) -> dict:
        metrics = tracker.list_metrics(platform=platform, account_id=account_id)
        return {
            "metrics": [m.model_dump(mode="json") for m in metrics],
            "insights": tracker.build_insights_prompt(),
        }

    @app.post("/api/analytics/refresh")
    def refresh_analytics() -> dict:
        summary = tracker.refresh_from_studio(store=store, publisher=publisher)
        return {
            "summary": summary,
            "insights": tracker.build_insights_prompt(),
        }

    @app.post("/api/analytics/record", status_code=201)
    def record_analytics(metric: VideoMetrics) -> dict:
        saved = tracker.upsert(metric)
        return saved.model_dump(mode="json")

    @app.post("/api/studio/sync-clips")
    def sync_clips_to_studio(account_id: str | None = None) -> dict:
        """Import ready rendered clips from SQLite queue into Studio drafts for an account."""
        accounts = store.list_accounts()
        target_acc = (
            store.get_account(account_id)
            if account_id
            else (accounts[0] if accounts else None)
        )
        if not target_acc:
            raise HTTPException(status_code=404, detail="No target account available for sync")

        existing_clip_ids = {
            (p.account_id, p.clip_id) for p in store.list_posts() if p.clip_id is not None
        }
        added = 0
        for clip in db.list_clips():
            if not clip.output_path or not Path(clip.output_path).exists():
                continue
            if clip.status.value in ("failed", "rejected"):
                continue
            if (target_acc.id, clip.id) in existing_clip_ids:
                continue
            store.create_post(
                ScheduledPost(
                    account_id=target_acc.id,
                    platform=target_acc.platform,
                    category=target_acc.category,
                    clip_id=clip.id,
                    video_path=clip.output_path,
                    title=clip.title,
                    description=clip.description,
                    hashtags=clip.hashtags,
                    status=PostStatus.DRAFT,
                )
            )
            added += 1
        return {"synced": added, "account_id": target_acc.id}

    return app
