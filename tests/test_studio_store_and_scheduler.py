"""Tests for JSON-backed Multi-Account Studio Store, Scheduler, and FastAPI Control Panel."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from clipper.config import Settings
from clipper.models import Platform
from clipper.studio.app import create_studio_app
from clipper.studio.models import (
    Account,
    AccountCredentials,
    ManagedSource,
    PostStatus,
    RecurringSchedule,
    ScheduledPost,
)
from clipper.studio.scheduler import StudioScheduler
from clipper.studio.store import JsonStudioStore


def test_json_store_crud_and_filtering(tmp_path: Path) -> None:
    store = JsonStudioStore(tmp_path / "studio")

    acc1 = store.create_account(
        Account(
            name="TikTok GTA 6 TR",
            handle="@gta6tr",
            platform=Platform.TIKTOK,
            category="gaming",
            credentials=AccountCredentials(
                client_key="key_gaming",
                client_secret="secret_gaming_123",
                public_key="pub_123",
            ),
        )
    )
    acc2 = store.create_account(
        Account(
            name="TikTok Business TR",
            handle="@biztr",
            platform=Platform.TIKTOK,
            category="business",
            credentials=AccountCredentials(client_key="key_biz", client_secret="secret_biz"),
        )
    )

    assert len(store.list_accounts()) == 2
    assert len(store.list_accounts(platform=Platform.TIKTOK, category="gaming")) == 1
    assert len(store.list_accounts(category="business")) == 1
    assert (tmp_path / "studio" / "accounts.json").exists()

    # Update account
    acc1.name = "TikTok GTA 6 Pro"
    updated = store.update_account(acc1.id, acc1)
    assert updated is not None and updated.name == "TikTok GTA 6 Pro"

    # Sources CRUD
    src = store.create_source(
        ManagedSource(
            title="Foltyn GTA 6",
            url="https://youtube.com/watch?v=test123",
            category="gaming",
            account_ids=[acc1.id],
        )
    )
    assert len(store.list_sources(category="gaming", account_id=acc1.id)) == 1
    assert store.delete_source(src.id) is True

    # Delete second account
    assert store.delete_account(acc2.id) is True
    assert len(store.list_accounts()) == 1


def test_scheduler_executes_due_posts_and_recurring_slots(tmp_path: Path) -> None:
    store = JsonStudioStore(tmp_path / "studio")
    acc = store.create_account(
        Account(name="TikTok Gaming", platform=Platform.TIKTOK, category="gaming", daily_limit=5)
    )

    dummy_video = tmp_path / "clip.mp4"
    dummy_video.write_bytes(b"\x00" * 1024)

    due_post = store.create_post(
        ScheduledPost(
            account_id=acc.id,
            platform=Platform.TIKTOK,
            category="gaming",
            video_path=str(dummy_video),
            title="Due Post",
            scheduled_at="2026-12-11T12:00:00",
            status=PostStatus.SCHEDULED,
        )
    )
    future_post = store.create_post(
        ScheduledPost(
            account_id=acc.id,
            platform=Platform.TIKTOK,
            category="gaming",
            video_path=str(dummy_video),
            title="Future Post",
            scheduled_at="2026-12-12T18:00:00",
            status=PostStatus.SCHEDULED,
        )
    )
    draft_post = store.create_post(
        ScheduledPost(
            account_id=acc.id,
            platform=Platform.TIKTOK,
            category="gaming",
            video_path=str(dummy_video),
            title="Queued Draft for 13:00",
            status=PostStatus.DRAFT,
        )
    )
    store.create_schedule(
        RecurringSchedule(
            account_id=acc.id,
            name="Daily 13:00",
            days_of_week=[0, 1, 2, 3, 4, 5, 6],
            times_hhmm=["13:00"],
            enabled=True,
            auto_pick_drafts=True,
        )
    )

    published_ids: list[str] = []

    class _MockPublisher:
        def publish_post(self, post_id: str, dry_run: bool = False) -> ScheduledPost:
            p = store.get_post(post_id)
            assert p is not None
            p.status = PostStatus.PUBLISHED
            p.published_at = "2026-12-11T13:00:00"
            store.update_post(p.id, p)
            published_ids.append(post_id)
            return p

    scheduler = StudioScheduler(store=store, publisher=_MockPublisher())
    now = datetime(2026, 12, 11, 13, 0, 0)
    res1 = scheduler.run_once(now=now)
    assert res1 == {"published": 2, "failed": 0}
    assert set(published_ids) == {due_post.id, draft_post.id}
    assert store.get_post(future_post.id).status == PostStatus.SCHEDULED

    # Running again in the same minute must NOT double-trigger the recurring slot
    res2 = scheduler.run_once(now=now)
    assert res2 == {"published": 0, "failed": 0}


def test_studio_fastapi_panel_and_crud_endpoints(tmp_path: Path) -> None:
    settings = Settings(
        CLIPPER_DATA_DIR=tmp_path / "data",
        CLIPPER_DB_PATH=tmp_path / "data" / "clipper.db",
        TIKTOK_CLIENT_KEY="",
        TIKTOK_CLIENT_SECRET="",
    )
    app = create_studio_app(
        settings=settings,
        studio_dir=tmp_path / "studio",
        start_scheduler=False,
    )
    client = TestClient(app)

    # UI HTML loads
    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "ClipperStudio" in ui_resp.text

    # Create account with secrets
    create_resp = client.post(
        "/api/accounts",
        json={
            "name": "TikTok Gaming 2",
            "handle": "@gaming2",
            "platform": "tiktok",
            "category": "gaming",
            "credentials": {
                "client_key": "sbaw_test_key",
                "client_secret": "super_secret_value",
                "public_key": "pub_abc",
                "api_key": "api_xyz",
            },
        },
    )
    assert create_resp.status_code == 201
    acc_id = create_resp.json()["id"]

    # Secrets must be masked on list endpoint
    list_resp = client.get("/api/accounts")
    assert list_resp.status_code == 200
    acc_row = next(a for a in list_resp.json() if a["id"] == acc_id)
    assert acc_row["credentials"]["client_secret"] == ""
    assert "•••" in acc_row["credentials"]["client_secret_masked"]

    # Create post & test dry-run publish
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"\x00" * 2048)
    post_resp = client.post(
        "/api/posts",
        json={
            "account_id": acc_id,
            "video_path": str(video_file),
            "title": "Test Gaming Clip",
            "description": "Test desc",
            "hashtags": ["#Shorts", "#gta6"],
        },
    )
    assert post_resp.status_code == 201
    post_id = post_resp.json()["id"]

    pub_resp = client.post(f"/api/posts/{post_id}/publish-now?dry_run=true")
    assert pub_resp.status_code == 200
    assert "dryrun_tiktok" in pub_resp.json()["external_id"]

    # Scheduler toggle & overview
    tog = client.post("/api/scheduler/toggle")
    assert tog.status_code == 200
    assert tog.json()["enabled"] is False

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    assert ov.json()["counts"]["accounts_total"] >= 1
