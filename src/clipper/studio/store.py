"""Thread-safe, atomic JSON persistence layer for ClipperStudio (zero external database required)."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from clipper.config import Settings
from clipper.models import Platform
from clipper.studio.models import (
    Account,
    AccountCredentials,
    ManagedSource,
    PostStatus,
    RecurringSchedule,
    ScheduledPost,
)

T = TypeVar("T", bound=BaseModel)


class JsonStudioStore:
    """Atomic, file-backed JSON CRUD store under data/studio/."""

    def __init__(self, studio_dir: Path) -> None:
        self.studio_dir = Path(studio_dir)
        self.studio_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

        self.accounts_file = self.studio_dir / "accounts.json"
        self.sources_file = self.studio_dir / "sources.json"
        self.posts_file = self.studio_dir / "posts.json"
        self.schedules_file = self.studio_dir / "schedules.json"

    def _read_list(self, path: Path, model_cls: type[T]) -> list[T]:
        with self._lock:
            if not path.exists():
                return []
            raw = json.loads(path.read_text(encoding="utf-8") or "[]")
            return [model_cls.model_validate(item) for item in raw]

    def _write_list(self, path: Path, items: list[BaseModel], secret_mode: bool = False) -> None:
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".json.tmp")
            payload = [item.model_dump(mode="json") for item in items]
            tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, path)
            if secret_mode:
                try:
                    path.chmod(0o600)
                except OSError:
                    pass

    # ── Bootstrap existing local env accounts once ─────────────────────────

    def bootstrap_defaults(self, settings: Settings) -> None:
        """Seed initial TikTok & YouTube accounts from .env and secrets/ if accounts.json is empty."""
        if self.list_accounts():
            return

        seeded: list[Account] = []
        if settings.tiktok_client_key or Path(settings.tiktok_token_path).exists():
            seeded.append(
                Account(
                    id="acc_tiktok_gaming_main",
                    name="ClippingStudio (TikTok)",
                    handle="@ClippingStudio",
                    platform=Platform.TIKTOK,
                    category="gaming",
                    language="tr",
                    content_style="action_gaming",
                    daily_limit=settings.tiktok_daily_upload_limit,
                    active=True,
                    notes="Bağlı TikTok Content Posting API hesabı.",
                    credentials=AccountCredentials(
                        client_key=settings.tiktok_client_key,
                        client_secret=settings.tiktok_client_secret,
                        redirect_uri=settings.tiktok_redirect_uri,
                        token_path=str(settings.tiktok_token_path),
                        scopes=settings.tiktok_scopes,
                        mode=settings.tiktok_mode,
                        privacy="",
                    ),
                )
            )

        yt_secrets = Path(settings.youtube_client_secrets)
        if yt_secrets.exists() or Path(settings.youtube_token_path).exists():
            yt_client_id = ""
            yt_client_secret = ""
            if yt_secrets.exists():
                try:
                    raw_yt = json.loads(yt_secrets.read_text(encoding="utf-8"))
                    block = raw_yt.get("web") or raw_yt.get("installed") or {}
                    yt_client_id = str(block.get("client_id") or "")
                    yt_client_secret = str(block.get("client_secret") or "")
                except Exception:
                    pass
            seeded.append(
                Account(
                    id="acc_youtube_crea_tubes",
                    name="CreativeTube (@crea_tubes)",
                    handle="@crea_tubes",
                    platform=Platform.YOUTUBE,
                    category="gaming",
                    language="tr",
                    content_style="action_gaming",
                    daily_limit=6,
                    active=True,
                    notes="Bağlı YouTube Data API v3 hesabı.",
                    credentials=AccountCredentials(
                        client_key=yt_client_id,
                        client_secret=yt_client_secret,
                        redirect_uri=f"http://localhost:{settings.youtube_oauth_port}/",
                        client_secrets_path=str(settings.youtube_client_secrets),
                        token_path=str(settings.youtube_token_path),
                        scopes="https://www.googleapis.com/auth/youtube.upload",
                        mode="",
                        privacy="private",
                    ),
                )
            )

        if seeded:
            self._write_list(self.accounts_file, seeded, secret_mode=True)

    # ── Accounts CRUD ──────────────────────────────────────────────────────

    def list_accounts(
        self,
        platform: Platform | None = None,
        category: str | None = None,
    ) -> list[Account]:
        items = self._read_list(self.accounts_file, Account)
        if platform is not None:
            items = [a for a in items if a.platform == platform]
        if category:
            cat = category.strip().lower()
            items = [a for a in items if a.category.strip().lower() == cat]
        return items

    def get_account(self, account_id: str) -> Account | None:
        return next((a for a in self.list_accounts() if a.id == account_id), None)

    def create_account(self, account: Account) -> Account:
        with self._lock:
            items = self.list_accounts()
            # Ensure per-account default token path if omitted
            if not account.credentials.token_path:
                account.credentials.token_path = (
                    f"./secrets/{account.platform.value}_{account.id}_token.json"
                )
            items.append(account)
            self._write_list(self.accounts_file, items, secret_mode=True)
            return account

    def update_account(self, account_id: str, updated: Account) -> Account | None:
        with self._lock:
            items = self.list_accounts()
            for idx, existing in enumerate(items):
                if existing.id == account_id:
                    updated.id = account_id
                    updated.created_at = existing.created_at
                    updated.updated_at = datetime.now(UTC).isoformat()
                    items[idx] = updated
                    self._write_list(self.accounts_file, items, secret_mode=True)
                    return updated
            return None

    def delete_account(self, account_id: str) -> bool:
        with self._lock:
            items = self.list_accounts()
            filtered = [a for a in items if a.id != account_id]
            if len(filtered) == len(items):
                return False
            self._write_list(self.accounts_file, filtered, secret_mode=True)
            return True

    def list_categories(self) -> list[str]:
        cats = {"gaming", "business", "podcast", "motivation", "music"}
        for a in self.list_accounts():
            if a.category.strip():
                cats.add(a.category.strip().lower())
        for s in self.list_sources():
            if s.category.strip():
                cats.add(s.category.strip().lower())
        return sorted(cats)

    # ── Sources CRUD ───────────────────────────────────────────────────────

    def list_sources(
        self,
        category: str | None = None,
        account_id: str | None = None,
    ) -> list[ManagedSource]:
        items = self._read_list(self.sources_file, ManagedSource)
        if category:
            cat = category.strip().lower()
            items = [s for s in items if s.category.strip().lower() == cat]
        if account_id:
            items = [s for s in items if not s.account_ids or account_id in s.account_ids]
        return items

    def create_source(self, source: ManagedSource) -> ManagedSource:
        with self._lock:
            items = self.list_sources()
            items.insert(0, source)
            self._write_list(self.sources_file, items)
            return source

    def delete_source(self, source_id: str) -> bool:
        with self._lock:
            items = self.list_sources()
            filtered = [s for s in items if s.id != source_id]
            if len(filtered) == len(items):
                return False
            self._write_list(self.sources_file, filtered)
            return True

    # ── Posts CRUD ─────────────────────────────────────────────────────────

    def list_posts(
        self,
        account_id: str | None = None,
        platform: Platform | None = None,
        category: str | None = None,
        status: PostStatus | None = None,
    ) -> list[ScheduledPost]:
        items = self._read_list(self.posts_file, ScheduledPost)
        if account_id:
            items = [p for p in items if p.account_id == account_id]
        if platform is not None:
            items = [p for p in items if p.platform == platform]
        if category:
            cat = category.strip().lower()
            items = [p for p in items if p.category.strip().lower() == cat]
        if status is not None:
            items = [p for p in items if p.status == status]
        return items

    def get_post(self, post_id: str) -> ScheduledPost | None:
        return next((p for p in self.list_posts() if p.id == post_id), None)

    def create_post(self, post: ScheduledPost) -> ScheduledPost:
        with self._lock:
            items = self.list_posts()
            items.insert(0, post)
            self._write_list(self.posts_file, items)
            return post

    def update_post(self, post_id: str, updated: ScheduledPost) -> ScheduledPost | None:
        with self._lock:
            items = self.list_posts()
            for idx, existing in enumerate(items):
                if existing.id == post_id:
                    updated.id = post_id
                    updated.created_at = existing.created_at
                    items[idx] = updated
                    self._write_list(self.posts_file, items)
                    return updated
            return None

    def delete_post(self, post_id: str) -> bool:
        with self._lock:
            items = self.list_posts()
            filtered = [p for p in items if p.id != post_id]
            if len(filtered) == len(items):
                return False
            self._write_list(self.posts_file, filtered)
            return True

    def count_published_today(self, account_id: str) -> int:
        today = datetime.now().strftime("%Y-%m-%d")
        return sum(
            1
            for p in self.list_posts(account_id=account_id, status=PostStatus.PUBLISHED)
            if (p.published_at or "").startswith(today)
        )

    # ── Recurring Schedules CRUD ───────────────────────────────────────────

    def list_schedules(self, account_id: str | None = None) -> list[RecurringSchedule]:
        items = self._read_list(self.schedules_file, RecurringSchedule)
        if account_id:
            items = [s for s in items if s.account_id == account_id]
        return items

    def create_schedule(self, schedule: RecurringSchedule) -> RecurringSchedule:
        with self._lock:
            items = self.list_schedules()
            items.append(schedule)
            self._write_list(self.schedules_file, items)
            return schedule

    def update_schedule(
        self, schedule_id: str, updated: RecurringSchedule
    ) -> RecurringSchedule | None:
        with self._lock:
            items = self.list_schedules()
            for idx, existing in enumerate(items):
                if existing.id == schedule_id:
                    updated.id = schedule_id
                    updated.created_at = existing.created_at
                    items[idx] = updated
                    self._write_list(self.schedules_file, items)
                    return updated
            return None

    def delete_schedule(self, schedule_id: str) -> bool:
        with self._lock:
            items = self.list_schedules()
            filtered = [s for s in items if s.id != schedule_id]
            if len(filtered) == len(items):
                return False
            self._write_list(self.schedules_file, filtered)
            return True
