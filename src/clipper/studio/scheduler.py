"""Lightweight in-process async scheduler for timed posts & recurring per-account slots."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta

from clipper.studio.models import PostStatus
from clipper.studio.router import MultiAccountPublisher
from clipper.studio.store import JsonStudioStore

logger = logging.getLogger(__name__)


def _parse_local_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    cleaned = value.strip().replace("Z", "")
    try:
        dt = datetime.fromisoformat(cleaned)
        return dt.replace(tzinfo=None)
    except ValueError:
        return None


class StudioScheduler:
    """Evaluates scheduled posts and recurring account slots on a clean 30s tick."""

    def __init__(
        self,
        store: JsonStudioStore,
        publisher: MultiAccountPublisher,
        tick_seconds: float = 30.0,
    ) -> None:
        self.store = store
        self.publisher = publisher
        self.tick_seconds = tick_seconds
        self.enabled: bool = True
        self.last_run_at: str = ""
        self.last_summary: str = "Hazır"
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _loop(self) -> None:
        while True:
            if self.enabled:
                try:
                    await asyncio.to_thread(self.run_once)
                except Exception as exc:
                    logger.warning("Scheduler tick error: %s", exc)
            await asyncio.sleep(self.tick_seconds)

    def run_once(self, now: datetime | None = None, dry_run: bool = False) -> dict[str, int]:
        """Execute one deterministic scheduler sweep over timed posts and recurring slots."""
        current = (now or datetime.now()).replace(tzinfo=None)
        self.last_run_at = current.isoformat(timespec="seconds")
        published_count = 0
        failed_count = 0

        # 1. Process explicitly scheduled posts whose scheduled_at <= now
        for post in self.store.list_posts(status=PostStatus.SCHEDULED):
            due_at = _parse_local_dt(post.scheduled_at)
            if due_at is None or due_at > current:
                continue
            try:
                self.publisher.publish_post(post.id, dry_run=dry_run)
                published_count += 1
            except Exception as exc:
                logger.warning("Scheduled post %s failed: %s", post.id, exc)
                failed_count += 1

        # 2. Process recurring per-account daily time slots (e.g. 13:00, 19:00)
        #    Include a 45-minute catch-up window so sleeping/restarted machines don't drop a daily slot.
        weekday = current.weekday()
        catch_up_minutes = 45

        for rule in self.store.list_schedules():
            if not rule.enabled or not rule.auto_pick_drafts:
                continue
            if weekday not in rule.days_of_week:
                continue

            matched_slot_key: str | None = None
            for hhmm in rule.times_hhmm:
                try:
                    hh, mm = (int(x) for x in hhmm.strip().split(":", 1))
                    slot_dt = current.replace(hour=hh, minute=mm, second=0, microsecond=0)
                except Exception:
                    continue
                delta = current - slot_dt
                if timedelta(0) <= delta <= timedelta(minutes=catch_up_minutes):
                    candidate_key = slot_dt.strftime("%Y-%m-%d %H:%M")
                    if rule.last_triggered_slot != candidate_key:
                        matched_slot_key = candidate_key
                        break

            if not matched_slot_key:
                continue

            account = self.store.get_account(rule.account_id)
            if not account or not account.active:
                continue

            # Pick the oldest queued draft for this account
            drafts = self.store.list_posts(account_id=account.id, status=PostStatus.DRAFT)
            if not drafts:
                continue
            next_draft = drafts[-1]  # list_posts inserts newest at index 0

            rule.last_triggered_slot = matched_slot_key
            self.store.update_schedule(rule.id, rule)
            try:
                self.publisher.publish_post(next_draft.id, dry_run=dry_run)
                published_count += 1
            except Exception as exc:
                logger.warning("Recurring rule %s failed on post %s: %s", rule.id, next_draft.id, exc)
                failed_count += 1

        self.last_summary = f"Son tarama: {self.last_run_at} (Yayınlanan: {published_count}, Hata: {failed_count})"
        return {"published": published_count, "failed": failed_count}

    def status_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "tick_seconds": self.tick_seconds,
            "last_run_at": self.last_run_at,
            "last_summary": self.last_summary,
        }
