"""Multi-account publisher router: routes any ScheduledPost through its target Account's credentials."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

from clipper.config import Settings
from clipper.db import ClipperDB
from clipper.models import ClipRecord, ClipStatus, Platform
from clipper.publishing import InstagramPublisher, PublishResult, TikTokPublisher, YouTubePublisher
from clipper.studio.models import Account, PostStatus, ScheduledPost
from clipper.studio.store import JsonStudioStore

logger = logging.getLogger(__name__)


class MultiAccountPublisher:
    """Publishes ScheduledPosts using per-account isolated API keys, secrets, and OAuth tokens."""

    def __init__(
        self,
        store: JsonStudioStore,
        base_settings: Settings,
        db: ClipperDB,
    ) -> None:
        self.store = store
        self.base_settings = base_settings
        self.db = db
        # In-memory PKCE verifier cache keyed by account_id for panel-driven TikTok OAuth
        self._pkce_verifiers: dict[str, str] = {}

    def _settings_for_account(self, account: Account) -> Settings:
        creds = account.credentials
        updates: dict[str, object] = {}
        if account.platform == Platform.TIKTOK:
            updates.update(
                {
                    "tiktok_client_key": creds.client_key or self.base_settings.tiktok_client_key,
                    "tiktok_client_secret": creds.client_secret
                    or self.base_settings.tiktok_client_secret,
                    "tiktok_redirect_uri": creds.redirect_uri
                    or self.base_settings.tiktok_redirect_uri,
                    "tiktok_token_path": Path(
                        creds.token_path
                        or f"./secrets/tiktok_{account.id}_token.json"
                    ),
                    "tiktok_scopes": creds.scopes or self.base_settings.tiktok_scopes,
                    "tiktok_mode": creds.mode if creds.mode in ("inbox", "direct") else "inbox",
                    "tiktok_daily_upload_limit": account.daily_limit,
                }
            )
        elif account.platform == Platform.YOUTUBE:
            updates.update(
                {
                    "youtube_client_secrets": Path(
                        creds.client_secrets_path or str(self.base_settings.youtube_client_secrets)
                    ),
                    "youtube_token_path": Path(
                        creds.token_path or f"./secrets/youtube_{account.id}_token.json"
                    ),
                    "youtube_default_privacy": (
                        creds.privacy
                        if creds.privacy in ("public", "unlisted", "private")
                        else "private"
                    ),
                    "youtube_daily_upload_limit": account.daily_limit,
                }
            )
        return self.base_settings.model_copy(update=updates)

    def start_tiktok_oauth(self, account_id: str) -> str:
        account = self.store.get_account(account_id)
        if not account or account.platform != Platform.TIKTOK:
            raise ValueError(f"TikTok account '{account_id}' not found")
        tk = TikTokPublisher(self._settings_for_account(account), self.db)
        auth_url, _state, verifier = tk.build_authorize_url()
        self._pkce_verifiers[account_id] = verifier
        return auth_url

    def finish_tiktok_oauth(self, account_id: str, code: str) -> str:
        account = self.store.get_account(account_id)
        if not account or account.platform != Platform.TIKTOK:
            raise ValueError(f"TikTok account '{account_id}' not found")
        verifier = self._pkce_verifiers.get(account_id)
        if not verifier:
            raise RuntimeError("No pending OAuth session for this account. Click 'TikTok Bağla' first.")
        tk = TikTokPublisher(self._settings_for_account(account), self.db)
        tk.exchange_code(code, verifier)
        self._pkce_verifiers.pop(account_id, None)
        return str(self._settings_for_account(account).tiktok_token_path)

    def run_youtube_oauth(self, account_id: str) -> str:
        account = self.store.get_account(account_id)
        if not account or account.platform != Platform.YOUTUBE:
            raise ValueError(f"YouTube account '{account_id}' not found")
        acc_settings = self._settings_for_account(account)
        yt = YouTubePublisher(acc_settings, self.db)
        token_path = yt.authenticate()
        return str(token_path)

    def publish_post(self, post_id: str, dry_run: bool = False) -> ScheduledPost:
        post = self.store.get_post(post_id)
        if post is None:
            raise ValueError(f"Post '{post_id}' not found")

        account = self.store.get_account(post.account_id)
        if account is None:
            raise ValueError(f"Account '{post.account_id}' not found")
        if not account.active:
            raise RuntimeError(f"Account '{account.name}' is paused.")

        used_today = self.store.count_published_today(account.id)
        if used_today >= account.daily_limit:
            raise RuntimeError(
                f"Daily limit reached for '{account.name}' ({used_today}/{account.daily_limit})."
            )

        post.status = PostStatus.PUBLISHING
        post.error = ""
        self.store.update_post(post.id, post)

        clip_adapter = ClipRecord(
            id=post.clip_id or 0,
            campaign_id=0,
            source_id=0,
            start_sec=0.0,
            end_sec=30.0,
            title=post.title,
            description=post.description,
            hashtags=post.hashtags,
            output_path=post.video_path,
            status=ClipStatus.APPROVED,
        )

        acc_settings = self._settings_for_account(account)
        try:
            result: PublishResult
            if account.platform == Platform.TIKTOK:
                result = TikTokPublisher(acc_settings, self.db).publish(
                    clip_adapter,
                    privacy_status=account.credentials.mode,
                    dry_run=dry_run,
                )
            elif account.platform == Platform.YOUTUBE:
                result = YouTubePublisher(acc_settings, self.db).publish(
                    clip_adapter,
                    privacy_status=account.credentials.privacy,
                    dry_run=dry_run,
                )
            else:
                result = InstagramPublisher().publish(clip_adapter, dry_run=dry_run)

            post.status = PostStatus.PUBLISHED if not dry_run else PostStatus.DRAFT
            post.external_id = result.external_video_id
            post.published_url = result.published_url
            post.published_at = datetime.now().isoformat(timespec="seconds")
            post.error = ""
            self.store.update_post(post.id, post)
            return post
        except Exception as exc:
            logger.exception("Failed publishing post %s on account %s: %s", post.id, account.id, exc)
            post.status = PostStatus.FAILED
            post.error = str(exc)[:400]
            self.store.update_post(post.id, post)
            raise
