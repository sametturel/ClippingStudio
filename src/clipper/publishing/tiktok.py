"""TikTok Content Posting API v2 publisher with OAuth 2.0 PKCE and Inbox/Direct upload."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
import time
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import httpx

from clipper.config import Settings
from clipper.db import ClipperDB
from clipper.models import ClipRecord, Platform
from clipper.publishing.base import PublishResult

logger = logging.getLogger(__name__)

TIKTOK_AUTH_URL = "https://www.tiktok.com/v2/auth/authorize/"
TIKTOK_TOKEN_URL = "https://open.tiktokapis.com/v2/oauth/token/"
TIKTOK_INBOX_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/inbox/video/init/"
TIKTOK_DIRECT_INIT_URL = "https://open.tiktokapis.com/v2/post/publish/video/init/"
TIKTOK_STATUS_URL = "https://open.tiktokapis.com/v2/post/publish/status/fetch/"

TIKTOK_SCOPES = "user.info.basic,video.upload,video.publish"
CHUNK_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB chunks (within TikTok 5-64 MB rule)


def _generate_pkce_pair() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    challenge = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return verifier, challenge


def _format_tiktok_caption(clip: ClipRecord) -> str:
    tags = [t if t.startswith("#") else f"#{t}" for t in clip.hashtags if t.strip()]
    title = clip.title.strip()
    desc = clip.description.strip()
    parts = [title]
    if desc and desc.lower() != title.lower():
        parts.append(desc)
    if tags:
        parts.append(" ".join(tags[:10]))
    return "\n".join(p for p in parts if p).strip()[:2200]


class TikTokPublisher:
    """Publishes 9:16 vertical clips to TikTok via Content Posting API v2 (Inbox or Direct)."""

    platform = Platform.TIKTOK

    def __init__(self, settings: Settings, db: ClipperDB) -> None:
        self.settings = settings
        self.db = db

    def build_authorize_url(self, scopes: str | None = None) -> tuple[str, str, str]:
        """Return (authorize_url, state, code_verifier) for TikTok OAuth 2.0 PKCE."""
        if not self.settings.tiktok_client_key:
            raise ValueError("TIKTOK_CLIENT_KEY is not configured in .env")
        state = secrets.token_urlsafe(16)
        verifier, challenge = _generate_pkce_pair()
        params = {
            "client_key": self.settings.tiktok_client_key,
            "scope": scopes or self.settings.tiktok_scopes,
            "response_type": "code",
            "redirect_uri": self.settings.tiktok_redirect_uri,
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"{TIKTOK_AUTH_URL}?{urllib.parse.urlencode(params)}", state, verifier

    def exchange_code(self, code: str, code_verifier: str) -> dict:
        """Exchange authorization code for access + refresh tokens and persist them."""
        payload = {
            "client_key": self.settings.tiktok_client_key,
            "client_secret": self.settings.tiktok_client_secret,
            "code": urllib.parse.unquote(code.strip()),
            "grant_type": "authorization_code",
            "redirect_uri": self.settings.tiktok_redirect_uri,
            "code_verifier": code_verifier,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                TIKTOK_TOKEN_URL,
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            data = resp.json()
        if "access_token" not in data:
            raise RuntimeError(f"TikTok token exchange failed: {data}")
        data["obtained_at"] = int(time.time())
        self._save_token(data)
        return data

    def authenticate_interactive(self, code_callback=None, scopes: str | None = None) -> Path:
        """Open browser for TikTok OAuth 2.0 PKCE and save the resulting token."""
        auth_url, _state, verifier = self.build_authorize_url(scopes=scopes)
        redirect = self.settings.tiktok_redirect_uri
        webbrowser.open(auth_url)

        code: str | None = None
        if redirect.startswith("http://localhost:") or redirect.startswith("http://127.0.0.1:"):
            parsed = urllib.parse.urlparse(redirect)
            port = parsed.port or 8766
            received: dict[str, str] = {}

            class _Handler(BaseHTTPRequestHandler):
                def do_GET(self):  # noqa: N802
                    qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                    if "code" in qs:
                        received["code"] = qs["code"][0]
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.end_headers()
                    self.wfile.write(
                        b"<h2>TikTok authentication complete! You can close this tab.</h2>"
                    )

                def log_message(self, format, *args):  # noqa: A002
                    return

            server = HTTPServer(("127.0.0.1", port), _Handler)
            server.handle_request()
            code = received.get("code")
        elif code_callback is not None:
            code = code_callback(auth_url)

        if not code:
            raise RuntimeError("No TikTok authorization code received.")

        self.exchange_code(code, verifier)
        return Path(self.settings.tiktok_token_path)

    def _save_token(self, token_data: dict) -> None:
        token_path = Path(self.settings.tiktok_token_path)
        token_path.parent.mkdir(parents=True, exist_ok=True)
        token_path.write_text(json.dumps(token_data, indent=2), encoding="utf-8")
        try:
            token_path.chmod(0o600)
        except OSError:
            pass

    def _get_access_token(self) -> str:
        token_path = Path(self.settings.tiktok_token_path)
        if not token_path.exists():
            raise FileNotFoundError(
                f"TikTok token not found at '{token_path}'. Run `uv run clipper auth-tiktok` first."
            )
        data = json.loads(token_path.read_text(encoding="utf-8"))
        obtained = int(data.get("obtained_at", 0))
        expires_in = int(data.get("expires_in", 86400))

        # Refresh proactively if expired or expiring within 5 minutes
        if time.time() >= obtained + expires_in - 300 and data.get("refresh_token"):
            payload = {
                "client_key": self.settings.tiktok_client_key,
                "client_secret": self.settings.tiktok_client_secret,
                "grant_type": "refresh_token",
                "refresh_token": data["refresh_token"],
            }
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(
                    TIKTOK_TOKEN_URL,
                    data=payload,
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
                refreshed = resp.json()
            if "access_token" in refreshed:
                refreshed["obtained_at"] = int(time.time())
                self._save_token(refreshed)
                data = refreshed
        return str(data["access_token"])

    def publish(
        self,
        clip: ClipRecord,
        privacy_status: str | None = None,
        publish_at: str | None = None,
        dry_run: bool = False,
    ) -> PublishResult:
        video_path = Path(clip.output_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Rendered clip file does not exist: {video_path}")

        uploaded_today = self.db.count_publications_today(Platform.TIKTOK)
        if uploaded_today >= self.settings.tiktok_daily_upload_limit:
            raise RuntimeError(
                f"Daily TikTok upload limit reached ({uploaded_today}/{self.settings.tiktok_daily_upload_limit})."
            )

        mode = self.settings.tiktok_mode
        privacy = privacy_status or ("SELF_ONLY" if mode == "direct" else "inbox_draft")

        if dry_run:
            return PublishResult(
                platform=Platform.TIKTOK,
                external_video_id=f"dryrun_tiktok_{clip.id}",
                published_url=f"https://www.tiktok.com/@creator/video/dryrun_{clip.id}",
                privacy_status=privacy,
                dry_run=True,
            )

        access_token = self._get_access_token()
        file_size = video_path.stat().st_size
        # TikTok rule: <= 64MB must be uploaded in a single chunk; > 64MB uses floor(size / chunk_size)
        if file_size <= 64 * 1024 * 1024:
            chunk_size = file_size
            total_chunks = 1
        else:
            chunk_size = CHUNK_SIZE_BYTES
            total_chunks = max(1, file_size // chunk_size)

        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }

        source_info = {
            "source": "FILE_UPLOAD",
            "video_size": file_size,
            "chunk_size": chunk_size,
            "total_chunk_count": total_chunks,
        }

        if mode == "inbox":
            init_url = TIKTOK_INBOX_INIT_URL
            init_body: dict[str, object] = {"source_info": source_info}
        else:
            init_url = TIKTOK_DIRECT_INIT_URL
            privacy_map = {
                "public": "PUBLIC_TO_EVERYONE",
                "private": "SELF_ONLY",
                "unlisted": "SELF_ONLY",
                "friends": "MUTUAL_FOLLOW_FRIENDS",
            }
            tk_privacy = privacy_map.get(privacy.lower(), privacy.upper())
            init_body = {
                "post_info": {
                    "title": _format_tiktok_caption(clip),
                    "privacy_level": tk_privacy,
                    "disable_duet": False,
                    "disable_comment": False,
                    "disable_stitch": False,
                },
                "source_info": source_info,
            }

        with httpx.Client(timeout=120.0) as client:
            init_resp = client.post(init_url, headers=headers, json=init_body)
            init_data = init_resp.json()
            err = init_data.get("error", {})
            if init_resp.status_code >= 400 or err.get("code") not in (None, "ok"):
                raise RuntimeError(f"TikTok upload init failed: {init_data}")

            publish_id = str(init_data["data"]["publish_id"])
            upload_url = str(init_data["data"]["upload_url"])

            # Upload MP4 chunks via PUT (final chunk absorbs any trailing remainder)
            with video_path.open("rb") as fh:
                offset = 0
                for chunk_idx in range(total_chunks):
                    read_size = (file_size - offset) if chunk_idx == total_chunks - 1 else chunk_size
                    chunk = fh.read(read_size)
                    if not chunk:
                        break
                    end_byte = offset + len(chunk) - 1
                    put_headers = {
                        "Content-Type": "video/mp4",
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end_byte}/{file_size}",
                    }
                    put_resp = client.put(upload_url, headers=put_headers, content=chunk)
                    if put_resp.status_code not in (200, 201, 206):
                        raise RuntimeError(
                            f"TikTok chunk upload failed ({put_resp.status_code}): {put_resp.text[:300]}"
                        )
                    offset += len(chunk)

        return PublishResult(
            platform=Platform.TIKTOK,
            external_video_id=publish_id,
            published_url=f"https://www.tiktok.com/creator-center/upload?publish_id={publish_id}",
            privacy_status=privacy,
            dry_run=False,
        )
