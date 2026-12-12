"""YouTube Data API v3 Shorts publisher with OAuth 2.0, resumable upload, and quota guard."""

from __future__ import annotations

import logging
from pathlib import Path

from clipper.config import Settings
from clipper.db import ClipperDB
from clipper.models import ClipRecord, Platform
from clipper.publishing.base import PublishResult

logger = logging.getLogger(__name__)

YOUTUBE_UPLOAD_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


_GAMING_CATEGORY_RE = None


def _infer_youtube_category_and_lang(clip: ClipRecord) -> tuple[str, str]:
    """Infer optimal YouTube categoryId (20=Gaming, 27=Education, 22=People) and audio language."""
    import re

    blob = " ".join([clip.title, clip.description, " ".join(clip.hashtags), clip.hook_reason])
    if re.search(
        r"\b(gta|gta\s*6|gtavi|gaming|game|oyun|minecraft|roblox|trollheim|foltyn|gameplay|stunt)\b",
        blob,
        re.IGNORECASE,
    ):
        cat_id = "20"
    elif re.search(
        r"\b(tutorial|lesson|coach|mentor|business|marketing|eğitim|strateji|podcast)\b",
        blob,
        re.IGNORECASE,
    ):
        cat_id = "27"
    else:
        cat_id = "22"

    has_tr = any(ch in f"{clip.title} {clip.description}" for ch in "çğıöşüÇĞİÖŞÜ")
    has_tr_vo = "lang=tr" in clip.hook_reason.lower() or "vo=true" in clip.hook_reason.lower() or "tr" in clip.hook_reason.lower().split(",")
    audio_lang = "tr" if (has_tr or has_tr_vo) else "en"
    return cat_id, audio_lang


def format_youtube_metadata(clip: ClipRecord) -> tuple[str, str, list[str]]:
    """Format title (<=100 chars), description with hashtags, and tag list for Shorts."""
    tags = [t.lstrip("#").strip() for t in clip.hashtags if t.strip()]
    if "shorts" not in {t.lower() for t in tags}:
        tags.insert(0, "Shorts")

    hashtag_line = " ".join(f"#{t}" for t in tags[:10])
    title = clip.title.strip()[:92]
    if "#shorts" not in title.lower() and len(title) <= 92:
        title = f"{title} #Shorts"

    description_parts = [p for p in [clip.description.strip(), hashtag_line] if p]
    description = "\n\n".join(description_parts)[:4900]
    return title, description, tags[:15]


class YouTubePublisher:
    """Publishes 9:16 vertical clips to YouTube Shorts via Data API v3."""

    platform = Platform.YOUTUBE

    def __init__(self, settings: Settings, db: ClipperDB) -> None:
        self.settings = settings
        self.db = db

    def _get_credentials(self, port: int | None = None):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials
        from google_auth_oauthlib.flow import InstalledAppFlow

        token_path = Path(self.settings.youtube_token_path)
        secrets_path = Path(self.settings.youtube_client_secrets)
        creds = None

        if token_path.exists():
            creds = Credentials.from_authorized_user_file(str(token_path), YOUTUBE_UPLOAD_SCOPES)

        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                if not secrets_path.exists():
                    raise FileNotFoundError(
                        f"YouTube OAuth client secrets not found at '{secrets_path}'. "
                        "Download OAuth credentials from Google Cloud Console and save them there."
                    )
                import json

                raw = json.loads(secrets_path.read_text(encoding="utf-8"))
                # Web OAuth clients require a fixed Authorized Redirect URI (e.g. http://localhost:8765/)
                oauth_port = (
                    port
                    if port is not None
                    else (self.settings.youtube_oauth_port if "web" in raw else 0)
                )
                flow = InstalledAppFlow.from_client_secrets_file(
                    str(secrets_path), YOUTUBE_UPLOAD_SCOPES
                )
                creds = flow.run_local_server(port=oauth_port)
            token_path.parent.mkdir(parents=True, exist_ok=True)
            token_path.write_text(creds.to_json(), encoding="utf-8")
        return creds

    def authenticate(self, port: int | None = None) -> Path:
        """Run or refresh YouTube OAuth 2.0 authentication and return token file path."""
        self._get_credentials(port=port)
        return Path(self.settings.youtube_token_path)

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

        uploaded_today = self.db.count_publications_today(Platform.YOUTUBE)
        if uploaded_today >= self.settings.youtube_daily_upload_limit:
            raise RuntimeError(
                f"Daily YouTube upload limit reached ({uploaded_today}/{self.settings.youtube_daily_upload_limit})."
            )

        privacy = privacy_status or self.settings.youtube_default_privacy
        if publish_at:
            # YouTube requires privacyStatus='private' when scheduling via publishAt
            privacy = "private"

        title, description, tags = format_youtube_metadata(clip)

        if dry_run:
            logger.info(
                "[DRY RUN] Would upload '%s' (%s) to YouTube as %s",
                title,
                video_path.name,
                privacy,
            )
            return PublishResult(
                platform=Platform.YOUTUBE,
                external_video_id=f"dryrun_clip_{clip.id}",
                published_url=f"https://youtube.com/shorts/dryrun_clip_{clip.id}",
                privacy_status=privacy,
                dry_run=True,
            )

        from googleapiclient.discovery import build
        from googleapiclient.http import MediaFileUpload

        creds = self._get_credentials()
        youtube = build("youtube", "v3", credentials=creds)

        status_body: dict[str, object] = {
            "privacyStatus": privacy,
            "selfDeclaredMadeForKids": False,
        }
        if publish_at:
            status_body["publishAt"] = publish_at

        lang = (
            "tr"
            if any(ch in f"{title} {description}" for ch in "çğıöşüÇĞİÖŞÜ")
            else "en"
        )
        category_id, audio_lang = _infer_youtube_category_and_lang(clip)
        body = {
            "snippet": {
                "title": title,
                "description": description,
                "tags": tags,
                "categoryId": category_id,
                "defaultLanguage": lang,
                "defaultAudioLanguage": audio_lang,
            },
            "status": status_body,
        }

        media = MediaFileUpload(
            str(video_path),
            mimetype="video/mp4",
            chunksize=4 * 1024 * 1024,
            resumable=True,
        )
        request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

        response = None
        while response is None:
            _status, response = request.next_chunk()

        video_id = str(response["id"])
        return PublishResult(
            platform=Platform.YOUTUBE,
            external_video_id=video_id,
            published_url=f"https://youtube.com/shorts/{video_id}",
            privacy_status=privacy,
            dry_run=False,
        )
