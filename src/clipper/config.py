"""Application configuration powered by pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Storage
    data_dir: Path = Field(default=Path("./data"), alias="CLIPPER_DATA_DIR")
    db_path: Path = Field(default=Path("./data/clipper.db"), alias="CLIPPER_DB_PATH")
    campaigns_yaml: Path = Field(default=Path("./campaigns.yaml"), alias="CLIPPER_CAMPAIGNS_YAML")

    # LLM
    llm_provider: Literal["auto", "ollama", "gemini", "openai", "heuristic"] = Field(
        default="auto", alias="CLIPPER_LLM_PROVIDER"
    )
    ollama_base_url: str = Field(default="http://127.0.0.1:11434", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="qwen2.5vl:7b", alias="OLLAMA_MODEL")
    ollama_text_model: str = Field(default="", alias="OLLAMA_TEXT_MODEL")
    ollama_vision_enabled: bool = Field(default=True, alias="CLIPPER_OLLAMA_VISION_ENABLED")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")
    openai_api_key: str = Field(default="", alias="OPENAI_API_KEY")
    openai_base_url: str = Field(default="https://api.openai.com/v1", alias="OPENAI_BASE_URL")
    openai_model: str = Field(default="gpt-4o-mini", alias="OPENAI_MODEL")

    # Transcription
    whisper_backend: Literal["auto", "mlx", "faster-whisper"] = Field(
        default="auto", alias="CLIPPER_WHISPER_BACKEND"
    )
    whisper_model: str = Field(default="base", alias="CLIPPER_WHISPER_MODEL")

    # Video rendering
    video_encoder: Literal["auto", "h264_videotoolbox", "libx264"] = Field(
        default="auto", alias="CLIPPER_VIDEO_ENCODER"
    )
    frame_mode: Literal["smart_split", "fit_blur", "fill"] = Field(
        default="smart_split", alias="CLIPPER_FRAME_MODE"
    )
    target_width: int = Field(default=1080, alias="CLIPPER_TARGET_WIDTH")
    target_height: int = Field(default=1920, alias="CLIPPER_TARGET_HEIGHT")
    target_fps: int = Field(default=30, alias="CLIPPER_TARGET_FPS")
    min_clip_seconds: int = Field(default=20, alias="CLIPPER_MIN_CLIP_SECONDS")
    max_clip_seconds: int = Field(default=58, alias="CLIPPER_MAX_CLIP_SECONDS")

    # Compliance & Publishing
    auto_approve: bool = Field(default=False, alias="CLIPPER_AUTO_APPROVE")
    auto_approve_min_score: int = Field(default=80, alias="CLIPPER_AUTO_APPROVE_MIN_SCORE")
    youtube_daily_upload_limit: int = Field(default=20, alias="CLIPPER_YOUTUBE_DAILY_UPLOAD_LIMIT")
    youtube_default_privacy: Literal["public", "unlisted", "private"] = Field(
        default="unlisted", alias="CLIPPER_YOUTUBE_DEFAULT_PRIVACY"
    )
    youtube_client_secrets: Path = Field(
        default=Path("./secrets/client_secrets.json"), alias="CLIPPER_YOUTUBE_CLIENT_SECRETS"
    )
    youtube_token_path: Path = Field(
        default=Path("./secrets/youtube_token.json"), alias="CLIPPER_YOUTUBE_TOKEN_PATH"
    )
    youtube_oauth_port: int = Field(default=8765, alias="CLIPPER_YOUTUBE_OAUTH_PORT")

    # TikTok Content Posting API
    tiktok_client_key: str = Field(default="", alias="TIKTOK_CLIENT_KEY")
    tiktok_client_secret: str = Field(default="", alias="TIKTOK_CLIENT_SECRET")
    tiktok_redirect_uri: str = Field(
        default="https://sametturel.github.io/ClippingStudio/callback.html",
        alias="TIKTOK_REDIRECT_URI",
    )
    tiktok_token_path: Path = Field(
        default=Path("./secrets/tiktok_token.json"), alias="TIKTOK_TOKEN_PATH"
    )
    tiktok_mode: Literal["inbox", "direct"] = Field(
        default="inbox", alias="CLIPPER_TIKTOK_MODE"
    )
    tiktok_scopes: str = Field(
        default="user.info.basic,video.upload", alias="TIKTOK_SCOPES"
    )
    tiktok_daily_upload_limit: int = Field(default=20, alias="CLIPPER_TIKTOK_DAILY_UPLOAD_LIMIT")

    # Discovery thresholds
    min_cpm_usd: float = Field(default=1.0, alias="CLIPPER_MIN_CPM_USD")
    min_remaining_budget_usd: float = Field(default=500.0, alias="CLIPPER_MIN_REMAINING_BUDGET_USD")

    # Review UI
    review_host: str = Field(default="127.0.0.1", alias="CLIPPER_REVIEW_HOST")
    review_port: int = Field(default=8787, alias="CLIPPER_REVIEW_PORT")

    @property
    def sources_dir(self) -> Path:
        return self.data_dir / "sources"

    @property
    def transcripts_dir(self) -> Path:
        return self.data_dir / "transcripts"

    @property
    def renders_dir(self) -> Path:
        return self.data_dir / "renders"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    def ensure_dirs(self) -> None:
        """Create required runtime directories idempotently."""
        for directory in (
            self.data_dir,
            self.db_path.parent,
            self.sources_dir,
            self.transcripts_dir,
            self.renders_dir,
            self.tmp_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def resolved_llm_provider(self) -> Literal["ollama", "gemini", "openai", "heuristic"]:
        if self.llm_provider != "auto":
            return self.llm_provider
        if self.gemini_api_key.strip():
            return "gemini"
        if self.openai_api_key.strip():
            return "openai"
        if self._is_ollama_available():
            return "ollama"
        return "heuristic"

    def _is_ollama_available(self) -> bool:
        import httpx

        try:
            resp = httpx.get(f"{self.ollama_base_url.rstrip('/')}/api/tags", timeout=0.6)
            return resp.status_code == 200
        except Exception:
            return False

    def resolved_llm_model(self) -> str:
        provider = self.resolved_llm_provider()
        if provider == "ollama":
            return self.ollama_model
        if provider == "gemini":
            return self.gemini_model
        if provider == "openai":
            return self.openai_model
        return "offline-heuristic"
