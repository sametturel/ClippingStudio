"""Download licensed source videos via yt-dlp or ingest local media files."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import yt_dlp


@dataclass(frozen=True)
class MediaMetadata:
    title: str
    duration_sec: float
    width: int
    height: int
    fps: float
    video_path: Path
    audio_path: Path
    heatmap: list[dict] = field(default_factory=list)


def probe_media(media_path: Path) -> tuple[float, int, int, float]:
    """Return (duration_sec, width, height, fps) via ffprobe."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration:stream=width,height,r_frame_rate,codec_type",
        "-of",
        "json",
        str(media_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    duration = float(data.get("format", {}).get("duration") or 0.0)
    width = 0
    height = 0
    fps = 30.0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            rate = str(stream.get("r_frame_rate") or "30/1")
            if "/" in rate:
                num, den = rate.split("/", 1)
                if float(den) > 0:
                    fps = float(num) / float(den)
            else:
                fps = float(rate)
            break
    return duration, width, height, fps


def extract_audio_wav(video_path: Path, audio_path: Path) -> Path:
    """Extract 16kHz mono PCM WAV for fast, accurate Whisper transcription."""
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    if audio_path.exists() and audio_path.stat().st_size > 0:
        return audio_path
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(audio_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return audio_path


class SourceDownloader:
    """Downloads remote URLs via yt-dlp or copies local licensed source files."""

    def __init__(self, sources_dir: Path) -> None:
        self.sources_dir = Path(sources_dir)
        self.sources_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _source_key(source_url: str) -> str:
        return hashlib.sha256(source_url.encode("utf-8")).hexdigest()[:12]

    def ingest(self, source_url: str) -> MediaMetadata:
        key = self._source_key(source_url)
        target_video = self.sources_dir / f"{key}.mp4"
        target_audio = self.sources_dir / f"{key}.wav"

        local_candidate = Path(source_url.removeprefix("file://"))
        if local_candidate.exists() and local_candidate.is_file():
            if not target_video.exists():
                shutil.copy2(local_candidate, target_video)
            title = local_candidate.stem
        else:
            title = self._download_remote(source_url, target_video)

        extract_audio_wav(target_video, target_audio)
        duration, width, height, fps = probe_media(target_video)
        heatmap = self._load_heatmap(target_video)
        return MediaMetadata(
            title=title,
            duration_sec=duration,
            width=width,
            height=height,
            fps=fps,
            video_path=target_video,
            audio_path=target_audio,
            heatmap=heatmap,
        )

    @staticmethod
    def _meta_path(target_video: Path) -> Path:
        return target_video.with_suffix(".meta.json")

    @classmethod
    def _load_heatmap(cls, target_video: Path) -> list[dict]:
        meta_path = cls._meta_path(target_video)
        if not meta_path.exists():
            return []
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            raw = payload.get("heatmap") or []
            return [item for item in raw if isinstance(item, dict)]
        except Exception:
            return []

    @classmethod
    def _save_meta(cls, target_video: Path, info: dict) -> None:
        meta_path = cls._meta_path(target_video)
        payload = {
            "title": str(info.get("title") or target_video.stem),
            "channel": str(info.get("channel") or info.get("uploader") or ""),
            "view_count": int(info.get("view_count") or 0),
            "duration": float(info.get("duration") or 0.0),
            "heatmap": [item for item in (info.get("heatmap") or []) if isinstance(item, dict)],
        }
        meta_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def _is_intact(video_path: Path) -> bool:
        """Reject truncated/corrupt downloads: video stream must span the container duration."""
        if not video_path.exists() or video_path.stat().st_size == 0:
            return False
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,duration",
            "-of",
            "json",
            str(video_path),
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            return False
        data = json.loads(result.stdout or "{}")
        container = float(data.get("format", {}).get("duration") or 0.0)
        video = next(
            (s for s in data.get("streams", []) if s.get("codec_type") == "video"), None
        )
        if container <= 0 or video is None:
            return False
        video_duration = float(video.get("duration") or container)
        return video_duration >= container * 0.97

    def _purge(self, target_video: Path) -> None:
        for leftover in self.sources_dir.glob(f"{target_video.stem}.*"):
            if leftover.suffix != ".wav":
                leftover.unlink(missing_ok=True)
        target_video.with_suffix(".wav").unlink(missing_ok=True)

    def _download_remote(self, url: str, target_video: Path) -> str:
        if self._is_intact(target_video):
            meta_path = self._meta_path(target_video)
            if meta_path.exists():
                try:
                    return str(json.loads(meta_path.read_text(encoding="utf-8")).get("title") or target_video.stem)
                except Exception:
                    pass
            return target_video.stem
        self._purge(target_video)

        last_error: Exception | None = None
        for max_height in (1080, 1080, 720):
            try:
                title = self._run_ytdlp(url, target_video, max_height)
            except yt_dlp.utils.DownloadError as exc:  # transient 403 / connection resets
                last_error = exc
                self._purge(target_video)
                continue
            if self._is_intact(target_video):
                return title
            self._purge(target_video)
        raise RuntimeError(f"Download failed or produced a corrupt file: {url}") from last_error

    def _run_ytdlp(self, url: str, target_video: Path, max_height: int = 1080) -> str:
        outtmpl = str(target_video.with_suffix(".%(ext)s"))
        ydl_opts = {
            # Prefer H.264 (hardware decode, robust seeking); fall back to any mp4.
            "format": (
                f"bestvideo[height<={max_height}][vcodec^=avc1]+bestaudio[ext=m4a]/"
                f"bestvideo[height<={max_height}][ext=mp4]+bestaudio[ext=m4a]/"
                f"best[height<={max_height}][ext=mp4]/best"
            ),
            "merge_output_format": "mp4",
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "retries": 10,
            "fragment_retries": 10,
            "file_access_retries": 5,
            "continuedl": False,
            "http_chunk_size": 10 * 1024 * 1024,
            "noprogress": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = str(info.get("title") or target_video.stem)
            downloaded = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
            if downloaded.exists() and downloaded != target_video:
                downloaded.replace(target_video)
            self._save_meta(target_video, info if isinstance(info, dict) else {})
        if not target_video.exists():
            raise FileNotFoundError(f"yt-dlp did not produce expected file: {target_video}")
        return title
