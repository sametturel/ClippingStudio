"""Download licensed source videos via yt-dlp or ingest local media files."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from dataclasses import dataclass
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
        return MediaMetadata(
            title=title,
            duration_sec=duration,
            width=width,
            height=height,
            fps=fps,
            video_path=target_video,
            audio_path=target_audio,
        )

    def _download_remote(self, url: str, target_video: Path) -> str:
        if target_video.exists() and target_video.stat().st_size > 0:
            return target_video.stem

        outtmpl = str(target_video.with_suffix(".%(ext)s"))
        ydl_opts = {
            "format": "bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/best[height<=1080][ext=mp4]/best",
            "merge_output_format": "mp4",
            "outtmpl": outtmpl,
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)
            title = str(info.get("title") or target_video.stem)
            downloaded = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
            if downloaded.exists() and downloaded != target_video:
                downloaded.replace(target_video)
        if not target_video.exists():
            raise FileNotFoundError(f"yt-dlp did not produce expected file: {target_video}")
        return title
