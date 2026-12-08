"""End-to-end rendering test with real FFmpeg 9:16 vertical export + karaoke captions."""

from __future__ import annotations

import subprocess
from pathlib import Path

from clipper.ingestion import probe_media
from clipper.models import WordTimestamp
from clipper.rendering import ClipRenderer, detect_video_encoder


def _generate_synthetic_16_9_video(out_path: Path, duration_sec: int = 5) -> Path:
    """Create a real 1280x720 16:9 MP4 with synthetic audio using FFmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"testsrc=duration={duration_sec}:size=1280x720:rate=30",
        "-f",
        "lavfi",
        "-i",
        f"sine=frequency=440:duration={duration_sec}",
        "-c:v",
        "h264_videotoolbox" if detect_video_encoder() == "h264_videotoolbox" else "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out_path


def test_render_16_9_to_9_16_with_karaoke_captions(tmp_path: Path) -> None:
    src = _generate_synthetic_16_9_video(tmp_path / "source_16_9.mp4", duration_sec=5)
    out = tmp_path / "short_9_16.mp4"

    words = [
        WordTimestamp(word="Stop", start=0.2, end=0.7),
        WordTimestamp(word="scrolling", start=0.7, end=1.3),
        WordTimestamp(word="right", start=1.3, end=1.8),
        WordTimestamp(word="now", start=1.8, end=2.3),
        WordTimestamp(word="and", start=2.3, end=2.7),
        WordTimestamp(word="watch", start=2.7, end=3.2),
        WordTimestamp(word="this!", start=3.2, end=3.8),
    ]

    renderer = ClipRenderer(target_width=1080, target_height=1920, target_fps=30, encoder="auto")
    rendered = renderer.render_clip(
        source_video_path=src,
        output_path=out,
        start_sec=0.5,
        end_sec=4.0,
        words=words,
    )

    assert rendered.exists()
    assert rendered.stat().st_size > 10_000

    duration, width, height, fps = probe_media(rendered)
    assert width == 1080
    assert height == 1920
    assert 3.0 <= duration <= 4.2
    assert fps >= 25.0
