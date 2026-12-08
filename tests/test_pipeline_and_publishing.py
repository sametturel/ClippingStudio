"""Full pipeline + Review UI + YouTube/TikTok/Instagram publisher integration tests."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from clipper.config import Settings
from clipper.models import Campaign, ClipStatus, Platform, Transcript, WordTimestamp
from clipper.pipeline import ClippingPipeline
from clipper.rendering import detect_video_encoder
from clipper.review_ui import create_review_app


class _StubTranscriber:
    """Fast deterministic transcriber for integration testing without model downloads."""

    def transcribe(self, audio_path: Path, cache_key: str | None = None) -> tuple[Transcript, Path]:
        words = [
            WordTimestamp(word=f"word{i}", start=i * 0.4, end=i * 0.4 + 0.35)
            for i in range(15)
        ]
        transcript = Transcript(
            language="en",
            duration_sec=6.0,
            text=" ".join(w.word for w in words),
            words=words,
        )
        out = audio_path.with_suffix(".transcript.json")
        out.write_text(transcript.model_dump_json(), encoding="utf-8")
        return transcript, out


def _make_local_video(path: Path) -> Path:
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc=duration=6:size=1280x720:rate=30",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=520:duration=6",
        "-c:v",
        "h264_videotoolbox" if detect_video_encoder() == "h264_videotoolbox" else "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return path


def test_full_pipeline_and_review_dashboard(tmp_path: Path) -> None:
    settings = Settings(
        CLIPPER_DATA_DIR=tmp_path / "data",
        CLIPPER_DB_PATH=tmp_path / "data" / "clipper.db",
        CLIPPER_LLM_PROVIDER="heuristic",
        CLIPPER_AUTO_APPROVE=False,
    )
    pipeline = ClippingPipeline(settings=settings, transcriber=_StubTranscriber())

    campaign = pipeline.add_campaign(
        Campaign(
            external_id="e2e-camp",
            title="E2E Licensed Podcast",
            brand="FounderLab",
            cpm_usd=2.5,
            total_budget_usd=10000.0,
            remaining_budget_usd=9500.0,
            min_duration_sec=5,
            max_duration_sec=10,
            required_hashtags=["#Shorts", "#FounderLab"],
        )
    )
    assert campaign.id is not None

    local_video = _make_local_video(tmp_path / "licensed_podcast.mp4")
    clips = pipeline.process_source(
        campaign_id=campaign.id,
        source_url=str(local_video),
        max_clips=1,
    )
    assert len(clips) == 1
    clip = clips[0]
    assert clip.status == ClipStatus.PENDING_REVIEW
    assert Path(clip.output_path).exists()

    # Review UI verification
    client = TestClient(create_review_app(pipeline))
    resp = client.get("/")
    assert resp.status_code == 200
    assert "AI Clipping Agent" in resp.text

    media_resp = client.get(f"/media/{clip.id}")
    assert media_resp.status_code == 200
    assert media_resp.headers["content-type"] == "video/mp4"

    # Approve via UI
    approve_resp = client.post(f"/clips/{clip.id}/approve", follow_redirects=False)
    assert approve_resp.status_code == 303
    assert pipeline.db.get_clip(clip.id).status == ClipStatus.APPROVED

    # Dry-run publish to YouTube, TikTok, and Instagram via unified Publisher interface
    yt_res = pipeline.publish_clip(clip.id, platform=Platform.YOUTUBE, dry_run=True)
    assert yt_res.dry_run is True
    assert "youtube.com/shorts/" in yt_res.published_url

    tt_res = pipeline.publish_clip(clip.id, platform=Platform.TIKTOK, dry_run=True)
    assert tt_res.platform == Platform.TIKTOK

    ig_res = pipeline.publish_clip(clip.id, platform=Platform.INSTAGRAM, dry_run=True)
    assert ig_res.platform == Platform.INSTAGRAM
