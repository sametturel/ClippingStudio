"""Tests for upgraded growth architecture: outlier source ranking, heatmap, smart_split, metadata, catch-up scheduler, and closed-loop analytics."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from clipper.analytics import AnalyticsTracker, VideoMetrics
from clipper.config import Settings
from clipper.discovery.source_finder import SourceFinder
from clipper.intelligence.virality import extract_peak_windows
from clipper.models import Campaign, ClipRecord, Platform, Transcript, WordTimestamp
from clipper.publishing.tiktok import _format_tiktok_caption
from clipper.publishing.youtube import _infer_youtube_category_and_lang
from clipper.rendering.reframer import FaceTrackingReframer
from clipper.studio.app import create_studio_app
from clipper.studio.models import Account, PostStatus, RecurringSchedule, ScheduledPost
from clipper.studio.scheduler import StudioScheduler
from clipper.studio.store import JsonStudioStore


def test_source_finder_ranks_outliers_and_excludes_used(monkeypatch) -> None:
    import yt_dlp

    fake_entries = [
        {"id": "low_vid0001", "title": "Random gameplay", "channel": "SmallCh", "duration": 900, "view_count": 200},
        {"id": "used_vid002", "title": "Already done GTA 6", "channel": "Foltyn", "duration": 900, "view_count": 900000},
        {"id": "high_vid003", "title": "POOR To RICH 24 Hours In GTA 6!", "channel": "Foltyn", "duration": 1100, "view_count": 1500000},
    ]

    class _FakeYDL:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def extract_info(self, query, download=False):
            return {"entries": fake_entries}

    monkeypatch.setattr(yt_dlp, "YoutubeDL", _FakeYDL)
    camp = Campaign(external_id="c1", title="Foltyn GTA 6", brand="Foltyn")
    finder = SourceFinder(min_duration_sec=180, min_views=10_000)
    found = finder.find_sources(
        camp,
        limit=2,
        exclude_urls={"https://www.youtube.com/watch?v=used_vid002"},
    )
    assert len(found) == 2
    assert found[0].url.endswith("high_vid003")
    assert found[0].outlier_score > found[1].outlier_score


def test_virality_uses_heatmap_signal() -> None:
    words = [
        WordTimestamp(word=f"word{i}", start=float(i), end=float(i) + 0.8)
        for i in range(90)
    ]
    tr = Transcript(language="en", duration_sec=90.0, text=" ".join(w.word for w in words), words=words)
    heatmap = [{"start_time": 55.0, "end_time": 70.0, "value": 1.0}]
    peaks = extract_peak_windows(tr, min_duration_sec=20, max_duration_sec=35, top_k=3, heatmap=heatmap)
    assert any(p.heatmap_score >= 14.0 for p in peaks)


def test_reframer_smart_split_with_corner_facecam_and_fallback() -> None:
    reframer = FaceTrackingReframer(target_width=1080, target_height=1920, mode="smart_split")
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    # Paint warm skin-tone pixels inside the corner facecam box so skin validation passes
    frame[50:190, 60:180] = (140, 175, 220)  # BGR -> high Cr, medium Cb skin tone
    # Force corner face detection on synthetic frames (2 agreeing detections at frames 0 and 5)
    reframer._detect_faces = lambda _f: [(60.0, 50.0, 120.0, 140.0)]  # type: ignore[method-assign]
    for _ in range(6):
        out = reframer.reframe(frame)
    assert out.shape == (1920, 1080, 3)
    assert reframer.is_split_active is True

    # Without faces, smart_split falls back cleanly to fit_blur
    reframer_no_face = FaceTrackingReframer(target_width=1080, target_height=1920, mode="smart_split")
    reframer_no_face._detect_faces = lambda _f: []  # type: ignore[method-assign]
    out2 = reframer_no_face.reframe(frame)
    assert out2.shape == (1920, 1080, 3)
    assert reframer_no_face.is_split_active is False


def test_platform_metadata_and_tiktok_cta() -> None:
    clip = ClipRecord(
        campaign_id=1,
        source_id=1,
        start_sec=0.0,
        end_sec=28.0,
        title="POLİSTEN MOPEDLE KAÇTI!",
        description="Sizce yakalanmadan kaçabilir mi?",
        hashtags=["#Shorts", "#gta6", "#oyun"],
        hook_reason="Localized (tr, style=action_gaming, vo=True) from Clip #1",
    )
    cat_id, audio_lang = _infer_youtube_category_and_lang(clip)
    assert cat_id == "20"
    assert audio_lang == "tr"

    tk_caption = _format_tiktok_caption(clip)
    assert "POLİSTEN MOPEDLE KAÇTI!" in tk_caption
    assert "Sizce yakalanmadan kaçabilir mi?" in tk_caption
    assert "#gta6" in tk_caption


def test_scheduler_catch_up_window(tmp_path: Path) -> None:
    store = JsonStudioStore(tmp_path / "studio")
    acc = store.create_account(Account(name="TK", platform=Platform.TIKTOK, category="gaming"))
    vid = tmp_path / "c.mp4"
    vid.write_bytes(b"0" * 1024)
    store.create_post(
        ScheduledPost(account_id=acc.id, video_path=str(vid), title="Draft", status=PostStatus.DRAFT)
    )
    store.create_schedule(
        RecurringSchedule(account_id=acc.id, times_hhmm=["13:00"], enabled=True, auto_pick_drafts=True)
    )

    published: list[str] = []

    class _MockPub:
        def publish_post(self, post_id: str, dry_run: bool = False):
            p = store.get_post(post_id)
            assert p is not None
            p.status = PostStatus.PUBLISHED
            store.update_post(p.id, p)
            published.append(post_id)
            return p

    sched = StudioScheduler(store=store, publisher=_MockPub())
    # 13:18 is within the 45-min catch-up window of 13:00
    assert sched.run_once(now=datetime(2026, 12, 12, 13, 18, 0)) == {"published": 1, "failed": 0}
    # Second tick must not re-fire the same slot
    assert sched.run_once(now=datetime(2026, 12, 12, 13, 19, 0)) == {"published": 0, "failed": 0}
    assert len(published) == 1


def test_analytics_tracker_insights_and_studio_endpoints(tmp_path: Path) -> None:
    tracker = AnalyticsTracker(tmp_path / "studio" / "analytics.json")
    tracker.upsert(
        VideoMetrics(
            external_id="yt1",
            platform="youtube",
            title="SAVAŞ JETİ ÇALDI, TAKLA ATTI!",
            views=1200,
            likes=45,
            comments=8,
        )
    )
    insights = tracker.build_insights_prompt()
    assert "1200 views" in insights
    assert "SAVAŞ JETİ ÇALDI" in insights

    cfg = Settings(
        CLIPPER_DATA_DIR=tmp_path / "data",
        CLIPPER_DB_PATH=tmp_path / "data" / "clipper.db",
        CLIPPER_LLM_PROVIDER="heuristic",
    )
    app = create_studio_app(settings=cfg, studio_dir=tmp_path / "studio", start_scheduler=False)
    client = TestClient(app)

    res_get = client.get("/api/analytics")
    assert res_get.status_code == 200
    assert len(res_get.json()["metrics"]) == 1
    assert "SAVAŞ JETİ" in res_get.json()["insights"]

    res_rec = client.post(
        "/api/analytics/record",
        json={"external_id": "tk99", "platform": "tiktok", "title": "MOPED KAÇIŞI", "views": 410, "likes": 19},
    )
    assert res_rec.status_code == 201
    assert len(client.get("/api/analytics").json()["metrics"]) == 2
