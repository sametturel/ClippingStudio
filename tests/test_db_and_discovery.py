"""Tests for SQLite persistence and campaign discovery/scoring."""

from __future__ import annotations

import json
from pathlib import Path

from clipper.db import ClipperDB
from clipper.discovery import (
    ContentRewardsProvider,
    DiscoveryService,
    YamlCampaignProvider,
    score_campaign,
)
from clipper.models import (
    Campaign,
    ClipRecord,
    ClipStatus,
    Platform,
    PublicationRecord,
    SourceVideo,
)


def test_opportunity_scoring_and_platform_gate() -> None:
    strong = Campaign(
        external_id="strong",
        title="High CPM Podcast",
        cpm_usd=3.5,
        total_budget_usd=20000.0,
        remaining_budget_usd=18000.0,
        platforms=[Platform.YOUTUBE, Platform.TIKTOK],
    )
    tiktok_only = Campaign(
        external_id="tt-only",
        title="TikTok Exclusive",
        cpm_usd=4.0,
        total_budget_usd=20000.0,
        remaining_budget_usd=20000.0,
        platforms=[Platform.TIKTOK],
    )
    assert score_campaign(strong, Platform.YOUTUBE) > 80.0
    assert score_campaign(tiktok_only, Platform.YOUTUBE) == 0.0
    assert score_campaign(tiktok_only, Platform.TIKTOK) == 100.0


def test_content_rewards_html_and_json_parsing() -> None:
    provider = ContentRewardsProvider()
    next_data = {
        "props": {
            "pageProps": {
                "campaigns": [
                    {
                        "id": "cr-101",
                        "title": "SaaS Founder Clips",
                        "brand": "AcmeSaaS",
                        "cpm": 2.5,
                        "total_budget": 10000,
                        "spent_budget": 2000,
                        "platforms": ["youtube_shorts", "tiktok"],
                    }
                ]
            }
        }
    }
    html = f'<html><head><script id="__NEXT_DATA__" type="application/json">{json.dumps(next_data)}</script></head></html>'
    parsed = provider.parse_response(html, "text/html")
    assert len(parsed) == 1
    assert parsed[0].external_id == "cr-101"
    assert parsed[0].cpm_usd == 2.5
    assert parsed[0].remaining_budget_usd == 8000.0
    assert Platform.YOUTUBE in parsed[0].platforms


def test_yaml_discovery_and_db_idempotency(tmp_path: Path) -> None:
    yaml_file = tmp_path / "campaigns.yaml"
    yaml_file.write_text(
        """
campaigns:
  - external_id: "camp-a"
    title: "Creator A"
    brand: "Brand A"
    cpm_usd: 2.0
    total_budget_usd: 10000
    remaining_budget_usd: 9000
    platforms: ["youtube"]
  - external_id: "camp-low"
    title: "Low CPM"
    brand: "Brand B"
    cpm_usd: 0.2
    total_budget_usd: 1000
    remaining_budget_usd: 100
    platforms: ["youtube"]
""",
        encoding="utf-8",
    )
    service = DiscoveryService(
        providers=[YamlCampaignProvider(yaml_file)],
        min_cpm_usd=1.0,
        min_remaining_budget_usd=500.0,
    )
    found = service.discover()
    assert len(found) == 1
    assert found[0].external_id == "camp-a"

    db = ClipperDB(tmp_path / "test.db")
    c1 = db.upsert_campaign(found[0])
    c2 = db.upsert_campaign(found[0])
    assert c1.id == c2.id

    src = db.upsert_source(SourceVideo(campaign_id=c1.id, url="https://example.com/v1"))
    clip = db.create_clip(
        ClipRecord(
            campaign_id=c1.id,
            source_id=src.id,
            start_sec=0.0,
            end_sec=30.0,
            title="Hook Clip",
            virality_score=85,
            status=ClipStatus.APPROVED,
        )
    )
    db.record_publication(
        PublicationRecord(
            clip_id=clip.id,
            platform=Platform.YOUTUBE,
            external_video_id="yt123",
            published_url="https://youtube.com/shorts/yt123",
        )
    )
    assert db.count_publications_today(Platform.YOUTUBE) == 1
    assert db.get_stats()["active_campaigns"] == 1
