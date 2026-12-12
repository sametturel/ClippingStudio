"""End-to-end idempotent orchestration pipeline for the AI Clipping Agent."""

from __future__ import annotations

import logging
from pathlib import Path

from clipper.config import Settings
from clipper.db import ClipperDB
from clipper.discovery import (
    ContentRewardsProvider,
    DiscoveredSource,
    DiscoveryService,
    SourceFinder,
    YamlCampaignProvider,
    score_campaign,
)
from clipper.ingestion import SourceDownloader
from clipper.intelligence import MomentSelector
from clipper.models import (
    Campaign,
    ClipRecord,
    ClipStatus,
    Platform,
    PublicationRecord,
    SourceStatus,
    SourceVideo,
)
from clipper.publishing import (
    InstagramPublisher,
    Publisher,
    PublishResult,
    TikTokPublisher,
    YouTubePublisher,
)
from clipper.rendering import ClipRenderer
from clipper.transcription import WhisperTranscriber

logger = logging.getLogger(__name__)


class ClippingPipeline:
    """Coordinates discovery, ingestion, transcription, AI selection, rendering, and publishing."""

    def __init__(
        self,
        settings: Settings | None = None,
        db: ClipperDB | None = None,
        downloader: SourceDownloader | None = None,
        transcriber: WhisperTranscriber | None = None,
        selector: MomentSelector | None = None,
        renderer: ClipRenderer | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.settings.ensure_dirs()
        self.db = db or ClipperDB(self.settings.db_path)
        self.downloader = downloader or SourceDownloader(self.settings.sources_dir)
        self.transcriber = transcriber or WhisperTranscriber(
            transcripts_dir=self.settings.transcripts_dir,
            backend=self.settings.whisper_backend,
            model_size=self.settings.whisper_model,
        )
        self.selector = selector or MomentSelector(self.settings)
        self.renderer = renderer or ClipRenderer(
            target_width=self.settings.target_width,
            target_height=self.settings.target_height,
            target_fps=self.settings.target_fps,
            encoder=self.settings.video_encoder,
            frame_mode=self.settings.frame_mode,
        )

    def discover_campaigns(
        self,
        include_remote: bool = True,
        target_platform: Platform = Platform.YOUTUBE,
    ) -> list[Campaign]:
        """Discover active campaigns from configured providers and persist to SQLite."""
        providers = [YamlCampaignProvider(self.settings.campaigns_yaml)]
        if include_remote:
            providers.append(ContentRewardsProvider())

        service = DiscoveryService(
            providers=providers,
            min_cpm_usd=self.settings.min_cpm_usd,
            min_remaining_budget_usd=self.settings.min_remaining_budget_usd,
            target_platform=target_platform,
        )
        discovered = service.discover()
        saved: list[Campaign] = []
        for camp in discovered:
            saved.append(self.db.upsert_campaign(camp))
        return saved

    def add_campaign(self, campaign: Campaign) -> Campaign:
        """Score and persist a manually registered licensed campaign."""
        campaign.opportunity_score = score_campaign(campaign, Platform.YOUTUBE)
        return self.db.upsert_campaign(campaign)

    def find_campaign_sources(
        self,
        campaign_id: int,
        limit: int = 5,
        min_duration_sec: int = 180,
    ) -> list[DiscoveredSource]:
        """Automatically discover fresh, high-performing long-form sources not yet processed."""
        campaign = self.db.get_campaign(campaign_id)
        if campaign is None:
            raise ValueError(f"Campaign {campaign_id} not found")
        already_processed = {s.url for s in self.db.list_sources()}
        finder = SourceFinder(min_duration_sec=min_duration_sec)
        found = finder.find_sources(campaign, limit=limit, exclude_urls=already_processed)
        if found:
            merged = list(dict.fromkeys([*campaign.allowed_sources, *(s.url for s in found)]))
            campaign.allowed_sources = merged
            self.db.upsert_campaign(campaign)
        return found

    def process_source(
        self,
        campaign_id: int,
        source_url: str,
        max_clips: int = 3,
    ) -> list[ClipRecord]:
        """Run ingest -> transcribe -> AI select -> 9:16 render for one licensed source."""
        campaign = self.db.get_campaign(campaign_id)
        if campaign is None:
            raise ValueError(f"Campaign {campaign_id} not found")

        # 1. Ingest licensed source video
        source = self.db.upsert_source(
            SourceVideo(campaign_id=campaign_id, url=source_url, status=SourceStatus.PENDING)
        )
        meta = self.downloader.ingest(source_url)
        source = self.db.upsert_source(
            SourceVideo(
                campaign_id=campaign_id,
                url=source_url,
                title=meta.title,
                duration_sec=meta.duration_sec,
                local_video_path=str(meta.video_path),
                local_audio_path=str(meta.audio_path),
                status=SourceStatus.DOWNLOADED,
            )
        )
        assert source.id is not None

        # 2. Transcribe with word-level timestamps (cached)
        transcript, transcript_path = self.transcriber.transcribe(
            meta.audio_path, cache_key=meta.audio_path.stem
        )
        source = self.db.upsert_source(
            source.model_copy(
                update={
                    "transcript_path": str(transcript_path),
                    "status": SourceStatus.TRANSCRIBED,
                }
            )
        )

        # 3. 4-signal virality detection (audio, pacing, heatmap, vision) + AI narrative + channel learnings
        channel_insights = ""
        try:
            from clipper.analytics import AnalyticsTracker

            channel_insights = AnalyticsTracker(
                self.settings.data_dir / "studio" / "analytics.json"
            ).build_insights_prompt()
        except Exception:
            channel_insights = ""

        candidates = self.selector.select(
            campaign,
            transcript,
            max_clips=max_clips,
            audio_path=Path(source.local_audio_path) if source.local_audio_path else None,
            heatmap=meta.heatmap,
            source_video_path=Path(source.local_video_path) if source.local_video_path else None,
            channel_insights=channel_insights,
        )
        if not candidates:
            logger.warning("No clip candidates selected for source %s", source_url)
            return []

        # 4. Render each candidate into 9:16 vertical MP4 with karaoke captions
        rendered_records: list[ClipRecord] = []
        for idx, cand in enumerate(candidates, start=1):
            clip = self.db.create_clip(
                ClipRecord(
                    campaign_id=campaign_id,
                    source_id=source.id,
                    start_sec=cand.start_sec,
                    end_sec=cand.end_sec,
                    title=cand.title,
                    description=cand.description,
                    hashtags=cand.hashtags,
                    hook_reason=cand.hook_reason,
                    virality_score=cand.virality_score,
                    compliance_passed=cand.compliance_passed,
                    compliance_notes=cand.compliance_notes,
                    status=ClipStatus.CANDIDATE,
                )
            )
            assert clip.id is not None
            out_path = self.settings.renders_dir / f"camp{campaign_id}_clip{clip.id}_{idx}.mp4"
            try:
                self.renderer.render_clip(
                    source_video_path=Path(source.local_video_path),
                    output_path=out_path,
                    start_sec=cand.start_sec,
                    end_sec=cand.end_sec,
                    words=transcript.words,
                    hook_banner=cand.title,
                )
                should_auto_approve = (
                    self.settings.auto_approve
                    and cand.compliance_passed
                    and cand.virality_score >= self.settings.auto_approve_min_score
                )
                next_status = (
                    ClipStatus.APPROVED if should_auto_approve else ClipStatus.PENDING_REVIEW
                )
                updated = self.db.update_clip_status(
                    clip.id, status=next_status, output_path=str(out_path)
                )
                if updated:
                    rendered_records.append(updated)
            except Exception as exc:
                logger.exception("Failed to render clip %s: %s", clip.id, exc)
                self.db.update_clip_status(clip.id, status=ClipStatus.FAILED)

        self.db.upsert_source(source.model_copy(update={"status": SourceStatus.PROCESSED}))
        return rendered_records

    def get_publisher(self, platform: Platform) -> Publisher:
        if platform == Platform.YOUTUBE:
            return YouTubePublisher(self.settings, self.db)
        if platform == Platform.TIKTOK:
            return TikTokPublisher(self.settings, self.db)
        if platform == Platform.INSTAGRAM:
            return InstagramPublisher()
        raise ValueError(f"Unsupported platform: {platform}")

    def publish_clip(
        self,
        clip_id: int,
        platform: Platform = Platform.YOUTUBE,
        privacy_status: str | None = None,
        publish_at: str | None = None,
        dry_run: bool = False,
        force: bool = False,
    ) -> PublishResult:
        """Publish an approved clip to the requested platform and log the publication."""
        clip = self.db.get_clip(clip_id)
        if clip is None:
            raise ValueError(f"Clip {clip_id} not found")
        if not force and clip.status not in (ClipStatus.APPROVED, ClipStatus.PUBLISHED):
            raise ValueError(
                f"Clip {clip_id} has status '{clip.status}'. Approve it first or pass force=True."
            )
        if not force and not clip.compliance_passed:
            raise ValueError(
                f"Clip {clip_id} failed compliance checks: {clip.compliance_notes}"
            )

        publisher = self.get_publisher(platform)
        result = publisher.publish(
            clip=clip,
            privacy_status=privacy_status,
            publish_at=publish_at,
            dry_run=dry_run,
        )

        if not dry_run:
            self.db.record_publication(
                PublicationRecord(
                    clip_id=clip_id,
                    platform=platform,
                    external_video_id=result.external_video_id,
                    published_url=result.published_url,
                    privacy_status=result.privacy_status,
                    status="published",
                )
            )
            self.db.update_clip_status(clip_id, ClipStatus.PUBLISHED)
        return result
