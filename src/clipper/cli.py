"""Command-line interface for the AI Clipping Agent."""

from __future__ import annotations

import logging

import typer
import uvicorn
from rich.console import Console
from rich.table import Table

from clipper.config import Settings
from clipper.models import Campaign, ClipStatus, Platform
from clipper.pipeline import ClippingPipeline
from clipper.review_ui import create_review_app

app = typer.Typer(
    name="clipper",
    help="Production-ready AI Clipping Agent for campaign discovery, 9:16 video processing, and YouTube Shorts publishing.",
    no_args_is_help=True,
)
campaign_app = typer.Typer(help="Manage licensed clipping campaigns.")
app.add_typer(campaign_app, name="campaign")

console = Console()


def _get_pipeline() -> ClippingPipeline:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    return ClippingPipeline(Settings())


@app.command()
def status() -> None:
    """Show runtime configuration, active hardware encoder, and database stats."""
    pipe = _get_pipeline()
    stats = pipe.db.get_stats()
    table = Table(title="AI Clipping Agent — Status")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold")
    table.add_row(
        "LLM Provider",
        f"{pipe.settings.resolved_llm_provider()} ({pipe.settings.resolved_llm_model()})",
    )
    table.add_row("Video Encoder", pipe.renderer.encoder)
    table.add_row("Database", str(pipe.settings.db_path))
    table.add_row("Active Campaigns", str(stats["active_campaigns"]))
    table.add_row("Ingested Sources", str(stats["sources"]))
    table.add_row("Clips Total", str(stats["clips_total"]))
    table.add_row("Pending Review", str(stats["clips_pending_review"]))
    table.add_row("Approved", str(stats["clips_approved"]))
    table.add_row("Published", str(stats["clips_published"]))
    table.add_row(
        "YouTube Uploads Today",
        f"{pipe.db.count_publications_today(Platform.YOUTUBE)}/{pipe.settings.youtube_daily_upload_limit}",
    )
    console.print(table)


@app.command()
def discover(
    local_only: bool = typer.Option(
        False, "--local-only", help="Only load campaigns from campaigns.yaml (skip remote scraping)."
    ),
    platform: Platform = typer.Option(
        Platform.YOUTUBE, "--platform", "-p", help="Target platform (youtube | tiktok | instagram)."
    ),
) -> None:
    """Discover and score active clipping campaigns."""
    pipe = _get_pipeline()
    campaigns = pipe.discover_campaigns(include_remote=not local_only, target_platform=platform)
    if not campaigns:
        console.print("[yellow]No active campaigns matched your CPM/budget filters.[/yellow]")
        return

    table = Table(title=f"Discovered Campaigns ({len(campaigns)})")
    table.add_column("ID", style="cyan")
    table.add_column("Score", style="green")
    table.add_column("Brand")
    table.add_column("Title")
    table.add_column("CPM ($)")
    table.add_column("Remaining ($)")
    table.add_column("Provider", style="dim")
    for c in campaigns:
        table.add_row(
            str(c.id),
            f"{c.opportunity_score:.1f}",
            c.brand,
            c.title[:48],
            f"${c.cpm_usd:.2f}",
            f"${c.remaining_budget_usd:,.0f}",
            c.provider,
        )
    console.print(table)


@campaign_app.command("list")
def campaign_list() -> None:
    """List saved campaigns ordered by opportunity score."""
    pipe = _get_pipeline()
    campaigns = pipe.db.list_campaigns(active_only=True)
    table = Table(title="Saved Campaigns")
    table.add_column("ID", style="cyan")
    table.add_column("Score", style="green")
    table.add_column("Brand")
    table.add_column("Title")
    table.add_column("CPM ($)")
    table.add_column("Budget Left ($)")
    for c in campaigns:
        table.add_row(
            str(c.id),
            f"{c.opportunity_score:.1f}",
            c.brand,
            c.title[:50],
            f"${c.cpm_usd:.2f}",
            f"${c.remaining_budget_usd:,.0f}",
        )
    console.print(table)


@campaign_app.command("add")
def campaign_add(
    external_id: str = typer.Option(..., "--id", help="Unique campaign slug/ID."),
    title: str = typer.Option(..., "--title", help="Campaign title."),
    brand: str = typer.Option(..., "--brand", help="Brand or creator name."),
    cpm: float = typer.Option(1.5, "--cpm", help="Payout per 1,000 views in USD."),
    budget: float = typer.Option(5000.0, "--budget", help="Remaining campaign budget in USD."),
    brief: str = typer.Option("", "--brief", help="Campaign rules and content brief."),
    hashtag: list[str] = typer.Option(["#Shorts"], "--hashtag", help="Required hashtag(s)."),
) -> None:
    """Register a licensed clipping campaign manually."""
    pipe = _get_pipeline()
    saved = pipe.add_campaign(
        Campaign(
            external_id=external_id,
            provider="cli",
            title=title,
            brand=brand,
            cpm_usd=cpm,
            total_budget_usd=budget,
            remaining_budget_usd=budget,
            required_hashtags=hashtag,
            brief=brief,
        )
    )
    console.print(
        f"[green]Saved campaign #{saved.id}[/green] ({saved.title}) — Opportunity Score: {saved.opportunity_score:.1f}"
    )


@app.command("find-sources")
def find_sources(
    campaign_id: int = typer.Option(..., "--campaign", "-c", help="Target campaign ID."),
    limit: int = typer.Option(5, "--limit", "-n", help="Max source videos to find."),
    min_duration: int = typer.Option(
        180, "--min-duration", help="Minimum source video duration in seconds."
    ),
) -> None:
    """Automatically find long-form source videos for a discovered campaign."""
    pipe = _get_pipeline()
    sources = pipe.find_campaign_sources(
        campaign_id=campaign_id, limit=limit, min_duration_sec=min_duration
    )
    if not sources:
        console.print("[yellow]No matching long-form source videos found.[/yellow]")
        return

    table = Table(title=f"Discovered Source Videos for Campaign #{campaign_id}")
    table.add_column("#", style="cyan")
    table.add_column("Channel")
    table.add_column("Duration")
    table.add_column("Title")
    table.add_column("URL", style="blue")
    for idx, src in enumerate(sources, start=1):
        mins = f"{int(src.duration_sec // 60)}m {int(src.duration_sec % 60):02d}s" if src.duration_sec else "-"
        table.add_row(str(idx), src.channel[:24], mins, src.title[:44], src.url)
    console.print(table)


@app.command()
def process(
    campaign_id: int = typer.Option(..., "--campaign", "-c", help="Target campaign ID."),
    source: str = typer.Option(..., "--source", "-s", help="Licensed source video URL or local path."),
    max_clips: int = typer.Option(3, "--max-clips", "-n", help="Maximum clips to generate."),
) -> None:
    """Ingest, transcribe, select viral moments, and render 9:16 captioned Shorts."""
    pipe = _get_pipeline()
    clips = pipe.process_source(campaign_id=campaign_id, source_url=source, max_clips=max_clips)
    if not clips:
        console.print("[yellow]No clips were rendered.[/yellow]")
        return

    table = Table(title=f"Rendered Clips ({len(clips)})")
    table.add_column("ID", style="cyan")
    table.add_column("Status")
    table.add_column("Score", style="green")
    table.add_column("Compliance")
    table.add_column("Duration")
    table.add_column("Title")
    table.add_column("File", style="dim")
    for clip in clips:
        table.add_row(
            str(clip.id),
            clip.status.value,
            str(clip.virality_score),
            "PASS" if clip.compliance_passed else "FAIL",
            f"{clip.end_sec - clip.start_sec:.1f}s",
            clip.title[:40],
            clip.output_path,
        )
    console.print(table)


@app.command()
def clips(
    status_filter: ClipStatus | None = typer.Option(None, "--status", help="Filter by clip status."),
) -> None:
    """List generated clips in the database."""
    pipe = _get_pipeline()
    items = pipe.db.list_clips(status=status_filter)
    table = Table(title=f"Clips ({len(items)})")
    table.add_column("ID", style="cyan")
    table.add_column("Campaign")
    table.add_column("Status")
    table.add_column("Score")
    table.add_column("Compliance")
    table.add_column("Title")
    for clip in items:
        table.add_row(
            str(clip.id),
            str(clip.campaign_id),
            clip.status.value,
            str(clip.virality_score),
            "PASS" if clip.compliance_passed else "FAIL",
            clip.title[:48],
        )
    console.print(table)


@app.command()
def localize(
    clip_id: int = typer.Option(..., "--clip", "-c", help="Existing clip ID to localize."),
    lang: str = typer.Option("tr", "--lang", "-l", help="Target language code (e.g. tr)."),
    style: str = typer.Option(
        "auto",
        "--style",
        help="Editorial mode: auto | action_gaming (4s intro VO) | educational_talk (full translated subtitles) | music_edit.",
    ),
    voiceover: bool | None = typer.Option(
        None,
        "--voiceover/--no-voiceover",
        help="Force voiceover on/off (default: auto based on detected content style).",
    ),
    voice: str | None = typer.Option(
        None, "--voice", help="Optional edge-tts voice name (default: en-US-AndrewMultilingualNeural)."
    ),
    title_override: str | None = typer.Option(None, "--title", help="Optional custom hook banner title."),
    script_override: str | None = typer.Option(None, "--script", help="Optional custom 3-4s intro narration script."),
    desc_override: str | None = typer.Option(None, "--desc", help="Optional custom description."),
    tags_override: str | None = typer.Option(None, "--tags", help="Optional space-separated hashtags."),
) -> None:
    """Create a content-aware localized clip (auto-selects intro VO vs full translated subtitles)."""
    from pathlib import Path

    from clipper.intelligence.translator import (
        ContentStyle,
        LocalizedClipContent,
        localize_clip,
    )
    from clipper.models import ClipRecord, Transcript
    from clipper.rendering.voiceover import synthesize_voiceover

    pipe = _get_pipeline()
    orig = pipe.db.get_clip(clip_id)
    if orig is None:
        console.print(f"[red]Clip #{clip_id} not found.[/red]")
        raise typer.Exit(code=1)

    source = pipe.db.get_source(orig.source_id)
    if source is None or not source.transcript_path or not Path(source.transcript_path).exists():
        console.print(f"[red]Source video or transcript missing for clip #{clip_id}.[/red]")
        raise typer.Exit(code=1)

    campaign = pipe.db.get_campaign(orig.campaign_id)
    transcript = Transcript.model_validate_json(
        Path(source.transcript_path).read_text(encoding="utf-8")
    )
    if title_override and script_override:
        parsed_tags = [
            (t if t.startswith("#") else f"#{t}")
            for t in (tags_override or "#Shorts #keşfet #viral").split()
            if t.strip()
        ]
        localized = LocalizedClipContent(
            style=ContentStyle.ACTION_GAMING,
            title=title_override.strip(),
            description=(desc_override or script_override).strip(),
            hashtags=parsed_tags,
            words=[],
            narration_script=script_override.strip(),
            use_intro_voiceover=True,
        )
    else:
        channel_insights = ""
        try:
            from clipper.analytics import AnalyticsTracker

            channel_insights = AnalyticsTracker(
                pipe.settings.data_dir / "studio" / "analytics.json"
            ).build_insights_prompt()
        except Exception:
            channel_insights = ""
        localized = localize_clip(
            settings=pipe.settings,
            title=orig.title,
            description=orig.description,
            hashtags=orig.hashtags,
            words=transcript.words,
            start_sec=orig.start_sec,
            end_sec=orig.end_sec,
            target_lang=lang,
            campaign=campaign,
            style=style,
            channel_insights=channel_insights,
        )

    should_vo = localized.use_intro_voiceover if voiceover is None else voiceover
    new_clip = pipe.db.create_clip(
        ClipRecord(
            campaign_id=orig.campaign_id,
            source_id=orig.source_id,
            start_sec=orig.start_sec,
            end_sec=orig.end_sec,
            title=localized.title,
            description=localized.description,
            hashtags=localized.hashtags,
            hook_reason=f"Localized ({lang}, style={localized.style.value}, vo={should_vo}) from Clip #{orig.id}",
            virality_score=orig.virality_score,
            compliance_passed=orig.compliance_passed,
            compliance_notes=orig.compliance_notes,
            status=ClipStatus.CANDIDATE,
        )
    )
    assert new_clip.id is not None

    vo_path: Path | None = None
    vo_dur: float | None = None
    caption_words = localized.words
    if should_vo and localized.narration_script:
        vo_file = pipe.settings.tmp_dir / f"vo_clip{new_clip.id}_{lang}.mp3"
        vo_path, vo_words, vo_dur = synthesize_voiceover(
            text=localized.narration_script,
            output_path=vo_file,
            lang=lang,
            voice=voice,
            clip_start_offset=orig.start_sec,
        )
        # Keep caption continuity after the 3-4s Turkish intro instead of dropping to empty frames
        vo_cutoff = orig.start_sec + (vo_dur or 3.8) + 0.25
        tail_words = [
            w for w in transcript.words if w.start >= vo_cutoff and w.end <= orig.end_sec
        ]
        caption_words = [*(vo_words or localized.words), *tail_words]

    out_path = pipe.settings.renders_dir / f"camp{orig.campaign_id}_clip{new_clip.id}_{lang}.mp4"
    pipe.renderer.render_clip(
        source_video_path=Path(source.local_video_path),
        output_path=out_path,
        start_sec=orig.start_sec,
        end_sec=orig.end_sec,
        words=caption_words,
        hook_banner=localized.title,
        voiceover_path=vo_path,
        voiceover_duration_sec=vo_dur,
    )
    pipe.db.update_clip_status(new_clip.id, ClipStatus.PENDING_REVIEW, output_path=str(out_path))
    console.print(
        f"[green]Created localized ({lang}, {localized.style.value}) Clip #{new_clip.id}[/green] -> {out_path}"
    )
    console.print(f"[bold yellow]Title :[/bold yellow] {localized.title}")
    console.print(f"[bold yellow]Desc  :[/bold yellow] {localized.description}")
    console.print(f"[bold yellow]Tags  :[/bold yellow] {' '.join(localized.hashtags)}")


@app.command()
def approve(clip_id: int = typer.Argument(..., help="Clip ID to approve for publishing.")) -> None:
    """Approve a clip in the review queue."""
    pipe = _get_pipeline()
    updated = pipe.db.update_clip_status(clip_id, ClipStatus.APPROVED)
    if not updated:
        console.print(f"[red]Clip #{clip_id} not found.[/red]")
        raise typer.Exit(code=1)
    console.print(f"[green]Clip #{clip_id} approved.[/green]")


@app.command()
def publish(
    clip_id: int = typer.Option(..., "--clip", help="Clip ID to publish."),
    platform: Platform = typer.Option(Platform.YOUTUBE, "--platform", help="Target platform."),
    privacy: str | None = typer.Option(None, "--privacy", help="public | unlisted | private"),
    publish_at: str | None = typer.Option(
        None, "--publish-at", help="Optional RFC3339 schedule time (e.g. 2026-12-08T18:00:00Z)."
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Validate everything without uploading."),
    force: bool = typer.Option(False, "--force", help="Bypass approval/compliance gate."),
) -> None:
    """Publish an approved clip to YouTube Shorts (or Phase-2 platforms)."""
    pipe = _get_pipeline()
    result = pipe.publish_clip(
        clip_id=clip_id,
        platform=platform,
        privacy_status=privacy,
        publish_at=publish_at,
        dry_run=dry_run,
        force=force,
    )
    prefix = "[DRY RUN] " if result.dry_run else ""
    console.print(
        f"[green]{prefix}Published clip #{clip_id} to {result.platform.value}[/green] -> {result.published_url} ({result.privacy_status})"
    )
    if result.platform == Platform.TIKTOK:
        clip_obj = pipe.db.get_clip(clip_id)
        if clip_obj:
            import subprocess

            tags = " ".join(t if t.startswith("#") else f"#{t}" for t in clip_obj.hashtags[:10])
            caption_block = f"{clip_obj.title}\n{clip_obj.description}\n{tags}"
            try:
                subprocess.run(["pbcopy"], input=caption_block.encode("utf-8"), check=False)
                console.print("[dim](TikTok açıklaması otomatik olarak panoya kopyalandı)[/dim]")
            except FileNotFoundError:
                pass
            console.print("\n[bold yellow]Ready-to-paste TikTok Caption:[/bold yellow]")
            console.print(caption_block)


@app.command()
def auth(
    port: int | None = typer.Option(
        None, "--port", help="Local callback port (default: 8765 for web clients, auto for desktop)."
    ),
) -> None:
    """Authenticate YouTube Data API v3 via OAuth 2.0 and store refresh token."""
    pipe = _get_pipeline()
    from clipper.publishing import YouTubePublisher

    yt = YouTubePublisher(pipe.settings, pipe.db)
    token_path = yt.authenticate(port=port)
    console.print(f"[green]YouTube OAuth authentication successful![/green] Token saved to {token_path}")


@app.command("auth-tiktok")
def auth_tiktok(
    scopes: str | None = typer.Option(
        None, "--scopes", help="Comma-separated TikTok scopes (default: user.info.basic,video.upload)."
    ),
) -> None:
    """Authenticate TikTok Content Posting API via OAuth 2.0 PKCE and store token."""
    pipe = _get_pipeline()
    from clipper.publishing import TikTokPublisher

    tk = TikTokPublisher(pipe.settings, pipe.db)

    def _prompt_for_code(auth_url: str) -> str:
        console.print("\n[cyan]Opening TikTok authorization URL in your browser:[/cyan]")
        console.print(auth_url)
        console.print(
            "\nAfter approving, copy the [bold yellow]code[/bold yellow] shown on the callback page and paste it below:"
        )
        return typer.prompt("Authorization code")

    token_path = tk.authenticate_interactive(code_callback=_prompt_for_code, scopes=scopes)
    console.print(f"[green]TikTok OAuth authentication successful![/green] Token saved to {token_path}")


@app.command()
def metrics(
    refresh: bool = typer.Option(False, "--refresh", help="Fetch fresh view/like/comment counts from platform APIs."),
) -> None:
    """Show closed-loop video performance metrics and AI prompt insights."""
    from clipper.analytics import AnalyticsTracker
    from clipper.studio.router import MultiAccountPublisher
    from clipper.studio.store import JsonStudioStore

    pipe = _get_pipeline()
    studio_dir = pipe.settings.data_dir / "studio"
    tracker = AnalyticsTracker(studio_dir / "analytics.json")
    if refresh:
        store = JsonStudioStore(studio_dir)
        publisher = MultiAccountPublisher(store=store, base_settings=pipe.settings, db=pipe.db)
        summary = tracker.refresh_from_studio(store=store, publisher=publisher)
        console.print(f"[cyan]Refreshed metrics -> updated={summary['updated']}, errors={summary['errors']}[/cyan]")

    rows = tracker.list_metrics()
    if not rows:
        console.print("[yellow]No metrics tracked yet. Record or publish + run `--refresh`.[/yellow]")
        return

    table = Table(title=f"Tracked Performance ({len(rows)})")
    table.add_column("Platform")
    table.add_column("Title", max_width=40)
    table.add_column("Views", justify="right")
    table.add_column("Likes", justify="right")
    table.add_column("Comments", justify="right")
    table.add_column("Score", justify="right")
    for m in rows[:20]:
        table.add_row(m.platform, m.title, str(m.views), str(m.likes), str(m.comments), f"{m.engagement_score:.1f}")
    console.print(table)
    insights = tracker.build_insights_prompt()
    if insights:
        console.print("\n[bold green]AI Prompt Insights:[/bold green]")
        console.print(insights)


@app.command()
def studio(
    host: str | None = typer.Option(None, "--host", help="Bind host."),
    port: int | None = typer.Option(None, "--port", help="Bind port."),
) -> None:
    """Launch the Multi-Account, JSON-backed ClipperStudio Control Panel with Calendar & Scheduler."""
    from clipper.studio.app import create_studio_app

    settings = Settings()
    bind_host = host or settings.review_host
    bind_port = port or settings.review_port
    console.print(
        f"[bold yellow]Starting ClipperStudio Control Panel[/bold yellow] at [cyan]http://{bind_host}:{bind_port}[/cyan]"
    )
    uvicorn.run(create_studio_app(settings=settings), host=bind_host, port=bind_port)


@app.command()
def review(
    host: str | None = typer.Option(None, "--host", help="Bind host."),
    port: int | None = typer.Option(None, "--port", help="Bind port."),
) -> None:
    """Launch the local FastAPI Review Dashboard."""
    pipe = _get_pipeline()
    bind_host = host or pipe.settings.review_host
    bind_port = port or pipe.settings.review_port
    console.print(f"[cyan]Starting Review Dashboard at http://{bind_host}:{bind_port}[/cyan]")
    uvicorn.run(create_review_app(pipe), host=bind_host, port=bind_port)
