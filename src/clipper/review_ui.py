"""Lightweight local FastAPI Review Dashboard for human-in-the-loop clip QA."""

from __future__ import annotations

from html import escape
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse

from clipper.models import ClipStatus, Platform
from clipper.pipeline import ClippingPipeline


def create_review_app(pipeline: ClippingPipeline) -> FastAPI:
    app = FastAPI(title="AI Clipping Agent — Review Dashboard")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        stats = pipeline.db.get_stats()
        clips = pipeline.db.list_clips()
        cards_html: list[str] = []

        for clip in clips:
            badge_color = {
                ClipStatus.PENDING_REVIEW: "#f59e0b",
                ClipStatus.APPROVED: "#10b981",
                ClipStatus.PUBLISHED: "#3b82f6",
                ClipStatus.REJECTED: "#ef4444",
                ClipStatus.FAILED: "#6b7280",
            }.get(clip.status, "#6b7280")
            comp_badge = (
                '<span class="pill ok">Compliance OK</span>'
                if clip.compliance_passed
                else f'<span class="pill err">Compliance Failed: {escape(clip.compliance_notes)}</span>'
            )
            video_tag = (
                f'<video controls preload="metadata" src="/media/{clip.id}"></video>'
                if clip.output_path and Path(clip.output_path).exists()
                else '<div class="empty">No rendered file</div>'
            )
            cards_html.append(
                f"""
                <article class="card">
                  <div class="video-wrap">{video_tag}</div>
                  <div class="meta">
                    <div class="row">
                      <span class="pill" style="background:{badge_color}">{clip.status.value}</span>
                      <span class="score">Score: {clip.virality_score}/100</span>
                      {comp_badge}
                    </div>
                    <h3>#{clip.id} — {escape(clip.title)}</h3>
                    <p class="muted">{escape(clip.hook_reason or clip.description)}</p>
                    <p class="tags">{escape(" ".join(clip.hashtags))}</p>
                    <p class="muted">{clip.start_sec:.1f}s – {clip.end_sec:.1f}s ({clip.end_sec - clip.start_sec:.1f}s)</p>
                    <div class="actions">
                      <form method="post" action="/clips/{clip.id}/approve"><button class="btn ok">Approve</button></form>
                      <form method="post" action="/clips/{clip.id}/reject"><button class="btn err">Reject</button></form>
                      <form method="post" action="/clips/{clip.id}/publish?platform=youtube&dry_run=true"><button class="btn">YT Dry-Run</button></form>
                      <form method="post" action="/clips/{clip.id}/publish?platform=tiktok&dry_run=false"><button class="btn">TikTok Draft</button></form>
                    </div>
                  </div>
                </article>
                """
            )

        body = "\n".join(cards_html) or '<p class="muted">No clips yet. Run `clipper process` first.</p>'
        return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>AI Clipping Agent — Review Queue</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0b0f17; color: #e5e7eb; margin: 0; padding: 28px; }}
    header {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 24px; border-bottom: 1px solid #1f2937; padding-bottom: 16px; }}
    .stats {{ display: flex; gap: 14px; font-size: 13px; color: #9ca3af; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr)); gap: 20px; }}
    .card {{ background: #111827; border: 1px solid #1f2937; border-radius: 14px; overflow: hidden; display: flex; flex-direction: column; }}
    .video-wrap {{ background: #000; display: flex; justify-content: center; }}
    video {{ width: 100%; max-height: 460px; object-fit: contain; }}
    .meta {{ padding: 16px; display: flex; flex-direction: column; gap: 8px; }}
    .row {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
    .pill {{ font-size: 11px; font-weight: 700; text-transform: uppercase; padding: 3px 8px; border-radius: 999px; color: #0b0f17; background: #9ca3af; }}
    .pill.ok {{ background: #10b981; }}
    .pill.err {{ background: #ef4444; color: #fff; }}
    .score {{ font-size: 12px; font-weight: 600; color: #fbbf24; }}
    h3 {{ margin: 4px 0 0; font-size: 16px; }}
    .muted {{ color: #9ca3af; font-size: 13px; margin: 0; }}
    .tags {{ color: #60a5fa; font-size: 12px; margin: 0; }}
    .actions {{ display: flex; gap: 8px; margin-top: 8px; }}
    .btn {{ border: 1px solid #374151; background: #1f2937; color: #fff; padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 12px; font-weight: 600; }}
    .btn.ok {{ background: #065f46; border-color: #10b981; }}
    .btn.err {{ background: #7f1d1d; border-color: #ef4444; }}
  </style>
</head>
<body>
  <header>
    <div>
      <h1 style="margin:0;font-size:22px;">AI Clipping Agent — Review Queue</h1>
    </div>
    <div class="stats">
      <span>Campaigns: <strong>{stats["active_campaigns"]}</strong></span>
      <span>Pending: <strong>{stats["clips_pending_review"]}</strong></span>
      <span>Approved: <strong>{stats["clips_approved"]}</strong></span>
      <span>Published: <strong>{stats["clips_published"]}</strong></span>
    </div>
  </header>
  <main class="grid">{body}</main>
</body>
</html>"""

    @app.get("/media/{clip_id}")
    def serve_media(clip_id: int) -> FileResponse:
        clip = pipeline.db.get_clip(clip_id)
        if not clip or not clip.output_path or not Path(clip.output_path).exists():
            raise HTTPException(status_code=404, detail="Clip media not found")
        return FileResponse(clip.output_path, media_type="video/mp4")

    @app.post("/clips/{clip_id}/approve")
    def approve_clip(clip_id: int) -> RedirectResponse:
        updated = pipeline.db.update_clip_status(clip_id, ClipStatus.APPROVED)
        if not updated:
            raise HTTPException(status_code=404, detail="Clip not found")
        return RedirectResponse(url="/", status_code=303)

    @app.post("/clips/{clip_id}/reject")
    def reject_clip(clip_id: int) -> RedirectResponse:
        updated = pipeline.db.update_clip_status(clip_id, ClipStatus.REJECTED)
        if not updated:
            raise HTTPException(status_code=404, detail="Clip not found")
        return RedirectResponse(url="/", status_code=303)

    @app.post("/clips/{clip_id}/publish")
    def publish_clip(
        clip_id: int,
        platform: Platform = Platform.YOUTUBE,
        dry_run: bool = True,
    ) -> dict:
        try:
            res = pipeline.publish_clip(
                clip_id=clip_id,
                platform=platform,
                dry_run=dry_run,
                force=dry_run,
            )
            return {
                "platform": res.platform.value,
                "video_id": res.external_video_id,
                "url": res.published_url,
                "privacy": res.privacy_status,
                "dry_run": res.dry_run,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
