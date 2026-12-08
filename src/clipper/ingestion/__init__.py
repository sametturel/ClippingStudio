"""Source video ingestion (yt-dlp + local files + FFmpeg audio extraction)."""

from clipper.ingestion.downloader import MediaMetadata, SourceDownloader, probe_media

__all__ = ["MediaMetadata", "SourceDownloader", "probe_media"]
