"""Multi-platform short-form video publishers."""

from clipper.publishing.base import Publisher, PublishResult
from clipper.publishing.stubs import InstagramPublisher
from clipper.publishing.tiktok import TikTokPublisher
from clipper.publishing.youtube import YouTubePublisher

__all__ = [
    "InstagramPublisher",
    "PublishResult",
    "Publisher",
    "TikTokPublisher",
    "YouTubePublisher",
]
