"""Video rendering: 9:16 face-tracking reframer, dynamic karaoke captions, and FFmpeg encoder."""

from clipper.rendering.captions import CaptionBand, CaptionTimeline, build_caption_timeline
from clipper.rendering.reframer import FaceTrackingReframer
from clipper.rendering.renderer import ClipRenderer, detect_video_encoder

__all__ = [
    "CaptionBand",
    "CaptionTimeline",
    "ClipRenderer",
    "FaceTrackingReframer",
    "build_caption_timeline",
    "detect_video_encoder",
]
