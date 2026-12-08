"""Single-pass 9:16 vertical clip renderer using OpenCV + Pillow + FFmpeg VideoToolbox."""

from __future__ import annotations

import logging
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2

from clipper.models import WordTimestamp
from clipper.rendering.captions import build_caption_timeline, render_hook_banner
from clipper.rendering.reframer import FaceTrackingReframer

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def detect_video_encoder() -> str:
    """Detect hardware H.264 encoder (h264_videotoolbox on Apple Silicon), else libx264."""
    try:
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        if "h264_videotoolbox" in out:
            return "h264_videotoolbox"
    except Exception:
        pass
    return "libx264"


class ClipRenderer:
    """Renders 1080x1920 9:16 Shorts with smooth face tracking and karaoke captions."""

    def __init__(
        self,
        target_width: int = 1080,
        target_height: int = 1920,
        target_fps: int = 30,
        encoder: str = "auto",
        frame_mode: str = "fit_blur",
    ) -> None:
        self.target_width = target_width
        self.target_height = target_height
        self.target_fps = target_fps
        self.encoder = detect_video_encoder() if encoder == "auto" else encoder
        self.frame_mode = frame_mode

    def render_clip(
        self,
        source_video_path: Path,
        output_path: Path,
        start_sec: float,
        end_sec: float,
        words: list[WordTimestamp] | None = None,
        hook_banner: str | None = None,
    ) -> Path:
        """Render [start_sec, end_sec] from source_video_path into output_path."""
        duration = max(0.5, end_sec - start_sec)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(source_video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open source video: {source_video_path}")

        src_fps = cap.get(cv2.CAP_PROP_FPS) or float(self.target_fps)
        out_fps = min(src_fps, float(self.target_fps)) if src_fps > 0 else float(self.target_fps)
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

        reframer = FaceTrackingReframer(
            target_width=self.target_width,
            target_height=self.target_height,
            mode=self.frame_mode,
        )
        captions = build_caption_timeline(
            words=words or [],
            clip_start_sec=start_sec,
            clip_end_sec=end_sec,
            target_width=self.target_width,
            target_height=self.target_height,
        )
        banner_bgr = banner_alpha = None
        banner_y = 0
        if hook_banner and self.frame_mode == "fit_blur":
            banner_bgr, banner_alpha, banner_y = render_hook_banner(
                hook_banner,
                target_width=self.target_width,
                target_height=self.target_height,
            )

        encoder_args = (
            ["-c:v", "h264_videotoolbox", "-b:v", "6M"]
            if self.encoder == "h264_videotoolbox"
            else ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]
        )

        ffmpeg_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.target_width}x{self.target_height}",
            "-r",
            f"{out_fps:.3f}",
            "-i",
            "pipe:0",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(source_video_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            *encoder_args,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_path),
        ]

        logger.info(
            "Rendering clip %.1fs-%.1fs (%s) -> %s",
            start_sec,
            end_sec,
            self.encoder,
            output_path.name,
        )

        proc = subprocess.Popen(
            ffmpeg_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        total_out_frames = max(1, int(round(duration * out_fps)))
        frame_step = max(1, int(round(src_fps / out_fps))) if src_fps > out_fps * 1.25 else 1
        written = 0
        src_idx = 0

        try:
            assert proc.stdin is not None
            while written < total_out_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                if src_idx % frame_step != 0:
                    src_idx += 1
                    continue
                src_idx += 1

                vertical = reframer.reframe(frame)
                if banner_bgr is not None and banner_alpha is not None and banner_y > 0:
                    bh = banner_bgr.shape[0]
                    y2 = min(banner_y + bh, vertical.shape[0])
                    ah = y2 - banner_y
                    if ah > 0:
                        roi = vertical[banner_y:y2, :].astype("float32")
                        blended = banner_bgr[:ah].astype("float32") * banner_alpha[:ah] + roi * (
                            1.0 - banner_alpha[:ah]
                        )
                        vertical[banner_y:y2, :] = blended.clip(0, 255).astype("uint8")
                t_rel = written / out_fps
                captions.composite_onto(vertical, t_rel)
                proc.stdin.write(vertical.tobytes())
                written += 1
        finally:
            cap.release()
            if proc.stdin:
                proc.stdin.close()
            stderr_output = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
            ret = proc.wait()

        if ret != 0:
            raise RuntimeError(f"FFmpeg render failed (exit {ret}):\n{stderr_output[-1200:]}")
        if written == 0:
            raise RuntimeError(f"No frames rendered for segment {start_sec}-{end_sec}")
        return output_path
