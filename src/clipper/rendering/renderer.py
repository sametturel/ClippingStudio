"""Frame-accurate 9:16 vertical clip renderer using FFmpeg decode pipe + Pillow + VideoToolbox + Quality Gate."""

from __future__ import annotations

import json
import logging
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from clipper.ingestion.downloader import probe_media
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


def verify_rendered_clip(
    output_path: Path,
    expected_duration: float,
    expected_width: int,
    expected_height: int,
) -> None:
    """Post-render Quality Gate: verify exact resolution, non-empty file, and A/V sync."""
    if not output_path.exists() or output_path.stat().st_size < 10_000:
        raise RuntimeError(f"Rendered clip missing or too small: {output_path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,duration,nb_frames",
        "-of",
        "json",
        str(output_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    streams = json.loads(res.stdout).get("streams", [])

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if video_stream is None:
        raise RuntimeError(f"Quality Gate failed: no video stream in {output_path}")

    w = int(video_stream.get("width") or 0)
    h = int(video_stream.get("height") or 0)
    if w != expected_width or h != expected_height:
        raise RuntimeError(
            f"Quality Gate failed: resolution {w}x{h} != expected {expected_width}x{expected_height}"
        )

    v_dur = float(video_stream.get("duration") or 0.0)
    if v_dur < max(1.0, expected_duration - 2.0):
        raise RuntimeError(
            f"Quality Gate failed: video cut short ({v_dur:.2f}s < expected {expected_duration:.2f}s)"
        )

    if audio_stream is not None:
        a_dur = float(audio_stream.get("duration") or 0.0)
        if a_dur > 0 and abs(v_dur - a_dur) > 1.2:
            raise RuntimeError(
                f"Quality Gate failed: A/V desync detected (video={v_dur:.2f}s, audio={a_dur:.2f}s)"
            )


class ClipRenderer:
    """Renders 1080x1920 9:16 Shorts via frame-accurate FFmpeg decode -> Pillow/OpenCV -> FFmpeg encode."""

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
        voiceover_path: Path | None = None,
        voiceover_duration_sec: float | None = None,
    ) -> Path:
        """Render [start_sec, end_sec] from source_video_path into output_path with Quality Gate."""
        duration = max(0.5, end_sec - start_sec)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        _src_dur, src_w, src_h, _src_fps = probe_media(source_video_path)
        if src_w <= 0 or src_h <= 0:
            raise RuntimeError(f"Failed to probe valid video dimensions for {source_video_path}")

        # Cap decode width to 1280 (even height) for fast, exact, memory-safe streaming
        if src_w > 1280:
            dec_w = 1280
            dec_h = max(2, int(round(src_h * (1280.0 / src_w))) & ~1)
        else:
            dec_w = src_w & ~1
            dec_h = src_h & ~1

        out_fps = float(self.target_fps)
        frame_bytes = dec_w * dec_h * 3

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
        if hook_banner and self.frame_mode in ("fit_blur", "smart_split"):
            banner_bgr, banner_alpha, banner_y = render_hook_banner(
                hook_banner,
                target_width=self.target_width,
                target_height=self.target_height,
            )

        # 1. Frame-accurate FFmpeg decoder (eliminates OpenCV keyframe seek & VFR drift bugs)
        decode_cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{duration:.3f}",
            "-i",
            str(source_video_path),
            "-vf",
            f"fps={out_fps:.3f},scale={dec_w}:{dec_h}:flags=lanczos",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]

        encoder_args = (
            ["-c:v", "h264_videotoolbox", "-b:v", "6M"]
            if self.encoder == "h264_videotoolbox"
            else ["-c:v", "libx264", "-preset", "fast", "-crf", "20"]
        )

        # 2. Hardware-accelerated FFmpeg encoder + dynamic timeline audio ducking for intro voiceover
        if voiceover_path and Path(voiceover_path).exists():
            duck_until = round((voiceover_duration_sec or 4.5) + 0.25, 2)
            audio_inputs = [
                "-ss",
                f"{start_sec:.3f}",
                "-t",
                f"{duration:.3f}",
                "-i",
                str(source_video_path),
                "-i",
                str(voiceover_path),
                "-filter_complex",
                (
                    f"[1:a]volume='if(lt(t,{duck_until}),0.16,min(1.0,0.16+(t-{duck_until})*1.6))':eval=frame[bg];"
                    "[2:a]volume=1.18[vo];"
                    "[bg][vo]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
                ),
                "-map",
                "0:v:0",
                "-map",
                "[aout]",
            ]
        else:
            audio_inputs = [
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
            ]

        encode_cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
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
            *audio_inputs,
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
            "Rendering clip %.1fs-%.1fs (%s, FFmpeg decode %dx%d) -> %s",
            start_sec,
            end_sec,
            self.encoder,
            dec_w,
            dec_h,
            output_path.name,
        )

        dec_proc = subprocess.Popen(
            decode_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        enc_proc = subprocess.Popen(
            encode_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

        written = 0
        frozen_pairs = 0
        prev_sample: np.ndarray | None = None

        try:
            assert dec_proc.stdout is not None
            assert enc_proc.stdin is not None
            while True:
                raw = dec_proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                frame = np.frombuffer(raw, dtype=np.uint8).reshape((dec_h, dec_w, 3))

                # Freeze/loop detector on every 15th frame
                if written % 15 == 0:
                    sample = frame[::16, ::16, 0].astype(np.int16)
                    if prev_sample is not None and float(np.mean(np.abs(sample - prev_sample))) < 0.25:
                        frozen_pairs += 1
                    prev_sample = sample

                vertical = reframer.reframe(frame)
                if banner_bgr is not None and banner_alpha is not None and banner_y > 0:
                    active_banner_y = (
                        max(16, reframer.split_divider_y - banner_bgr.shape[0] // 2)
                        if reframer.is_split_active
                        else banner_y
                    )
                    bh = banner_bgr.shape[0]
                    y2 = min(active_banner_y + bh, vertical.shape[0])
                    ah = y2 - active_banner_y
                    if ah > 0:
                        roi = vertical[active_banner_y:y2, :].astype(np.float32)
                        blended = banner_bgr[:ah].astype(np.float32) * banner_alpha[:ah] + roi * (
                            1.0 - banner_alpha[:ah]
                        )
                        vertical[active_banner_y:y2, :] = np.clip(blended, 0, 255).astype(np.uint8)

                t_rel = written / out_fps
                captions.composite_onto(vertical, t_rel)
                enc_proc.stdin.write(vertical.tobytes())
                written += 1
        finally:
            if dec_proc.stdout:
                dec_proc.stdout.close()
            if enc_proc.stdin:
                enc_proc.stdin.close()
            dec_err = dec_proc.stderr.read().decode("utf-8", errors="replace") if dec_proc.stderr else ""
            enc_err = enc_proc.stderr.read().decode("utf-8", errors="replace") if enc_proc.stderr else ""
            dec_ret = dec_proc.wait()
            enc_ret = enc_proc.wait()

        if dec_ret != 0:
            raise RuntimeError(f"FFmpeg decode failed (exit {dec_ret}):\n{dec_err[-800:]}")
        if enc_ret != 0:
            raise RuntimeError(f"FFmpeg encode failed (exit {enc_ret}):\n{enc_err[-800:]}")
        if written == 0:
            raise RuntimeError(f"No frames rendered for segment {start_sec}-{end_sec}")

        # Freeze sanity check (ignore very short synthetic tests < 2s)
        total_samples = max(1, written // 15)
        if duration >= 8.0 and total_samples >= 4 and (frozen_pairs / total_samples) > 0.85:
            raise RuntimeError(
                f"Quality Gate failed: video appears frozen ({frozen_pairs}/{total_samples} static intervals)"
            )

        # 3. Post-render Quality Gate (ffprobe resolution + duration + A/V sync)
        verify_rendered_clip(
            output_path=output_path,
            expected_duration=duration,
            expected_width=self.target_width,
            expected_height=self.target_height,
        )
        return output_path
