"""Smooth 9:16 vertical reframing with OpenCV face tracking and EMA camera stabilization."""

from __future__ import annotations

import cv2
import numpy as np


class FaceTrackingReframer:
    """Reframes horizontal video into 9:16 using either 'fit_blur' (full 16:9 preserved) or 'fill' (face-tracked crop)."""

    def __init__(
        self,
        target_width: int = 1080,
        target_height: int = 1920,
        smoothing_alpha: float = 0.12,
        detect_every_n_frames: int = 5,
        mode: str = "fit_blur",
    ) -> None:
        self.target_width = target_width
        self.target_height = target_height
        self.target_aspect = target_width / target_height
        self.smoothing_alpha = smoothing_alpha
        self.detect_every_n_frames = max(1, detect_every_n_frames)
        self.mode = mode

        self._face_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            cascade = cv2.CascadeClassifier(cascade_path)
            if not cascade.empty():
                self._face_cascade = cascade
        self._smoothed_cx: float | None = None
        self._frame_counter = 0

    def reset(self) -> None:
        self._smoothed_cx = None
        self._frame_counter = 0

    def _detect_face_center_x(self, frame_bgr: np.ndarray) -> float | None:
        if self._face_cascade is None:
            return None
        h, w = frame_bgr.shape[:2]
        scale = 320.0 / max(w, 1)
        small = cv2.resize(frame_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.15,
            minNeighbors=5,
            minSize=(24, 24),
        )
        if len(faces) == 0:
            return None
        # Pick the largest detected face (dominant speaker)
        x, _y, fw, _fh = max(faces, key=lambda rect: rect[2] * rect[3])
        return (x + fw / 2.0) / scale

    def _reframe_fit_blur(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Preserve 100% of the wide frame centered over a darkened blurred 9:16 background with subtle motion."""
        import math

        h, w = frame_bgr.shape[:2]

        # Fast blurred background: downscale -> blur -> upscale to 9:16
        crop_w = min(w, int(round(h * self.target_aspect)))
        x1 = max(0, (w - crop_w) // 2)
        bg_crop = frame_bgr[0:h, x1 : x1 + crop_w]
        bg_small = cv2.resize(bg_crop, (135, 240), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(bg_small, (21, 21), 0)
        bg = cv2.resize(bg_small, (self.target_width, self.target_height), interpolation=cv2.INTER_LINEAR)
        bg = (bg.astype(np.float32) * 0.40).astype(np.uint8)

        # Subtle breathing micro-zoom (1.00x -> 1.04x) for visual polish & originality
        zoom = 1.0 + 0.02 * (1.0 - math.cos(self._frame_counter * 0.05))
        if zoom > 1.001:
            zw = max(2, int(round(w / zoom)))
            zh = max(2, int(round(h / zoom)))
            zx1 = max(0, (w - zw) // 2)
            zy1 = max(0, (h - zh) // 2)
            src_fg = frame_bgr[zy1 : zy1 + zh, zx1 : zx1 + zw]
        else:
            src_fg = frame_bgr

        # Scale full source frame to fit 100% of target_width
        fg_w = self.target_width
        fg_h = max(1, int(round(h * (fg_w / max(w, 1)))))
        if fg_h > self.target_height:
            fg_h = self.target_height
            fg_w = max(1, int(round(w * (fg_h / max(h, 1)))))

        fg = cv2.resize(
            src_fg,
            (fg_w, fg_h),
            interpolation=cv2.INTER_AREA if src_fg.shape[1] >= fg_w else cv2.INTER_CUBIC,
        )
        self._frame_counter += 1
        y_off = (self.target_height - fg_h) // 2
        x_off = (self.target_width - fg_w) // 2
        bg[y_off : y_off + fg_h, x_off : x_off + fg_w] = fg
        return bg

    def reframe(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Convert a single BGR frame into 9:16 target dimensions."""
        h, w = frame_bgr.shape[:2]
        src_aspect = w / max(h, 1)

        if self.mode == "fit_blur" and src_aspect > self.target_aspect * 1.1:
            return self._reframe_fit_blur(frame_bgr)

        if self._smoothed_cx is None:
            self._smoothed_cx = w / 2.0

        if self._frame_counter % self.detect_every_n_frames == 0:
            detected_cx = self._detect_face_center_x(frame_bgr)
            if detected_cx is not None:
                # Apply deadband to avoid micro-jitter when speaker barely moves
                if abs(detected_cx - self._smoothed_cx) > w * 0.02:
                    self._smoothed_cx = (
                        self.smoothing_alpha * detected_cx
                        + (1.0 - self.smoothing_alpha) * self._smoothed_cx
                    )
        self._frame_counter += 1

        src_aspect = w / max(h, 1)
        if src_aspect > self.target_aspect:
            # Horizontal source -> vertical crop
            crop_h = h
            crop_w = int(round(h * self.target_aspect))
            crop_w = min(crop_w, w)
            x1 = int(round(self._smoothed_cx - crop_w / 2.0))
            x1 = max(0, min(x1, w - crop_w))
            cropped = frame_bgr[0:crop_h, x1 : x1 + crop_w]
        else:
            # Already vertical or taller -> center vertical crop
            crop_w = w
            crop_h = int(round(w / self.target_aspect))
            crop_h = min(crop_h, h)
            y1 = max(0, (h - crop_h) // 2)
            cropped = frame_bgr[y1 : y1 + crop_h, 0:crop_w]

        return cv2.resize(
            cropped,
            (self.target_width, self.target_height),
            interpolation=cv2.INTER_AREA if cropped.shape[1] >= self.target_width else cv2.INTER_CUBIC,
        )
