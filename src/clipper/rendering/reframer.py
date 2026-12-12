"""Smooth 9:16 vertical reframing with smart Facecam+Gameplay split layout, face tracking, and EMA stabilization."""

from __future__ import annotations

import math

import cv2
import numpy as np


class FaceTrackingReframer:
    """Reframes 16:9 video into 9:16 via 'smart_split' (facecam top + action bottom), 'fit_blur', or 'fill'."""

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
            for fname in (
                "haarcascade_frontalface_alt2.xml",
                "haarcascade_frontalface_default.xml",
            ):
                cascade_path = cv2.data.haarcascades + fname
                cascade = cv2.CascadeClassifier(cascade_path)
                if not cascade.empty():
                    self._face_cascade = cascade
                    break

        self._smoothed_cx: float | None = None
        self._frame_counter = 0
        # Locked corner facecam ROI (x1, y1, x2, y2) in source frame coordinates once confirmed
        self._facecam_roi: tuple[int, int, int, int] | None = None
        self._facecam_candidates: list[tuple[float, float, float, float]] = []
        self._facecam_checked = False
        self._split_top_h = int(self.target_height * 0.36)

    @property
    def is_split_active(self) -> bool:
        return self._facecam_roi is not None

    @property
    def split_divider_y(self) -> int:
        return self._split_top_h

    def reset(self) -> None:
        self._smoothed_cx = None
        self._frame_counter = 0
        self._facecam_roi = None
        self._facecam_candidates = []
        self._facecam_checked = False

    def _detect_faces(self, frame_bgr: np.ndarray) -> list[tuple[float, float, float, float]]:
        if self._face_cascade is None:
            return []
        h, w = frame_bgr.shape[:2]
        scale = 640.0 / max(w, 1)
        small = cv2.resize(frame_bgr, (max(1, int(w * scale)), max(1, int(h * scale))))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(18, 18),
        )
        return [
            (x / scale, y / scale, fw / scale, fh / scale)
            for (x, y, fw, fh) in faces
        ]

    def _detect_face_center_x(self, frame_bgr: np.ndarray) -> float | None:
        faces = self._detect_faces(frame_bgr)
        if not faces:
            return None
        x, _y, fw, _fh = max(faces, key=lambda rect: rect[2] * rect[3])
        return x + fw / 2.0

    @staticmethod
    def _skin_ratio(frame_bgr: np.ndarray, x: float, y: float, fw: float, fh: float) -> float:
        h, w = frame_bgr.shape[:2]
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(w, int(x + fw)), min(h, int(y + fh))
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return 0.0
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        mask = cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127))
        return float(np.mean(mask > 0))

    def _roi_still_has_facecam(self, frame_bgr: np.ndarray) -> bool:
        """Verify locked corner webcam ROI still contains skin tones or a visible face."""
        if self._facecam_roi is None:
            return False
        x1, y1, x2, y2 = self._facecam_roi
        h, w = frame_bgr.shape[:2]
        roi = frame_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]
        if roi.size == 0:
            return False
        # Real facecam boxes maintain at least 12% warm skin pixels across frames
        if self._skin_ratio(frame_bgr, x1, y1, x2 - x1, y2 - y1) >= 0.12:
            return True
        return bool(self._detect_faces(roi))

    def _try_lock_corner_facecam(self, frame_bgr: np.ndarray) -> None:
        """Detect a real streamer corner webcam with skin validation and periodic self-healing."""
        if self._facecam_roi is not None:
            # Self-heal if streamer hides/moves the webcam mid-clip
            if self._frame_counter % 30 == 0 and not self._roi_still_has_facecam(frame_bgr):
                self._facecam_roi = None
                self._facecam_candidates = []
                self._facecam_checked = False
            return

        if self._facecam_checked and self._frame_counter % 45 != 0:
            return
        if self._frame_counter % 5 != 0:
            return

        h, w = frame_bgr.shape[:2]
        faces = self._detect_faces(frame_bgr)
        if not faces:
            return

        for fx, fy, fw, fh in sorted(faces, key=lambda r: r[2] * r[3], reverse=True):
            cx = fx + fw / 2.0
            cy = fy + fh / 2.0
            in_horizontal_edge = cx < w * 0.30 or cx > w * 0.70
            reasonable_cam_size = fw < w * 0.25 and fh < h * 0.38
            if not (in_horizontal_edge and reasonable_cam_size):
                continue

            # Reject asphalt/car bumpers: require real human skin ratio (stricter in lower half)
            min_skin = 0.28 if cy < h * 0.50 else 0.42
            if self._skin_ratio(frame_bgr, fx, fy, fw, fh) < min_skin:
                continue

            matched = any(
                abs((px + pfw / 2.0) - cx) < w * 0.06 and abs((py + pfh / 2.0) - cy) < h * 0.08
                for px, py, pfw, pfh in self._facecam_candidates
            )
            if not matched:
                self._facecam_candidates.append((fx, fy, fw, fh))
                continue

            # Tight framing around the streamer's webcam box so neighboring game edges stay minimal
            pad_h = min(max(fh * 2.1, h * 0.22), h * 0.27)
            top_aspect = self.target_width / max(self._split_top_h, 1)
            pad_w = pad_h * top_aspect
            x1 = max(0, int(cx - pad_w / 2.0))
            y1 = max(0, int(cy - pad_h / 2.0))
            x2 = min(w, int(cx + pad_w / 2.0))
            y2 = min(h, int(cy + pad_h / 2.0))
            # Maintain exact top-panel aspect ratio so the streamer's face is never stretched
            rw = x2 - x1
            rh = y2 - y1
            if rw / max(rh, 1) > top_aspect:
                rw_new = int(round(rh * top_aspect))
                cx_box = (x1 + x2) // 2
                x1 = max(0, cx_box - rw_new // 2)
                x2 = min(w, x1 + rw_new)
            else:
                rh_new = int(round(rw / top_aspect))
                cy_box = (y1 + y2) // 2
                y1 = max(0, cy_box - rh_new // 2)
                y2 = min(h, y1 + rh_new)
            if (x2 - x1) >= 120 and (y2 - y1) >= 90:
                self._facecam_roi = (x1, y1, x2, y2)
                self._facecam_checked = True
                return

    def _reframe_smart_split(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Render top 36% cropped streamer facecam + bottom 64% zoomed gameplay in 9:16."""
        assert self._facecam_roi is not None
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = self._facecam_roi
        cam_crop = frame_bgr[max(0, y1) : min(h, y2), max(0, x1) : min(w, x2)]

        top_h = self._split_top_h
        bot_h = self.target_height - top_h
        top_panel = cv2.resize(cam_crop, (self.target_width, top_h), interpolation=cv2.INTER_CUBIC)

        # Bottom panel: center-weighted crop of gameplay with slight opening punch-in zoom
        punch = 1.06 if self._frame_counter < 20 else 1.0
        bot_aspect = self.target_width / max(bot_h, 1)
        crop_h = int(round(h / punch))
        crop_w = min(w, int(round(crop_h * bot_aspect)))
        gx1 = max(0, (w - crop_w) // 2)
        gy1 = max(0, (h - crop_h) // 2)
        game_crop = frame_bgr[gy1 : gy1 + crop_h, gx1 : gx1 + crop_w]
        bot_panel = cv2.resize(game_crop, (self.target_width, bot_h), interpolation=cv2.INTER_CUBIC)

        canvas = np.empty((self.target_height, self.target_width, 3), dtype=np.uint8)
        canvas[:top_h, :] = top_panel
        canvas[top_h:, :] = bot_panel
        # Crisp 4px dark divider between facecam and gameplay
        canvas[max(0, top_h - 2) : min(self.target_height, top_h + 2), :] = (18, 18, 22)
        self._frame_counter += 1
        return canvas

    def _reframe_fit_blur(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Preserve 100% of the wide frame centered over a darkened blurred 9:16 background with subtle motion."""
        h, w = frame_bgr.shape[:2]

        # Fast blurred background: downscale -> blur -> upscale to 9:16
        crop_w = min(w, int(round(h * self.target_aspect)))
        x1 = max(0, (w - crop_w) // 2)
        bg_crop = frame_bgr[0:h, x1 : x1 + crop_w]
        bg_small = cv2.resize(bg_crop, (135, 240), interpolation=cv2.INTER_AREA)
        bg_small = cv2.GaussianBlur(bg_small, (21, 21), 0)
        bg = cv2.resize(bg_small, (self.target_width, self.target_height), interpolation=cv2.INTER_LINEAR)
        bg = (bg.astype(np.float32) * 0.40).astype(np.uint8)

        # Opening 0.8s punch-in ease (1.07x -> 1.00x) + subtle breathing motion for retention
        intro_punch = max(0.0, 0.06 * (1.0 - self._frame_counter / 24.0)) if self._frame_counter < 24 else 0.0
        zoom = 1.0 + intro_punch + 0.02 * (1.0 - math.cos(self._frame_counter * 0.05))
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

        if self.mode == "smart_split" and src_aspect > self.target_aspect * 1.1:
            self._try_lock_corner_facecam(frame_bgr)
            if self._facecam_roi is not None:
                return self._reframe_smart_split(frame_bgr)
            return self._reframe_fit_blur(frame_bgr)

        if self.mode == "fit_blur" and src_aspect > self.target_aspect * 1.1:
            return self._reframe_fit_blur(frame_bgr)

        if self._smoothed_cx is None:
            self._smoothed_cx = w / 2.0

        if self._frame_counter % self.detect_every_n_frames == 0:
            detected_cx = self._detect_face_center_x(frame_bgr)
            if detected_cx is not None:
                if abs(detected_cx - self._smoothed_cx) > w * 0.02:
                    self._smoothed_cx = (
                        self.smoothing_alpha * detected_cx
                        + (1.0 - self.smoothing_alpha) * self._smoothed_cx
                    )
        self._frame_counter += 1

        if src_aspect > self.target_aspect:
            crop_h = h
            crop_w = int(round(h * self.target_aspect))
            crop_w = min(crop_w, w)
            x1 = int(round(self._smoothed_cx - crop_w / 2.0))
            x1 = max(0, min(x1, w - crop_w))
            cropped = frame_bgr[0:crop_h, x1 : x1 + crop_w]
        else:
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
