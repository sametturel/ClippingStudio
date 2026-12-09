"""OpusClip-style active-word karaoke caption generator rendered via Pillow RGBA bands."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from clipper.models import WordTimestamp

_FONT_CANDIDATES = [
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


@dataclass(frozen=True)
class CaptionBand:
    """Pre-rendered RGBA caption strip for a specific [start, end) time slice."""

    start_sec: float
    end_sec: float
    bgr: np.ndarray  # shape (band_h, width, 3), uint8
    alpha: np.ndarray  # shape (band_h, width, 1), float32 in [0, 1]


class CaptionTimeline:
    """Fast O(1)-amortized lookup of pre-rendered karaoke caption bands."""

    def __init__(self, bands: list[CaptionBand], y_offset: int) -> None:
        self.bands = bands
        self.y_offset = y_offset
        self._cursor = 0

    def reset(self) -> None:
        self._cursor = 0

    def composite_onto(self, frame_bgr: np.ndarray, t_sec: float) -> np.ndarray:
        """Alpha-blend the active caption band onto frame_bgr in place."""
        n = len(self.bands)
        if n == 0:
            return frame_bgr

        while self._cursor < n and self.bands[self._cursor].end_sec <= t_sec:
            self._cursor += 1
        if self._cursor >= n:
            return frame_bgr

        band = self.bands[self._cursor]
        if not (band.start_sec <= t_sec < band.end_sec):
            return frame_bgr

        bh, bw = band.bgr.shape[:2]
        y1 = self.y_offset
        y2 = min(y1 + bh, frame_bgr.shape[0])
        actual_h = y2 - y1
        if actual_h <= 0 or bw != frame_bgr.shape[1]:
            return frame_bgr

        roi = frame_bgr[y1:y2, 0:bw].astype(np.float32)
        alpha = band.alpha[:actual_h]
        fg = band.bgr[:actual_h].astype(np.float32)
        blended = fg * alpha + roi * (1.0 - alpha)
        frame_bgr[y1:y2, 0:bw] = np.clip(blended, 0, 255).astype(np.uint8)
        return frame_bgr


def _smart_upper(text: str) -> str:
    """Uppercase preserving Turkish dotted/dotless I rules when Turkish chars are present."""
    if any(ch in text for ch in "çğıöşüÇĞİÖŞÜ"):
        return text.replace("i", "İ").replace("ı", "I").upper()
    return text.upper()


def _render_caption_band(
    words: list[str],
    active_index: int,
    width: int,
    band_height: int,
    font_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Render a centered single-line karaoke caption that always fits within phone width."""
    img = Image.new("RGBA", (width, band_height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    display_words = [_smart_upper(w) for w in words]
    max_text_width = width - 96
    gap = 20
    pad_x = 16
    pad_y = 10

    # Auto-shrink font size if a 3-word group is wider than the 1080px safe area
    current_size = font_size
    font = _load_bold_font(current_size)
    while current_size > 28:
        bboxes = [draw.textbbox((0, 0), token, font=font, stroke_width=4) for token in display_words]
        widths = [b[2] - b[0] for b in bboxes]
        total_w = sum(widths) + gap * max(len(display_words) - 1, 0) + pad_x * 2
        if total_w <= max_text_width:
            break
        current_size -= 4
        font = _load_bold_font(current_size)

    bboxes = [draw.textbbox((0, 0), token, font=font, stroke_width=4) for token in display_words]
    widths = [b[2] - b[0] for b in bboxes]
    heights = [b[3] - b[1] for b in bboxes]
    total_w = sum(widths) + gap * max(len(display_words) - 1, 0)
    max_h = max(heights) if heights else 60

    x = max(48, (width - total_w) // 2)
    y = (band_height - max_h) // 2

    for idx, token in enumerate(display_words):
        tw = widths[idx]
        th = heights[idx]
        if idx == active_index:
            # Vibrant yellow pill highlight behind active spoken word
            pill_box = (x - pad_x, y - pad_y, x + tw + pad_x, y + th + pad_y + 6)
            draw.rounded_rectangle(pill_box, radius=18, fill=(255, 212, 0, 245))
            draw.text(
                (x, y),
                token,
                font=font,
                fill=(18, 18, 18, 255),
            )
        else:
            # Crisp white text with thick black outline for high contrast
            draw.text(
                (x, y),
                token,
                font=font,
                fill=(255, 255, 255, 255),
                stroke_width=5,
                stroke_fill=(0, 0, 0, 255),
            )
        x += tw + gap

    rgba = np.array(img, dtype=np.uint8)
    bgr = rgba[:, :, [2, 1, 0]]
    alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha


def build_caption_timeline(
    words: list[WordTimestamp],
    clip_start_sec: float,
    clip_end_sec: float,
    target_width: int = 1080,
    target_height: int = 1920,
    words_per_group: int = 3,
) -> CaptionTimeline:
    """Build a pre-rendered karaoke CaptionTimeline relative to [0, clip_duration]."""
    clipped = [
        WordTimestamp(
            word=w.word.strip(),
            start=max(0.0, w.start - clip_start_sec),
            end=max(0.05, min(clip_end_sec - clip_start_sec, w.end - clip_start_sec)),
        )
        for w in words
        if w.word.strip() and w.end > clip_start_sec and w.start < clip_end_sec
    ]

    band_height = int(target_height * 0.13)
    y_offset = int(target_height * 0.69)  # Below centered 16:9 video and above Shorts bottom UI
    font_size = max(44, int(target_width * 0.058))

    bands: list[CaptionBand] = []
    for i in range(0, len(clipped), words_per_group):
        group = clipped[i : i + words_per_group]
        tokens = [g.word for g in group]
        for active_idx, word_ts in enumerate(group):
            end_t = (
                group[active_idx + 1].start
                if active_idx + 1 < len(group) and group[active_idx + 1].start > word_ts.start
                else max(word_ts.end, word_ts.start + 0.15)
            )
            bgr, alpha = _render_caption_band(
                tokens,
                active_index=active_idx,
                width=target_width,
                band_height=band_height,
                font_size=font_size,
            )
            bands.append(
                CaptionBand(
                    start_sec=word_ts.start,
                    end_sec=end_t,
                    bgr=bgr,
                    alpha=alpha,
                )
            )
    return CaptionTimeline(bands=bands, y_offset=y_offset)


def render_hook_banner(
    text: str,
    target_width: int = 1080,
    target_height: int = 1920,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Render a high-contrast 1-2 line viral hook headline for the upper blurred zone."""
    cleaned = _smart_upper(text.strip())
    if not cleaned:
        empty = np.zeros((1, target_width, 3), dtype=np.uint8)
        alpha = np.zeros((1, target_width, 1), dtype=np.float32)
        return empty, alpha, 0

    band_h = int(target_height * 0.14)
    y_offset = int(target_height * 0.16)
    img = Image.new("RGBA", (target_width, band_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Wrap into at most 2 balanced lines
    words = cleaned.split()
    lines = [cleaned]
    if len(words) > 4:
        mid = (len(words) + 1) // 2
        lines = [" ".join(words[:mid]), " ".join(words[mid:])]

    max_w = target_width - 140
    font_size = max(46, int(target_width * 0.056))
    font = _load_bold_font(font_size)
    while font_size > 30:
        line_widths = [draw.textbbox((0, 0), ln, font=font, stroke_width=4)[2] for ln in lines]
        if max(line_widths) <= max_w:
            break
        font_size -= 4
        font = _load_bold_font(font_size)

    bboxes = [draw.textbbox((0, 0), ln, font=font, stroke_width=4) for ln in lines]
    widths = [b[2] - b[0] for b in bboxes]
    heights = [b[3] - b[1] for b in bboxes]
    line_gap = 14
    total_h = sum(heights) + line_gap * (len(lines) - 1)
    box_w = max(widths) + 56
    box_h = total_h + 36
    bx1 = max(36, (target_width - box_w) // 2)
    by1 = max(8, (band_h - box_h) // 2)

    # Dark translucent card with bold yellow border so it pops over blurred footage
    draw.rounded_rectangle(
        (bx1, by1, bx1 + box_w, by1 + box_h),
        radius=24,
        fill=(14, 18, 28, 215),
        outline=(255, 212, 0, 245),
        width=5,
    )

    cur_y = by1 + 16
    for idx, ln in enumerate(lines):
        lx = (target_width - widths[idx]) // 2
        fill_color = (255, 212, 0, 255) if idx == 0 else (255, 255, 255, 255)
        draw.text((lx, cur_y), ln, font=font, fill=fill_color)
        cur_y += heights[idx] + line_gap

    rgba = np.array(img, dtype=np.uint8)
    bgr = rgba[:, :, [2, 1, 0]]
    alpha = (rgba[:, :, 3:4].astype(np.float32)) / 255.0
    return bgr, alpha, y_offset
