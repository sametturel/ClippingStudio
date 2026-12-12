"""4-Signal Virality Engine: WAV audio energy/contrast, pacing/hooks, YouTube heatmap, and in-medias-res peak windowing."""

from __future__ import annotations

import re
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from clipper.models import Transcript

_HOOK_TRIGGER_RE = re.compile(
    r"\b(wait|no way|bro|never|secret|million|thousand|insane|crazy|police|caught|watch|actually|stopped|literally|why|how|what|bak|nasıl|neden|imkansız|sakın|gerçek|polis|yakalandı)\b|[?!]",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PeakWindow:
    start_sec: float
    end_sec: float
    audio_score: float  # 0..35
    pacing_score: float  # 0..25
    heatmap_score: float  # 0..15
    signal_total: float  # 0..75 (LLM narrative adds up to 25 -> 100)
    transcript_excerpt: str


def compute_audio_energy_per_second(audio_path: Path | None) -> np.ndarray:
    """Compute normalized RMS energy (0..1) for every 1-second slice of a 16kHz mono WAV."""
    if not audio_path or not Path(audio_path).exists() or Path(audio_path).suffix.lower() != ".wav":
        return np.array([], dtype=np.float32)

    try:
        with wave.open(str(audio_path), "rb") as wf:
            rate = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            if width != 2 or rate <= 0:
                return np.array([], dtype=np.float32)
            raw = wf.readframes(wf.getnframes())
    except Exception:
        return np.array([], dtype=np.float32)

    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)

    n_secs = len(samples) // rate
    if n_secs <= 0:
        return np.array([], dtype=np.float32)

    trimmed = samples[: n_secs * rate].reshape(n_secs, rate)
    rms = np.sqrt(np.mean(trimmed * trimmed, axis=1) + 1e-12)
    p95 = float(np.percentile(rms, 95)) or 1.0
    return np.clip(rms / p95, 0.0, 1.0).astype(np.float32)


def _refine_in_medias_res_start(
    energy: np.ndarray,
    w_start: float,
    w_end: float,
    min_duration_sec: int,
) -> float:
    """Pull window start forward so the first 0-2s open right before the highest audio/action spike."""
    if len(energy) == 0:
        return w_start
    i0 = max(0, int(w_start))
    i1 = min(len(energy), int(w_end))
    if i1 - i0 < max(min_duration_sec + 4, 10):
        return w_start

    seg = energy[i0:i1]
    peak_offset = int(np.argmax(seg))
    # Only shift forward if the spike sits deep in the window (>3s in) and leaves room for min_duration_sec
    if peak_offset > 3 and float(seg[peak_offset]) >= 0.65:
        candidate_start = w_start + max(0, peak_offset - 1.5)
        if w_end - candidate_start >= min_duration_sec:
            return candidate_start
    return w_start


def extract_peak_windows(
    transcript: Transcript,
    audio_path: Path | None = None,
    min_duration_sec: int = 20,
    max_duration_sec: int = 45,
    top_k: int = 6,
    heatmap: list[dict] | None = None,
) -> list[PeakWindow]:
    """Scan the entire video timeline and return top_k non-overlapping high-virality windows."""
    total_dur = transcript.duration_sec or (transcript.words[-1].end if transcript.words else 0.0)
    if total_dur < min_duration_sec:
        return []

    win_len = min(max(min_duration_sec + 10, 28), max_duration_sec)
    energy = compute_audio_energy_per_second(audio_path)

    # Skip the first 15s intro boilerplate if the video is longer than 3 minutes
    scan_start = 15 if total_dur > 180 else 0
    step = 5

    raw_windows: list[PeakWindow] = []
    t = float(scan_start)
    while t + min_duration_sec <= total_dur:
        w_start = t
        w_end = min(t + win_len, total_dur)
        w_start = _refine_in_medias_res_start(energy, w_start, w_end, min_duration_sec)

        # Snap start/end to clean word boundaries when available
        win_words = [w for w in transcript.words if w_start <= w.start <= w_end]
        if win_words:
            w_start = win_words[0].start
            # Prefer ending on sentence punctuation within [min_duration_sec, max_duration_sec]
            for w in reversed(win_words):
                if w.end - w_start >= min_duration_sec and w.word.endswith((".", "?", "!")):
                    w_end = w.end
                    break

        dur = max(w_end - w_start, 1.0)
        if dur < min_duration_sec:
            t += step
            continue

        # Signal 1: Audio energy, opening punch & dynamic contrast (0..35 pts)
        if len(energy) > int(w_start):
            seg_e = energy[int(w_start) : min(len(energy), int(w_end) + 1)]
            if len(seg_e) > 0:
                peak_e = float(np.percentile(seg_e, 90))
                contrast = float(np.std(seg_e))
                mean_e = float(np.mean(seg_e))
                open_e = float(np.max(seg_e[: min(3, len(seg_e))]))
                audio_score = min(
                    35.0,
                    (peak_e * 15.0) + (contrast * 24.0) + (mean_e * 8.0) + (open_e * 6.0),
                )
            else:
                audio_score = 15.0
        else:
            audio_score = 15.0

        # Signal 2: Opening 3s hook triggers + speech pacing density (0..25 pts)
        opening_words = [w for w in win_words if w.start <= w_start + 3.5]
        opening_text = " ".join(w.word for w in opening_words)
        full_text = " ".join(w.word for w in win_words)
        wps = len(win_words) / dur
        pace_pts = min(12.0, max(0.0, (wps - 1.2) * 5.0))
        hook_hits = len(_HOOK_TRIGGER_RE.findall(opening_text))
        body_hits = len(_HOOK_TRIGGER_RE.findall(full_text))
        hook_pts = min(13.0, hook_hits * 4.5 + min(body_hits, 4) * 1.0)
        pacing_score = round(pace_pts + hook_pts, 2)

        # Signal 3: YouTube Most Replayed Heatmap (0..15 pts when present)
        heatmap_score = 0.0
        if heatmap:
            vals = [
                float(p.get("value", 0.0))
                for p in heatmap
                if float(p.get("end_time", 0.0)) >= w_start
                and float(p.get("start_time", 0.0)) <= w_end
            ]
            if vals:
                heatmap_score = round(min(15.0, max(vals) * 15.0), 2)

        total_sig = round(audio_score + pacing_score + heatmap_score, 2)
        raw_windows.append(
            PeakWindow(
                start_sec=round(w_start, 2),
                end_sec=round(w_end, 2),
                audio_score=round(audio_score, 2),
                pacing_score=pacing_score,
                heatmap_score=heatmap_score,
                signal_total=total_sig,
                transcript_excerpt=full_text[:600],
            )
        )
        t += step

    # Greedy non-overlapping selection (minimum 15s gap between selected peaks)
    raw_windows.sort(key=lambda w: w.signal_total, reverse=True)
    selected: list[PeakWindow] = []
    for cand in raw_windows:
        if any(
            not (cand.end_sec + 15.0 <= chosen.start_sec or cand.start_sec >= chosen.end_sec + 15.0)
            for chosen in selected
        ):
            continue
        selected.append(cand)
        if len(selected) >= top_k:
            break

    return selected
