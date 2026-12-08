"""Word-level Whisper transcription with Apple Silicon (mlx-whisper) & faster-whisper support."""

from __future__ import annotations

import logging
import platform
from pathlib import Path

from clipper.models import Transcript, WordTimestamp

logger = logging.getLogger(__name__)


class WhisperTranscriber:
    """Produces cached word-level transcripts for accurate karaoke captions and AI slicing."""

    def __init__(
        self,
        transcripts_dir: Path,
        backend: str = "auto",
        model_size: str = "base",
    ) -> None:
        self.transcripts_dir = Path(transcripts_dir)
        self.transcripts_dir.mkdir(parents=True, exist_ok=True)
        self.backend = backend
        self.model_size = model_size
        self._faster_model = None

    def _resolve_backend(self) -> str:
        if self.backend != "auto":
            return self.backend
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            try:
                import mlx_whisper  # noqa: F401

                return "mlx"
            except ImportError:
                pass
        return "faster-whisper"

    def transcribe(self, audio_path: Path, cache_key: str | None = None) -> tuple[Transcript, Path]:
        key = cache_key or audio_path.stem
        cache_path = self.transcripts_dir / f"{key}.transcript.json"
        if cache_path.exists():
            transcript = Transcript.model_validate_json(cache_path.read_text(encoding="utf-8"))
            return transcript, cache_path

        resolved = self._resolve_backend()
        logger.info("Transcribing %s using %s (%s)", audio_path.name, resolved, self.model_size)
        if resolved == "mlx":
            transcript = self._transcribe_mlx(audio_path)
        else:
            transcript = self._transcribe_faster_whisper(audio_path)

        cache_path.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")
        return transcript, cache_path

    def _transcribe_mlx(self, audio_path: Path) -> Transcript:
        import mlx_whisper

        repo_map = {
            "tiny": "mlx-community/whisper-tiny-mlx",
            "base": "mlx-community/whisper-base-mlx",
            "small": "mlx-community/whisper-small-mlx",
            "medium": "mlx-community/whisper-medium-mlx",
            "large-v3": "mlx-community/whisper-large-v3-mlx",
        }
        hf_repo = repo_map.get(self.model_size, self.model_size)
        result = mlx_whisper.transcribe(
            str(audio_path),
            path_or_hf_repo=hf_repo,
            word_timestamps=True,
        )
        words: list[WordTimestamp] = []
        for seg in result.get("segments", []):
            for item in seg.get("words", []):
                text = str(item.get("word", "")).strip()
                if not text:
                    continue
                words.append(
                    WordTimestamp(
                        word=text,
                        start=max(0.0, float(item.get("start", 0.0))),
                        end=max(0.0, float(item.get("end", 0.0))),
                    )
                )
        duration = words[-1].end if words else 0.0
        return Transcript(
            language=str(result.get("language") or "en"),
            duration_sec=duration,
            text=str(result.get("text") or "").strip(),
            words=words,
        )

    def _transcribe_faster_whisper(self, audio_path: Path) -> Transcript:
        import wave

        import numpy as np
        from faster_whisper import WhisperModel

        if self._faster_model is None:
            self._faster_model = WhisperModel(
                self.model_size,
                device="cpu",
                compute_type="int8",
            )

        # Load 16kHz mono PCM WAV directly as float32 numpy array (bypasses PyAV version quirks)
        audio_input: str | np.ndarray = str(audio_path)
        if audio_path.suffix.lower() == ".wav":
            with wave.open(str(audio_path), "rb") as wf:
                if wf.getnchannels() == 1 and wf.getsampwidth() == 2 and wf.getframerate() == 16000:
                    pcm = wf.readframes(wf.getnframes())
                    audio_input = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0

        segments, info = self._faster_model.transcribe(
            audio_input,
            word_timestamps=True,
            vad_filter=True,
        )
        words: list[WordTimestamp] = []
        full_text_parts: list[str] = []
        for seg in segments:
            seg_text = seg.text.strip()
            if seg_text:
                full_text_parts.append(seg_text)
            if seg.words:
                for w in seg.words:
                    token = w.word.strip()
                    if not token:
                        continue
                    words.append(
                        WordTimestamp(
                            word=token,
                            start=max(0.0, float(w.start)),
                            end=max(0.0, float(w.end)),
                        )
                    )
        duration = float(getattr(info, "duration", 0.0) or (words[-1].end if words else 0.0))
        return Transcript(
            language=str(getattr(info, "language", "en") or "en"),
            duration_sec=duration,
            text=" ".join(full_text_parts),
            words=words,
        )
