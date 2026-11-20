"""faster-whisper ASR with word timestamps (``ours-wordassign``, FORMATS.md §6).

``WhisperModel("large-v3", device="cuda", compute_type="float16")`` wrapped in
``BatchedInferencePipeline``; ``transcribe(audio, batch_size=16, language=<cli>, word_timestamps=True,
beam_size=5)`` with either full-coverage ``clip_timestamps`` (``vad_mode="chunk"``, default; see
:mod:`wpf.chunking` for why the built-in VAD is not used as a filter) or the built-in ``vad_filter=True``
(``vad_mode="filter"``). The model is loaded once per process (``load_s``). The word list keeps the strings
exactly as emitted (CJK tokens without spaces, Latin tokens with their leading space).

CTranslate2 owns the whisper weights: its GPU memory is NOT visible to ``torch.cuda.max_memory_allocated``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from wpf.audio import SAMPLE_RATE
from wpf.chunking import default_chunk_params, full_coverage_chunks
from wpf.env import pkg_version

WHISPER_REPO = "Systran/faster-whisper-large-v3"
DEFAULT_MODEL = "large-v3"
#: ``chunk``: full-coverage clips, VAD only picks cut points (default; see wpf.chunking).
#: ``filter``: faster-whisper's built-in ``vad_filter=True`` (spec-literal; drops speech on quiet far-field audio).
VAD_MODES = ("chunk", "filter")


@dataclass
class ASRResult:
    words: list[dict[str, Any]]      # [{start, end, word, prob}] in emission order
    segments: list[dict[str, Any]]   # raw faster-whisper segments [{start, end, text, avg_logprob, ...}]
    info: dict[str, Any] = field(default_factory=dict)
    asr_s: float = 0.0


class WhisperASR:
    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        device: str = "cuda",
        compute_type: str = "float16",
        language: Optional[str] = "zh",
        batch_size: int = 16,
        beam_size: int = 5,
        vad_mode: str = "chunk",
        word_timestamps: bool = True,
        device_index: int = 0,
        chunk_kwargs: Optional[dict[str, Any]] = None,
    ):
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        if vad_mode not in VAD_MODES:
            raise ValueError(f"vad_mode must be one of {VAD_MODES}, got {vad_mode!r}")
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.language = language
        self.batch_size = int(batch_size)
        self.beam_size = int(beam_size)
        self.vad_mode = vad_mode
        self.chunk_kwargs = dict(chunk_kwargs or {})
        self.word_timestamps = bool(word_timestamps)
        t0 = time.perf_counter()
        self.model = WhisperModel(model_size, device=device, device_index=device_index, compute_type=compute_type)
        self.pipeline = BatchedInferencePipeline(model=self.model)
        self.load_s = time.perf_counter() - t0

    # ------------------------------------------------------------------------------ description
    def transcribe_options(self) -> dict[str, Any]:
        vad: dict[str, Any] = {"mode": self.vad_mode}
        if self.vad_mode == "filter":
            vad["detail"] = "faster-whisper built-in silero VAD (vad_filter=True, default VadOptions); dropped audio is never transcribed"
        else:
            vad["detail"] = ("full-coverage clip_timestamps (wpf.chunking): silero frame probabilities on an RMS-normalised copy "
                             "only pick the cut points (longest late silence > soft cut at the lowest-probability frame > "
                             "earlier silence); clips <= chunk_s cover the whole signal (drop_silence_s=None)")
            vad["chunking"] = {**default_chunk_params(), **self.chunk_kwargs}
        return {"batch_size": self.batch_size, "language": self.language, "task": "transcribe",
                "word_timestamps": self.word_timestamps, "vad": vad,
                "beam_size": self.beam_size, "other": "faster-whisper BatchedInferencePipeline defaults"}

    def config(self) -> dict[str, Any]:
        return {"engine": "faster-whisper", "model": self.model_size, "repo": WHISPER_REPO,
                "compute_type": self.compute_type, "transcribe": self.transcribe_options()}

    def describe(self) -> str:
        return (f"faster-whisper {self.model_size} {self.compute_type} batched{self.batch_size} "
                f"word_timestamps vad={self.vad_mode} beam{self.beam_size} language={self.language} "
                f"(faster-whisper {pkg_version('faster-whisper')}, ctranslate2 {pkg_version('ctranslate2')})")

    # ------------------------------------------------------------------------------ inference
    def transcribe(self, samples: np.ndarray) -> ASRResult:
        """``samples``: float32 mono 16 kHz. Consumes the generator; returns words + raw segments."""
        if samples.dtype != np.float32:
            samples = samples.astype(np.float32)
        t0 = time.perf_counter()
        plan = None
        if self.vad_mode == "chunk":
            plan = full_coverage_chunks(samples, SAMPLE_RATE, **self.chunk_kwargs)
        t_chunk = time.perf_counter()
        seg_iter, info = self.pipeline.transcribe(
            samples, batch_size=self.batch_size, language=self.language, task="transcribe",
            word_timestamps=self.word_timestamps, vad_filter=self.vad_mode == "filter", beam_size=self.beam_size,
            clip_timestamps=plan.clip_timestamps if plan is not None else None,
        )
        words: list[dict[str, Any]] = []
        segments: list[dict[str, Any]] = []
        for seg in seg_iter:
            segments.append({
                "start": float(seg.start), "end": float(seg.end), "text": seg.text,
                "avg_logprob": float(seg.avg_logprob), "no_speech_prob": float(seg.no_speech_prob),
                "compression_ratio": float(seg.compression_ratio),
                "n_words": len(seg.words) if seg.words else 0,
            })
            for wd in seg.words or []:
                words.append({"start": float(wd.start), "end": float(wd.end), "word": wd.word,
                              "prob": round(float(wd.probability), 4)})
        asr_s = time.perf_counter() - t0
        meta = {
            "language": getattr(info, "language", None),
            "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
            "duration": float(getattr(info, "duration", 0.0) or 0.0),
            "duration_after_vad": float(getattr(info, "duration_after_vad", 0.0) or 0.0),
            "n_segments": len(segments), "n_words": len(words),
            "vad_mode": self.vad_mode, "chunking_s": t_chunk - t0,
            "chunking": plan.describe() if plan is not None else None,
        }
        return ASRResult(words=words, segments=segments, info=meta, asr_s=asr_s)
