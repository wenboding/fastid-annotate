"""Decode a wav once (soundfile) into float32 mono 16 kHz, shared by ASR and diarization.

The benchmark files are already 16 kHz mono PCM16, so decoding is exact (``x / 32768``); downmix
(channel mean) and polyphase resampling only happen when the file differs. :meth:`AudioData.pyannote_file`
wraps the same samples as the ``{"waveform": (1, T) tensor, "sample_rate", "uri"}`` mapping the pyannote
pipelines take, so both consumers see identical samples.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


@dataclass
class AudioData:
    samples: np.ndarray  # float32, shape (T,), mono at ``sample_rate``
    sample_rate: int
    path: str
    source_sample_rate: int
    source_channels: int
    source_subtype: str

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate

    @property
    def resampled(self) -> bool:
        return self.source_sample_rate != self.sample_rate

    @property
    def downmixed(self) -> bool:
        return self.source_channels != 1

    def pyannote_file(self, uri: str) -> dict[str, Any]:
        """``{"waveform": torch (1, T) float32, "sample_rate": int, "uri": str}`` (no copy of the samples)."""
        import torch  # local import: keep this module importable without torch

        waveform = torch.from_numpy(np.ascontiguousarray(self.samples))[None, :]
        return {"waveform": waveform, "sample_rate": self.sample_rate, "uri": uri}

    def describe(self) -> dict[str, Any]:
        return {
            "path": self.path, "duration_s": self.duration_s, "sample_rate": self.sample_rate,
            "source_sample_rate": self.source_sample_rate, "source_channels": self.source_channels,
            "source_subtype": self.source_subtype, "resampled": self.resampled, "downmixed": self.downmixed,
        }


def to_mono_16k(data: np.ndarray, sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """``(T,)`` or ``(T, C)`` float array -> float32 mono at ``target_sr``."""
    x = np.asarray(data, dtype=np.float32)
    if x.ndim == 2:
        x = x[:, 0] if x.shape[1] == 1 else x.mean(axis=1, dtype=np.float32)
    elif x.ndim != 1:
        raise ValueError(f"expected (T,) or (T, C) samples, got shape {x.shape}")
    if sr != target_sr:
        from scipy.signal import resample_poly

        g = math.gcd(int(sr), int(target_sr))
        x = resample_poly(x.astype(np.float64), target_sr // g, sr // g).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def load_audio(path: str | Path, target_sr: int = SAMPLE_RATE) -> AudioData:
    """Read ``path`` with soundfile and normalise to float32 mono ``target_sr``."""
    path = Path(path)
    info = sf.info(str(path))
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    samples = to_mono_16k(data, sr, target_sr)
    return AudioData(samples=samples, sample_rate=target_sr, path=str(path), source_sample_rate=int(sr),
                     source_channels=int(info.channels), source_subtype=str(info.subtype))


def cut_spans(samples: np.ndarray, sr: int, spans: list[list[float]], max_s: float | None = None) -> np.ndarray:
    """Concatenate ``[start, end]`` second spans (in order); stop once ``max_s`` seconds are collected.

    Spans are clipped to the signal; a partial last span is kept up to the budget. Returns a float32
    (T,) array (empty when nothing falls inside the signal).
    """
    pieces: list[np.ndarray] = []
    budget = None if max_s is None else int(round(max_s * sr))
    got = 0
    n = len(samples)
    for span in spans:
        start, end = float(span[0]), float(span[1])
        a, b = max(0, int(round(start * sr))), min(n, int(round(end * sr)))
        if b <= a:
            continue
        if budget is not None:
            b = min(b, a + (budget - got))
            if b <= a:
                break
        pieces.append(samples[a:b])
        got += b - a
        if budget is not None and got >= budget:
            break
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    return np.ascontiguousarray(np.concatenate(pieces), dtype=np.float32)
