"""Full-coverage chunking for the batched ASR (``vad_mode="chunk"``).

Why: faster-whisper's ``BatchedInferencePipeline`` needs either its built-in silero VAD (``vad_filter=True``)
or explicit ``clip_timestamps``. On quiet far-field meeting audio silero's recall collapses: on AliMeeting
``R8001_M8004`` (95 % speech, -35 dBFS) the default threshold 0.5 keeps 58 % of the reference speech and even
0.1 keeps 78 %; every dropped second is a deletion for the whole benchmark. Here silero only decides WHERE to
cut: the signal is covered by consecutive clips of at most ``chunk_s`` seconds. A clip boundary is placed, in
this order of preference, (1) in the middle of the longest silence (frames with speech probability below
``silence_threshold`` for at least ``min_silence_s``) found in the late part of the window
(``[min_cut_s, chunk_s]`` after the clip start), (2) at the frame with the lowest speech probability in that
late part when it is at most ``soft_max_prob`` ("soft cut"), (3) in the latest earlier silence that still leaves
a clip of ``min_clip_s``, (4) at the lowest-probability frame regardless of its value. Nothing is removed
unless ``drop_silence_s`` is set, in which case only the interior of silences longer than that (minus
``margin_s`` next to the speech) is skipped. Whisper's own ``no_speech_threshold`` / ``log_prob_threshold``
filter still drops chunks it decodes as silence. The VAD runs on an RMS-normalised copy (``norm_dbfs``); the
ASR always sees the original samples.

The planner (:func:`plan_chunks`) is pure numpy over a probability array and is unit-tested without silero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

FRAME_SAMPLES = 512        # silero window (32 ms at 16 kHz)
CHUNK_S = 30.0             # whisper window
MIN_CUT_S = 15.0           # cuts are looked for in [start + MIN_CUT_S, start + CHUNK_S]
SILENCE_THRESHOLD = 0.15   # frame is "silence" below this speech probability
MIN_SILENCE_S = 0.3        # minimum silence run to count as a silence
SOFT_MAX_PROB = 0.5        # soft cut accepted when the late window's minimum probability is <= this
MIN_CLIP_S = 2.0           # an earlier silence is used only if it leaves a clip at least this long
TAIL_S = 0.05              # a remainder shorter than this is absorbed into the previous clip
VAD_NORM_DBFS = -14.0      # RMS level of the copy the VAD sees (clipped to [-1, 1]); None = raw

Region = tuple[float, float]


@dataclass
class ChunkPlan:
    clips: list[dict[str, float]]          # [{"start", "end"}] seconds, sorted, contiguous unless silences were dropped
    n_silence_cuts: int = 0
    n_soft_cuts: int = 0
    n_early_silence_cuts: int = 0
    n_forced_cuts: int = 0                 # lowest-probability frame above soft_max_prob (continuous speech)
    n_hard_splits: int = 0                 # no probabilities at all (VAD unavailable)
    n_silences: int = 0
    silence_s: float = 0.0
    covered_s: float = 0.0
    dropped_s: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def clip_timestamps(self) -> list[dict[str, float]]:
        return self.clips

    def describe(self) -> dict[str, Any]:
        lens = [c["end"] - c["start"] for c in self.clips]
        return {
            "n_clips": len(self.clips), "n_silence_cuts": self.n_silence_cuts, "n_soft_cuts": self.n_soft_cuts,
            "n_early_silence_cuts": self.n_early_silence_cuts, "n_forced_cuts": self.n_forced_cuts,
            "n_hard_splits": self.n_hard_splits, "n_silences": self.n_silences, "silence_s": round(self.silence_s, 3),
            "covered_s": round(self.covered_s, 3), "dropped_s": round(self.dropped_s, 3),
            "clip_len_s": {"min": round(min(lens), 3), "mean": round(float(np.mean(lens)), 3), "max": round(max(lens), 3)} if lens else None,
            "params": dict(self.params),
        }


def normalize_for_vad(samples: np.ndarray, target_dbfs: float = VAD_NORM_DBFS) -> np.ndarray:
    """RMS-normalise a copy to ``target_dbfs`` and clip to [-1, 1] (the VAD sees this, the ASR never does)."""
    x = np.asarray(samples, dtype=np.float32)
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0
    if rms < 1e-6:
        return x.copy()
    gain = (10.0 ** (target_dbfs / 20.0)) / rms
    return np.clip(x * gain, -1.0, 1.0).astype(np.float32)


def speech_probabilities(samples: np.ndarray, sr: int = 16000, norm_dbfs: Optional[float] = VAD_NORM_DBFS) -> tuple[np.ndarray, float]:
    """silero speech probability per 512-sample frame (faster-whisper's bundled model) -> ``(probs, frame_s)``."""
    from faster_whisper.vad import get_vad_model

    x = normalize_for_vad(samples, norm_dbfs) if norm_dbfs is not None else np.asarray(samples, dtype=np.float32)
    pad = (-len(x)) % FRAME_SAMPLES
    if pad:
        x = np.pad(x, (0, pad))
    if x.size == 0:
        return np.zeros(0, dtype=np.float32), FRAME_SAMPLES / sr
    probs = np.asarray(get_vad_model()(x), dtype=np.float32).reshape(-1)
    return probs, FRAME_SAMPLES / sr


def silences_from_probs(probs: np.ndarray, frame_s: float, threshold: float = SILENCE_THRESHOLD,
                        min_silence_s: float = MIN_SILENCE_S, total_s: Optional[float] = None) -> list[Region]:
    """Runs of frames below ``threshold`` lasting at least ``min_silence_s`` -> ``[(start_s, end_s), ...]``."""
    p = np.asarray(probs, dtype=np.float32).reshape(-1)
    if p.size == 0:
        return []
    low = p < threshold
    edges = np.diff(np.concatenate(([0], low.astype(np.int8), [0])))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    out: list[Region] = []
    for s, e in zip(starts, ends):
        t0, t1 = s * frame_s, e * frame_s
        if total_s is not None:
            t1 = min(t1, total_s)
        if t1 - t0 >= min_silence_s - 1e-9:
            out.append((t0, t1))
    return out


def _argmin_frame(probs: np.ndarray, frame_s: float, t0: float, t1: float) -> Optional[tuple[float, float]]:
    """(centre time, prob) of the lowest-probability frame whose centre lies in [t0, t1]."""
    if probs.size == 0 or t1 < t0:
        return None
    i0 = max(0, int(np.ceil(t0 / frame_s - 0.5)))
    i1 = min(len(probs) - 1, int(np.floor(t1 / frame_s - 0.5)))
    if i1 < i0:
        return None
    k = i1 - int(np.argmin(probs[i0:i1 + 1][::-1]))  # last minimum: ties -> latest frame (longer clips)
    return (k + 0.5) * frame_s, float(probs[k])


def _chunk_interval(a: float, b: float, silences: list[Region], probs: np.ndarray, frame_s: float, chunk_s: float,
                    min_cut_s: float, soft_max_prob: float, min_clip_s: float, plan: ChunkPlan) -> None:
    """Cover [a, b] with clips <= chunk_s (see module docstring for the cut preference order).

    A remainder of at most ``chunk_s + TAIL_S`` becomes the last clip (truncated to ``chunk_s``: at most
    ``TAIL_S`` of audio is lost instead of forcing a cut for a few milliseconds).
    """
    cs = a
    mids = [((s + e) / 2.0, e - s) for s, e in silences]
    while b - cs > chunk_s + TAIL_S:
        window = cs + chunk_s - TAIL_S
        late = [m for m in mids if cs + min_cut_s <= m[0] <= window]
        soft = _argmin_frame(probs, frame_s, cs + min_cut_s, window)
        early = [m for m in mids if cs + min_clip_s <= m[0] < cs + min_cut_s]
        if late:
            mid = max(late, key=lambda m: (m[1], m[0]))[0]
            plan.n_silence_cuts += 1
        elif soft is not None and soft[1] <= soft_max_prob:
            mid = soft[0]
            plan.n_soft_cuts += 1
        elif early:
            mid = max(early, key=lambda m: m[0])[0]
            plan.n_early_silence_cuts += 1
        elif soft is not None:
            mid = soft[0]
            plan.n_forced_cuts += 1
        else:
            mid = window
            plan.n_hard_splits += 1
        mid = min(max(mid, cs + TAIL_S), window)
        plan.clips.append({"start": cs, "end": mid})
        cs = mid
    if b > cs:
        plan.clips.append({"start": cs, "end": min(b, cs + chunk_s)})


def plan_chunks(
    probs: np.ndarray,
    frame_s: float,
    total_s: float,
    chunk_s: float = CHUNK_S,
    min_cut_s: float = MIN_CUT_S,
    silence_threshold: float = SILENCE_THRESHOLD,
    min_silence_s: float = MIN_SILENCE_S,
    soft_max_prob: float = SOFT_MAX_PROB,
    min_clip_s: float = MIN_CLIP_S,
    drop_silence_s: Optional[float] = None,
    margin_s: float = 1.0,
) -> ChunkPlan:
    """Plan full-coverage clips from per-frame speech probabilities of a ``total_s`` long signal.

    With ``drop_silence_s`` the interior of silences longer than it (keeping ``margin_s`` next to the speech)
    is not covered; leading / trailing silences are treated the same way. An empty ``probs`` (VAD unavailable)
    covers the signal with hard splits every ``chunk_s``.
    """
    total_s = float(total_s)
    probs = np.asarray(probs, dtype=np.float32).reshape(-1)
    plan = ChunkPlan(clips=[], params={"chunk_s": chunk_s, "min_cut_s": min_cut_s, "silence_threshold": silence_threshold,
                                       "min_silence_s": min_silence_s, "soft_max_prob": soft_max_prob,
                                       "min_clip_s": min_clip_s, "drop_silence_s": drop_silence_s, "margin_s": margin_s,
                                       "frame_s": frame_s})
    if total_s <= 0:
        return plan
    silences = silences_from_probs(probs, frame_s, silence_threshold, min_silence_s, total_s=total_s)
    plan.n_silences = len(silences)
    plan.silence_s = sum(e - s for s, e in silences)

    intervals: list[list[float]] = [[0.0, total_s]]
    if drop_silence_s is not None:
        intervals = []
        cursor = 0.0
        for gs, ge in silences:
            if ge - gs > drop_silence_s:
                hole_start = gs + (margin_s if gs > 0 else 0.0)
                hole_end = ge - (margin_s if ge < total_s else 0.0)
                if hole_end > hole_start:
                    if hole_start > cursor:
                        intervals.append([cursor, hole_start])
                    cursor = hole_end
        if cursor < total_s:
            intervals.append([cursor, total_s])
    for a, b in intervals:
        inner = [(s, e) for s, e in silences if a < (s + e) / 2.0 < b]
        _chunk_interval(a, b, inner, probs, frame_s, chunk_s, min_cut_s, soft_max_prob, min_clip_s, plan)
    plan.clips = [c for c in plan.clips if c["end"] - c["start"] > 0]
    plan.covered_s = sum(c["end"] - c["start"] for c in plan.clips)
    plan.dropped_s = max(0.0, total_s - plan.covered_s)
    return plan


def full_coverage_chunks(
    samples: np.ndarray,
    sr: int = 16000,
    norm_dbfs: Optional[float] = VAD_NORM_DBFS,
    **plan_kwargs: Any,
) -> ChunkPlan:
    """silero frame probabilities (on a normalised copy) -> :func:`plan_chunks` for a float32 mono waveform."""
    probs, frame_s = speech_probabilities(samples, sr, norm_dbfs=norm_dbfs)
    plan = plan_chunks(probs, frame_s, len(samples) / sr, **plan_kwargs)
    plan.params.update({"vad": "silero (faster-whisper bundled model), frame-level probabilities", "norm_dbfs": norm_dbfs})
    return plan


def default_chunk_params() -> dict[str, Any]:
    return {"chunk_s": CHUNK_S, "min_cut_s": MIN_CUT_S, "silence_threshold": SILENCE_THRESHOLD, "min_silence_s": MIN_SILENCE_S,
            "soft_max_prob": SOFT_MAX_PROB, "min_clip_s": MIN_CLIP_S, "drop_silence_s": None, "margin_s": 1.0,
            "norm_dbfs": VAD_NORM_DBFS, "frame_samples": FRAME_SAMPLES}


__all__ = ["ChunkPlan", "normalize_for_vad", "speech_probabilities", "silences_from_probs", "plan_chunks",
           "full_coverage_chunks", "default_chunk_params"]
