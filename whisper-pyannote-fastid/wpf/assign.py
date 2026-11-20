"""Word -> speaker assignment and turn building (pure numpy / python; unit-tested on CPU).

Policy (recorded in ``ASSIGN_POLICY`` and in every ``meta``):

1. every word gets the speaker of the **exclusive** diarization segment with the largest temporal
   overlap (ties -> the earliest segment);
2. a word with zero overlap gets the nearest exclusive segment if its gap is <= ``fill_nearest_s``
   (default 1.0 s), else the previous word's speaker, else ``UNKNOWN``;
3. turns merge consecutive words with the same speaker; a new turn starts when the speaker changes or
   the gap to the previous word is > ``turn_gap_s`` (default 1.0 s);
4. turn text is the plain concatenation of the word strings exactly as the ASR emitted them (CJK tokens
   carry no spaces, Latin tokens carry their own leading space); nothing is normalised here.

Words are processed in the order given (the pipeline sorts them by ``start`` first, stable).
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

import numpy as np

UNKNOWN = "UNKNOWN"
DEFAULT_FILL_NEAREST_S = 1.0
DEFAULT_TURN_GAP_S = 1.0

ASSIGN_POLICY: dict[str, Any] = {
    "word_speaker": "max temporal overlap with the exclusive diarization; ties -> earliest segment",
    "zero_overlap": "nearest exclusive segment within fill_nearest_s, else previous word's speaker, else UNKNOWN",
    "turns": "merge consecutive same-speaker words; new turn when inter-word gap > turn_gap_s",
    "text": "concatenation of ASR word strings as emitted (no normalisation, no added spaces)",
}

Segment = tuple[float, float, str]


def segments_from_annotation(annotation: Any) -> list[Segment]:
    """``pyannote.core.Annotation`` -> sorted ``[(start, end, label), ...]`` (no pyannote import needed)."""
    segs = [(float(seg.start), float(seg.end), str(label))
            for seg, _, label in annotation.itertracks(yield_label=True)]
    segs.sort(key=lambda s: (s[0], s[1]))
    return segs


def _as_arrays(segments: Sequence[Segment]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if not segments:
        return np.zeros(0), np.zeros(0), []
    starts = np.asarray([s[0] for s in segments], dtype=np.float64)
    ends = np.asarray([s[1] for s in segments], dtype=np.float64)
    labels = [str(s[2]) for s in segments]
    if np.any(ends < starts):
        raise ValueError("segment with end < start")
    return starts, ends, labels


def assign_words(
    words: Iterable[dict[str, Any]],
    segments: Sequence[Segment],
    fill_nearest_s: float = DEFAULT_FILL_NEAREST_S,
    unknown: str = UNKNOWN,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Attach ``speaker`` to every word (copies) and return ``(words, counts)``.

    ``counts`` says how many words were resolved by each rule: ``overlap``, ``nearest``, ``previous``,
    ``unknown``. Each returned word also carries ``assign`` (the rule name) for audit; the pipeline strips
    it before writing.
    """
    starts, ends, labels = _as_arrays(segments)
    out: list[dict[str, Any]] = []
    counts = {"overlap": 0, "nearest": 0, "previous": 0, "unknown": 0}
    prev_speaker: str | None = None
    for w in words:
        ws, we = float(w["start"]), float(w["end"])
        if we < ws:
            raise ValueError(f"word with end < start: {w!r}")
        speaker, rule = None, None
        if len(labels):
            overlap = np.minimum(we, ends) - np.maximum(ws, starts)
            k = int(np.argmax(overlap))  # first max -> earliest segment on ties
            if overlap[k] > 0.0:
                speaker, rule = labels[k], "overlap"
            else:
                gap = np.maximum(np.maximum(starts - we, ws - ends), 0.0)
                k = int(np.argmin(gap))
                if gap[k] <= fill_nearest_s:
                    speaker, rule = labels[k], "nearest"
        if speaker is None:
            if prev_speaker is not None:
                speaker, rule = prev_speaker, "previous"
            else:
                speaker, rule = unknown, "unknown"
        counts[rule] += 1
        nw = dict(w)
        nw["speaker"] = speaker
        nw["assign"] = rule
        out.append(nw)
        if speaker != unknown:
            prev_speaker = speaker
    return out, counts


def build_turns(words: Sequence[dict[str, Any]], turn_gap_s: float = DEFAULT_TURN_GAP_S) -> list[dict[str, Any]]:
    """Merge consecutive same-speaker words into ``{"start", "end", "speaker", "text"}`` turns."""
    turns: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    for w in words:
        ws, we, spk, text = float(w["start"]), float(w["end"]), str(w["speaker"]), str(w["word"])
        if cur is not None and spk == cur["speaker"] and (ws - cur["_last_end"]) <= turn_gap_s:
            cur["end"] = max(cur["end"], we)
            cur["_last_end"] = we
            cur["text"] += text
            cur["n_words"] += 1
        else:
            cur = {"start": ws, "end": we, "speaker": spk, "text": text, "_last_end": we, "n_words": 1}
            turns.append(cur)
    for t in turns:
        t.pop("_last_end", None)
    return turns


def sort_words(words: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Stable sort by (start, end)."""
    return sorted(words, key=lambda w: (float(w["start"]), float(w["end"])))


def assign_and_build(
    words: Iterable[dict[str, Any]],
    segments: Sequence[Segment],
    fill_nearest_s: float = DEFAULT_FILL_NEAREST_S,
    turn_gap_s: float = DEFAULT_TURN_GAP_S,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Full policy: sort -> assign -> turns. Returns ``(words, turns, stats)``."""
    assigned, counts = assign_words(sort_words(words), segments, fill_nearest_s=fill_nearest_s)
    turns = build_turns(assigned, turn_gap_s=turn_gap_s)
    stats = {"n_words": len(assigned), "n_turns": len(turns), "assign_counts": counts,
             "fill_nearest_s": fill_nearest_s, "turn_gap_s": turn_gap_s,
             "n_exclusive_segments": len(segments)}
    return assigned, turns, stats
