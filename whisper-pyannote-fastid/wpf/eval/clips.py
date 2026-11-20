"""Clip protocol (FORMATS.md section 7): frozen 40-50 s clip manifests, clip wavs, clip references.

Protocol (deterministic, documented):

* Each meeting ``uri`` is covered from t = 0 by contiguous, non-overlapping clips.
* Clip lengths are drawn one after another with
  ``numpy.random.default_rng(seed + stable_hash(uri)).uniform(lo, hi)`` where
  ``stable_hash(uri) = int.from_bytes(sha256(uri.encode("utf-8")).digest()[:4], "big")``
  and each draw is rounded to 10 ms, so every boundary is an exact multiple of 160 samples at 16 kHz.
* The file end is the soundfile duration floored to 10 ms.  When a drawn length overshoots the end but the
  remaining span is still >= ``lo`` it becomes the last clip (its length is then in [lo, drawn) and so still in
  [lo, hi]); a final remainder < ``lo`` is dropped.
* ``clip_id = f"{uri}_c{k:04d}"`` with k counted from 0 per meeting.
* A reference utterance belongs to the clip containing its midpoint (``clip.start <= mid < clip.end``); its
  clip-relative times are clamped to [0, clip length].  Utterances whose midpoint is in the dropped remainder
  are dropped.
* Clip RTTMs: reference segments are clipped to the clip boundaries; pieces shorter than 0.05 s are dropped.

CLI (run with the release repo on ``PYTHONPATH``)::

    python -m wpf.eval.clips build --corpus alimeeting --subset test --list test.lst \
        --out-root pyannote_work/data/_p10/clips [--data-root pyannote_work/data]
    python -m wpf.eval.clips refs --manifest <...>.clips.jsonl --ref-dir <dir with uri.ref.jsonl> --out-dir <dir>

``build`` writes ``<out-root>/<corpus>_<subset>.clips.jsonl`` (+ ``.sha256`` + ``.meta.json``), the clip wavs
``<out-root>/wav/<corpus>_<subset>/<clip_id>.wav`` (16 kHz mono PCM16) and, for DER on clips,
``<out-root>/{rttm,uem}/<corpus>_<subset>/<clip_id>.{rttm,uem}`` and ``<out-root>/lists/<corpus>_<subset>.lst``.

Clip protocol v2 (``--align utterance``; lead decision 2026-10-04, ``data/_p10/clips_v2/``)
------------------------------------------------------------------------------------------
v1 (above, still the default) cuts at fixed lengths regardless of speech, so 12.8 / 13.2 / 15.6 % of the reference
tokens (AliMeeting Eval / Test / AISHELL-4 test) sit in utterances that straddle a clip boundary: their whole text is
credited to the midpoint clip while their audio is split.  v2 never splits an utterance:

* **free times**: 10 ms ticks ``t`` where no reference utterance of the meeting (``refs/<corpus>_<subset>/<uri>.ref.jsonl``,
  all speakers) is active, i.e. no utterance has ``start < t < end`` (an utterance's own start / end are free, so
  touching utterances leave their common point free); the file start (0) and the file end (soundfile duration floored
  to 10 ms) are always free.  Reference times carry <= 3 decimals and are handled as integer milliseconds (exact).
* the walk starts at 0; per clip the **target length** is drawn exactly as in v1 (same rng, same seed, same 10 ms
  rounding), and the clip end is the free tick **nearest to start + target within [start + min_len, start + max_len]**
  (default [35, 55] s; ties -> the earlier tick).  If that window holds no free tick the clip is **extended** to the
  first free tick after ``start + max_len`` and recorded as ``"extended": true``.  When fewer than ``min_len`` seconds
  remain the **tail is dropped** (its utterances and tokens are counted in the ``.meta.json``).
* every reference utterance lies entirely inside one clip or inside the dropped tail -- asserted by the builder (the
  ``.meta.json`` records ``straddling_utterances: 0``); the clip references (``refs`` command, midpoint rule) are then
  exact without clamping (``--require-whole`` checks it).
* manifest rows: ``{"clip_id", "uri", "start", "end", "target_end", "extended"}`` (``target_end`` = start + drawn length,
  the point the boundary was snapped from).  Clip ids, wav / rttm / uem / list layout as in v1, under their own root::

    python -m wpf.eval.clips build --align utterance --corpus alimeeting --subset eval --list eval.lst \
        --out-root pyannote_work/data/_p10/clips_v2 [--ref-dir pyannote_work/data/_p10/refs/alimeeting_eval] \
        [--min-len 35 --max-len 55] [--v1-manifest pyannote_work/data/_p10/clips/alimeeting_eval.clips.jsonl]
    python -m wpf.eval.clips refs --manifest .../clips_v2/alimeeting_eval.clips.jsonl \
        --ref-dir .../refs/alimeeting_eval --out-dir .../refs/clips_v2/alimeeting_eval --require-whole
"""
from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import soundfile as sf

DEFAULT_SEED = 20260930
SAMPLE_RATE = 16000
TICKS_PER_S = 100  # clip boundaries are multiples of 10 ms
MIN_RTTM_PIECE = 0.05
MS_PER_TICK = 1000 // TICKS_PER_S
ALIGN_CHOICES = ("none", "utterance")  # none = v1 (fixed lengths), utterance = v2 (boundaries at reference-free times)
V2_MIN_LEN = 35.0
V2_MAX_LEN = 55.0
V2_PROTOCOL = "clips-v2-utterance-aligned"


# ----------------------------------------------------------------------------------------------- helpers
def stable_hash(text: str) -> int:
    """Process-independent 32-bit hash of ``text`` (Python's ``hash()`` is salted per process)."""
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:4], "big")


def default_data_root() -> Path:
    """``$WPF_DATA_ROOT``, else ``./pyannote_work/data``, else ``./data``."""
    env = os.environ.get("WPF_DATA_ROOT")
    if env:
        return Path(env)
    for cand in (Path("pyannote_work") / "data", Path("data")):
        if cand.is_dir():
            return cand
    raise FileNotFoundError("data root not found: pass data_root / --data-root or set WPF_DATA_ROOT")


def read_list(path: Path | str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [line.strip() for line in fh if line.strip()]


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_sha256(path: Path | str) -> str:
    """Write ``<path>.sha256`` as ``<hex> *<basename>`` (``sha256sum -c`` compatible from that folder)."""
    path = Path(path)
    digest = sha256_file(path)
    with open(str(path) + ".sha256", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{digest} *{path.name}\n")
    return digest


def verify_sha256(path: Path | str) -> bool | None:
    """True/False if a ``.sha256`` sidecar exists and matches/doesn't; None when there is no sidecar."""
    side = Path(str(path) + ".sha256")
    if not side.is_file():
        return None
    expected = side.read_text(encoding="utf-8").split()[0].lower()
    return expected == sha256_file(path)


def write_jsonl(rows: Iterable[dict], path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:  # LF on every OS -> stable sha256
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path | str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ----------------------------------------------------------------------------------------------- manifest
def plan_clips(uri: str, n_frames: int, sample_rate: int = SAMPLE_RATE, seed: int = DEFAULT_SEED,
               lo: float = 40.0, hi: float = 50.0) -> list[dict]:
    """Clip rows for one meeting of ``n_frames`` samples (see module docstring for the protocol)."""
    if not 0 < lo <= hi:
        raise ValueError(f"need 0 < lo <= hi, got lo={lo} hi={hi}")
    rng = np.random.default_rng(seed + stable_hash(uri))
    end_t = n_frames * TICKS_PER_S // sample_rate  # file end floored to 10 ms
    lo_t = int(round(lo * TICKS_PER_S))
    rows: list[dict] = []
    b = 0
    while end_t - b >= lo_t:
        length_t = int(round(float(rng.uniform(lo, hi)) * TICKS_PER_S))
        e = min(b + length_t, end_t)  # overshoot -> remaining span (>= lo) is the last clip
        rows.append({"clip_id": f"{uri}_c{len(rows):04d}", "uri": uri,
                     "start": b / TICKS_PER_S, "end": e / TICKS_PER_S})
        b = e
    return rows


def make_clip_manifest(corpus: str, subset: str, list_name: str, seed: int = DEFAULT_SEED,
                       lo: float = 40.0, hi: float = 50.0, data_root: Path | str | None = None, *,
                       align: str = "none", ref_dir: Path | str | None = None, min_len: float = V2_MIN_LEN,
                       max_len: float = V2_MAX_LEN) -> list[dict]:
    """Clip rows for every uri of ``<data_root>/<corpus>/lists/<list_name>`` (durations from soundfile).

    ``align="none"`` (default) = v1 fixed-length clips; ``align="utterance"`` = v2 (``plan_clips_aligned``, references
    from ``ref_dir``, default ``<data_root>/_p10/refs/<corpus>_<subset>``; see ``make_clip_manifest_v2`` for the stats)."""
    if align not in ALIGN_CHOICES:
        raise ValueError(f"align must be one of {ALIGN_CHOICES}, got {align!r}")
    root = Path(data_root) if data_root is not None else default_data_root()
    if align == "utterance":
        return make_clip_manifest_v2(corpus, subset, list_name, seed=seed, lo=lo, hi=hi, data_root=root, ref_dir=ref_dir,
                                     min_len=min_len, max_len=max_len)[0]
    rows: list[dict] = []
    for uri in read_list(root / corpus / "lists" / list_name):
        info = sf.info(str(root / corpus / "wav" / subset / f"{uri}.wav"))
        if info.samplerate != SAMPLE_RATE or info.channels != 1:
            raise ValueError(f"{uri}: expected 16 kHz mono, got {info.samplerate} Hz x {info.channels}")
        rows.extend(plan_clips(uri, info.frames, info.samplerate, seed=seed, lo=lo, hi=hi))
    return rows


# ----------------------------------------------------------------------------------------------- v2 (utterance-aligned)
def _ms(t: float) -> int:
    """Seconds -> integer milliseconds (reference times carry <= 3 decimals, so this is exact)."""
    return int(round(float(t) * 1000))


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def utterance_spans_ms(ref_rows: Iterable[dict], end_ms: int) -> tuple[list[tuple[int, int]], int]:
    """``([(start_ms, end_ms)], n_clamped)``: every reference row clamped to ``[0, end_ms]`` (the file end); ``n_clamped``
    counts rows that ended after the file end (the file end is always a valid boundary)."""
    spans: list[tuple[int, int]] = []
    n_clamped = 0
    for r in ref_rows:
        s, e = _ms(r["start"]), _ms(r["end"])
        if e > end_ms:
            n_clamped += 1
            e = end_ms
        s = min(max(0, s), end_ms)
        spans.append((s, max(s, e)))
    return spans, n_clamped


def busy_intervals(spans: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Union of the **open** intervals ``(s, e)`` (``e > s``), sorted: a point t is busy iff ``s < t < e`` for some span.
    Touching spans (``e == next s``) are not merged, so their common point stays free."""
    merged: list[tuple[int, int]] = []
    for s, e in sorted(sp for sp in spans if sp[1] > sp[0]):
        if merged and s < merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def free_tick_ranges(spans: Iterable[tuple[int, int]], end_tick: int) -> list[tuple[int, int]]:
    """Sorted closed ranges ``[lo, hi]`` of 10 ms ticks (t = k / 100 s, ``0 <= k <= end_tick``) at which no span
    (milliseconds, see ``busy_intervals``) is active.  Tick 0 and ``end_tick`` are always free."""
    ranges: list[tuple[int, int]] = []
    free_from = 0  # ms
    for s, e in busy_intervals(spans):
        lo, hi = _ceil_div(free_from, MS_PER_TICK), min(s // MS_PER_TICK, end_tick)
        if lo <= hi:
            ranges.append((lo, hi))
        free_from = max(free_from, e)
    lo = min(_ceil_div(free_from, MS_PER_TICK), end_tick)
    if not ranges or ranges[-1][1] < lo:
        ranges.append((lo, end_tick))
    else:
        ranges[-1] = (ranges[-1][0], end_tick)
    if ranges[0][0] > 0:  # the file start is free by definition (spans never start before 0)
        ranges.insert(0, (0, 0))
    return ranges


def nearest_free_tick(ranges: list[tuple[int, int]], lo: int, hi: int, target: int) -> Optional[int]:
    """Free tick in ``[lo, hi]`` nearest to ``target`` (ties -> the earlier tick); None when the window has none."""
    best: Optional[tuple[int, int]] = None
    for r_lo, r_hi in ranges:
        if r_hi < lo:
            continue
        if r_lo > hi:
            break
        a, b = max(r_lo, lo), min(r_hi, hi)
        t = min(max(target, a), b)
        d = abs(t - target)
        if best is None or d < best[0]:
            best = (d, t)
    return None if best is None else best[1]


def first_free_tick_after(ranges: list[tuple[int, int]], tick: int) -> Optional[int]:
    """Smallest free tick ``> tick`` (None if there is none)."""
    for r_lo, r_hi in ranges:
        if r_hi > tick:
            return max(r_lo, tick + 1)
    return None


def plan_clips_aligned(uri: str, n_frames: int, ref_rows: Iterable[dict], sample_rate: int = SAMPLE_RATE,
                       seed: int = DEFAULT_SEED, lo: float = 40.0, hi: float = 50.0, min_len: float = V2_MIN_LEN,
                       max_len: float = V2_MAX_LEN) -> tuple[list[dict], dict]:
    """v2 clip rows for one meeting + planning info (see the module docstring, "Clip protocol v2").

    Returns ``(rows, info)``; ``info`` = ``{end_s, n_utts, n_utts_clamped_at_file_end, tail: [start_s, end_s] | None,
    n_free_ranges, snaps: [boundary - target in s for every clip], extended: [clip_id, ...]}``."""
    if not 0 < lo <= hi:
        raise ValueError(f"need 0 < lo <= hi, got lo={lo} hi={hi}")
    if not 0 < min_len <= lo or hi > max_len:
        raise ValueError(f"need 0 < min_len <= lo <= hi <= max_len, got {min_len} / {lo} / {hi} / {max_len}")
    ref_rows = list(ref_rows)
    rng = np.random.default_rng(seed + stable_hash(uri))
    end_t = n_frames * TICKS_PER_S // sample_rate  # file end floored to 10 ms (as in v1)
    spans, n_clamped = utterance_spans_ms(ref_rows, end_t * MS_PER_TICK)
    ranges = free_tick_ranges(spans, end_t)
    min_t, max_t = int(round(min_len * TICKS_PER_S)), int(round(max_len * TICKS_PER_S))
    rows: list[dict] = []
    snaps: list[float] = []
    b = 0
    while end_t - b >= min_t:
        length_t = int(round(float(rng.uniform(lo, hi)) * TICKS_PER_S))  # the v1 draw, same rng sequence
        target = b + length_t
        e = nearest_free_tick(ranges, b + min_t, min(b + max_t, end_t), target)
        extended = e is None
        if extended:  # no free tick in the window (only possible when b + max_t < end_t; the file end is free)
            e = first_free_tick_after(ranges, b + max_t)
            if e is None:  # cannot happen: end_t is free and > b + max_t here
                raise AssertionError(f"{uri}: no free tick after {(b + max_t) / TICKS_PER_S} s")
        rows.append({"clip_id": f"{uri}_c{len(rows):04d}", "uri": uri, "start": b / TICKS_PER_S, "end": e / TICKS_PER_S,
                     "target_end": target / TICKS_PER_S, "extended": extended})
        snaps.append((e - target) / TICKS_PER_S)
        b = e
    info = {"end_s": end_t / TICKS_PER_S, "n_utts": len(ref_rows), "n_utts_clamped_at_file_end": n_clamped,
            "tail": [b / TICKS_PER_S, end_t / TICKS_PER_S] if end_t > b else None, "n_free_ranges": len(ranges),
            "snaps": snaps, "extended": [r["clip_id"] for r in rows if r["extended"]]}
    return rows, info


def utterance_placement(clips: list[dict], ref_rows: Iterable[dict], end_s: Optional[float] = None) -> dict:
    """Where every reference utterance of one meeting falls w.r.t. its clips (exact, integer milliseconds).

    ``clips`` = the meeting's manifest rows; ``end_s`` = file end (utterances are clamped to it, None = no clamp).
    Returns ``{"inside": [(clip_id, row)], "tail": [rows entirely at/after the last clip end], "straddling": [rows with
    a clip boundary strictly inside], "outside": [rows neither inside a clip nor in the tail, e.g. before the first
    clip]}``.  Boundaries = every clip start and end."""
    clips = sorted(clips, key=lambda c: c["start"])
    out: dict[str, list] = {"inside": [], "tail": [], "straddling": [], "outside": []}
    if not clips:
        out["tail"] = list(ref_rows)
        return out
    bounds = sorted({_ms(c["start"]) for c in clips} | {_ms(c["end"]) for c in clips})
    starts = [_ms(c["start"]) for c in clips]
    last_end = _ms(clips[-1]["end"])
    end_ms = _ms(end_s) if end_s is not None else None
    for r in ref_rows:
        s, e = _ms(r["start"]), _ms(r["end"])
        if end_ms is not None:
            e, s = min(e, end_ms), min(s, end_ms)
            e = max(s, e)
        i = bisect.bisect_right(bounds, s)  # first boundary > s
        if i < len(bounds) and bounds[i] < e:
            out["straddling"].append(r)
            continue
        if s >= last_end:
            out["tail"].append(r)
            continue
        k = bisect.bisect_right(starts, s) - 1
        if k >= 0 and starts[k] <= s and e <= _ms(clips[k]["end"]):
            out["inside"].append((clips[k]["clip_id"], r))
        else:
            out["outside"].append(r)
    return out


def _n_tokens(rows: Iterable[dict]) -> int:
    from wpf.eval.textnorm import tokenize

    return sum(len(tokenize(r.get("text") or "")) for r in rows)


def make_clip_manifest_v2(corpus: str, subset: str, list_name: str, seed: int = DEFAULT_SEED, lo: float = 40.0,
                          hi: float = 50.0, data_root: Path | str | None = None, ref_dir: Path | str | None = None,
                          min_len: float = V2_MIN_LEN, max_len: float = V2_MAX_LEN) -> tuple[list[dict], dict]:
    """v2 rows for every uri of the list + per-uri planning info and placement counts.

    Raises ``AssertionError`` when any reference utterance straddles a clip boundary or lies outside every clip and the
    tail (the v2 invariant)."""
    root = Path(data_root) if data_root is not None else default_data_root()
    ref_dir = Path(ref_dir) if ref_dir is not None else root / "_p10" / "refs" / f"{corpus}_{subset}"
    rows: list[dict] = []
    per_uri: dict[str, dict] = {}
    for uri in read_list(root / corpus / "lists" / list_name):
        info = sf.info(str(root / corpus / "wav" / subset / f"{uri}.wav"))
        if info.samplerate != SAMPLE_RATE or info.channels != 1:
            raise ValueError(f"{uri}: expected 16 kHz mono, got {info.samplerate} Hz x {info.channels}")
        ref_path = ref_dir / f"{uri}.ref.jsonl"
        if not ref_path.is_file():
            raise FileNotFoundError(f"reference missing for {uri}: {ref_path} (v2 boundaries need the meeting reference)")
        ref_rows = read_jsonl(ref_path)
        uri_rows, plan = plan_clips_aligned(uri, info.frames, ref_rows, info.samplerate, seed=seed, lo=lo, hi=hi,
                                            min_len=min_len, max_len=max_len)
        place = utterance_placement(uri_rows, ref_rows, end_s=plan["end_s"])
        bad = place["straddling"] + place["outside"]
        if bad:
            raise AssertionError(f"{uri}: {len(place['straddling'])} utterance(s) straddle a v2 clip boundary and "
                                 f"{len(place['outside'])} lie outside every clip and the tail, first: {bad[0]}")
        plan.update({"ref_sha256": sha256_file(ref_path), "n_inside": len(place["inside"]), "n_tail": len(place["tail"]),
                     "n_straddling": 0, "tokens_inside": _n_tokens(r for _, r in place["inside"]),
                     "tokens_tail": _n_tokens(place["tail"]), "duration_s": info.frames / info.samplerate})
        per_uri[uri] = plan
        rows.extend(uri_rows)
    return rows, per_uri


def write_manifest(rows: list[dict], path: Path | str) -> str:
    """Write the manifest JSONL (LF line endings) and its ``.sha256`` sidecar; return the hex digest."""
    write_jsonl(rows, path)
    return write_sha256(path)


def read_manifest(path: Path | str, verify: bool = True) -> list[dict]:
    if verify and verify_sha256(path) is False:
        raise ValueError(f"{path}: sha256 does not match its .sha256 sidecar (manifest is frozen)")
    return read_jsonl(path)


def _frames(t: float, sample_rate: int = SAMPLE_RATE) -> int:
    return int(round(t * sample_rate))


def cut_clips(manifest_path: Path | str, wav_root: Path | str, out_dir: Path | str,
              overwrite: bool = False) -> list[Path]:
    """Cut ``<wav_root>/<uri>.wav`` into ``<out_dir>/<clip_id>.wav`` (16 kHz mono PCM16, exact samples).

    Existing outputs with the right number of frames are kept unless ``overwrite``; writes go through a
    ``.part`` file + rename so an interrupted run never leaves a truncated wav behind.
    """
    rows = read_manifest(manifest_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_uri: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_uri[r["uri"]].append(r)
    written: list[Path] = []
    for uri, clips in by_uri.items():
        src = Path(wav_root) / f"{uri}.wav"
        with sf.SoundFile(str(src)) as fh:
            if fh.samplerate != SAMPLE_RATE or fh.channels != 1:
                raise ValueError(f"{src}: expected 16 kHz mono, got {fh.samplerate} Hz x {fh.channels}")
            for c in clips:
                s, e = _frames(c["start"]), _frames(c["end"])
                if e > fh.frames:
                    raise ValueError(f"{c['clip_id']}: clip end {c['end']} beyond {src} ({fh.frames} frames)")
                out = out_dir / f"{c['clip_id']}.wav"
                if out.is_file() and not overwrite and sf.info(str(out)).frames == e - s:
                    written.append(out)
                    continue
                fh.seek(s)
                data = fh.read(e - s, dtype="int16")
                if len(data) != e - s:
                    raise IOError(f"{src}: short read for {c['clip_id']} ({len(data)} of {e - s} frames)")
                part = out.with_name(out.name + ".part")
                sf.write(str(part), data, SAMPLE_RATE, subtype="PCM_16", format="WAV")
                os.replace(part, out)
                written.append(out)
    return written


# ----------------------------------------------------------------------------------------------- references
def _clips_by_uri(manifest: list[dict]) -> dict[str, list[dict]]:
    by_uri: dict[str, list[dict]] = defaultdict(list)
    for c in manifest:
        by_uri[c["uri"]].append(c)
    for clips in by_uri.values():
        clips.sort(key=lambda c: c["start"])
    return by_uri


def clip_reference(ref_rows: Iterable[dict], manifest: list[dict]) -> dict[str, list[dict]]:
    """Assign FORMATS section-1 reference rows to clips by midpoint; return ``{clip_id: [rows]}``.

    Every clip of the manifest is a key (possibly with an empty list).  Output rows keep all input fields,
    with ``uri`` = clip_id, clip-relative ``start``/``end`` clamped to the clip, and the originals in
    ``parent_uri``/``parent_start``/``parent_end``.  Rows are sorted by (start, end).
    """
    by_uri = _clips_by_uri(manifest)
    starts = {u: [c["start"] for c in cs] for u, cs in by_uri.items()}
    out: dict[str, list[dict]] = {c["clip_id"]: [] for c in manifest}
    for row in ref_rows:
        clips = by_uri.get(row["uri"])
        if not clips:
            continue
        mid = (float(row["start"]) + float(row["end"])) / 2.0
        i = bisect.bisect_right(starts[row["uri"]], mid) - 1
        if i < 0 or not (clips[i]["start"] <= mid < clips[i]["end"]):
            continue  # midpoint in the dropped remainder (or outside every clip)
        c = clips[i]
        length = c["end"] - c["start"]
        new = dict(row)
        new["uri"] = c["clip_id"]
        new["start"] = round(max(0.0, float(row["start"]) - c["start"]), 3)
        new["end"] = round(min(length, float(row["end"]) - c["start"]), 3)
        new["parent_uri"] = row["uri"]
        new["parent_start"] = row["start"]
        new["parent_end"] = row["end"]
        out[c["clip_id"]].append(new)
    for rows in out.values():
        rows.sort(key=lambda r: (r["start"], r["end"]))
    return out


def read_rttm_segments(rttm_path: Path | str) -> list[tuple[str, str, float, float, str]]:
    """``[(file_id, channel, start, end, label)]`` for every SPEAKER line."""
    segs = []
    with open(rttm_path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                start = float(p[3])
                segs.append((p[1], p[2], start, start + float(p[4]), p[7]))
    return segs


def clip_rttm(rttm_path: Path | str, manifest: list[dict], min_dur: float = MIN_RTTM_PIECE) -> dict[str, list[str]]:
    """Clip the reference RTTM segments to each clip; return ``{clip_id: [rttm lines]}`` (clip-relative).

    Segments are cut at the clip boundaries; pieces shorter than ``min_dur`` are dropped.  Only clips whose
    uri appears in the RTTM are keys.  Lines are sorted by (start, duration, label), no trailing newline.
    """
    by_uri = _clips_by_uri(manifest)
    out: dict[str, list[tuple[float, str]]] = {}
    for file_id, chan, s, e, label in read_rttm_segments(rttm_path):
        for c in by_uri.get(file_id, ()):
            out.setdefault(c["clip_id"], [])
            cs, ce = max(s, c["start"]), min(e, c["end"])
            if ce - cs < min_dur - 1e-9:
                continue
            rs = round(cs - c["start"], 3)
            dur = round(ce - cs, 3)
            out[c["clip_id"]].append(
                ((rs, dur, label), f"SPEAKER {c['clip_id']} {chan} {rs:.3f} {dur:.3f} <NA> <NA> {label} <NA> <NA>"))
    return {cid: [line for _, line in sorted(v, key=lambda t: t[0])] for cid, v in out.items()}


def clips_overlapping(manifest: list[dict], spans_by_uri: dict[str, list[list[float]]]) -> set[str]:
    """clip_ids whose [start, end) intersects any span of their uri (e.g. far-field enrollment spans)."""
    hit = set()
    for c in manifest:
        for s, e in spans_by_uri.get(c["uri"], ()):
            if s < c["end"] and e > c["start"]:
                hit.add(c["clip_id"])
                break
    return hit


def write_clip_refs(manifest: list[dict], ref_dir: Path | str, out_dir: Path | str) -> int:
    """``<ref_dir>/<uri>.ref.jsonl`` -> ``<out_dir>/<clip_id>.ref.jsonl`` for every clip; returns #rows."""
    out_dir = Path(out_dir)
    n = 0
    for uri in sorted({c["uri"] for c in manifest}):
        rows = read_jsonl(Path(ref_dir) / f"{uri}.ref.jsonl")
        per_clip = clip_reference(rows, [c for c in manifest if c["uri"] == uri])
        for cid, crows in per_clip.items():
            write_jsonl(crows, out_dir / f"{cid}.ref.jsonl")
            n += len(crows)
    return n


def whole_utterance_check(manifest: list[dict], ref_dir: Path | str) -> dict:
    """v2 check of the clip references: every utterance inside one clip (assigned whole, no clamping) or in a dropped
    tail; returns counts + up to 5 offending rows (``ok`` False when anything straddles or lies outside)."""
    res = {"n_utts": 0, "inside": 0, "tail": 0, "straddling": 0, "outside": 0, "examples": []}
    for uri in sorted({c["uri"] for c in manifest}):
        rows = read_jsonl(Path(ref_dir) / f"{uri}.ref.jsonl")
        place = utterance_placement([c for c in manifest if c["uri"] == uri], rows)
        res["n_utts"] += len(rows)
        for k in ("inside", "tail", "straddling", "outside"):
            res[k] += len(place[k])
        for r in (place["straddling"] + place["outside"])[: max(0, 5 - len(res["examples"]))]:
            res["examples"].append({k: r.get(k) for k in ("uri", "speaker", "start", "end")})
    res["ok"] = res["straddling"] == 0 and res["outside"] == 0
    return res


def segments_cut_by_boundaries(segs: Iterable[tuple[str, str, float, float, str]], clips: list[dict],
                               ref_rows: Optional[Iterable[dict]] = None) -> tuple[int, int]:
    """``(n_cut, n_cut_at_junction)``: RTTM segments with a clip boundary strictly inside (informational for v2: DER is
    time-based), and how many of those cuts sit at a junction of the reference utterances (a reference utterance ends
    and another starts exactly there, e.g. the corpus RTTM merged two touching same-speaker TextGrid intervals)."""
    bounds = sorted({_ms(c["start"]) for c in clips} | {_ms(c["end"]) for c in clips})
    ends = {_ms(r["end"]) for r in ref_rows or ()}
    starts = {_ms(r["start"]) for r in ref_rows or ()}
    n = n_junction = 0
    for _, _, s, e, _ in segs:
        s_ms, e_ms = _ms(s), _ms(e)
        i = bisect.bisect_right(bounds, s_ms)
        hit = [b for b in bounds[i:] if b < e_ms]
        if hit:
            n += 1
            n_junction += all(b in ends and b in starts for b in hit)
    return n, n_junction


# ----------------------------------------------------------------------------------------------- CLI
def summarize(rows: list[dict], durations: dict[str, float]) -> dict:
    per_uri: dict[str, int] = defaultdict(int)
    for r in rows:
        per_uri[r["uri"]] += 1
    clip_s = sum(r["end"] - r["start"] for r in rows)
    total_s = sum(durations.values())
    lengths = [r["end"] - r["start"] for r in rows]
    return {
        "n_files": len(durations), "n_clips": len(rows),
        "clips_per_file_min": min(per_uri.values()) if per_uri else 0,
        "clips_per_file_max": max(per_uri.values()) if per_uri else 0,
        "clip_len_min": round(min(lengths), 2) if lengths else None,
        "clip_len_median": round(statistics.median(lengths), 2) if lengths else None,
        "clip_len_max": round(max(lengths), 2) if lengths else None,
        "clip_hours": round(clip_s / 3600, 4), "audio_hours": round(total_s / 3600, 4),
        "dropped_remainder_s": round(total_s - clip_s, 2),
    }


def _write_clip_side_files(rows: list[dict], durations: dict[str, float], root: Path, corpus: str, subset: str,
                           out_root: Path, tag: str, ref_dir: Optional[Path] = None) -> tuple[int, int]:
    """Clip RTTM / UEM / list files for DER on clips; returns ``segments_cut_by_boundaries`` summed over the meetings."""
    rttm_dir, uem_dir = out_root / "rttm" / tag, out_root / "uem" / tag
    rttm_dir.mkdir(parents=True, exist_ok=True)
    uem_dir.mkdir(parents=True, exist_ok=True)
    n_cut = n_junction = 0
    for uri in durations:
        uri_clips = [c for c in rows if c["uri"] == uri]
        rttm_path = root / corpus / "rttm" / subset / f"{uri}.rttm"
        lines = clip_rttm(rttm_path, uri_clips)
        if uri_clips:
            refs = read_jsonl(ref_dir / f"{uri}.ref.jsonl") if ref_dir is not None else None
            a, b = segments_cut_by_boundaries(read_rttm_segments(rttm_path), uri_clips, refs)
            n_cut, n_junction = n_cut + a, n_junction + b
        for c in uri_clips:
            with open(rttm_dir / f"{c['clip_id']}.rttm", "w", encoding="utf-8", newline="\n") as fh:
                fh.writelines(line + "\n" for line in lines.get(c["clip_id"], []))
            with open(uem_dir / f"{c['clip_id']}.uem", "w", encoding="utf-8", newline="\n") as fh:
                fh.write(f"{c['clip_id']} 1 0.000 {c['end'] - c['start']:.3f}\n")
    (out_root / "lists").mkdir(parents=True, exist_ok=True)
    with open(out_root / "lists" / f"{tag}.lst", "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(c["clip_id"] + "\n" for c in rows)
    return n_cut, n_junction


def _pct(a: float, b: float) -> Optional[float]:
    return round(100.0 * a / b, 2) if b else None


def v1_comparison(v1_manifest: Path, ref_dir: Path, uris: list[str]) -> dict:
    """Boundary statistics of a v1 manifest on the same references (the artefact v2 removes)."""
    from wpf.eval.textnorm import tokenize

    v1 = read_manifest(v1_manifest)
    by_uri = _clips_by_uri(v1)
    n_utt = n_tok = s_utt = s_tok = mid_dropped_tok = 0
    for uri in uris:
        rows = read_jsonl(ref_dir / f"{uri}.ref.jsonl")
        place = utterance_placement(by_uri.get(uri, []), rows)
        n_utt += len(rows)
        n_tok += sum(len(tokenize(r["text"])) for r in rows)
        s_utt += len(place["straddling"])
        s_tok += sum(len(tokenize(r["text"])) for r in place["straddling"])
        assigned = clip_reference(rows, by_uri.get(uri, []))
        mid_dropped_tok += sum(len(tokenize(r["text"])) for r in rows) - sum(
            len(tokenize(r["text"])) for crows in assigned.values() for r in crows)
    lengths = [c["end"] - c["start"] for c in v1]
    return {"manifest": str(v1_manifest), "sha256": sha256_file(v1_manifest), "n_clips": len(v1),
            "clip_hours": round(sum(lengths) / 3600, 4), "straddling_utterances": s_utt, "straddling_tokens": s_tok,
            "straddling_utterances_pct": _pct(s_utt, n_utt), "straddling_tokens_pct": _pct(s_tok, n_tok),
            "dropped_tokens_midpoint_rule": mid_dropped_tok, "n_ref_utts": n_utt, "n_ref_tokens": n_tok}


def _cmd_build_v2(args: argparse.Namespace) -> int:
    root = Path(args.data_root) if args.data_root else default_data_root()
    out_root = Path(args.out_root)
    v1_root = root / "_p10" / "clips"
    if out_root.resolve() == v1_root.resolve():
        print(f"ERROR: --align utterance must not write into the v1 clip folder {v1_root} (use e.g. _p10/clips_v2)",
              file=sys.stderr)
        return 2
    tag = f"{args.corpus}_{args.subset}"
    list_path = root / args.corpus / "lists" / args.list
    ref_dir = Path(args.ref_dir) if args.ref_dir else root / "_p10" / "refs" / tag
    rows, per_uri = make_clip_manifest_v2(args.corpus, args.subset, args.list, seed=args.seed, lo=args.lo, hi=args.hi,
                                          data_root=root, ref_dir=ref_dir, min_len=args.min_len, max_len=args.max_len)
    manifest_path = out_root / f"{tag}.clips.jsonl"
    if manifest_path.is_file() and not args.overwrite:
        tmp = out_root / f".{tag}.clips.jsonl.new"
        write_jsonl(rows, tmp)
        same = sha256_file(tmp) == sha256_file(manifest_path)
        tmp.unlink()
        if not same:
            print(f"ERROR: {manifest_path} exists with different content (frozen manifest); pass --overwrite to replace it "
                  f"(also re-cuts the clip wavs)", file=sys.stderr)
            return 2
    digest = write_manifest(rows, manifest_path)
    uris = read_list(list_path)
    durations = {u: per_uri[u]["duration_s"] for u in uris}
    summary = summarize(rows, durations)
    lengths = [r["end"] - r["start"] for r in rows]
    snaps = [abs(s) for u in uris for s in per_uri[u]["snaps"]]
    clip_tokens: dict[str, int] = defaultdict(int)
    from wpf.eval.textnorm import tokenize

    for uri in uris:  # tokens per clip (whole utterances, exact containment)
        place = utterance_placement([r for r in rows if r["uri"] == uri], read_jsonl(ref_dir / f"{uri}.ref.jsonl"),
                                    end_s=per_uri[uri]["end_s"])
        for cid, r in place["inside"]:
            clip_tokens[cid] += len(tokenize(r["text"]))
    hist_edges = [35, 40, 45, 50, 55, 60, 90, 120]
    hist = {f"[{a},{b})": sum(1 for x in lengths if a <= x < b) for a, b in zip(hist_edges[:-1], hist_edges[1:])}
    hist[f">={hist_edges[-1]}"] = sum(1 for x in lengths if x >= hist_edges[-1])
    n_utts = sum(per_uri[u]["n_utts"] for u in uris)
    n_inside = sum(per_uri[u]["n_inside"] for u in uris)
    n_tail = sum(per_uri[u]["n_tail"] for u in uris)
    tok_in = sum(per_uri[u]["tokens_inside"] for u in uris)
    tok_tail = sum(per_uri[u]["tokens_tail"] for u in uris)
    extended = [{"clip_id": r["clip_id"], "start": r["start"], "end": r["end"], "length": round(r["end"] - r["start"], 2)}
                for r in rows if r["extended"]]
    summary.update({
        "n_extended": len(extended), "extended_len_max": max((e["length"] for e in extended), default=None),
        "n_clips_over_60s": sum(1 for x in lengths if x > 60.0), "n_clips_over_90s": sum(1 for x in lengths if x > 90.0),
        "length_histogram": hist,
        "n_ref_utts": n_utts, "n_ref_tokens": tok_in + tok_tail, "n_utts_in_clips": n_inside, "n_tokens_in_clips": tok_in,
        "dropped_tail_utts": n_tail, "dropped_tail_tokens": tok_tail,
        "dropped_tail_s": round(sum((p["tail"][1] - p["tail"][0]) if p["tail"] else 0.0 for p in per_uri.values()), 2),
        "n_clips_without_ref_tokens": sum(1 for r in rows if clip_tokens.get(r["clip_id"], 0) == 0),
        "clips_without_ref_tokens": [r["clip_id"] for r in rows if clip_tokens.get(r["clip_id"], 0) == 0],
        "straddling_utterances": sum(per_uri[u]["n_straddling"] for u in uris),
        "utts_clamped_at_file_end": sum(per_uri[u]["n_utts_clamped_at_file_end"] for u in uris),
        "snap_abs_s": {"median": round(statistics.median(snaps), 2) if snaps else None,
                       "mean": round(statistics.fmean(snaps), 2) if snaps else None,
                       "max": round(max(snaps), 2) if snaps else None},
    })
    if summary["straddling_utterances"] != 0 or n_inside + n_tail != n_utts:
        raise AssertionError(f"{tag}: v2 invariant violated ({summary['straddling_utterances']} straddling, "
                             f"{n_inside} + {n_tail} != {n_utts})")
    n_cut, n_junction = _write_clip_side_files(rows, durations, root, args.corpus, args.subset, out_root, tag, ref_dir)
    v1_manifest = Path(args.v1_manifest) if args.v1_manifest else v1_root / f"{tag}.clips.jsonl"
    refs_manifest = ref_dir / "manifest.json"
    meta = {
        "protocol": V2_PROTOCOL, "corpus": args.corpus, "subset": args.subset, "list": args.list,
        "list_sha256": sha256_file(list_path), "manifest": manifest_path.name, "manifest_sha256": digest,
        "seed": args.seed, "lo": args.lo, "hi": args.hi, "min_len": args.min_len, "max_len": args.max_len,
        "resolution_s": 1 / TICKS_PER_S,
        "rng": "target length = numpy.random.default_rng(seed + int.from_bytes(sha256(uri.encode('utf-8')).digest()[:4], "
               "'big')).uniform(lo, hi) rounded to 10 ms (the v1 draw, one per clip)",
        "rules": {
            "free_time": "10 ms tick t with no reference utterance (any speaker) active: no utterance has start < t < end "
                         "(integer ms); file start and end (duration floored to 10 ms) always free",
            "boundary": "free tick nearest to start + target within [start + min_len, start + max_len]; ties -> earlier tick",
            "extended": "window without a free tick -> first free tick after start + max_len; row 'extended': true",
            "tail": "remainder < min_len dropped (utterances / tokens counted)",
            "invariant": "every reference utterance lies entirely inside one clip or inside the dropped tail (asserted)",
        },
        "refs": {"dir": str(ref_dir), "manifest_json_sha256": sha256_file(refs_manifest) if refs_manifest.is_file() else None,
                 "per_uri_sha256": {u: per_uri[u]["ref_sha256"] for u in uris}},
        "numpy": np.__version__, "summary": summary,
        "checks": {"straddling_utterances": summary["straddling_utterances"],
                   "no_straddle": "0 utterances straddle a boundary (asserted while planning and recounted on the written "
                                  "manifest)",
                   "tokens_conserved": tok_in + tok_tail == summary["n_ref_tokens"],
                   "rttm_segments_cut_by_boundaries": n_cut,
                   "rttm_segments_cut_at_utterance_junction": n_junction,
                   "rttm_note": "reference RTTM segments are cut at clip boundaries as in v1 (DER is time-based); the corpus "
                                "RTTM can merge touching same-speaker TextGrid intervals into one segment, and a v2 boundary "
                                "may sit exactly at such a junction (a reference utterance ends and the next one starts "
                                "there): 'cut_at_utterance_junction' counts those, i.e. no transcribed utterance is cut"},
        "extended_clips": extended,
        "per_uri": {u: {"n_clips": sum(1 for r in rows if r["uri"] == u), "duration_s": per_uri[u]["duration_s"],
                        "n_extended": len(per_uri[u]["extended"]), "tail": per_uri[u]["tail"],
                        "n_utts": per_uri[u]["n_utts"], "tail_utts": per_uri[u]["n_tail"],
                        "tail_tokens": per_uri[u]["tokens_tail"]} for u in uris},
        "v1_comparison": v1_comparison(v1_manifest, ref_dir, uris) if v1_manifest.is_file() else None,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(out_root / f"{tag}.clips.meta.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    if not args.no_wav:
        cut_clips(manifest_path, root / args.corpus / "wav" / args.subset, out_root / "wav" / tag, overwrite=args.overwrite)
    print(json.dumps({"manifest": str(manifest_path), "sha256": digest,
                      **{k: v for k, v in summary.items() if k not in ("clips_without_ref_tokens", "length_histogram")}},
                     ensure_ascii=False))
    return 0


def _cmd_build(args: argparse.Namespace) -> int:
    if getattr(args, "align", "none") == "utterance":
        return _cmd_build_v2(args)
    root = Path(args.data_root) if args.data_root else default_data_root()
    out_root = Path(args.out_root)
    tag = f"{args.corpus}_{args.subset}"
    list_path = root / args.corpus / "lists" / args.list
    rows = make_clip_manifest(args.corpus, args.subset, args.list, seed=args.seed, lo=args.lo, hi=args.hi,
                              data_root=root)
    manifest_path = out_root / f"{tag}.clips.jsonl"
    digest = write_manifest(rows, manifest_path)
    wav_root = root / args.corpus / "wav" / args.subset
    durations = {u: sf.info(str(wav_root / f"{u}.wav")).duration for u in read_list(list_path)}
    summary = summarize(rows, durations)
    meta = {
        "corpus": args.corpus, "subset": args.subset, "list": args.list, "list_sha256": sha256_file(list_path),
        "manifest": manifest_path.name, "manifest_sha256": digest,
        "seed": args.seed, "lo": args.lo, "hi": args.hi, "resolution_s": 1 / TICKS_PER_S,
        "rng": "numpy.random.default_rng(seed + int.from_bytes(sha256(uri.encode('utf-8')).digest()[:4], 'big'))"
               ".uniform(lo, hi), rounded to 10 ms; overshoot >= lo kept as last clip; remainder < lo dropped",
        "numpy": np.__version__, "summary": summary,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(out_root / f"{tag}.clips.meta.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    # clip RTTM / UEM / list for DER on clips
    rttm_dir, uem_dir = out_root / "rttm" / tag, out_root / "uem" / tag
    rttm_dir.mkdir(parents=True, exist_ok=True)
    uem_dir.mkdir(parents=True, exist_ok=True)
    for uri in durations:
        uri_clips = [c for c in rows if c["uri"] == uri]
        lines = clip_rttm(root / args.corpus / "rttm" / args.subset / f"{uri}.rttm", uri_clips)
        for c in uri_clips:
            with open(rttm_dir / f"{c['clip_id']}.rttm", "w", encoding="utf-8", newline="\n") as fh:
                fh.writelines(line + "\n" for line in lines.get(c["clip_id"], []))
            with open(uem_dir / f"{c['clip_id']}.uem", "w", encoding="utf-8", newline="\n") as fh:
                fh.write(f"{c['clip_id']} 1 0.000 {c['end'] - c['start']:.3f}\n")
    (out_root / "lists").mkdir(parents=True, exist_ok=True)
    with open(out_root / "lists" / f"{tag}.lst", "w", encoding="utf-8", newline="\n") as fh:
        fh.writelines(c["clip_id"] + "\n" for c in rows)
    if not args.no_wav:
        cut_clips(manifest_path, wav_root, out_root / "wav" / tag, overwrite=args.overwrite)
    print(json.dumps({"manifest": str(manifest_path), "sha256": digest, **summary}, ensure_ascii=False))
    return 0


def _cmd_refs(args: argparse.Namespace) -> int:
    manifest = read_manifest(args.manifest)
    if getattr(args, "require_whole", False):
        chk = whole_utterance_check(manifest, args.ref_dir)
        print(f"whole-utterance check: {json.dumps(chk, ensure_ascii=False)}")
        if not chk["ok"]:
            print("ERROR: utterances straddle a clip boundary (not a v2 manifest?); no references written", file=sys.stderr)
            return 1
    n = write_clip_refs(manifest, args.ref_dir, args.out_dir)
    print(f"wrote clip references for {len(manifest)} clips ({n} utterances) to {args.out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.eval.clips", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="manifest + sha256 + clip wavs/rttm/uem for one corpus subset")
    b.add_argument("--corpus", required=True)
    b.add_argument("--subset", required=True)
    b.add_argument("--list", required=True, help="list file name under <data-root>/<corpus>/lists/")
    b.add_argument("--out-root", required=True)
    b.add_argument("--data-root", default=None)
    b.add_argument("--seed", type=int, default=DEFAULT_SEED)
    b.add_argument("--lo", type=float, default=40.0)
    b.add_argument("--hi", type=float, default=50.0)
    b.add_argument("--no-wav", action="store_true", help="skip cutting the clip wavs")
    b.add_argument("--overwrite", action="store_true")
    b.add_argument("--align", choices=ALIGN_CHOICES, default="none",
                   help="none = v1 fixed lengths (default); utterance = clip protocol v2 (boundaries at reference-free times)")
    b.add_argument("--ref-dir", default=None, help="v2: meeting references (default <data-root>/_p10/refs/<corpus>_<subset>)")
    b.add_argument("--min-len", type=float, default=V2_MIN_LEN, help="v2: shortest clip / boundary window start (s)")
    b.add_argument("--max-len", type=float, default=V2_MAX_LEN, help="v2: boundary window end (s); beyond = extended clip")
    b.add_argument("--v1-manifest", default=None, help="v2: v1 manifest for the comparison block of the .meta.json "
                                                       "(default <data-root>/_p10/clips/<corpus>_<subset>.clips.jsonl)")
    b.set_defaults(func=_cmd_build)
    r = sub.add_parser("refs", help="cut <uri>.ref.jsonl references into clip-relative <clip_id>.ref.jsonl")
    r.add_argument("--manifest", required=True)
    r.add_argument("--ref-dir", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--require-whole", action="store_true",
                   help="v2: refuse (exit 1, nothing written) if any utterance straddles a clip boundary")
    r.set_defaults(func=_cmd_refs)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
