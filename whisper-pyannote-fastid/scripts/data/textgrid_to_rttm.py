# Provenance: copied 2026-10-03 (release task E3) from the research harness
#   pyannote_work/eval/tools/textgrid_to_rttm.py (sha256 5c6abd2b0cec3ae4...).
# Release changes: docstring paths only (logic byte-identical).
# Runs standalone: no import of the harness package `pyeval`; sibling imports only (scripts/data/).
"""Convert speaker annotations (Praat TextGrid, Audacity labels) to RTTM, plus RTTM/UEM I/O helpers.

Library
-------
* ``read_textgrid(path)``   -> raw intervals ``(start, end, tier_name, text)`` of every IntervalTier.
  Uses the ``textgrid`` package (``pip install textgrid``) and falls back to a tolerant built-in parser
  (long and short Praat formats, UTF-8/UTF-16/GBK) when the package rejects a file.
* ``read_audacity(path)``   -> the same tuples from an Audacity label track (``start<TAB>end<TAB>label``).
* ``intervals_to_segments`` -> ``(start, end, speaker)`` segments: drops empty/ignored marks, applies a
  speaker prefix (e.g. ``"<uri>_"`` for per-meeting speaker ids), merges touching intervals of the same
  speaker and drops segments shorter than ``min_dur``.
* ``write_rttm`` / ``read_rttm`` / ``rttm_max_end`` / ``write_uem`` / ``read_uem`` / ``check_extent``.

CLI
---
    python scripts/data/textgrid_to_rttm.py FILE [FILE ...] --out-dir DIR [--speaker-prefix "{uri}_"]
                                          [--format auto|textgrid|audacity] [--min-dur 0] [--merge-gap 0]
                                          [--uem-duration SEC] [--dry-run]
    python scripts/data/textgrid_to_rttm.py FILE --uri NAME --out path/to/NAME.rttm      # single file

One RTTM per input (``<uri>.rttm``, uri = input stem unless ``--uri``).  ``{uri}`` inside
``--speaker-prefix`` is replaced by the uri.  Prints per-file segment/speaker counts and exits 1 on
missing inputs.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

_TOOLS_DIR = str(Path(__file__).resolve().parent)
if _TOOLS_DIR not in sys.path:  # sibling imports (to_mono16k) also when imported as a library
    sys.path.insert(0, _TOOLS_DIR)

Interval = tuple[float, float, str, str]  # start, end, tier/label, text
Segment = tuple[float, float, str]  # start, end, speaker


# --------------------------------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------------------------------
def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "gbk", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


_LONG_TIER = re.compile(r'class\s*=\s*"IntervalTier"\s*name\s*=\s*"((?:[^"]|"")*)"', re.S)
_LONG_INTERVAL = re.compile(r'intervals\s*\[\d+\]\s*:\s*xmin\s*=\s*([-+\d.eE]+)\s*xmax\s*=\s*([-+\d.eE]+)\s*text\s*=\s*"((?:[^"]|"")*)"', re.S)
_ITEM_SPLIT = re.compile(r"item\s*\[\d+\]\s*:", re.S)


def _parse_long(text: str) -> list[Interval]:
    out: list[Interval] = []
    for block in _ITEM_SPLIT.split(text)[1:]:
        m = _LONG_TIER.search(block)
        if not m:
            continue  # PointTier or unknown
        tier = m.group(1).replace('""', '"')
        for s, e, mark in _LONG_INTERVAL.findall(block):
            out.append((float(s), float(e), tier, mark.replace('""', '"')))
    return out


def _parse_short(text: str) -> list[Interval]:
    lines = [ln.strip() for ln in text.splitlines()]
    lines = [ln for ln in lines if ln != ""]
    # header: File type, Object class, xmin, xmax, <exists>, n_tiers
    try:
        idx = next(i for i, ln in enumerate(lines) if ln.startswith('"IntervalTier"') or ln.startswith('"TextTier"'))
    except StopIteration:
        return []
    out: list[Interval] = []
    i = idx
    n_lines = len(lines)

    def unq(s: str) -> str:
        s = s.strip()
        if s.startswith('"') and s.endswith('"') and len(s) >= 2:
            s = s[1:-1]
        return s.replace('""', '"')

    while i < n_lines:
        kind = unq(lines[i])
        if kind == "IntervalTier":
            name = unq(lines[i + 1])
            n = int(float(lines[i + 4]))
            i += 5
            for _ in range(n):
                s, e = float(lines[i]), float(lines[i + 1])
                mark_lines = [lines[i + 2]]
                # multi-line marks: continue until the quote closes
                j = i + 2
                while mark_lines[-1].count('"') % 2 == 1 and j + 1 < n_lines:
                    j += 1
                    mark_lines.append(lines[j])
                out.append((s, e, name, unq(" ".join(mark_lines))))
                i = j + 1
        elif kind == "TextTier":
            n = int(float(lines[i + 4]))
            i += 5 + 2 * n
        else:
            i += 1
    return out


def read_textgrid_builtin(path: str | Path) -> list[Interval]:
    """Tolerant Praat TextGrid reader (long or short format) without third-party dependencies."""
    text = _read_text(Path(path))
    if "TextGrid" not in text[:200]:
        raise ValueError(f"{path}: not a Praat TextGrid (missing header)")
    if re.search(r"^\s*item\s*\[", text, re.M):
        return _parse_long(text)
    return _parse_short(text)


def read_textgrid(path: str | Path, parser: str = "auto") -> list[Interval]:
    """Read all IntervalTier intervals of a Praat TextGrid.

    ``parser``: ``"textgrid"`` (the PyPI package), ``"builtin"``, or ``"auto"`` (package first, built-in
    fallback with a warning on stderr).  Returns ``(start, end, tier_name, text)`` in file order.
    """
    path = Path(path)
    if parser in ("auto", "textgrid"):
        try:
            import textgrid as tgmod  # type: ignore

            tg = tgmod.TextGrid.fromFile(str(path))
            out: list[Interval] = []
            for tier in tg:
                if isinstance(tier, tgmod.IntervalTier):
                    for iv in tier:
                        out.append((float(iv.minTime), float(iv.maxTime), str(tier.name), str(iv.mark or "")))
            return out
        except ImportError:
            if parser == "textgrid":
                raise
        except Exception as e:  # noqa: BLE001  (package is strict about overlaps/duplicates)
            if parser == "textgrid":
                raise
            print(f"warning: textgrid package failed on {path.name} ({e}); using built-in parser", file=sys.stderr)
    return read_textgrid_builtin(path)


def read_audacity(path: str | Path) -> list[Interval]:
    """Read an Audacity label track: ``start<TAB>end<TAB>label`` lines (spectral ``\\`` lines skipped)."""
    out: list[Interval] = []
    for ln in _read_text(Path(path)).splitlines():
        if not ln.strip() or ln.startswith("\\"):
            continue
        parts = ln.rstrip("\n").split("\t")
        if len(parts) < 2:
            parts = ln.split()
        if len(parts) < 2:
            continue
        try:
            s, e = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        label = parts[2].strip() if len(parts) > 2 else ""
        out.append((s, e, label, label))
    return out


def sanitize_label(label: str) -> str:
    """Make a label safe for RTTM (no whitespace); empty labels become ``UNK``."""
    label = re.sub(r"\s+", "_", label.strip())
    return label or "UNK"


def intervals_to_segments(
    intervals: Iterable[Interval],
    speaker_prefix: str = "",
    ignore_marks: Optional[str] = None,
    min_dur: float = 0.0,
    merge_gap: float = 0.0,
    speaker_from: str = "tier",
) -> list[Segment]:
    """Turn raw intervals into ``(start, end, speaker)`` speech segments.

    Intervals whose text is empty (or matches the ``ignore_marks`` regex, full match) are non-speech.
    ``speaker_from`` selects the speaker id: ``"tier"`` (tier name; TextGrids of meetings) or
    ``"text"`` (the mark itself; Audacity labels).  Touching/overlapping intervals of the same speaker
    are merged when their gap is ``<= merge_gap``; segments shorter than ``min_dur`` are dropped.
    """
    ignore = re.compile(ignore_marks) if ignore_marks else None
    per_spk: dict[str, list[tuple[float, float]]] = {}
    for s, e, tier, text in intervals:
        mark = text.strip()
        if not mark or (ignore is not None and ignore.fullmatch(mark)):
            continue
        if e <= s:
            continue
        spk = speaker_prefix + sanitize_label(tier if speaker_from == "tier" else mark)
        per_spk.setdefault(spk, []).append((s, e))
    segments: list[Segment] = []
    for spk, ivs in per_spk.items():
        ivs.sort()
        cur_s, cur_e = ivs[0]
        for s, e in ivs[1:]:
            if s - cur_e <= merge_gap:
                cur_e = max(cur_e, e)
            else:
                segments.append((cur_s, cur_e, spk))
                cur_s, cur_e = s, e
        segments.append((cur_s, cur_e, spk))
    segments = [seg for seg in segments if seg[1] - seg[0] >= min_dur]
    segments.sort(key=lambda t: (t[0], t[1], t[2]))
    return segments


def detect_format(path: str | Path) -> str:
    """``"textgrid"`` or ``"audacity"`` from the extension / header."""
    p = Path(path)
    if p.suffix.lower() == ".textgrid":
        return "textgrid"
    if p.suffix.lower() == ".txt":
        return "audacity"
    return "textgrid" if "TextGrid" in _read_text(p)[:200] else "audacity"


def load_segments(path: str | Path, fmt: str = "auto", parser: str = "auto", **kw) -> list[Segment]:
    """Read a TextGrid or Audacity file and return speech segments (see :func:`intervals_to_segments`)."""
    fmt = detect_format(path) if fmt == "auto" else fmt
    if fmt == "textgrid":
        return intervals_to_segments(read_textgrid(path, parser=parser), speaker_from="tier", **kw)
    if fmt == "audacity":
        return intervals_to_segments(read_audacity(path), speaker_from="text", **kw)
    raise ValueError(f"unknown format {fmt!r}")


# --------------------------------------------------------------------------------------------------
# RTTM / UEM
# --------------------------------------------------------------------------------------------------
def rttm_lines(segments: Iterable[Segment], uri: str, channel: int = 1) -> list[str]:
    """RTTM ``SPEAKER`` lines (3-decimal onset/duration, NIST layout)."""
    return [f"SPEAKER {uri} {channel} {s:.3f} {e - s:.3f} <NA> <NA> {spk} <NA> <NA>\n"
            for s, e, spk in sorted(segments, key=lambda t: (t[0], t[1], t[2]))]


def write_rttm(path: str | Path, segments: Iterable[Segment], uri: str, dry_run: bool = False) -> bool:
    """Write an RTTM file; returns True if the file was (or would be) written/changed."""
    from to_mono16k import write_text_if_changed  # local import: sibling module

    return write_text_if_changed(path, "".join(rttm_lines(segments, uri)), dry_run=dry_run)


def read_rttm(path: str | Path) -> list[Segment]:
    """Read ``SPEAKER`` lines of an RTTM as ``(start, end, speaker)``."""
    out: list[Segment] = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            f = ln.split()
            if len(f) >= 8 and f[0] == "SPEAKER":
                s, d = float(f[3]), float(f[4])
                out.append((s, s + d, f[7]))
    return out


def rttm_max_end(path: str | Path) -> float:
    """Latest segment end in an RTTM (0.0 for an empty file)."""
    segs = read_rttm(path)
    return max((e for _, e, _ in segs), default=0.0)


def write_uem(path: str | Path, uri: str, start: float, end: float, channel: int = 1, dry_run: bool = False) -> bool:
    """Write a single-line UEM ``<uri> <channel> <start> <end>``."""
    from to_mono16k import write_text_if_changed

    return write_text_if_changed(path, f"{uri} {channel} {start:.3f} {end:.3f}\n", dry_run=dry_run)


def read_uem(path: str | Path) -> list[tuple[str, float, float]]:
    """Read UEM lines as ``(uri, start, end)``."""
    out: list[tuple[str, float, float]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for ln in fh:
            f = ln.split()
            if len(f) >= 4 and not ln.startswith(";"):
                out.append((f[0], float(f[2]), float(f[3])))
    return out


def check_extent(rttm_path: str | Path, duration: float, uem_path: Optional[str | Path] = None, tol: float = 0.1) -> list[str]:
    """Sanity checks used by every dataset tool; returns a list of problems (empty = OK).

    * ``max(RTTM end) <= duration + tol``
    * every UEM line lies within ``[0, duration + tol]`` (when ``uem_path`` is given)
    """
    problems: list[str] = []
    m = rttm_max_end(rttm_path)
    if m > duration + tol:
        problems.append(f"RTTM extends past audio: max end {m:.3f} > duration {duration:.3f} + {tol}")
    if uem_path is not None:
        for _, s, e in read_uem(uem_path):
            if s < -tol or e > duration + tol:
                problems.append(f"UEM [{s:.3f}, {e:.3f}] outside [0, {duration:.3f} + {tol}]")
    return problems


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point.  Returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="TextGrid / Audacity label files (or directories, recursed)")
    ap.add_argument("--out-dir", type=Path, default=None, help="directory for <uri>.rttm files")
    ap.add_argument("--out", type=Path, default=None, help="single-input form: exact output RTTM path")
    ap.add_argument("--uri", default=None, help="single-input form: URI written into the RTTM (default: input stem)")
    ap.add_argument("--format", choices=["auto", "textgrid", "audacity"], default="auto")
    ap.add_argument("--parser", choices=["auto", "textgrid", "builtin"], default="auto", help="TextGrid parser")
    ap.add_argument("--speaker-prefix", default="", help='prefix for speaker ids, e.g. "{uri}_" (per-file ids)')
    ap.add_argument("--ignore-marks", default=None, help="regex (full match) of interval texts treated as non-speech")
    ap.add_argument("--min-dur", type=float, default=0.0, help="drop segments shorter than this (s)")
    ap.add_argument("--merge-gap", type=float, default=0.0, help="merge same-speaker segments with gap <= this (s)")
    ap.add_argument("--uem-dir", type=Path, default=None, help="also write <uri>.uem here (needs --uem-duration or the audio)")
    ap.add_argument("--uem-duration", type=float, default=None, help="UEM end for every file (s); default = last interval end")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    files: list[Path] = []
    for s in args.inputs:
        p = Path(s)
        if p.is_dir():
            files.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in (".textgrid", ".txt")))
        else:
            files.append(p)
    if args.out is not None or args.uri is not None:
        if len(files) != 1:
            ap.error("--out / --uri require exactly one input file")
        if args.out is None:
            ap.error("--uri requires --out (or use --out-dir)")
    elif args.out_dir is None:
        ap.error("--out-dir is required (or --out for a single input)")
    n_missing = sum(1 for f in files if not f.exists())
    for f in files:
        if not f.exists():
            print(f"MISSING: {f}", file=sys.stderr)
    n_ok = n_seg = 0
    for f in files:
        if not f.exists():
            continue
        uri = args.uri or f.stem
        try:
            segs = load_segments(f, fmt=args.format, parser=args.parser, speaker_prefix=args.speaker_prefix.replace("{uri}", uri),
                                 ignore_marks=args.ignore_marks, min_dur=args.min_dur, merge_gap=args.merge_gap)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED: {f}: {e}", file=sys.stderr)
            n_missing += 1
            continue
        out = args.out if args.out is not None else args.out_dir / f"{uri}.rttm"
        changed = write_rttm(out, segs, uri, dry_run=args.dry_run)
        spk = sorted({s for _, _, s in segs})
        print(f"{uri}: {len(segs)} segments, {len(spk)} speakers -> {out}{' (unchanged)' if not changed else ''}")
        if args.uem_dir is not None:
            end = args.uem_duration if args.uem_duration is not None else max((e for _, e, _ in segs), default=0.0)
            write_uem(args.uem_dir / f"{uri}.uem", uri, 0.0, end, dry_run=args.dry_run)
        n_ok += 1
        n_seg += len(segs)
    print(f"textgrid_to_rttm: {n_ok} files converted, {n_seg} segments, {n_missing} missing/failed"
          f"{' [dry-run]' if args.dry_run else ''}")
    return 1 if n_missing else 0


if __name__ == "__main__":
    sys.exit(main())
