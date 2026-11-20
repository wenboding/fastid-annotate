"""Far-field TextGrid -> ``<uri>.ref.jsonl`` reference transcripts (docs/FORMATS.md §1).

One row per non-empty TextGrid interval::

    {"uri": "R8001_M8004", "speaker": "SPK8013", "start": 6.9, "end": 18.29, "text": "<normalised>", "raw_text": "<TextGrid text>"}

sorted by ``(start, end, speaker)``.  ``text`` is the FORMATS §5 normalisation (``wpf.eval.textnorm``).

Speaker labels (must equal the roster keys of the registration manifests, FORMATS §8):

* AliMeeting: tier ``N_SPK8013`` -> speaker ``SPK8013`` (the ``N_`` channel prefix is dropped, B4 convention);
  the RTTM label stays ``N_SPK8013``.
* AISHELL-4: tier ``002-F`` -> speaker ``<uri>_002-F`` == RTTM label (``prep_aishell4.py`` rule).

Rules: intervals with empty / whitespace-only text are skipped (they are non-speech in the RTTM too);
intervals with ``end <= start`` are skipped and counted; intervals whose *normalised* text is empty (only
fillers / punctuation) are **dropped but counted** (``n_dropped_empty``).  Per file the set of speakers
(tiers with >= 1 non-empty interval) must equal the RTTM label set and the ``labels`` field of the
registration manifest row of that uri; any mismatch aborts the build.

CLI (from ``Sound_Process/`` with the release repo on ``PYTHONPATH``)::

    python -m wpf.eval.refs build --corpus alimeeting --subset eval --data-root pyannote_work/data \
        --dl-root pyannote_work/data/_dl --out-root pyannote_work/data/_p10/refs [--textgrid-dir DIR]
    python -m wpf.eval.refs crop --ref pyannote_work/data/_p10/refs/alimeeting_eval/R8001_M8004.ref.jsonl \
        --uri R8001_M8004_crop3min --start 0 --end 180 --out-dir pyannote_work/data/_p10/refs/smoke

``build`` writes ``<out-root>/<corpus>_<subset>/<uri>.ref.jsonl`` and ``manifest.json`` (per-file
utterance / token / dropped counts, speakers, sha256 of every file, filler marks found).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from wpf.eval.textnorm import FILLER_TAG_RE, TEXTNORM_VERSION, normalize, tokenize

Interval = tuple[float, float, str, str]  # start, end, tier name, text

# ------------------------------------------------------------------------------------------ TextGrid
_LONG_TIER = re.compile(r'class\s*=\s*"IntervalTier"\s*name\s*=\s*"((?:[^"]|"")*)"', re.S)
_LONG_INTERVAL = re.compile(
    r'intervals\s*\[\d+\]\s*:\s*xmin\s*=\s*([-+\d.eE]+)\s*xmax\s*=\s*([-+\d.eE]+)\s*text\s*=\s*"((?:[^"]|"")*)"', re.S)
_ITEM_SPLIT = re.compile(r"item\s*\[\d+\]\s*:", re.S)


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    for enc in ("utf-8-sig", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _parse_long(text: str) -> list[Interval]:
    out: list[Interval] = []
    for block in _ITEM_SPLIT.split(text)[1:]:
        m = _LONG_TIER.search(block)
        if not m:
            continue  # PointTier / unknown
        tier = m.group(1).replace('""', '"')
        for s, e, mark in _LONG_INTERVAL.findall(block):
            out.append((float(s), float(e), tier, mark.replace('""', '"')))
    return out


def _parse_short(text: str) -> list[Interval]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    def unq(s: str) -> str:
        if s.startswith('"') and s.endswith('"') and len(s) >= 2:
            s = s[1:-1]
        return s.replace('""', '"')

    out: list[Interval] = []
    i, n = 0, len(lines)
    while i < n:
        kind = unq(lines[i])
        if kind == "IntervalTier":
            name = unq(lines[i + 1])
            count = int(float(lines[i + 4]))
            i += 5
            for _ in range(count):
                s, e = float(lines[i]), float(lines[i + 1])
                j = i + 2
                mark_lines = [lines[j]]
                while mark_lines[-1].count('"') % 2 == 1 and j + 1 < n:
                    j += 1
                    mark_lines.append(lines[j])
                out.append((s, e, name, unq(" ".join(mark_lines))))
                i = j + 1
        elif kind == "TextTier":
            i += 5 + 2 * int(float(lines[i + 4]))
        else:
            i += 1
    return out


def read_textgrid(path: str | Path) -> list[Interval]:
    """All IntervalTier intervals ``(start, end, tier, text)`` of a Praat TextGrid (long or short format)."""
    path = Path(path)
    text = _read_text(path)
    if "TextGrid" not in text[:200]:
        raise ValueError(f"{path}: not a Praat TextGrid")
    if re.search(r"^\s*item\s*\[", text, re.M):
        return _parse_long(text)
    return _parse_short(text)


# ------------------------------------------------------------------------------------------ speakers
def speaker_from_tier(corpus: str, uri: str, tier: str) -> tuple[str, str]:
    """``(reference speaker, RTTM label)`` for a TextGrid tier name."""
    label = re.sub(r"\s+", "_", tier.strip()) or "UNK"
    if corpus == "alimeeting":
        spk = label[2:] if label.startswith("N_") else label
        return spk, label
    if corpus == "aishell4":
        return f"{uri}_{label}", f"{uri}_{label}"
    return label, label


def textgrid_dir_for(corpus: str, subset: str, dl_root: Path) -> Path:
    if corpus == "alimeeting":
        tag = {"eval": "Eval_Ali", "test": "Test_Ali", "train": "Train_Ali"}.get(subset)
        if tag is None:
            raise ValueError(f"unknown alimeeting subset {subset!r}")
        return dl_root / tag / f"{tag}_far" / "textgrid_dir"
    if corpus == "aishell4":
        return dl_root / subset / "TextGrid"  # layout of the extracted OpenSLR-111 archive
    raise ValueError(f"unknown corpus {corpus!r}")


# ------------------------------------------------------------------------------------------ conversion
def textgrid_to_rows(path: str | Path, uri: str, corpus: str) -> tuple[list[dict], dict]:
    """Reference rows of one TextGrid + stats (``n_intervals, n_nonempty, n_dropped_empty, n_bad_time,
    speakers`` (with >= 1 non-empty interval), ``rttm_labels``, ``filler_marks`` Counter, ``n_tokens``)."""
    rows: list[dict] = []
    stats = {"n_intervals": 0, "n_nonempty": 0, "n_dropped_empty": 0, "n_bad_time": 0}
    speakers: dict[str, str] = {}
    marks: Counter = Counter()
    n_tokens = 0
    for s, e, tier, text in read_textgrid(path):
        stats["n_intervals"] += 1
        raw = text.strip()
        if not raw:
            continue
        if e <= s:
            stats["n_bad_time"] += 1
            continue
        stats["n_nonempty"] += 1
        spk, label = speaker_from_tier(corpus, uri, tier)
        speakers[spk] = label
        marks.update(FILLER_TAG_RE.findall(raw))
        norm = normalize(raw)
        if not norm:
            stats["n_dropped_empty"] += 1
            continue
        n_tokens += len(tokenize(norm))
        rows.append({"uri": uri, "speaker": spk, "start": round(s, 3), "end": round(e, 3),
                     "text": norm, "raw_text": raw})
    rows.sort(key=lambda r: (r["start"], r["end"], r["speaker"]))
    stats.update({"n_utts": len(rows), "n_tokens": n_tokens, "speakers": speakers,
                  "filler_marks": dict(marks)})
    return rows, stats


def read_rttm_labels(path: str | Path) -> set[str]:
    labels = set()
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 8 and p[0] == "SPEAKER":
                labels.add(p[7])
    return labels


def registration_labels(reg_dir: Path, corpus: str, subset: str) -> dict[str, dict[str, str]]:
    """``{uri: labels}`` (roster key -> RTTM label) from the n_over = 0 rows of every ``<corpus>_<subset>_*.jsonl``."""
    out: dict[str, dict[str, str]] = {}
    for path in sorted(reg_dir.glob(f"{corpus}_{subset}_*.jsonl")):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("n_over", 0) != 0:
                    continue
                prev = out.get(row["uri"])
                if prev is not None and prev != row["labels"]:
                    raise ValueError(f"{path.name}: labels of {row['uri']} differ between manifests")
                out[row["uri"]] = dict(row["labels"])
    return out


def verify_speakers(uri: str, tg_speakers: dict[str, str], rttm_labels: set[str] | None,
                    reg_labels: dict[str, str] | None) -> list[str]:
    """Problems (empty = OK) comparing TextGrid speakers with the RTTM label set and the manifest labels."""
    problems = []
    if rttm_labels is not None and set(tg_speakers.values()) != rttm_labels:
        problems.append(f"{uri}: TextGrid RTTM labels {sorted(tg_speakers.values())} != RTTM {sorted(rttm_labels)}")
    if reg_labels is not None:
        if set(tg_speakers) != set(reg_labels):
            problems.append(f"{uri}: TextGrid speakers {sorted(tg_speakers)} != manifest labels {sorted(reg_labels)}")
        else:
            bad = {k: (v, reg_labels[k]) for k, v in tg_speakers.items() if reg_labels[k] != v}
            if bad:
                problems.append(f"{uri}: RTTM label mismatch vs manifest: {bad}")
    return problems


# ------------------------------------------------------------------------------------------ I/O helpers
def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(rows: Iterable[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_list(path: str | Path) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def crop_reference(rows: Iterable[dict], uri: str, start: float, end: float) -> list[dict]:
    """Rows whose midpoint lies in ``[start, end)``, re-based to ``start`` and clamped (same rule as clips)."""
    out = []
    for r in rows:
        mid = (float(r["start"]) + float(r["end"])) / 2.0
        if not (start <= mid < end):
            continue
        new = dict(r)
        new["uri"] = uri
        new["start"] = round(max(0.0, float(r["start"]) - start), 3)
        new["end"] = round(min(end - start, float(r["end"]) - start), 3)
        new["parent_uri"] = r["uri"]
        new["parent_start"] = r["start"]
        new["parent_end"] = r["end"]
        out.append(new)
    out.sort(key=lambda r: (r["start"], r["end"], r["speaker"]))
    return out


# ------------------------------------------------------------------------------------------ build
def build(corpus: str, subset: str, data_root: Path, dl_root: Path, out_root: Path,
          textgrid_dir: Path | None = None, list_name: str | None = None, strict: bool = True) -> dict:
    tg_dir = Path(textgrid_dir) if textgrid_dir else textgrid_dir_for(corpus, subset, Path(dl_root))
    if not tg_dir.is_dir():
        raise FileNotFoundError(f"TextGrid directory not found: {tg_dir} (nothing is downloaded automatically)")
    list_path = Path(data_root) / corpus / "lists" / f"{list_name or subset}.lst"
    uris = read_list(list_path)
    rttm_dir = Path(data_root) / corpus / "rttm" / subset
    reg_labels = registration_labels(Path(data_root) / "_p10" / "registration", corpus, subset)
    tag = f"{corpus}_{subset}"
    out_dir = Path(out_root) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, dict] = {}
    problems: list[str] = []
    marks_total: Counter = Counter()
    for uri in uris:
        tg = tg_dir / f"{uri}.TextGrid"
        if not tg.is_file():
            problems.append(f"{uri}: TextGrid missing: {tg}")
            continue
        rows, st = textgrid_to_rows(tg, uri, corpus)
        rttm = rttm_dir / f"{uri}.rttm"
        rttm_labels = read_rttm_labels(rttm) if rttm.is_file() else None
        if rttm_labels is None:
            problems.append(f"{uri}: RTTM missing: {rttm}")
        if uri not in reg_labels:
            problems.append(f"{uri}: no registration manifest row (n_over 0) under {data_root}/_p10/registration")
        problems.extend(verify_speakers(uri, st["speakers"], rttm_labels, reg_labels.get(uri)))
        left = {r["speaker"] for r in rows}
        lost = sorted(set(st["speakers"]) - left)
        if lost:
            print(f"warning: {uri}: speakers with no utterance left after normalisation: {lost}", file=sys.stderr)
        out = out_dir / f"{uri}.ref.jsonl"
        write_jsonl(rows, out)
        marks_total.update(st["filler_marks"])
        files[uri] = {
            "file": out.name, "sha256": sha256_file(out), "textgrid": str(tg),
            "n_utts": st["n_utts"], "n_tokens": st["n_tokens"], "n_dropped_empty": st["n_dropped_empty"],
            "n_bad_time": st["n_bad_time"], "n_intervals": st["n_intervals"], "n_nonempty": st["n_nonempty"],
            "n_speakers": len(st["speakers"]), "speakers": st["speakers"],
            "speakers_without_utts": lost, "filler_marks": st["filler_marks"],
            "duration_ref_end": max((r["end"] for r in rows), default=0.0),
        }
        print(f"  {uri}: {st['n_utts']} utts, {st['n_tokens']} tokens, {len(st['speakers'])} spk, "
              f"dropped_empty {st['n_dropped_empty']}")
    manifest = {
        "corpus": corpus, "subset": subset, "list": str(list_path), "list_sha256": sha256_file(list_path),
        "textgrid_dir": str(tg_dir), "textnorm_version": TEXTNORM_VERSION,
        "speaker_rule": ("tier N_SPKxxxx -> SPKxxxx (RTTM keeps N_SPKxxxx)" if corpus == "alimeeting"
                         else "tier T -> <uri>_T (== RTTM label)"),
        "n_files": len(files), "n_utts": sum(f["n_utts"] for f in files.values()),
        "n_tokens": sum(f["n_tokens"] for f in files.values()),
        "n_dropped_empty": sum(f["n_dropped_empty"] for f in files.values()),
        "n_bad_time": sum(f["n_bad_time"] for f in files.values()),
        "n_speakers": sum(f["n_speakers"] for f in files.values()),
        "filler_marks_found": dict(marks_total),
        "problems": problems, "files": files,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print(f"refs[{tag}]: {manifest['n_files']} files, {manifest['n_utts']} utts, {manifest['n_tokens']} tokens, "
          f"{manifest['n_dropped_empty']} dropped-empty, {manifest['n_bad_time']} bad-time, "
          f"filler marks {manifest['filler_marks_found'] or 'none'}, {len(problems)} problems -> {out_dir}")
    if problems and strict:
        raise SystemExit(f"refs[{tag}]: {len(problems)} problems (see above)")
    return manifest


def _cmd_build(args: argparse.Namespace) -> int:
    build(args.corpus, args.subset, Path(args.data_root), Path(args.dl_root), Path(args.out_root),
          textgrid_dir=Path(args.textgrid_dir) if args.textgrid_dir else None, list_name=args.list,
          strict=not args.lenient)
    return 0


def _cmd_crop(args: argparse.Namespace) -> int:
    rows = crop_reference(read_jsonl(args.ref), args.uri, args.start, args.end)
    out = Path(args.out_dir) / f"{args.uri}.ref.jsonl"
    write_jsonl(rows, out)
    n_tok = sum(len(tokenize(r["text"])) for r in rows)
    print(f"wrote {len(rows)} utterances ({n_tok} tokens) to {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.eval.refs", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="TextGrids of one corpus subset -> <uri>.ref.jsonl + manifest.json")
    b.add_argument("--corpus", required=True, choices=["alimeeting", "aishell4"])
    b.add_argument("--subset", required=True)
    b.add_argument("--data-root", required=True, help="pyannote_work/data (lists/, rttm/, _p10/registration/)")
    b.add_argument("--dl-root", required=True, help="pyannote_work/data/_dl (raw archives with TextGrids)")
    b.add_argument("--out-root", required=True)
    b.add_argument("--textgrid-dir", default=None, help="override the TextGrid directory")
    b.add_argument("--list", default=None, help="list name under <data-root>/<corpus>/lists/ (default = subset)")
    b.add_argument("--lenient", action="store_true", help="write outputs even when checks fail")
    b.set_defaults(func=_cmd_build)
    c = sub.add_parser("crop", help="window of a reference (midpoint rule) as a new uri")
    c.add_argument("--ref", required=True)
    c.add_argument("--uri", required=True)
    c.add_argument("--start", type=float, required=True)
    c.add_argument("--end", type=float, required=True)
    c.add_argument("--out-dir", required=True)
    c.set_defaults(func=_cmd_crop)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
