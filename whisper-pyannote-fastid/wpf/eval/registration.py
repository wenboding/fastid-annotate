"""Registration protocol (FORMATS.md section 8): frozen Match-Regist / Over-Regist manifests.

One row per (meeting ``uri``, ``n_over``).  The roster holds every reference speaker of the meeting (from the
far-field reference RTTM) plus, for ``n_over > 0``, extra speakers sampled from OTHER meetings of the same
corpus/subset list.  Every roster entry carries an enrollment spec: an audio path (relative to
``<data_root>/<corpus>/``) and the spans of that audio to embed.

Enrollment sources
------------------
``headset`` (AliMeeting only)
    The wearer's near-field wav ``enroll/<uri>_<SPK>/<uri>_N_<SPK>.wav``.  Name mapping, verified on disk
    for eval + test: far-field RTTM label ``N_SPK8013`` -> speaker name ``SPK8013`` -> folder
    ``<uri>_SPK8013`` (drops ``N_``) -> files ``<uri>_N_SPK8013.{wav,rttm}`` (keep ``N_``); the sibling RTTM
    has file id ``<uri>_N_SPK8013`` and label ``SPK8013``.  Spans = the first ``enroll_seconds`` of the
    wearer's RTTM segments that are >= ``min_segment`` (the last one truncated), in headset-wav time.
    FORMATS section 8 does not require time-disjointness for this source, so ``exclude_spans`` is empty.
``farfield`` (all corpora)
    The meeting's far-field wav.  Spans = the first ``enroll_seconds`` of the speaker's reference speech
    counted from the START of the meeting, using only segments >= ``min_segment`` (the last one truncated).
    Overlapped speech is allowed by default (the literal rule); ``exclude_overlap=True`` removes regions where
    any other reference speaker is active first and applies ``min_segment`` to the single-speaker pieces
    (cleaner audio, but enrollment then reaches much further into the meeting).  The seconds of each
    speaker's enrollment overlapped by other reference speakers are reported in the ``.meta.json``.
    ``exclude_spans`` = merged full extents of the reference segments of this meeting's own speakers that
    enrollment audio was drawn from: the scorer removes them from whole-meeting scoring and the clip protocol
    drops clips intersecting them (``wpf.eval.clips.clips_overlapping``).

Speaker names follow FORMATS section 1: AliMeeting drops the far-field ``N_`` prefix (``SPK8013``); other
corpora keep the RTTM label (AISHELL-4 labels are per-meeting ``<uri>_<tier>``).  ``labels`` maps each
roster name back to its RTTM label.

Over-Regist sampling: per uri, the pool = all speakers of the other meetings in the list (sorted by name) is
permuted once with ``numpy.random.default_rng(seed + stable_hash(uri))``; ``n_over = n`` takes the first n of
that permutation, so rosters are nested across the sweep and identical across enrollment sources.  When the
pool is smaller than n every pool speaker is used and ``n_over_actual`` records the count (``n_over`` keeps the
requested sweep value).  ``roster`` keys are sorted by name so their order does not reveal which are extras.

Runners must use only ``roster`` + ``enroll_spans``; ``extras``, ``roster_uri``, ``labels``, ``enroll_s`` and
``exclude_spans`` are scorer/audit metadata.

CLI::

    python -m wpf.eval.registration build --corpus alimeeting --subset eval --list eval.lst \
        --source headset --out-root pyannote_work/data/_p10/registration [--data-root pyannote_work/data]
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import soundfile as sf

from wpf.eval.clips import (DEFAULT_SEED, default_data_root, read_list, read_rttm_segments, sha256_file,
                            stable_hash, write_jsonl, write_sha256)

SOURCES = ("headset", "farfield")
DEFAULT_N_OVER = (0, 1, 5, 10, 25, 50)
MIN_ENROLLABLE_S = 10.0

Interval = tuple[float, float]


class InsufficientEnrollmentError(ValueError):
    """Raised when speakers lack enrollable speech (all offenders are listed, none is skipped)."""


# ----------------------------------------------------------------------------------------------- intervals
def merge_intervals(intervals) -> list[Interval]:
    out: list[list[float]] = []
    for s, e in sorted((float(s), float(e)) for s, e in intervals):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def subtract_intervals(a: Interval, others: list[Interval]) -> list[Interval]:
    """Pieces of ``a`` not covered by the (merged, sorted) ``others``."""
    s, e = a
    pieces = []
    cur = s
    for os_, oe in others:
        if oe <= cur:
            continue
        if os_ >= e:
            break
        if os_ > cur:
            pieces.append((cur, os_))
        cur = max(cur, oe)
        if cur >= e:
            break
    if cur < e:
        pieces.append((cur, e))
    return pieces


def select_enrollment(segments: list[Interval], enroll_seconds: float, min_segment: float,
                      others: list[Interval] | None = None) -> tuple[list[list[float]], float, float, list[Interval]]:
    """First ``enroll_seconds`` of speech from ``segments`` in time order.

    If ``others`` is given, their union is removed from each segment first.  Only pieces >= ``min_segment``
    count; the last piece taken is truncated so the total is exactly ``enroll_seconds`` when enough speech
    exists.  Returns ``(spans, used_seconds, enrollable_seconds, parent_segments_used)``.
    """
    merged_others = merge_intervals(others) if others else []
    pieces: list[tuple[float, float, Interval]] = []
    for seg in sorted(segments):
        for ps, pe in (subtract_intervals(seg, merged_others) if merged_others else [seg]):
            if pe - ps >= min_segment - 1e-9:
                pieces.append((ps, pe, seg))
    enrollable = sum(pe - ps for ps, pe, _ in pieces)
    spans: list[list[float]] = []
    parents: list[Interval] = []
    used = 0.0
    for ps, pe, seg in pieces:
        if enroll_seconds - used < 5e-4:  # spans are on a 1 ms grid
            break
        start = round(ps, 3)
        end = round(min(pe, ps + enroll_seconds - used), 3)
        if end <= start:
            break
        spans.append([start, end])
        used += end - start
        if not parents or parents[-1] != seg:
            parents.append(seg)
    return spans, round(used, 3), round(enrollable, 3), parents


# ----------------------------------------------------------------------------------------------- speakers
def speaker_name(corpus: str, label: str) -> str:
    """FORMATS section-1 speaker name for a far-field RTTM label."""
    if corpus == "alimeeting":
        m = re.fullmatch(r"N_(SPK\d+)", label)
        if not m:
            raise ValueError(f"unexpected AliMeeting far-field RTTM label {label!r} (want N_SPKdddd)")
        return m.group(1)
    return label


def headset_files(corpus_dir: Path, uri: str, label: str) -> tuple[Path, Path]:
    """(wav, rttm) of the AliMeeting headset enrollment for far-field label ``N_SPKdddd``."""
    name = speaker_name("alimeeting", label)
    folder = corpus_dir / "enroll" / f"{uri}_{name}"  # folder drops the N_ prefix ...
    return folder / f"{uri}_{label}.wav", folder / f"{uri}_{label}.rttm"  # ... the files keep it


def meeting_segments(rttm_path: Path, uri: str) -> dict[str, list[Interval]]:
    segs: dict[str, list[Interval]] = defaultdict(list)
    for file_id, _chan, s, e, label in read_rttm_segments(rttm_path):
        if file_id != uri:
            raise ValueError(f"{rttm_path}: file id {file_id!r} != {uri!r}")
        segs[label].append((s, e))
    return {k: sorted(v) for k, v in segs.items()}


@dataclass
class EnrollSpec:
    name: str
    label: str
    uri: str
    audio: str  # relative to <data_root>/<corpus>/
    spans: list[list[float]]
    used_s: float
    enrollable_s: float
    parents: list[Interval] = field(default_factory=list)
    overlap_s: float = 0.0  # enrollment seconds during which another reference speaker is also active


def build_speaker_table(corpus: str, subset: str, uris: list[str], source: str, data_root: Path,
                        enroll_seconds: float = 20.0, min_segment: float = 1.0,
                        exclude_overlap: bool = False,
                        min_enrollable: float = MIN_ENROLLABLE_S) -> tuple[dict[str, EnrollSpec], dict[str, list[str]]]:
    """Enrollment spec of every reference speaker of ``uris``; returns (table by name, names per uri).

    Raises ``InsufficientEnrollmentError`` listing every speaker with < ``min_enrollable`` s, and
    ``FileNotFoundError`` / ``ValueError`` for missing or inconsistent headset files.
    """
    if source not in SOURCES:
        raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
    if source == "headset" and corpus != "alimeeting":
        raise ValueError(f"{corpus} has no headset enrollment audio; use source='farfield'")
    corpus_dir = data_root / corpus
    table: dict[str, EnrollSpec] = {}
    names_by_uri: dict[str, list[str]] = {}
    problems: list[str] = []
    short: list[str] = []
    for uri in uris:
        ref = meeting_segments(corpus_dir / "rttm" / subset / f"{uri}.rttm", uri)
        names_by_uri[uri] = []
        for label in sorted(ref):
            name = speaker_name(corpus, label)
            if name in table:
                raise ValueError(f"speaker name {name!r} occurs in {table[name].uri} and {uri}")
            others = [iv for lab, ivs in ref.items() if lab != label for iv in ivs]
            if source == "headset":
                wav, rttm = headset_files(corpus_dir, uri, label)
                if not wav.is_file() or not rttm.is_file():
                    problems.append(f"{uri} {label}: missing {wav if not wav.is_file() else rttm}")
                    continue
                hs: list[Interval] = []
                for file_id, _c, s, e, lab in read_rttm_segments(rttm):
                    if file_id != f"{uri}_{label}" or lab not in (name, label):
                        problems.append(f"{rttm}: unexpected line file={file_id} label={lab}")
                        break
                    hs.append((s, e))
                audio_path, segs = wav, hs
            else:
                audio_path, segs = corpus_dir / "wav" / subset / f"{uri}.wav", ref[label]
            spans, used, enrollable, parents = select_enrollment(segs, enroll_seconds, min_segment,
                                                                 others if exclude_overlap else None)
            merged_others = merge_intervals(others)
            overlap = sum((e - s) - sum(pe - ps for ps, pe in subtract_intervals((s, e), merged_others))
                          for s, e in spans)
            dur = sf.info(str(audio_path)).duration
            if spans and spans[-1][1] > dur + 1e-3:
                problems.append(f"{uri} {label}: enrollment span ends at {spans[-1][1]} > audio {dur:.3f} s")
            if enrollable < min_enrollable - 1e-9:
                short.append(f"{uri} {label}: {enrollable:.2f} s enrollable ({source}, segments >= {min_segment} s"
                             f"{', overlap removed' if exclude_overlap else ''})")
            table[name] = EnrollSpec(name, label, uri, audio_path.relative_to(corpus_dir).as_posix(),
                                     spans, used, enrollable, parents, round(overlap, 3))
            names_by_uri[uri].append(name)
    if problems:
        raise ValueError("enrollment audio problems:\n  " + "\n  ".join(problems))
    if short:
        raise InsufficientEnrollmentError(
            f"{len(short)} speaker(s) lack >= {min_enrollable} s of enrollable speech:\n  " + "\n  ".join(short))
    return table, names_by_uri


def extras_order(uri: str, names_by_uri: dict[str, list[str]], seed: int = DEFAULT_SEED) -> list[str]:
    """Deterministic permutation of the speakers of all OTHER meetings (Over-Regist candidates)."""
    pool = sorted(n for u, names in names_by_uri.items() if u != uri for n in names)
    perm = np.random.default_rng(seed + stable_hash(uri)).permutation(len(pool))
    return [pool[i] for i in perm]


def build_registration(corpus: str, subset: str, list_name: str, source: str,
                       n_over_values=DEFAULT_N_OVER, seed: int = DEFAULT_SEED, enroll_seconds: float = 20.0,
                       min_segment: float = 1.0, data_root: Path | str | None = None,
                       exclude_overlap: bool = False, min_enrollable: float = MIN_ENROLLABLE_S,
                       return_table: bool = False):
    """Registration rows (FORMATS section 8) for every uri of the list x every ``n_over`` value."""
    n_over_values = list(n_over_values)
    if any(int(n) != n or n < 0 for n in n_over_values) or len(set(n_over_values)) != len(n_over_values):
        raise ValueError(f"n_over values must be distinct non-negative integers: {n_over_values}")
    root = Path(data_root) if data_root is not None else default_data_root()
    uris = read_list(root / corpus / "lists" / list_name)
    table, names_by_uri = build_speaker_table(corpus, subset, uris, source, root, enroll_seconds, min_segment,
                                              exclude_overlap, min_enrollable)
    rows = []
    for uri in uris:
        own = names_by_uri[uri]
        order = extras_order(uri, names_by_uri, seed)
        if source == "farfield":
            exclude = [[round(s, 3), round(e, 3)] for s, e in merge_intervals(
                iv for n in own for iv in table[n].parents)]
        else:
            exclude = []
        for n in n_over_values:
            extras = order[:int(n)]
            names = sorted(own + extras)
            rows.append({
                "uri": uri, "mode": "match-regist" if n == 0 else "over-regist", "n_over": int(n),
                "n_over_actual": len(extras), "corpus": corpus, "subset": subset, "source": source,
                "roster": {k: table[k].audio for k in names},
                "enroll_spans": {k: table[k].spans for k in names},
                "enroll_s": {k: table[k].used_s for k in names},
                "roster_uri": {k: table[k].uri for k in names},
                "labels": {k: table[k].label for k in names},
                "extras": extras,
                "exclude_spans": exclude,
            })
    return (rows, table) if return_table else rows


# ----------------------------------------------------------------------------------------------- CLI
def summarize(rows: list[dict], table: dict[str, EnrollSpec], enroll_seconds: float) -> dict:
    enrollable = [t.enrollable_s for t in table.values()]
    used = [t.used_s for t in table.values()]
    by_n: dict[int, list[int]] = defaultdict(list)
    capped: dict[int, int] = defaultdict(int)
    for r in rows:
        by_n[r["n_over"]].append(len(r["roster"]))
        capped[r["n_over"]] += r["n_over_actual"] < r["n_over"]
    excl = [sum(e - s for s, e in r["exclude_spans"]) for r in rows if r["n_over"] == min(by_n)]
    excl_end = [max((e for _, e in r["exclude_spans"]), default=0.0) for r in rows if r["n_over"] == min(by_n)]
    return {
        "n_meetings": len({r["uri"] for r in rows}), "n_rows": len(rows), "n_speakers": len(table),
        "roster_size_by_n_over": {str(n): [min(v), max(v)] for n, v in sorted(by_n.items())},
        "rows_capped_by_n_over": {str(n): c for n, c in sorted(capped.items()) if c},
        "enrollable_s_min": round(min(enrollable), 2), "enrollable_s_median": round(statistics.median(enrollable), 2),
        "used_s_min": round(min(used), 3),
        "enroll_overlap_frac_mean": round(sum(t.overlap_s for t in table.values()) / max(sum(used), 1e-9), 4),
        "enroll_overlap_frac_max": round(max(t.overlap_s / t.used_s for t in table.values() if t.used_s), 4),
        "speakers_under_enroll_seconds": sorted(
            f"{t.uri}:{t.name}:{t.used_s}" for t in table.values() if t.used_s < enroll_seconds - 1e-6),
        "exclude_s_per_meeting_max": round(max(excl), 2) if excl else 0.0,
        "exclude_end_max_s": round(max(excl_end), 2) if excl_end else 0.0,
    }


def _cmd_build(args: argparse.Namespace) -> int:
    root = Path(args.data_root) if args.data_root else default_data_root()
    n_over = tuple(int(x) for x in args.n_over.split(","))
    exclude_overlap = args.overlap == "exclude"
    rows, table = build_registration(args.corpus, args.subset, args.list, args.source, n_over, args.seed,
                                     args.enroll_seconds, args.min_segment, root, exclude_overlap,
                                     args.min_enrollable, return_table=True)
    out_root = Path(args.out_root)
    tag = f"{args.corpus}_{args.subset}_{args.source}"
    path = out_root / f"{tag}.jsonl"
    write_jsonl(rows, path)
    digest = write_sha256(path)
    summary = summarize(rows, table, args.enroll_seconds)
    list_path = root / args.corpus / "lists" / args.list
    meta = {
        "corpus": args.corpus, "subset": args.subset, "list": args.list, "list_sha256": sha256_file(list_path),
        "source": args.source, "manifest": path.name, "manifest_sha256": digest,
        "params": {"n_over_values": list(n_over), "seed": args.seed, "enroll_seconds": args.enroll_seconds,
                   "min_segment": args.min_segment, "min_enrollable": args.min_enrollable,
                   "exclude_overlap": exclude_overlap},
        "extras_rng": "pool = sorted speakers of other meetings; "
                      "numpy.random.default_rng(seed + int.from_bytes(sha256(uri.encode('utf-8')).digest()[:4], "
                      "'big')).permutation(len(pool)); first n_over",
        "paths_relative_to": f"<data_root>/{args.corpus}/",
        "numpy": np.__version__, "summary": summary,
        "speakers": {k: {"uri": t.uri, "label": t.label, "audio": t.audio, "enrollable_s": t.enrollable_s,
                         "used_s": t.used_s, "overlap_s": t.overlap_s,
                         "last_span_end": t.spans[-1][1] if t.spans else None}
                     for k, t in sorted(table.items())},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(out_root / f"{tag}.meta.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print(json.dumps({"manifest": str(path), "sha256": digest, **summary}, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.eval.registration", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="registration manifest (+ sha256 + meta) for one corpus subset/source")
    b.add_argument("--corpus", required=True)
    b.add_argument("--subset", required=True)
    b.add_argument("--list", required=True, help="list file name under <data-root>/<corpus>/lists/")
    b.add_argument("--source", required=True, choices=SOURCES)
    b.add_argument("--out-root", required=True)
    b.add_argument("--data-root", default=None)
    b.add_argument("--n-over", default=",".join(map(str, DEFAULT_N_OVER)))
    b.add_argument("--seed", type=int, default=DEFAULT_SEED)
    b.add_argument("--enroll-seconds", type=float, default=20.0)
    b.add_argument("--min-segment", type=float, default=1.0)
    b.add_argument("--min-enrollable", type=float, default=MIN_ENROLLABLE_S)
    b.add_argument("--overlap", choices=("include", "exclude"), default="include",
                   help="exclude = drop regions where another reference speaker is active before selecting")
    b.set_defaults(func=_cmd_build)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
