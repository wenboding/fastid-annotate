"""Per-clip registration manifests (D3 clip variant of FORMATS.md section 8).

A meeting-level manifest (``registration/<corpus>_<subset>_<source>.jsonl``, ``wpf.eval.registration``) has 6
rows per meeting (n_over in {0, 1, 5, 10, 25, 50}).  SpeakerLM's clip protocol registers, per 40-50 s clip,
the speakers *present in the clip* (Match-Regist) plus N_ov speakers from other meetings (Over-Regist).  This
module derives, from the meeting rows and the clip references (``refs/clips/<corpus>_<subset>/<clip_id>.ref.jsonl``),
one row per (clip, n_over)::

    {"clip_id": "R8001_M8004_c0007", "uri": "R8001_M8004_c0007", "parent_uri": "R8001_M8004",
     "clip_start": 312.0, "clip_end": 357.8, "mode": "over-regist", "n_over": 10, "n_over_actual": 10,
     "corpus": "alimeeting", "subset": "eval", "source": "headset",
     "present": ["SPK8013", "SPK8014"],              # >= 1 reference token inside the clip -> registered
     "absent_same_meeting": ["SPK8015", "SPK8016"],  # meeting speakers not in the clip: listed, NOT registered
     "extras": ["SPK8004", ...],                     # the meeting row's extras (first n_over of its permutation)
     "roster": {name: wav relative to <data_root>/<corpus>/},   # present + extras
     "enroll_spans": {...}, "enroll_s": {...}, "roster_uri": {...}, "labels": {...},   # restricted to the roster
     "exclude_spans": [[s, e], ...],                 # the meeting row's far-field enrollment spans (meeting time)
     "excluded_by_enroll_span": false}               # clip intersects an exclude span (B4 rule; farfield only)

Rules
-----
* ``roster`` = speakers with at least one reference token in the clip reference + the meeting row's ``extras``
  (same nested order across n_over as the meeting manifest, identical for headset / farfield).  Meeting speakers
  without a token in the clip go to ``absent_same_meeting`` and are **not** registered (an unregistered absent
  speaker cannot be falsely accepted by name; they are reported so the roster size per clip is auditable).
* Clips with no present speaker (no reference tokens) get no rows; they are listed under ``skipped`` in the
  ``.meta.json`` (the scorer excludes them from cpCER as well, lead decision B3).
* ``excluded_by_enroll_span`` is true when the clip intersects any ``exclude_spans`` of its meeting
  (``wpf.eval.clips.clips_overlapping`` = the scorer's clip-mode rule).  The rows are kept: the runner processes
  them and ``wpf.eval.score --clips --exclude-spans <meeting manifest>`` drops them (``excluded.enroll_overlap``).
  Headset rows have empty ``exclude_spans`` and are never excluded.
* ``uri`` **is the clip id** (``parent_uri`` = meeting) - the convention of the clip references and what
  ``wpf.enroll.select_row`` / ``wpf.cli run --reuse`` key on (the hypothesis files are ``<clip_id>.sdr.json``).
  The scorer's ``--exclude-spans`` takes the *meeting-level* manifest (keyed by meeting uri).
* ``corpus`` / ``subset`` / ``source`` are inherited verbatim, so ``wpf.enroll`` resolves the same voiceprint
  cache (``<cache>/voiceprints/<corpus>_<subset>_<source>/<name>.pyvp``) as the meeting rows: no new enrollment.

CLI (from ``Sound_Process/`` with ``PYTHONPATH=release/whisper-pyannote-fastid``)::

    python -m wpf.eval.registration_clips build --corpus alimeeting --subset eval --source headset \
        [--data-root pyannote_work/data] [--out DIR] [--clips-version 2]
    python -m wpf.eval.registration_clips build-all [--data-root pyannote_work/data] [--clips-version 2 --include-xcorpus]
    python -m wpf.eval.registration_clips check-cache --manifest <clips manifest.jsonl> [--cache-root <data_root>/_p10]

``build`` writes ``<data_root>/_p10/registration/clips/<corpus>_<subset>_<source>.jsonl`` + ``.sha256`` + ``.meta.json``.

Clip protocol v2 (``--clips-version 2``, utterance-aligned clips of ``wpf.eval.clips --align utterance``): same rules,
inputs ``_p10/clips_v2/<tag>.clips.jsonl`` + ``_p10/refs/clips_v2/<tag>/``, output ``_p10/registration/clips_v2/``.  The
meeting-level manifests and the voiceprint caches are unchanged (enrollment is per speaker, not per clip); the
cross-corpus AISHELL-4 variant is the ``farfield_xcorpus`` source (meeting manifest ``registration/
aishell4_test_farfield_xcorpus.jsonl`` of ``wpf.eval.registration_xcorpus``; ``build-all --include-xcorpus``).
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from wpf.eval.clips import clips_overlapping, read_jsonl, read_manifest, sha256_file, write_manifest
from wpf.eval.textnorm import tokenize

ROW_KEYS = ("clip_id", "uri", "parent_uri", "clip_start", "clip_end", "mode", "n_over", "n_over_actual", "corpus",
            "subset", "source", "present", "absent_same_meeting", "extras", "roster", "enroll_spans", "enroll_s",
            "roster_uri", "labels", "exclude_spans", "excluded_by_enroll_span")
DEFAULT_MANIFESTS = (("alimeeting", "eval", "headset"), ("alimeeting", "eval", "farfield"),
                     ("alimeeting", "test", "headset"), ("alimeeting", "test", "farfield"),
                     ("aishell4", "test", "farfield"))
XCORPUS_MANIFEST = ("aishell4", "test", "farfield_xcorpus")  # wpf.eval.registration_xcorpus meeting manifest
SOURCES = ("headset", "farfield", "farfield_xcorpus")
VOICEPRINT_DIRNAME = "voiceprints"
PYVP_SUFFIX = ".pyvp"
#: clip protocol version -> folder name under _p10/ (clips), _p10/refs/ (clip references), _p10/registration/ (per-clip)
CLIPS_DIRNAME = {1: "clips", 2: "clips_v2"}


# ----------------------------------------------------------------------------------------------- paths
def default_data_root() -> Path:
    from wpf.env import default_data_root as _d

    root = _d()
    if root is None:
        raise FileNotFoundError("pyannote_work/data not found; pass --data-root")
    return root


def meeting_manifest_path(data_root: Path, corpus: str, subset: str, source: str) -> Path:
    return data_root / "_p10" / "registration" / f"{corpus}_{subset}_{source}.jsonl"


def clips_dirname(clips_version: int = 1) -> str:
    if clips_version not in CLIPS_DIRNAME:
        raise ValueError(f"clips_version must be one of {sorted(CLIPS_DIRNAME)}, got {clips_version!r}")
    return CLIPS_DIRNAME[clips_version]


def clip_manifest_path(data_root: Path, corpus: str, subset: str, clips_version: int = 1) -> Path:
    return data_root / "_p10" / clips_dirname(clips_version) / f"{corpus}_{subset}.clips.jsonl"


def clip_refs_dir(data_root: Path, corpus: str, subset: str, clips_version: int = 1) -> Path:
    return data_root / "_p10" / "refs" / clips_dirname(clips_version) / f"{corpus}_{subset}"


def clip_registration_path(data_root: Path, corpus: str, subset: str, source: str, out_dir: Optional[Path] = None,
                           clips_version: int = 1) -> Path:
    out_dir = out_dir or (data_root / "_p10" / "registration" / clips_dirname(clips_version))
    return out_dir / f"{corpus}_{subset}_{source}.jsonl"


# ----------------------------------------------------------------------------------------------- core
def present_speakers(ref_rows: Iterable[dict]) -> list[str]:
    """Sorted speakers with at least one reference token (FORMATS section 5 tokenisation of ``text``)."""
    seen: set[str] = set()
    for r in ref_rows:
        if tokenize(r.get("text") or ""):
            seen.add(str(r["speaker"]))
    return sorted(seen)


def meeting_speakers(row: dict) -> list[str]:
    """Roster entries of a meeting row that belong to the meeting itself (roster minus extras), sorted."""
    extras = set(row.get("extras") or [])
    return sorted(k for k in row["roster"] if k not in extras)


def _restrict(mapping: Optional[dict], names: Iterable[str]) -> dict:
    mapping = mapping or {}
    return {n: mapping[n] for n in names if n in mapping}


def build_clip_row(meeting_row: dict, clip: dict, present: list[str]) -> dict:
    """One per-clip row from a meeting row (same n_over) and the clip's present speakers."""
    uri = meeting_row["uri"]
    if clip["uri"] != uri:
        raise ValueError(f"clip {clip['clip_id']} belongs to {clip['uri']}, meeting row is {uri}")
    extras = list(meeting_row.get("extras") or [])
    meeting = meeting_speakers(meeting_row)
    unknown = sorted(set(present) - set(meeting))
    if unknown:
        raise ValueError(f"{clip['clip_id']}: reference speakers {unknown} are not in the meeting roster of {uri} "
                         f"(manifest / reference mismatch)")
    roster_names = sorted(present) + extras  # present (sorted) first, extras in the manifest's nested order
    roster = {n: meeting_row["roster"][n] for n in roster_names}
    spans = meeting_row.get("exclude_spans") or []
    excluded = bool(clips_overlapping([clip], {uri: spans})) if spans else False
    extra_fields = {k: meeting_row[k] for k in ("extras_source",) if k in meeting_row}  # cross-corpus variant tag
    return extra_fields | {
        "clip_id": clip["clip_id"], "uri": clip["clip_id"], "parent_uri": uri,
        "clip_start": clip["start"], "clip_end": clip["end"],
        "mode": meeting_row["mode"], "n_over": int(meeting_row["n_over"]), "n_over_actual": len(extras),
        "corpus": meeting_row["corpus"], "subset": meeting_row["subset"], "source": meeting_row["source"],
        "present": sorted(present), "absent_same_meeting": [s for s in meeting if s not in set(present)],
        "extras": extras, "roster": roster,
        "enroll_spans": _restrict(meeting_row.get("enroll_spans"), roster_names),
        "enroll_s": _restrict(meeting_row.get("enroll_s"), roster_names),
        "roster_uri": _restrict(meeting_row.get("roster_uri"), roster_names),
        "labels": _restrict(meeting_row.get("labels"), roster_names),
        "exclude_spans": [[float(s), float(e)] for s, e in spans],
        "excluded_by_enroll_span": excluded,
    }


def build_clip_registration(meeting_rows: list[dict], clips: list[dict], refs_dir: Path | str,
                            source: Optional[str] = None) -> tuple[list[dict], list[dict], dict]:
    """``(rows, skipped, stats)`` for every (clip, n_over).

    ``meeting_rows``: the meeting-level manifest (all n_over rows); ``clips``: the FORMATS section 7 clip manifest;
    ``refs_dir``: folder of ``<clip_id>.ref.jsonl``.  ``skipped`` lists clips without a present speaker (reason
    ``no_ref_tokens`` / ``no_ref_file``).  Every meeting in the clip manifest must have meeting rows.
    """
    refs_dir = Path(refs_dir)
    if source is not None:
        meeting_rows = [r for r in meeting_rows if r["source"] == source]
    by_uri: dict[str, dict[int, dict]] = {}
    for r in meeting_rows:
        slot = by_uri.setdefault(r["uri"], {})
        n = int(r["n_over"])
        if n in slot:
            raise ValueError(f"duplicate meeting row for {r['uri']} n_over={n}")
        slot[n] = r
    n_over_values = sorted({int(r["n_over"]) for r in meeting_rows})
    rows: list[dict] = []
    skipped: list[dict] = []
    n_present: list[int] = []
    n_absent: list[int] = []
    excluded_clips: set[str] = set()
    roster_sizes: dict[int, list[int]] = {n: [] for n in n_over_values}
    for clip in clips:
        uri = clip["uri"]
        if uri not in by_uri:
            raise KeyError(f"no meeting rows for {uri} (clip {clip['clip_id']})")
        if sorted(by_uri[uri]) != n_over_values:
            raise ValueError(f"{uri}: n_over rows {sorted(by_uri[uri])} != {n_over_values}")
        ref_path = refs_dir / f"{clip['clip_id']}.ref.jsonl"
        if not ref_path.is_file():
            skipped.append({"clip_id": clip["clip_id"], "uri": uri, "reason": "no_ref_file"})
            continue
        present = present_speakers(read_jsonl(ref_path))
        if not present:
            skipped.append({"clip_id": clip["clip_id"], "uri": uri, "reason": "no_ref_tokens"})
            continue
        for n in n_over_values:
            row = build_clip_row(by_uri[uri][n], clip, present)
            rows.append(row)
            roster_sizes[n].append(len(row["roster"]))
            if row["excluded_by_enroll_span"]:
                excluded_clips.add(clip["clip_id"])
        n_present.append(len(present))
        n_absent.append(len(rows[-1]["absent_same_meeting"]))
    kept = len(n_present)
    stats = {
        "n_clips": len(clips), "n_clips_kept": kept, "n_clips_skipped": len(skipped), "n_rows": len(rows),
        "n_over_values": n_over_values, "n_meetings": len({c["uri"] for c in clips}),
        "n_clips_excluded_by_enroll_span": len(excluded_clips),
        "present_per_clip": {"min": min(n_present) if n_present else None, "max": max(n_present) if n_present else None,
                             "mean": round(statistics.fmean(n_present), 3) if n_present else None,
                             "histogram": dict(sorted(Counter(n_present).items()))},
        "absent_same_meeting_per_clip": {"mean": round(statistics.fmean(n_absent), 3) if n_absent else None,
                                         "histogram": dict(sorted(Counter(n_absent).items()))},
        "clips_with_all_meeting_speakers": sum(1 for a in n_absent if a == 0),
        "roster_size_by_n_over": {str(n): [min(v), max(v)] if v else None for n, v in roster_sizes.items()},
        "rows_over_50_voiceprints": sum(1 for r in rows if len(r["roster"]) > 50),
        "distinct_roster_speakers": len({n for r in rows for n in r["roster"]}),
    }
    return rows, skipped, stats


# ----------------------------------------------------------------------------------------------- cache check
def missing_voiceprints(rows: Iterable[dict], cache_root: Path | str) -> dict[str, list[str]]:
    """``{cache key: sorted missing speaker names}`` for every roster speaker of ``rows`` (empty == fully covered)."""
    cache_root = Path(cache_root)
    missing: dict[str, set[str]] = {}
    for r in rows:
        key = f"{r['corpus']}_{r['subset']}_{r['source']}"
        folder = cache_root / VOICEPRINT_DIRNAME / key
        for name in r["roster"]:
            if not (folder / f"{name}{PYVP_SUFFIX}").is_file():
                missing.setdefault(key, set()).add(name)
    return {k: sorted(v) for k, v in missing.items()}


# ----------------------------------------------------------------------------------------------- build / CLI
def build_and_write(corpus: str, subset: str, source: str, data_root: Path, out_dir: Optional[Path] = None,
                    registration: Optional[Path] = None, clips: Optional[Path] = None,
                    refs: Optional[Path] = None, clips_version: int = 1) -> dict:
    registration = registration or meeting_manifest_path(data_root, corpus, subset, source)
    clips = clips or clip_manifest_path(data_root, corpus, subset, clips_version)
    refs = refs or clip_refs_dir(data_root, corpus, subset, clips_version)
    for p in (registration, clips):
        if not Path(p).is_file():
            raise FileNotFoundError(f"manifest not found: {p}")
    if not Path(refs).is_dir():
        raise FileNotFoundError(f"clip references not found: {refs} (run `python -m wpf.eval.clips refs` first)")
    meeting_rows = read_manifest(registration)  # verifies the frozen sha256 sidecar
    clip_rows = read_manifest(clips)
    rows, skipped, stats = build_clip_registration(meeting_rows, clip_rows, refs, source=source)
    out = clip_registration_path(data_root, corpus, subset, source, out_dir, clips_version)
    digest = write_manifest(rows, out)
    meta = {
        "corpus": corpus, "subset": subset, "source": source,
        "extras_source": next((r["extras_source"] for r in meeting_rows if r.get("extras_source")), "same_corpus"),
        **({"clips_version": clips_version} if clips_version != 1 else {}),
        "manifest": out.name, "manifest_sha256": digest,
        "inputs": {"registration": {"path": str(registration), "sha256": sha256_file(registration)},
                   "clips": {"path": str(clips), "sha256": sha256_file(clips)},
                   "clip_refs_dir": str(refs)},
        "rules": {
            "roster": "speakers with >= 1 reference token in the clip reference (present) + the meeting row's extras (nested order)",
            "absent_same_meeting": "meeting speakers without a token in the clip: listed, not registered",
            "uri": "clip_id (hypothesis file / select_row key); parent_uri = meeting uri; scorer --exclude-spans takes the meeting manifest",
            "excluded_by_enroll_span": "clip intersects an exclude span of its meeting (wpf.eval.clips.clips_overlapping); rows kept, scorer drops them",
            "skipped": "clips without a present speaker have no rows (listed below)",
        },
        "summary": stats,
        "skipped": skipped,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with open(out.with_suffix(".meta.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return meta


def _cmd_build(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root).resolve() if args.data_root else default_data_root()
    out_dir = Path(args.out).resolve() if args.out else None
    meta = build_and_write(args.corpus, args.subset, args.source, data_root, out_dir,
                           Path(args.registration) if args.registration else None,
                           Path(args.clips) if args.clips else None, Path(args.refs) if args.refs else None,
                           clips_version=args.clips_version)
    print(json.dumps({"manifest": meta["manifest"], "sha256": meta["manifest_sha256"], **meta["summary"]}, ensure_ascii=False))
    return 0


def _cmd_build_all(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root).resolve() if args.data_root else default_data_root()
    out_dir = Path(args.out).resolve() if args.out else None
    specs = list(DEFAULT_MANIFESTS) + ([XCORPUS_MANIFEST] if args.include_xcorpus else [])
    for corpus, subset, source in specs:
        meta = build_and_write(corpus, subset, source, data_root, out_dir, clips_version=args.clips_version)
        s = meta["summary"]
        print(f"{meta['manifest']}: {s['n_clips_kept']}/{s['n_clips']} clips, {s['n_rows']} rows, "
              f"{s['n_clips_skipped']} skipped, {s['n_clips_excluded_by_enroll_span']} excluded_by_enroll_span, "
              f"roster {s['roster_size_by_n_over']}, sha256 {meta['manifest_sha256']}")
    return 0


def _cmd_check_cache(args: argparse.Namespace) -> int:
    rows = read_manifest(args.manifest)
    cache_root = Path(args.cache_root) if args.cache_root else default_data_root() / "_p10"
    missing = missing_voiceprints(rows, cache_root)
    names = {n for r in rows for n in r["roster"]}
    print(json.dumps({"manifest": str(args.manifest), "cache_root": str(cache_root), "n_rows": len(rows),
                      "n_roster_speakers": len(names), "missing": missing,
                      "covered": not missing}, ensure_ascii=False))
    return 0 if not missing else 1


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.eval.registration_clips", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="one per-clip manifest")
    b.add_argument("--corpus", required=True)
    b.add_argument("--subset", required=True)
    b.add_argument("--source", required=True, choices=SOURCES)
    b.add_argument("--registration", help="meeting-level manifest (default data/_p10/registration/<tag>_<source>.jsonl)")
    b.add_argument("--clips", help="clip manifest (default data/_p10/clips[_v2]/<tag>.clips.jsonl)")
    b.add_argument("--refs", help="clip reference folder (default data/_p10/refs/clips[_v2]/<tag>/)")
    b.add_argument("--data-root")
    b.add_argument("--out", help="output folder (default data/_p10/registration/clips[_v2]/)")
    b.add_argument("--clips-version", type=int, choices=sorted(CLIPS_DIRNAME), default=1,
                   help="clip protocol: 1 = fixed 40-50 s clips (default), 2 = utterance-aligned clips (clips_v2)")
    b.set_defaults(func=_cmd_build)
    a = sub.add_parser("build-all", help="the five P10 manifests (+ the AISHELL-4 cross-corpus variant)")
    a.add_argument("--data-root")
    a.add_argument("--out")
    a.add_argument("--clips-version", type=int, choices=sorted(CLIPS_DIRNAME), default=1)
    a.add_argument("--include-xcorpus", action="store_true", help="also build aishell4_test_farfield_xcorpus")
    a.set_defaults(func=_cmd_build_all)
    c = sub.add_parser("check-cache", help="verify every roster speaker has a cached voiceprint")
    c.add_argument("--manifest", required=True)
    c.add_argument("--cache-root")
    c.set_defaults(func=_cmd_check_cache)
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
