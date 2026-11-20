"""Score an experiment folder of ``<uri>.sdr.json`` files against ``<uri>.ref.jsonl`` references.

    python -m wpf.eval.score --exp <experiment folder> --refs <refs dir> [--view words|segments]
        [--clips <clips manifest.jsonl>] [--exclude-spans <registration manifest.jsonl> --n-over N]
        --out scores.json

* ``--exp``: folder with ``sdr/<uri>.sdr.json`` (FORMATS §3) or the ``sdr/`` folder itself / any folder
  holding ``*.sdr.json`` directly (smoke outputs).
* ``--refs``: folder with ``<uri>.ref.jsonl`` (FORMATS §1; ``wpf.eval.refs``), or the clip-level references
  (``wpf.eval.clips refs``) when ``--clips`` is given.
* ``--view words`` (default) scores the per-word speakers of ``words[]`` ordered by ``start``; ``--view
  segments`` scores ``segments[]``.  Turn boundaries do not matter for CER / cpCER / saCER because the
  text is concatenated per speaker, so the words view is the natural one for systems that attribute
  words (whisperX baselines, ours-wordassign; lead decision in TASKS.md).  A file without ``words`` is an
  error in the words view unless ``--empty-words-ok`` (scored as an empty hypothesis).
* ``--clips MANIFEST``: score per clip (hypothesis files are ``<clip_id>.sdr.json``, references are the
  clip-level ``<clip_id>.ref.jsonl``) and pool.  Clips whose reference has no tokens are excluded and
  listed (``excluded.no_ref_tokens``).
* ``--exclude-spans MANIFEST --n-over N``: registration manifest (FORMATS §8); the row of each uri with
  that ``n_over`` supplies ``exclude_spans`` (the far-field reference segments the enrollment audio was cut
  from; empty for headset enrollment).  Whole-meeting mode drops reference utterances and hypothesis
  words / segments whose **midpoint** lies inside such a span (an approximation: a word straddling a span
  edge is kept or dropped as a whole; overlapping speech of *other* speakers inside the span is dropped
  too).  Clip mode drops every clip that intersects a span (``excluded.enroll_overlap``), the B4 rule.
* saCER / Δsa are computed for files whose ``mode`` is ``match-regist`` / ``over-regist`` (hypothesis
  speakers are registered names or ``SPEAKER_XX`` / ``UNKNOWN``, which count as insertions); they are
  ``null`` for ``no-regist`` files (use ``--force-sa`` to compute them anyway).

Output (``--out``): per-file and pooled CER / cpCER / saCER / Δcp / Δsa (percent), edit counts, token
counts, exclusion counts.  Pooled = Σ edits / Σ reference tokens.  DER is not computed here.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from wpf.eval.sdr_metrics import add_counts, delta_cp, delta_sa, rate, score_items
from wpf.eval.textnorm import TEXTNORM_VERSION

REGISTRATION_MODES = ("match-regist", "over-regist")


# ------------------------------------------------------------------------------------------ I/O
def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def find_hyp_files(exp: str | Path) -> dict[str, Path]:
    """``{uri: path}`` of the ``*.sdr.json`` files under ``<exp>/sdr/`` (or ``<exp>`` itself)."""
    exp = Path(exp)
    folder = exp / "sdr" if (exp / "sdr").is_dir() else exp
    files = sorted(folder.glob("*.sdr.json"))
    return {p.name[: -len(".sdr.json")]: p for p in files}


def load_sdr(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def hyp_items(obj: dict, view: str, empty_words_ok: bool = False) -> tuple[list[dict], str]:
    """``(items, text_key)`` for the requested view."""
    if view == "segments":
        return list(obj.get("segments") or []), "text"
    if view == "words":
        words = obj.get("words") or []
        if not words and not empty_words_ok:
            raise ValueError(f"{obj.get('uri')}: no words[] in the output (system {obj.get('system')}); "
                             f"use --view segments or --empty-words-ok")
        return list(words), "word"
    raise ValueError(f"unknown view {view!r}")


def load_exclude_spans(manifest: str | Path, n_over: int) -> dict[str, list[list[float]]]:
    """``{uri: exclude_spans}`` from the registration manifest rows with the given ``n_over``."""
    out: dict[str, list[list[float]]] = {}
    seen = 0
    for row in read_jsonl(manifest):
        if int(row.get("n_over", 0)) != n_over:
            continue
        seen += 1
        out[row["uri"]] = [[float(s), float(e)] for s, e in row.get("exclude_spans", [])]
    if not seen:
        raise ValueError(f"{manifest}: no row with n_over == {n_over}")
    return out


# ------------------------------------------------------------------------------------------ filters
def midpoint_in_spans(start: float, end: float, spans: list[list[float]]) -> bool:
    mid = (float(start) + float(end)) / 2.0
    return any(s <= mid < e for s, e in spans)


def drop_in_spans(items: list[dict], spans: list[list[float]], offset: float = 0.0) -> tuple[list[dict], int]:
    """Items whose midpoint (+ ``offset``) is not inside any span, and the number dropped."""
    if not spans:
        return items, 0
    kept = [it for it in items if not midpoint_in_spans(float(it["start"]) + offset, float(it["end"]) + offset, spans)]
    return kept, len(items) - len(kept)


def spans_intersect(start: float, end: float, spans: list[list[float]]) -> bool:
    return any(s < end and e > start for s, e in spans)


# ------------------------------------------------------------------------------------------ scoring
def _summary(counts: dict, with_sa: bool) -> dict:
    out = {"cer": rate(counts["cer"]), "cpcer": rate(counts["cpcer"]),
           "delta_cp": delta_cp(counts["cpcer"], counts["cer"]), "sacer": None, "delta_sa": None}
    if with_sa and "sacer" in counts:
        out["sacer"] = rate(counts["sacer"])
        out["delta_sa"] = delta_sa(counts["sacer"], counts["cer"])
    return out


def score_experiment(exp: str | Path, refs: str | Path, view: str = "words", clips: str | Path | None = None,
                     exclude_spans: dict[str, list[list[float]]] | None = None, n_over: int | None = None,
                     empty_words_ok: bool = False, force_sa: bool = False, missing_hyp: str = "error") -> dict:
    refs = Path(refs)
    hyps = find_hyp_files(exp)
    if not hyps:
        raise FileNotFoundError(f"no *.sdr.json under {exp} (or {Path(exp) / 'sdr'})")
    excluded = {"no_ref_tokens": [], "enroll_overlap": [], "missing_hyp": []}
    dropped = {"ref_utts": 0, "hyp_items": 0}
    clip_rows: dict[str, dict] = {}
    if clips is not None:
        for c in read_jsonl(clips):
            clip_rows[c["clip_id"]] = c
        targets = list(clip_rows)
    else:
        targets = list(hyps)
    files: dict[str, dict] = {}
    systems, modes = set(), set()
    for uri in targets:
        ref_path = refs / f"{uri}.ref.jsonl"
        if not ref_path.is_file():
            raise FileNotFoundError(f"reference missing: {ref_path}")
        ref_rows = read_jsonl(ref_path)
        spans = (exclude_spans or {}).get(clip_rows[uri]["uri"] if clip_rows else uri, [])
        if clip_rows and spans and spans_intersect(clip_rows[uri]["start"], clip_rows[uri]["end"], spans):
            excluded["enroll_overlap"].append(uri)
            continue
        if not any(r.get("text") for r in ref_rows):
            excluded["no_ref_tokens"].append(uri)
            continue
        if uri not in hyps:
            if missing_hyp == "error":
                raise FileNotFoundError(f"hypothesis missing for {uri} under {exp}")
            excluded["missing_hyp"].append(uri)
            obj = {"uri": uri, "system": None, "mode": "no-regist", "segments": [], "words": []}
            items, text_key = [], "text"
        else:
            obj = load_sdr(hyps[uri])
            if obj.get("uri") != uri:
                raise ValueError(f"{hyps[uri]}: uri {obj.get('uri')!r} != file name {uri!r}")
            items, text_key = hyp_items(obj, view, empty_words_ok)
        systems.add(obj.get("system"))
        modes.add(obj.get("mode"))
        n_ref_dropped = n_hyp_dropped = 0
        if spans and not clip_rows:
            ref_rows, n_ref_dropped = drop_in_spans(ref_rows, spans)
            items, n_hyp_dropped = drop_in_spans(items, spans)
            dropped["ref_utts"] += n_ref_dropped
            dropped["hyp_items"] += n_hyp_dropped
        with_sa = force_sa or obj.get("mode") in REGISTRATION_MODES
        res = score_items(ref_rows, items, text_key, with_sa=with_sa)
        res.update({"system": obj.get("system"), "mode": obj.get("mode"), "n_ref_utts": len(ref_rows),
                    "n_hyp_items": len(items), "excluded_ref_utts": n_ref_dropped,
                    "excluded_hyp_items": n_hyp_dropped, "identification": obj.get("identification")})
        files[uri] = res
    # pooled
    pooled_counts = {"cer": add_counts(*(f["counts"]["cer"] for f in files.values())),
                     "cpcer": add_counts(*(f["counts"]["cpcer"] for f in files.values()))}
    sa_files = [f for f in files.values() if f.get("sacer") is not None]
    if sa_files:
        pooled_counts["sacer"] = add_counts(*(f["counts"]["sacer"] for f in sa_files))
    pooled = _summary(pooled_counts, with_sa=bool(sa_files))
    pooled.update({"counts": pooled_counts, "n_files": len(files), "n_files_sa": len(sa_files),
                   "n_ref_tokens": pooled_counts["cer"]["ref_len"], "n_hyp_tokens": pooled_counts["cer"]["hyp_len"]})
    return {
        "exp": str(exp), "refs": str(refs), "view": view, "clips": str(clips) if clips else None,
        "n_over": n_over, "exclude_spans_uris": sorted(exclude_spans) if exclude_spans else None,
        "systems": sorted(s for s in systems if s), "modes": sorted(m for m in modes if m),
        "textnorm_version": TEXTNORM_VERSION,
        "n_targets": len(targets), "n_scored": len(files),
        "excluded": excluded,
        "excluded_counts": {k: len(v) for k, v in excluded.items()},
        "dropped_in_exclude_spans": dropped,
        "pooled": pooled, "files": files,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def _fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def summary_line(result: dict) -> str:
    p = result["pooled"]
    ex = result["excluded_counts"]
    return (f"{result['view']}: {result['n_scored']} scored (excluded: no-ref {ex['no_ref_tokens']}, "
            f"enroll-overlap {ex['enroll_overlap']}, missing-hyp {ex['missing_hyp']}) | "
            f"CER {_fmt(p['cer'])}  cpCER {_fmt(p['cpcer'])}  dCP {_fmt(p['delta_cp'])}  "
            f"saCER {_fmt(p['sacer'])}  dSA {_fmt(p['delta_sa'])} | ref tokens {p['n_ref_tokens']} "
            f"hyp tokens {p['n_hyp_tokens']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.eval.score", description=__doc__.split("\n")[0])
    ap.add_argument("--exp", required=True)
    ap.add_argument("--refs", required=True)
    ap.add_argument("--view", choices=["words", "segments"], default="words")
    ap.add_argument("--clips", default=None, help="clip manifest jsonl (score per clip, pool)")
    ap.add_argument("--exclude-spans", default=None, help="registration manifest jsonl")
    ap.add_argument("--n-over", type=int, default=None, help="n_over row of the registration manifest")
    ap.add_argument("--empty-words-ok", action="store_true")
    ap.add_argument("--force-sa", action="store_true", help="compute saCER also for no-regist files")
    ap.add_argument("--missing-hyp", choices=["error", "empty"], default="error",
                    help="clips without a hypothesis file: error (default) or score as empty")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    exclude = None
    if args.exclude_spans:
        if args.n_over is None:
            ap.error("--exclude-spans needs --n-over")
        exclude = load_exclude_spans(args.exclude_spans, args.n_over)
    result = score_experiment(args.exp, args.refs, view=args.view, clips=args.clips, exclude_spans=exclude,
                              n_over=args.n_over, empty_words_ok=args.empty_words_ok, force_sa=args.force_sa,
                              missing_hyp=args.missing_hyp)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print(summary_line(result))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
