"""DER for clips (or any flat RTTM set) with explicit reference RTTM + UEM folders (FORMATS section 4 DER rule).

    python -m wpf.eval.der --hyp <dir with <id>.rttm> --ref-rttm <dir> --uem <dir> --corpus alimeeting \\
        [--clips <tag>.clips.jsonl | --ids <list.lst>] --out der.json

* Metric: ``pyannote.metrics.diarization.DiarizationErrorRate(collar=0.0, skip_overlap=False)`` (Hungarian mapping,
  overlap scored) with the UEM of each item passed explicitly (never the extent heuristic) -- the ``der_c0`` flavour
  of the harness scorer ``pyannote_work/eval/pyeval/score.py`` (validated against it on a whole-meeting experiment,
  see ``docs/AGENT_REPORTS.md`` "D2 clip grid").
* Per item: ``der_c0`` (percent; ``None`` when the reference has no speech inside the UEM), ``fa / miss / conf``
  (percent of the item's reference speech, ``None`` likewise), raw seconds in ``components``, ``n_ref`` / ``n_hyp``
  speaker counts (labels of the reference RTTM / of the hypothesis RTTM) and ``count_err``.
* Pooled: Sigma errors / Sigma reference speech over **all** items (items without reference speech contribute their
  false alarm to the numerator and nothing to the denominator = md-eval pooling); exact speaker-count rate
  (``n_hyp == n_ref``) over all items; MAE / signed bias; ``mean_der_c0`` over items with reference speech.
* Output layout mirrors the harness ``der.json`` (``per_dataset[<corpus>] = {"pooled": ..., "per_file": [...]}``) so
  ``scripts/run_system.py`` / ``scripts/run_grid.py`` read clip and whole-meeting DER the same way.

Hypothesis RTTM lines are read regardless of their file-id column (a system may write the clip id or anything else);
reference RTTM / UEM lines likewise (one item per file).  Missing hypothesis RTTM = error unless ``--missing-hyp empty``.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate

METRIC = {"name": "der_c0", "collar": 0.0, "skip_overlap": False, "mapping": "hungarian (pyannote.metrics)",
          "units": "percent"}


def read_rttm(path: str | Path, uri: str) -> Annotation:
    """Every ``SPEAKER`` line of ``path`` (any file column), zero / negative durations skipped."""
    ann = Annotation(uri=uri)
    track = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) < 8 or p[0] != "SPEAKER":
                continue
            start, dur = float(p[3]), float(p[4])
            if dur <= 0:
                continue
            ann[Segment(start, start + dur), track] = p[7]
            track += 1
    return ann


def read_uem(path: str | Path, uri: str) -> Timeline:
    tl = Timeline(uri=uri)
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if len(p) < 4 or p[0].startswith(";"):
                continue
            tl.add(Segment(float(p[2]), float(p[3])))
    tl = tl.support()
    if not tl:
        raise ValueError(f"{path}: empty UEM")
    return tl


def _pct(num: float, den: float) -> Optional[float]:
    return 100.0 * num / den if den > 0 else None


def score_item(uri: str, reference: Annotation, hypothesis: Annotation, uem: Timeline) -> dict[str, Any]:
    d = DiarizationErrorRate(collar=METRIC["collar"], skip_overlap=METRIC["skip_overlap"])(
        reference, hypothesis, uem=uem, detailed=True)
    comps = {"fa": float(d["false alarm"]), "miss": float(d["missed detection"]), "conf": float(d["confusion"]),
             "total": float(d["total"]), "correct": float(d["correct"])}
    err = comps["fa"] + comps["miss"] + comps["conf"]
    n_ref, n_hyp = len(reference.labels()), len(hypothesis.labels())
    return {"uri": uri, "der_c0": _pct(err, comps["total"]), "fa": _pct(comps["fa"], comps["total"]),
            "miss": _pct(comps["miss"], comps["total"]), "conf": _pct(comps["conf"], comps["total"]),
            "total": comps["total"], "n_ref": n_ref, "n_hyp": n_hyp, "count_err": n_hyp - n_ref,
            "count_abs_err": abs(n_hyp - n_ref), "uem_duration": float(uem.duration()), "components": comps}


def pool(rows: list[dict[str, Any]]) -> dict[str, Any]:
    acc = {k: sum(r["components"][k] for r in rows) for k in ("fa", "miss", "conf", "total")}
    err = acc["fa"] + acc["miss"] + acc["conf"]
    scored = [r for r in rows if r["der_c0"] is not None]
    n = len(rows)
    exact = sum(1 for r in rows if r["count_err"] == 0)
    return {"n_files": n, "der_c0": _pct(err, acc["total"]), "fa": _pct(acc["fa"], acc["total"]),
            "miss": _pct(acc["miss"], acc["total"]), "conf": _pct(acc["conf"], acc["total"]), "total": acc["total"],
            "error_s": err, "n_files_no_ref_speech": n - len(scored),
            "mean_der_c0": (sum(r["der_c0"] for r in scored) / len(scored)) if scored else None,
            "count": {"n": n, "exact_rate": 100.0 * exact / n if n else None, "n_exact": exact,
                      "mae": sum(r["count_abs_err"] for r in rows) / n if n else None,
                      "signed_bias": sum(r["count_err"] for r in rows) / n if n else None,
                      "over_rate": 100.0 * sum(1 for r in rows if r["count_err"] > 0) / n if n else None,
                      "under_rate": 100.0 * sum(1 for r in rows if r["count_err"] < 0) / n if n else None}}


def item_ids(clips: Optional[str | Path], ids: Optional[str | Path], hyp_dir: Path) -> list[str]:
    if clips:
        with open(clips, encoding="utf-8") as fh:
            return [json.loads(ln)["clip_id"] for ln in fh if ln.strip()]
    if ids:
        with open(ids, encoding="utf-8") as fh:
            return [ln.split("#", 1)[0].split()[0] for ln in fh if ln.split("#", 1)[0].strip()]
    return sorted(p.stem for p in hyp_dir.glob("*.rttm"))


def score_dir(hyp_dir: str | Path, ref_dir: str | Path, uem_dir: str | Path, ids: Iterable[str],
              missing_hyp: str = "error") -> tuple[list[dict[str, Any]], list[str]]:
    hyp_dir, ref_dir, uem_dir = Path(hyp_dir), Path(ref_dir), Path(uem_dir)
    rows, missing = [], []
    for uri in ids:
        ref_p, uem_p, hyp_p = ref_dir / f"{uri}.rttm", uem_dir / f"{uri}.uem", hyp_dir / f"{uri}.rttm"
        if not ref_p.is_file() or not uem_p.is_file():
            raise FileNotFoundError(f"reference RTTM / UEM missing for {uri}: {ref_p} / {uem_p}")
        if hyp_p.is_file():
            hyp = read_rttm(hyp_p, uri)
        elif missing_hyp == "empty":
            hyp = Annotation(uri=uri)
            missing.append(uri)
        else:
            raise FileNotFoundError(f"hypothesis RTTM missing: {hyp_p}")
        rows.append(score_item(uri, read_rttm(ref_p, uri), hyp, read_uem(uem_p, uri)))
    return rows, missing


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.eval.der", description=__doc__.split("\n\n")[0])
    ap.add_argument("--hyp", required=True, help="folder with <id>.rttm (e.g. <exp>/sdr or <exp>/rttm/<corpus>)")
    ap.add_argument("--ref-rttm", required=True)
    ap.add_argument("--uem", required=True)
    ap.add_argument("--corpus", required=True, help="key under per_dataset (harness der.json layout)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--clips", default=None, help="clip manifest: score exactly its clip ids, in order")
    src.add_argument("--ids", default=None, help="id list (one per line); default: every <hyp>/*.rttm")
    ap.add_argument("--missing-hyp", choices=["error", "empty"], default="error")
    ap.add_argument("--exp-name", default=None, help="recorded as 'exp' (default: parent folder name of --out)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    hyp_dir = Path(args.hyp)
    ids = item_ids(args.clips, args.ids, hyp_dir)
    if not ids:
        ap.error("no items to score")
    rows, missing = score_dir(hyp_dir, args.ref_rttm, args.uem, ids, args.missing_hyp)
    pooled = pool(rows)
    out = Path(args.out)
    result = {"exp": args.exp_name or out.resolve().parent.name, "scorer": "wpf.eval.der", "metric": METRIC,
              "hyp": str(hyp_dir.resolve()), "ref_rttm": str(Path(args.ref_rttm).resolve()),
              "uem": str(Path(args.uem).resolve()), "clips": str(Path(args.clips).resolve()) if args.clips else None,
              "datasets": [args.corpus], "missing_hyp": missing,
              "per_dataset": {args.corpus: {"pooled": pooled, "per_file": rows}},
              "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    c = pooled["count"]
    print(f"DER c0 {pooled['der_c0']:.2f} (fa {pooled['fa']:.2f} / miss {pooled['miss']:.2f} / conf {pooled['conf']:.2f}) "
          f"| {pooled['n_files']} items ({pooled['n_files_no_ref_speech']} without reference speech) "
          f"| exact count {c['exact_rate']:.2f} % ({c['n_exact']}/{c['n']}) | wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
