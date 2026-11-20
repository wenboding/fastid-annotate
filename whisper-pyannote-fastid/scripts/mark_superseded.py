"""Mark finished experiment folders as superseded (status + provenance) without touching any result file.

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/mark_superseded.py \\
        --suffix _clips --suffix _clips_diar --status superseded_by_clips_v2 \\
        --by "clip protocol v2 (utterance-aligned clips, data/_p10/clips_v2, folders _clips2)" \\
        [--note TEXT] [--experiments-root pyannote_work/experiments] [--dry-run]

Every folder ``<root>/<YYYYMMDD-HHMM>_p10_*<suffix>`` (exact suffix match: ``_clips`` never matches ``_clips2``) that has
a ``meta.json`` gets, through ``wpf.eval.experiment.update_meta``, ``status`` = the new value and a ``superseded`` block
``{previous_status, by, note, when}``.  ``scores.json`` / ``der.json`` / ``sdr/`` / logs are never touched, nothing is
deleted.  Folders whose status already starts with ``superseded`` are skipped (idempotent); folders without
``meta.json`` are listed.  A record of every folder is written to ``<root>/_<status>.json`` (appended per run).

Note for the run_grid / run_grid_d3 queues: ``run_grid.py`` ignores ``superseded*`` folders, so rebuild a grid's summary
(``--summary-only``) **before** marking its folders, and never re-launch a superseded grid (it would re-run every cell).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wpf.env import find_work_dir  # noqa: E402
from wpf.eval import experiment as ex  # noqa: E402

FOLDER_RE = re.compile(r"^\d{8}-\d{4}_p10_.+$")


def candidates(root: Path, suffixes: list[str]) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and FOLDER_RE.match(p.name)
                  and any(p.name.endswith(s) for s in suffixes))


def mark(root: Path, suffixes: list[str], status: str, by: str, note: str = "", dry_run: bool = False) -> dict[str, Any]:
    when = _dt.datetime.now().isoformat(timespec="seconds")
    out: dict[str, Any] = {"when": when, "status": status, "by": by, "note": note, "suffixes": suffixes, "dry_run": dry_run,
                           "marked": [], "already": [], "no_meta": []}
    for p in candidates(root, suffixes):
        if not (p / "meta.json").is_file():
            out["no_meta"].append(p.name)
            continue
        meta = ex.read_meta(p)
        prev = str(meta.get("status") or "")
        if prev.startswith("superseded"):
            out["already"].append({"folder": p.name, "status": prev})
            continue
        rec = {"folder": p.name, "previous_status": prev or None, "has_scores": (p / "scores.json").is_file(),
               "has_der": (p / "der.json").is_file()}
        if not dry_run:
            ex.update_meta(p, status=status, superseded={"previous_status": prev or None, "by": by, "note": note, "when": when})
            ex.log_line(p, f"status {prev or None!r} -> {status!r} ({by}); results untouched")
        out["marked"].append(rec)
    if not dry_run:
        log = root / f"_{status}.json"
        runs = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else []
        runs.append(out)
        ex.write_json(log, runs)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="mark_superseded.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suffix", action="append", required=True, help="folder-name suffix (repeatable), e.g. _clips")
    ap.add_argument("--status", required=True, help="new status, must start with 'superseded'")
    ap.add_argument("--by", required=True, help="what supersedes the folders (recorded)")
    ap.add_argument("--note", default="")
    ap.add_argument("--experiments-root", default=None, help="default pyannote_work/experiments")
    ap.add_argument("--dry-run", action="store_true", help="list what would be marked; change nothing")
    args = ap.parse_args(argv)
    if not args.status.startswith("superseded"):
        ap.error("--status must start with 'superseded' (run_grid.py skips exactly those folders)")
    work = find_work_dir()
    root = Path(args.experiments_root).resolve() if args.experiments_root else (work / "experiments" if work else None)
    if root is None or not root.is_dir():
        print(f"[mark_superseded] ERROR: experiments root not found ({root})", file=sys.stderr)
        return 2
    res = mark(root, list(args.suffix), args.status, args.by, args.note, args.dry_run)
    print(json.dumps({k: (len(v) if isinstance(v, list) and k in ("marked", "already", "no_meta") else v) for k, v in res.items()},
                     ensure_ascii=False))
    for r in res["marked"]:
        print(f"  {'would mark' if args.dry_run else 'marked'} {r['folder']} (was {r['previous_status']})")
    for name in res["no_meta"]:
        print(f"  no meta.json: {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
