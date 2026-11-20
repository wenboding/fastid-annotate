"""Resumable queue for the D1 whole-meeting benchmark grid (TASKS.md D1 + lead decisions of 2026-09-30).

One ``scripts/run_system.py`` call per cell ``(system, corpus, subset, mode, extra args)`` of ``scripts/grid_d1.json``,
in list order, skipping cells that already have a finished experiment folder. Safe to re-launch after an
interruption: nothing is ever deleted, finished cells are detected from the folders on disk, a failed cell is
retried until it has failed ``--max-attempts`` times (default 2) in total. Stdlib + ``wpf`` helpers only; run it
with the pinned venv from ``Sound_Process/`` (the driver dispatches cascades to ``venv_baselines`` itself)::

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/run_grid.py \\
        [--cells scripts/grid_d1.json] [--only KEY|SYSTEM|CORPUS-SUBSET ...] [--max-attempts 2] \\
        [--retry-failed] [--dry-run] [--summary-only] [--rescore]

Per cell:
  1. **skip** when ``<experiments>/*_p10_<system>_<corpus>-<subset>_<mode>`` (no ``_clips``) exists with ``scores.json``
     and a ``meta.json`` whose ``status`` is ``done`` (not ``superseded*`` / ``failed`` / ``running``) and whose
     ``merge_gap`` equals the cell's (``None`` = per-turn cascade);
  2. else **run** ``run_system.py --system … --corpus … --subset … --mode … [--merge-gap G] [args…]`` as a subprocess;
     its output is tee'd with time stamps into ``<experiments>/_grid_d1.log``; a non-zero exit (or a folder without
     ``scores.json``) is recorded in ``<experiments>/_grid_d1_status.json`` and the queue continues with the next cell
     (failed cells get a second round at the end of the launch);
  3. **post-process** every finished folder (idempotent): sdr count == list length == scored files, every ``sdr.json``
     schema-valid (``wpf.eval.schema``), sdr ``system`` == cell system, pooled reference tokens == the corpus constant
     (81 005 / 209 075 / 180 659), ``meta.merge_gap`` == cell, DER c0 + per-file table from ``der.json``; whisperX cells
     additionally get ``scores_segments.json`` (``wpf.eval.score --view segments``) and the number of words with speaker
     ``UNKNOWN``. Results go to ``meta.grid_checks`` (+ ``meta.unknown_words`` / ``meta.scores_segments``) via
     ``wpf.eval.experiment.update_meta`` and to the status file;
  4. **cross-check**: a cell whose pooled CER differs by more than 15 points from another finished cell with the same
     ASR engine (Paraformer: ``*-para``; faster-whisper / whisperX: everything else) on the same corpus is flagged
     (never auto-accepted: look at its log before quoting it).
At the end the summary table (system × corpus -> CER / cpCER / dCP / DER c0 / pooled ref tokens) is printed and written
with folder names, failures, flags and the per-file tables to ``<experiments>/_grid_d1_summary.md``.
Exit code 0 when every cell is done and unflagged, 1 otherwise. No timing numbers are read or reported (shared GPU).

Log / status / summary file names follow the cells file: ``grid_<x>.json`` -> ``_grid_<x>.log`` / ``_grid_<x>_status.json`` /
``_grid_<x>_summary.md`` (so ``grid_d1.json`` keeps the D1 names). D2 additions (all optional per cell; D1 cells use none):

* ``"clips": true`` -> ``run_system.py --clips <corpus>_<subset>`` (folder ``…_<mode>_clips``; clip DER by ``wpf.eval.der``;
  expected pooled clip reference tokens 80 701 / 207 663 / 179 921; AISHELL-4 has 6 clips without reference tokens, which
  the scorer excludes -> ``n_scored == n_list - 6``);
* ``"rttm_from": {"system": S, "clips": true}`` -> ``--rttm-dir <finished folder of that cell>/sdr`` and
  ``"rttm_from": "diarizen"`` -> ``--rttm-dir <finished diarizen cell of the same corpus/clips>/rttm/<corpus>``; a cell
  whose source is not finished yet waits (no attempt is used);
* ``"kind": "diarizen"`` -> ``wpf.baselines.diarizen_runner`` (venv_baselines; ``--uri-list`` = the clip list / corpus list,
  experiment layout) into ``<stamp>_p10_diarizen-v2_<corpus>-<subset>[_clips]_diar`` (an unfinished folder is resumed: the
  runner skips existing RTTMs), then ``wpf.eval.der`` -> ``der.json`` (done = ``der.json`` present);
* ``"kind": "command"`` (``"name"``, ``"argv"`` with ``{pinned}`` / ``{baselines}`` / ``{repo}`` placeholders, optional
  ``"background": true`` = start detached and continue, ``"wait_for": [names]`` = wait for those background commands
  first) -- used to trigger the D3 clip registration queue; output in ``<experiments>/_<grid>_<name>.log``;
* grid-level ``"title"``, ``"notes"``, ``"context_md"`` (markdown lines appended to the summary) and ``"crosscheck_with"``
  (other status files whose finished cells join the same-engine CER cross-check, e.g. D1 for whole-meeting addenda).

Clip protocol v2 (D2v2, utterance-aligned clips of ``wpf.eval.clips --align utterance``): grid-level ``"clips_version": 2``
(or per cell) -> ``run_system.py --clips <tag> --clips-version 2`` (data under ``data/_p10/clips_v2/``), folder suffix
``_clips2`` (diarizen: ``_clips2_diar``), cell key ``…|clips2``, summary column ``<corpus>-<subset> clips2``; the expected
pooled clip reference tokens / clips without reference tokens come from the grid keys ``"expected_clip_ref_tokens"`` /
``"expected_clip_no_ref"`` (``{"<corpus>-<subset>": n}``, frozen from the v2 manifests' ``.meta.json``).  v1 cells
(``clips_version`` 1, the default) keep their keys, folder names and checks.
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wpf.env import find_work_dir  # noqa: E402
from wpf.eval import experiment as ex  # noqa: E402
from wpf.eval.schema import MODES, SYSTEM_IDS, validate_sdr_file  # noqa: E402
from wpf.segasr import SYSTEM_ASR, default_pythons, subprocess_env  # noqa: E402

SOUND_PROCESS = REPO_ROOT.parents[1]
RUN_CWD = SOUND_PROCESS if (SOUND_PROCESS / "pyannote_work").is_dir() else REPO_ROOT
DEFAULT_CELLS = REPO_ROOT / "scripts" / "grid_d1.json"
LOG_NAME, STATUS_NAME, SUMMARY_NAME = "_grid_d1.log", "_grid_d1_status.json", "_grid_d1_summary.md"
#: pooled reference tokens per corpus-subset (B1 / B1b reports); every system must score exactly these
EXPECTED_REF_TOKENS = {"alimeeting-eval": 81005, "alimeeting-test": 209075, "aishell4-test": 180659}
#: clip protocol (B3 + clip refs): pooled clip reference tokens and clips without reference tokens (excluded by the scorer)
EXPECTED_CLIP_REF_TOKENS = {"alimeeting-eval": 80701, "alimeeting-test": 207663, "aishell4-test": 179921}
EXPECTED_CLIP_NO_REF = {"alimeeting-eval": 0, "alimeeting-test": 0, "aishell4-test": 6}
#: clip protocol version -> data folder under data/_p10/ and the label used in cell keys / folder suffixes / summary columns
CLIP_DIRS = {1: "clips", 2: "clips_v2"}
CLIP_LABELS = {1: "clips", 2: "clips2"}
DIARIZEN_SYSTEM = "diarizen-v2"
ENGINE = {s: ("paraformer" if SYSTEM_ASR.get(s) == "para" else "whisper") for s in SYSTEM_IDS}
CER_FLAG_POINTS = 15.0
UNKNOWN = "UNKNOWN"
EXP_PREFIX = "[run_system] experiment "


# ----------------------------------------------------------------------------------------- small helpers
def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def load_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path: Path, obj: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)
        fh.write("\n")
    os.replace(tmp, path)


class Log:
    """Time-stamped append-only log; ``echo`` also prints the line."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, msg: str, echo: bool = True) -> None:
        line = f"{now()} {msg}"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if echo:
            print(line, flush=True)


def _fmt(x: Any, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):+.2f}" if signed else f"{float(x):.2f}"


# ----------------------------------------------------------------------------------------- cells
def names_for(cells_path: Path) -> tuple[str, str, str]:
    """``(log, status, summary)`` file names for a cells file (``grid_d1.json`` -> the D1 names)."""
    stem = cells_path.stem
    return f"_{stem}.log", f"_{stem}_status.json", f"_{stem}_summary.md"


def clips_version(c: dict) -> int:
    """Clip protocol of a clip cell (1 = fixed 40-50 s, 2 = utterance-aligned); 1 for anything else."""
    return int(c.get("clips_version") or 1) if c.get("clips") else 1


def clip_label(c: dict) -> str:
    """``clips`` (v1) / ``clips2`` (v2) for clip cells, ``""`` otherwise."""
    return CLIP_LABELS[clips_version(c)] if c.get("clips") else ""


def clip_root(data_root: Path, c: dict) -> Path:
    return data_root / "_p10" / CLIP_DIRS[clips_version(c)]


def cell_key(c: dict) -> str:
    if c.get("kind") == "command":
        return f"command|{c['name']}"
    clip = f"|{clip_label(c)}" if c.get("clips") else ""
    if c.get("kind") == "diarizen":
        return f"{DIARIZEN_SYSTEM}|{c['corpus']}-{c['subset']}|diar" + clip
    return f"{c['system']}|{c['corpus']}-{c['subset']}|{c['mode']}" + clip


def corpus_tag(c: dict) -> str:
    """Corpus-subset (+ `` clips`` / `` clips2``): the unit of comparison (summary column, cross-check, expected tokens)."""
    if c.get("kind") == "command":
        return "-"
    return f"{c['corpus']}-{c['subset']}" + (f" {clip_label(c)}" if c.get("clips") else "")


def base_tag(c: dict) -> str:
    return f"{c['corpus']}-{c['subset']}"


def clip_tag(c: dict) -> str:
    """Clip manifest tag ``<corpus>_<subset>`` (data/_p10/clips/<tag>.clips.jsonl)."""
    return f"{c['corpus']}_{c['subset']}"


def folder_suffix(c: dict) -> str:
    clip = f"_{clip_label(c)}" if c.get("clips") else ""
    if c.get("kind") == "diarizen":
        return f"_p10_{DIARIZEN_SYSTEM}_{c['corpus']}-{c['subset']}" + clip + "_diar"
    return f"_p10_{c['system']}_{c['corpus']}-{c['subset']}_{c['mode']}" + clip


def _apply_clip_protocol(c: dict, grid: dict) -> None:
    """Clip cells: protocol version (cell > grid > 1) + frozen expectations of a non-default protocol from the grid."""
    if not c.get("clips"):
        return
    v = int(c.get("clips_version") or grid.get("clips_version") or 1)
    if v not in CLIP_DIRS:
        raise ValueError(f"clips_version {v!r} not in {sorted(CLIP_DIRS)}")
    if v == 1:
        c.pop("clips_version", None)  # v1 cells stay exactly as before (keys, records)
        return
    c["clips_version"] = v
    tag = base_tag(c)
    for gkey, ckey in (("expected_clip_ref_tokens", "expected_ref_tokens"), ("expected_clip_no_ref", "expected_no_ref")):
        if tag in (grid.get(gkey) or {}):
            c.setdefault(ckey, int(grid[gkey][tag]))


def load_cells(path: Path) -> list[dict]:
    obj = load_json(path)
    raw = obj["cells"] if isinstance(obj, dict) else obj
    grid = obj if isinstance(obj, dict) else {}
    cells: list[dict] = []
    for i, c in enumerate(raw):
        c = dict(c)
        kind = c.setdefault("kind", "system")
        if kind == "command":
            for k in ("name", "argv"):
                if k not in c:
                    raise ValueError(f"{path}: command cell {i} misses {k!r}")
            c.setdefault("background", False)
            c.setdefault("wait_for", [])
            c.setdefault("purpose", "")
            cells.append(c)
            continue
        if kind == "diarizen":
            c.setdefault("system", DIARIZEN_SYSTEM)
        elif kind != "system":
            raise ValueError(f"{path}: cell {i}: unknown kind {kind!r}")
        for k in ("system", "corpus", "subset"):
            if k not in c:
                raise ValueError(f"{path}: cell {i} misses {k!r}")
        c.setdefault("clips", False)
        c.setdefault("rttm_from", None)
        _apply_clip_protocol(c, grid)
        if kind == "diarizen":
            c.setdefault("purpose", "")
            c.setdefault("mode", "no-regist")
            c.setdefault("merge_gap", None)
            c.setdefault("args", [])
            c.setdefault("runner_args", [])
            cells.append(c)
            continue
        c.setdefault("mode", "no-regist")
        c.setdefault("merge_gap", None)
        c.setdefault("args", [])
        c.setdefault("runner_args", [])
        c.setdefault("purpose", "")
        if c["system"] not in SYSTEM_IDS:
            raise ValueError(f"{path}: cell {i}: unknown system {c['system']!r}")
        if c["mode"] not in MODES:
            raise ValueError(f"{path}: cell {i}: unknown mode {c['mode']!r}")
        if c["merge_gap"] is not None:
            if c["system"] not in SYSTEM_ASR:
                raise ValueError(f"{path}: cell {i}: merge_gap applies to cascades only")
            c["merge_gap"] = float(c["merge_gap"])
        cells.append(c)
    keys = [cell_key(c) for c in cells]
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate cells")
    return cells


def select_cells(cells: list[dict], only: Optional[list[str]]) -> list[dict]:
    if not only:
        return cells
    sel = set(only)
    def hit(c: dict) -> bool:
        if c.get("kind") == "command":
            return cell_key(c) in sel or c["name"] in sel
        return cell_key(c) in sel or c["system"] in sel or corpus_tag(c) in sel or base_tag(c) in sel
    return [c for c in cells if hit(c)]


# ----------------------------------------------------------------------------------------- folders on disk
def meta_merge_gap(meta: dict) -> Optional[float]:
    """``meta.merge_gap`` (driver >= D1), else ``config.merge_gap``, else a ``--merge-gap`` in the recorded extra args."""
    if meta.get("merge_gap") is not None:
        return float(meta["merge_gap"])
    cfg = meta.get("config") or {}
    if cfg.get("merge_gap") is not None:
        return float(cfg["merge_gap"])
    extra = list(cfg.get("runner_extra_args") or [])
    if "--merge-gap" in extra and extra.index("--merge-gap") + 1 < len(extra):
        return float(extra[extra.index("--merge-gap") + 1])
    return None


def merge_gap_matches(want: Optional[float], have: Optional[float]) -> bool:
    if want is None or have is None:
        return want is None and have is None
    return abs(float(want) - float(have)) < 1e-9


def candidate_folders(root: Path, cell: dict) -> list[Path]:
    suffix = folder_suffix(cell)
    return sorted((p for p in root.iterdir() if p.is_dir() and p.name.endswith(suffix)), reverse=True)


def diarizen_rttm_dir(exp: Path, cell: dict) -> Path:
    return exp / "rttm" / cell["corpus"]


def find_finished(root: Path, cell: dict, log: Optional[Log] = None) -> Optional[Path]:
    """Newest folder of the cell with ``scores.json`` + ``status: done`` + matching merge gap (None otherwise).
    Diarizen cells: newest folder with ``der.json`` (written only after a complete runner pass)."""
    if cell.get("kind") == "diarizen":
        for p in candidate_folders(root, cell):
            if (p / "der.json").is_file() and (p / "meta.json").is_file():
                return p
        return None
    for p in candidate_folders(root, cell):
        if not (p / "meta.json").is_file():
            continue
        try:
            meta = ex.read_meta(p)
        except (OSError, ValueError) as exc:
            if log:
                log(f"    ? {p.name}: unreadable meta.json ({exc}); ignored")
            continue
        status = str(meta.get("status") or "")
        if status.startswith("superseded"):
            continue
        if not (p / "scores.json").is_file():
            continue
        if status != "done":
            if log:
                log(f"    ? {p.name}: has scores.json but status {status!r}; ignored (not finished)")
            continue
        if not merge_gap_matches(cell.get("merge_gap"), meta_merge_gap(meta)):
            if log:
                log(f"    ? {p.name}: merge_gap {meta_merge_gap(meta)!r} != cell {cell.get('merge_gap')!r}; ignored")
            continue
        return p
    return None


def wait_for_free_stamp(root: Path, cell: dict, log: Log) -> None:
    """``new_experiment`` refuses an existing folder: never start a cell in a minute whose folder name already exists."""
    suffix = folder_suffix(cell)
    while (root / f"{_dt.datetime.now():%Y%m%d-%H%M}{suffix}").exists():
        log("    waiting for the next minute (a folder with this minute's stamp already exists)")
        time.sleep(5)


# ----------------------------------------------------------------------------------------- running a cell
def resolve_rttm_from(root: Path, cell: dict, cells: list[dict]) -> tuple[Optional[Path], str]:
    """``(--rttm-dir, description)`` for a cell with ``rttm_from`` (``(None, why)`` while the source is unfinished)."""
    src = cell.get("rttm_from")
    if not src:
        return None, ""
    if src == "diarizen":
        want = {"kind": "diarizen", "system": DIARIZEN_SYSTEM, "corpus": cell["corpus"], "subset": cell["subset"],
                "clips": cell.get("clips", False)}
    else:
        want = {"kind": "system", "mode": "no-regist", "merge_gap": None, "corpus": cell["corpus"],
                "subset": cell["subset"], "clips": bool(src.get("clips", cell.get("clips", False))), "system": src["system"]}
    if want["clips"] and clips_version(cell) != 1:
        want["clips_version"] = clips_version(cell)  # the source is a clip run of the same protocol
    exp = find_finished(root, want)
    if exp is None:
        return None, f"waiting for {cell_key(want)}"
    d = diarizen_rttm_dir(exp, want) if src == "diarizen" else exp / "sdr"
    if not d.is_dir() or not any(d.glob("*.rttm")):
        return None, f"source {exp.name} has no RTTMs under {d}"
    return d, f"{cell_key(want)} -> {exp.name}"


def driver_command(cell: dict, pythons: dict[str, Path], attempt: int, rttm_dir: Optional[Path] = None) -> list[str]:
    cmd = [str(pythons["pinned"]), str(REPO_ROOT / "scripts" / "run_system.py"), "--system", cell["system"],
           "--corpus", cell["corpus"], "--subset", cell["subset"], "--mode", cell["mode"]]
    if cell.get("clips"):
        cmd += ["--clips", clip_tag(cell)]
        if clips_version(cell) != 1:
            cmd += ["--clips-version", str(clips_version(cell))]
    if rttm_dir is not None:
        cmd += ["--rttm-dir", str(rttm_dir)]
    if cell.get("merge_gap") is not None:
        cmd += ["--merge-gap", repr(float(cell["merge_gap"]))]
    purpose = cell.get("purpose") or f"D1 grid {cell_key(cell)}"
    cmd += ["--purpose", f"{purpose} [run_grid attempt {attempt}]"]
    cmd += [str(a) for a in cell.get("args") or []]
    for a in cell.get("runner_args") or []:
        cmd += ["--runner-arg", str(a)]
    return cmd


def run_tee(cmd: list[str], log: Log, cwd: Path, env: dict[str, str]) -> tuple[int, Optional[Path], Optional[str]]:
    """Run ``cmd``; every output line goes to the grid log (not echoed). Returns (exit code, experiment dir, last line)."""
    log(f"    $ {' '.join(cmd)}", echo=False)
    try:
        proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
    except OSError as exc:
        log(f"    failed to start: {exc}")
        return 127, None, str(exc)
    exp_dir: Optional[Path] = None
    last: Optional[str] = None
    assert proc.stdout is not None
    for raw in proc.stdout:
        line = raw.rstrip("\r\n")
        if not line.strip():
            continue
        log(f"    | {line}", echo=False)
        if line.startswith(EXP_PREFIX):
            exp_dir = Path(line[len(EXP_PREFIX):].strip())
        last = line
    rc = proc.wait()
    log(f"    exit {rc}", echo=False)
    return rc, exp_dir, last


# ----------------------------------------------------------------------------------------- post-processing
def der_per_file(exp_dir: Path, corpus: str) -> dict[str, dict]:
    path = exp_dir / "der.json"
    if not path.is_file():
        return {}
    dj = load_json(path)
    rows = (((dj.get("per_dataset") or {}).get(corpus) or {}).get("per_file")) or []
    return {r["uri"]: {k: r.get(k) for k in ("der_c0", "fa", "miss", "conf", "n_ref", "n_hyp")} for r in rows}


def der_exact_rate(exp_dir: Path, corpus: str) -> Optional[float]:
    path = exp_dir / "der.json"
    if not path.is_file():
        return None
    pooled = (((load_json(path).get("per_dataset") or {}).get(corpus) or {}).get("pooled")) or {}
    return (pooled.get("count") or {}).get("exact_rate")


def postprocess_diarizen(cell: dict, exp_dir: Path, n_expected: Optional[int]) -> dict:
    """Checks + DER / exact count of a finished diarizen cell (no ASR, no scores.json)."""
    dj = load_json(exp_dir / "der.json")
    block = (dj.get("per_dataset") or {}).get(cell["corpus"]) or {}
    pooled, rows = block.get("pooled") or {}, block.get("per_file") or []
    n_rttm = len(list(diarizen_rttm_dir(exp_dir, cell).glob("*.rttm")))
    checks = {"when": now(), "n_list": n_expected, "n_rttm": n_rttm, "n_der_files": len(rows),
              "file_count_ok": n_expected is not None and n_rttm == n_expected == len(rows) == pooled.get("n_files"),
              "der_ok": pooled.get("der_c0") is not None}
    checks["failed_checks"] = [k for k in ("file_count_ok", "der_ok") if not checks[k]]
    checks["ok"] = not checks["failed_checks"]
    metrics = {"cer": None, "cpcer": None, "delta_cp": None, "der_c0": pooled.get("der_c0"), "der_fa": pooled.get("fa"),
               "der_miss": pooled.get("miss"), "der_conf": pooled.get("conf"),
               "exact_count_rate": (pooled.get("count") or {}).get("exact_rate"), "n_ref_tokens": None,
               "n_hyp_tokens": None, "n_files": pooled.get("n_files"), "view": "diarization", "unknown_words": None,
               "unknown_words_share": None, "segments_view": None}
    files = [{"uri": r["uri"], "cer": None, "cpcer": None, "delta_cp": None, "n_ref_tokens": None, "n_hyp_tokens": None,
              "n_ref_spk": r.get("n_ref"), "n_hyp_spk": r.get("n_hyp"), "der_c0": r.get("der_c0")} for r in rows]
    try:
        meta = load_json(exp_dir / "meta.json")
        meta["grid_checks"] = checks
        dump_json(exp_dir / "meta.json", meta)
    except (OSError, ValueError):
        pass
    return {"metrics": metrics, "checks": checks, "files": files}


def postprocess(cell: dict, exp_dir: Path, pythons: dict[str, Path], log: Log, rescore: bool = False) -> dict:
    """Sanity checks + metrics of a finished folder; writes ``meta.grid_checks`` (idempotent)."""
    meta = ex.read_meta(exp_dir)
    scores = load_json(exp_dir / "scores.json")
    pooled = scores["pooled"]
    sdr_files = sorted((exp_dir / "sdr").glob("*.sdr.json"))
    n_list = (meta.get("list") or {}).get("n_files")
    checks: dict[str, Any] = {"when": now(), "n_list": n_list, "n_sdr": len(sdr_files),
                              "n_scored": scores.get("n_scored"), "n_targets": scores.get("n_targets")}
    clips = bool(cell.get("clips"))
    no_ref = (scores.get("excluded_counts") or {}).get("no_ref_tokens", 0) or 0
    checks["clips"] = clips
    if clips:
        exp_no_ref = (EXPECTED_CLIP_NO_REF.get(base_tag(cell)) if clips_version(cell) == 1
                      else cell.get("expected_no_ref"))
        checks["n_no_ref_excluded"] = no_ref
        checks["no_ref_expected"] = exp_no_ref
        checks["file_count_ok"] = (bool(n_list) and len(sdr_files) == n_list == scores.get("n_targets")
                                   and scores.get("n_scored") == n_list - no_ref
                                   and (exp_no_ref is None or no_ref == exp_no_ref))
    else:
        checks["file_count_ok"] = bool(n_list) and len(sdr_files) == n_list == scores.get("n_scored")
    schema_errors: dict[str, list[str]] = {}
    for f in sdr_files:
        errs = validate_sdr_file(f)
        if errs:
            schema_errors[f.name] = errs[:5]
    checks["schema_ok"] = not schema_errors
    checks["schema_errors"] = schema_errors
    checks["sdr_systems"] = scores.get("systems")
    checks["system_id_ok"] = scores.get("systems") == [cell["system"]]
    if cell.get("clips") and clips_version(cell) != 1:
        expected = cell.get("expected_ref_tokens")
    else:
        expected = (EXPECTED_CLIP_REF_TOKENS if cell.get("clips") else EXPECTED_REF_TOKENS).get(base_tag(cell))
    checks["n_ref_tokens"] = pooled.get("n_ref_tokens")
    checks["ref_tokens_expected"] = expected
    checks["ref_tokens_ok"] = expected is None or pooled.get("n_ref_tokens") == expected
    checks["excluded_counts"] = scores.get("excluded_counts")
    checks["merge_gap"] = meta_merge_gap(meta)
    checks["merge_gap_ok"] = merge_gap_matches(cell.get("merge_gap"), checks["merge_gap"])
    der = meta.get("der") or {}
    per_file_der = der_per_file(exp_dir, cell["corpus"])
    checks["der_ok"] = der.get("der_c0") is not None and der.get("n_files") == n_list and len(per_file_der) == n_list
    checks["der_note"] = meta.get("der_note")

    unknown: Optional[dict[str, Any]] = None
    seg_summary: Optional[dict[str, Any]] = None
    if cell["system"].startswith("whisperx-"):
        unknown = {"total": 0, "n_words": 0, "per_file": {}}
        for f in sdr_files:
            obj = load_json(f)
            words = obj.get("words") or []
            n_unk = sum(1 for w in words if w.get("speaker") == UNKNOWN)
            unknown["per_file"][obj["uri"]] = {"unknown": n_unk, "n_words": len(words)}
            unknown["total"] += n_unk
            unknown["n_words"] += len(words)
        seg_path = exp_dir / "scores_segments.json"
        if rescore or not seg_path.is_file():
            cmd = [str(pythons["pinned"]), "-m", "wpf.eval.score", "--exp", str(exp_dir), "--refs", str(meta.get("refs")),
                   "--view", "segments", "--out", str(seg_path)]
            if clips and (meta.get("clip_manifest") or {}).get("path"):
                cmd[-2:-2] = ["--clips", str(meta["clip_manifest"]["path"])]
            rc, _, last = run_tee(cmd, log, RUN_CWD, subprocess_env("pinned"))
            ex.log_line(exp_dir, f"run_grid: segments view -> scores_segments.json (exit {rc}): {last}")
        if seg_path.is_file():
            sj = load_json(seg_path)
            sp = sj["pooled"]
            seg_summary = {k: sp.get(k) for k in ("cer", "cpcer", "delta_cp", "n_ref_tokens", "n_hyp_tokens")}
            seg_summary.update({"view": "segments", "n_scored": sj.get("n_scored"), "file": seg_path.name})
        checks["segments_view_ok"] = seg_summary is not None and seg_summary.get("n_scored") == (n_list - no_ref if clips else n_list)

    files_tbl: list[dict[str, Any]] = []
    for uri, f in (scores.get("files") or {}).items():
        row = {"uri": uri, "cer": f.get("cer"), "cpcer": f.get("cpcer"), "delta_cp": f.get("delta_cp"),
               "n_ref_tokens": f.get("n_ref_tokens"), "n_hyp_tokens": f.get("n_hyp_tokens"),
               "n_ref_spk": len(f.get("ref_speakers") or []), "n_hyp_spk": len(f.get("hyp_speakers") or []),
               "der_c0": (per_file_der.get(uri) or {}).get("der_c0")}
        if unknown is not None:
            row["unknown_words"] = (unknown["per_file"].get(uri) or {}).get("unknown")
        files_tbl.append(row)

    required = ["file_count_ok", "schema_ok", "system_id_ok", "ref_tokens_ok", "merge_gap_ok", "der_ok"]
    if "segments_view_ok" in checks:
        required.append("segments_view_ok")
    checks["failed_checks"] = [k for k in required if not checks.get(k)]
    checks["ok"] = not checks["failed_checks"]
    metrics = {"cer": pooled.get("cer"), "cpcer": pooled.get("cpcer"), "delta_cp": pooled.get("delta_cp"),
               "der_c0": der.get("der_c0"), "der_fa": der.get("fa"), "der_miss": der.get("miss"), "der_conf": der.get("conf"),
               "exact_count_rate": der.get("exact_count_rate", der_exact_rate(exp_dir, cell["corpus"])),
               "n_ref_tokens": pooled.get("n_ref_tokens"), "n_hyp_tokens": pooled.get("n_hyp_tokens"),
               "n_files": pooled.get("n_files"), "view": scores.get("view"),
               "unknown_words": unknown["total"] if unknown else None,
               "unknown_words_share": (unknown["total"] / unknown["n_words"] if unknown and unknown["n_words"] else None),
               "segments_view": seg_summary}
    fields: dict[str, Any] = {"grid_checks": checks}
    if unknown is not None:
        fields["unknown_words"] = unknown
    if seg_summary is not None:
        fields["scores_segments"] = seg_summary
    ex.update_meta(exp_dir, **fields)
    ex.log_line(exp_dir, f"run_grid checks: {'OK' if checks['ok'] else 'FLAGGED ' + ','.join(checks['failed_checks'])}"
                         f" (files {len(sdr_files)}/{n_list}, ref tokens {pooled.get('n_ref_tokens')}, DER {_fmt(der.get('der_c0'))})")
    return {"metrics": metrics, "checks": checks, "files": files_tbl}


def cer_crosscheck(records: list[dict], extra: Optional[list[dict]] = None) -> dict[str, list[str]]:
    """Cells whose pooled CER is > 15 points from another finished same-engine cell on the same corpus."""
    flags: dict[str, list[str]] = {}
    done = [r for r in records if r.get("state") == "done" and r.get("metrics") and r["metrics"].get("cer") is not None
            and r["cell"].get("kind", "system") == "system"]
    pool = done + [r for r in (extra or []) if r.get("state") == "done" and r.get("metrics")
                   and r["metrics"].get("cer") is not None and r["cell"].get("kind", "system") == "system"]
    for r in done:
        for o in pool:
            if (o is r or o.get("key") == r.get("key") or ENGINE[o["cell"]["system"]] != ENGINE[r["cell"]["system"]]
                    or corpus_tag(o["cell"]) != corpus_tag(r["cell"])):
                continue
            d = r["metrics"]["cer"] - o["metrics"]["cer"]
            if abs(d) > CER_FLAG_POINTS:
                flags.setdefault(r["key"], []).append(
                    f"CER {r['metrics']['cer']:.2f} vs {o['cell']['system']} {o['metrics']['cer']:.2f} ({d:+.1f} points)")
    return flags


# ----------------------------------------------------------------------------------------- summary
def matrix_lines(cells: list[dict], recs: dict[str, dict], markdown: bool) -> list[str]:
    cells = [c for c in cells if c.get("kind") != "command"]
    systems = list(dict.fromkeys(c["system"] for c in cells))
    tags = list(dict.fromkeys(corpus_tag(c) for c in cells))
    by_key = {cell_key(c): c for c in cells}

    def cell_text(system: str, tag: str) -> str:
        key = next((k for k, c in by_key.items() if c["system"] == system and corpus_tag(c) == tag), None)
        if key is None:
            return "—" if markdown else "-"
        r = recs.get(key) or {}
        m = r.get("metrics")
        if r.get("state") == "done" and m and m.get("view") == "diarization":
            txt = f"DER {_fmt(m['der_c0'])} / exact {_fmt(m.get('exact_count_rate'))} %"
            if not (r.get("checks") or {}).get("ok", True):
                txt += " [FLAG]"
            return txt
        if r.get("state") == "done" and m:
            txt = (f"CER {_fmt(m['cer'])} / cpCER {_fmt(m['cpcer'])} / dCP {_fmt(m['delta_cp'], signed=True)} / "
                   f"DER {_fmt(m['der_c0'])} / ref {m['n_ref_tokens']}")
            if m.get("exact_count_rate") is not None and by_key[key].get("clips"):
                txt += f" / exact {_fmt(m['exact_count_rate'])} %"
            if r.get("flags") or not (r.get("checks") or {}).get("ok", True):
                txt += " [FLAG]"
            return txt
        return {"failed": f"FAILED ({r.get('attempts', 0)} attempts)", "gave_up": f"FAILED x{r.get('attempts', 0)} (gave up)",
                "running": "running", "interrupted": "interrupted", "waiting": "waiting (source)"}.get(r.get("state"), "pending")

    if markdown:
        lines = ["| system | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
        for s in systems:
            label = s + (" (merge-gap 1.0)" if any(by_key[k].get("merge_gap") for k in by_key if by_key[k]["system"] == s) else "")
            lines.append(f"| {label} | " + " | ".join(cell_text(s, t) for t in tags) + " |")
        return lines
    width = max(len(s) for s in systems) + 2
    lines = [f"{'system':<{width}}" + "".join(f"{t:<64}" for t in tags)]
    for s in systems:
        lines.append(f"{s:<{width}}" + "".join(f"{cell_text(s, t):<64}" for t in tags))
    return lines


def write_summary(path: Path, cells: list[dict], recs: dict[str, dict], flags: dict[str, list[str]], root: Path,
                  cells_path: Path, grid: Optional[dict] = None) -> None:
    grid = grid or {}
    if grid.get("title"):
        return write_summary_generic(path, cells, recs, flags, root, cells_path, grid)
    L: list[str] = [f"# D1 whole-meeting grid — summary ({now()})", "",
                    f"Generated by `scripts/run_grid.py` from `{cells_path.name}` ({len(cells)} cells); experiments root `{root}`. "
                    "Whole meetings, mode `no-regist`; cascades use `--merge-gap 1.0`; words view for ours-wordassign* and whisperX "
                    "(whisperX segments view in `scores_segments.json`), segments view for the cascades. DER = harness scorer, collar 0, "
                    "overlap scored, from the system RTTM. **No timing numbers** (shared GPU; speed protocol = C7).", "",
                    "## Summary table (pooled CER / cpCER / dCP / DER c0 / reference tokens)", ""]
    L += matrix_lines(cells, recs, markdown=True)
    L += ["", "## Cells", "",
          "| cell | state | folder | view | CER | cpCER | dCP | DER c0 | ref tok | hyp tok | files | UNKNOWN words | segments-view CER / cpCER / dCP | checks |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        r = recs.get(cell_key(c)) or {}
        m = r.get("metrics") or {}
        ch = r.get("checks") or {}
        seg = m.get("segments_view") or {}
        seg_txt = (f"{_fmt(seg.get('cer'))} / {_fmt(seg.get('cpcer'))} / {_fmt(seg.get('delta_cp'), signed=True)}" if seg else "")
        unk = "" if m.get("unknown_words") is None else f"{m['unknown_words']} ({100 * (m.get('unknown_words_share') or 0):.2f} %)"
        checks_txt = ("OK" if ch.get("ok") else ("FAILED: " + ", ".join(ch.get("failed_checks") or []))) if ch else ""
        if flags.get(cell_key(c)):
            checks_txt += (" ; " if checks_txt else "") + "CER-flag: " + " ; ".join(flags[cell_key(c)])
        L.append(f"| {cell_key(c)} | {r.get('state', 'pending')} | `{r.get('exp') or ''}` | {m.get('view') or ''} | {_fmt(m.get('cer'))} | "
                 f"{_fmt(m.get('cpcer'))} | {_fmt(m.get('delta_cp'), signed=True)} | {_fmt(m.get('der_c0'))} | {m.get('n_ref_tokens') or ''} | "
                 f"{m.get('n_hyp_tokens') or ''} | {m.get('n_files') or ''} | {unk} | {seg_txt} | {checks_txt} |")
    fails = [(k, r) for k, r in recs.items() if r.get("failures")]
    L += ["", "## Failures", ""]
    if not fails:
        L.append("none")
    for k, r in fails:
        for f in r["failures"]:
            L.append(f"- `{k}` {f.get('when')}: exit {f.get('exit_code')}, folder `{f.get('exp')}`, last line: {f.get('last_line')}")
        if r.get("state") in ("failed", "gave_up"):
            L.append(f"  -> state {r['state']} after {r.get('attempts')} attempt(s)")
    L += ["", "## Flags (look at the cell log before quoting)", ""]
    any_flag = False
    for c in cells:
        r = recs.get(cell_key(c)) or {}
        ch = r.get("checks") or {}
        if ch and not ch.get("ok"):
            any_flag = True
            L.append(f"- `{cell_key(c)}`: failed checks {ch.get('failed_checks')} (schema errors: {len(ch.get('schema_errors') or {})}, "
                     f"files {ch.get('n_sdr')}/{ch.get('n_list')}, ref tokens {ch.get('n_ref_tokens')} vs {ch.get('ref_tokens_expected')}, "
                     f"der_note {ch.get('der_note')})")
        for msg in flags.get(cell_key(c), []):
            any_flag = True
            L.append(f"- `{cell_key(c)}`: {msg}")
    if not any_flag:
        L.append("none")
    L += ["", "## Per-file tables", ""]
    for c in cells:
        r = recs.get(cell_key(c)) or {}
        if not r.get("files"):
            continue
        has_unk = any("unknown_words" in row for row in r["files"])
        L += [f"### {cell_key(c)} — `{r.get('exp')}`", "",
              "| uri | CER | cpCER | dCP | DER c0 | ref tok | hyp tok | ref spk | hyp spk |" + (" UNKNOWN words |" if has_unk else ""),
              "|---|---|---|---|---|---|---|---|---|" + ("---|" if has_unk else "")]
        for row in r["files"]:
            L.append(f"| {row['uri']} | {_fmt(row['cer'])} | {_fmt(row['cpcer'])} | {_fmt(row['delta_cp'], signed=True)} | "
                     f"{_fmt(row['der_c0'])} | {row['n_ref_tokens']} | {row['n_hyp_tokens']} | {row['n_ref_spk']} | {row['n_hyp_spk']} |"
                     + (f" {row.get('unknown_words')} |" if has_unk else ""))
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


def write_summary_generic(path: Path, cells: list[dict], recs: dict[str, dict], flags: dict[str, list[str]], root: Path,
                          cells_path: Path, grid: dict) -> None:
    """Summary for grids that declare a ``title`` (D2+): matrix with exact-count rates, cells incl. diarizen/command cells,
    failures, flags, the grid's ``context_md`` block and per-file tables."""
    L: list[str] = [f"# {grid['title']} ({now()})", "",
                    f"Generated by `scripts/run_grid.py` from `{cells_path.name}` ({len(cells)} cells); experiments root `{root}`.", ""]
    L += [str(x) for x in (grid.get("notes") or [])]
    L += ["", "## Summary table (pooled CER / cpCER / dCP / DER c0 / reference tokens / exact speaker count)", ""]
    L += matrix_lines(cells, recs, markdown=True)
    L += ["", "## Cells", "",
          "| cell | state | folder | view | CER | cpCER | dCP | DER c0 | exact count % | ref tok | hyp tok | files | scored | "
          "UNKNOWN words | segments-view CER / cpCER / dCP | checks |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cells:
        r = recs.get(cell_key(c)) or {}
        if c.get("kind") == "command":
            L.append(f"| {cell_key(c)} | {r.get('state', 'pending')} | `{r.get('log') or ''}` | command | | | | | | | | | | | | "
                     f"exit {r.get('exit_code')} {('pid ' + str(r.get('pid'))) if r.get('pid') else ''} |")
            continue
        m = r.get("metrics") or {}
        ch = r.get("checks") or {}
        seg = m.get("segments_view") or {}
        seg_txt = (f"{_fmt(seg.get('cer'))} / {_fmt(seg.get('cpcer'))} / {_fmt(seg.get('delta_cp'), signed=True)}" if seg else "")
        unk = "" if m.get("unknown_words") is None else f"{m['unknown_words']} ({100 * (m.get('unknown_words_share') or 0):.2f} %)"
        checks_txt = ("OK" if ch.get("ok") else ("FAILED: " + ", ".join(ch.get("failed_checks") or []))) if ch else (r.get("detail") or "")
        if flags.get(cell_key(c)):
            checks_txt += (" ; " if checks_txt else "") + "CER-flag: " + " ; ".join(flags[cell_key(c)])
        scored = ch.get("n_scored") if ch.get("n_scored") is not None else ""
        if ch.get("n_no_ref_excluded"):
            scored = f"{scored} ({ch['n_no_ref_excluded']} no-ref excluded)"
        L.append(f"| {cell_key(c)} | {r.get('state', 'pending')} | `{r.get('exp') or ''}` | {m.get('view') or ''} | {_fmt(m.get('cer'))} | "
                 f"{_fmt(m.get('cpcer'))} | {_fmt(m.get('delta_cp'), signed=True)} | {_fmt(m.get('der_c0'))} | "
                 f"{_fmt(m.get('exact_count_rate'))} | {m.get('n_ref_tokens') or ''} | {m.get('n_hyp_tokens') or ''} | "
                 f"{m.get('n_files') or ''} | {scored} | {unk} | {seg_txt} | {checks_txt} |")
    fails = [(k, r) for k, r in recs.items() if r.get("failures") and k in {cell_key(c) for c in cells}]
    L += ["", "## Failures", ""]
    if not fails:
        L.append("none")
    for k, r in fails:
        for f in r["failures"]:
            L.append(f"- `{k}` {f.get('when')}: exit {f.get('exit_code')}, folder `{f.get('exp')}`, last line: {f.get('last_line')}")
        if r.get("state") in ("failed", "gave_up"):
            L.append(f"  -> state {r['state']} after {r.get('attempts')} attempt(s)")
    L += ["", "## Flags (look at the cell log before quoting)", ""]
    any_flag = False
    for c in cells:
        r = recs.get(cell_key(c)) or {}
        ch = r.get("checks") or {}
        if ch and not ch.get("ok"):
            any_flag = True
            L.append(f"- `{cell_key(c)}`: failed checks {ch.get('failed_checks')} (files {ch.get('n_sdr', ch.get('n_rttm'))}/"
                     f"{ch.get('n_list')}, ref tokens {ch.get('n_ref_tokens')} vs {ch.get('ref_tokens_expected')}, "
                     f"der_note {ch.get('der_note')})")
        for msg in flags.get(cell_key(c), []):
            any_flag = True
            L.append(f"- `{cell_key(c)}`: {msg}")
    if not any_flag:
        L.append("none")
    if grid.get("context_md"):
        L += [""] + [str(x) for x in grid["context_md"]]
    L += ["", "## Per-file tables", "", "Clip cells: per-clip rows are in each folder's `scores.json` / `der.json` "
          "(tables omitted here: 335-1010 rows per cell).", ""]
    for c in cells:
        r = recs.get(cell_key(c)) or {}
        if not r.get("files") or c.get("clips") or c.get("kind") != "system":
            continue
        L += [f"### {cell_key(c)} — `{r.get('exp')}`", "",
              "| uri | CER | cpCER | dCP | DER c0 | ref tok | hyp tok | ref spk | hyp spk |", "|---|---|---|---|---|---|---|---|---|"]
        for row in r["files"]:
            L.append(f"| {row['uri']} | {_fmt(row['cer'])} | {_fmt(row['cpcer'])} | {_fmt(row['delta_cp'], signed=True)} | "
                     f"{_fmt(row['der_c0'])} | {row['n_ref_tokens']} | {row['n_hyp_tokens']} | {row['n_ref_spk']} | {row['n_hyp_spk']} |")
        L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")


# ----------------------------------------------------------------------------------------- diarizen / command cells
def n_items(cell: dict, data_root: Path) -> int:
    lst = (clip_root(data_root, cell) / "lists" / f"{clip_tag(cell)}.lst" if cell.get("clips")
           else data_root / cell["corpus"] / "lists" / f"{cell['subset']}.lst")
    return len([ln for ln in lst.read_text(encoding="utf-8").splitlines() if ln.split("#", 1)[0].strip()])


def run_diarizen_cell(cell: dict, root: Path, data_root: Path, pythons: dict[str, Path], log: Log, attempt: int
                      ) -> tuple[int, Optional[Path], Optional[str]]:
    """DiariZen v2 on the clip (or meeting) wavs into a harness-layout folder, then ``wpf.eval.der`` -> ``der.json``.
    Resumes the newest unfinished folder of the cell (the runner skips RTTMs that already exist)."""
    unfinished = [p for p in candidate_folders(root, cell) if not (p / "der.json").is_file()]
    if unfinished:
        exp = unfinished[0]
        log(f"    resuming unfinished folder {exp.name}")
    else:
        wait_for_free_stamp(root, cell, log)
        exp = root / f"{_dt.datetime.now():%Y%m%d-%H%M}{folder_suffix(cell)}"
    clips = bool(cell.get("clips"))
    base = clip_root(data_root, cell)
    uri_list = base / "lists" / f"{clip_tag(cell)}.lst" if clips else data_root / cell["corpus"] / "lists" / f"{cell['subset']}.lst"
    wav_dir = base / "wav" / clip_tag(cell) if clips else data_root / cell["corpus"] / "wav" / cell["subset"]
    purpose = (cell.get("purpose") or f"grid {cell_key(cell)}") + f" [run_grid attempt {attempt}]"
    cmd = [str(pythons["baselines"]), "-m", "wpf.baselines.diarizen_runner", "--uri-list", str(uri_list), "--wav-dir", str(wav_dir),
           "--dataset", cell["corpus"], "--subset", cell["subset"], "--out", str(exp), "--purpose", purpose] + \
          [str(a) for a in cell.get("runner_args") or []]
    print(f"{EXP_PREFIX}{exp}", flush=True)
    rc, _, last = run_tee(cmd, log, RUN_CWD, subprocess_env("baselines"))
    if rc != 0:
        return rc, exp, last
    if clips:
        ref, uem = base / "rttm" / clip_tag(cell), base / "uem" / clip_tag(cell)
        sel = ["--clips", str(base / f"{clip_tag(cell)}.clips.jsonl")]
    else:
        ref, uem = data_root / cell["corpus"] / "rttm" / cell["subset"], data_root / cell["corpus"] / "uem" / cell["subset"]
        sel = ["--ids", str(uri_list)]
    der_cmd = [str(pythons["pinned"]), "-m", "wpf.eval.der", "--hyp", str(diarizen_rttm_dir(exp, cell)), "--ref-rttm", str(ref),
               "--uem", str(uem), *sel, "--corpus", cell["corpus"], "--out", str(exp / "der.json.tmp")]
    rc, _, last = run_tee(der_cmd, log, RUN_CWD, subprocess_env("pinned"))
    if rc == 0 and (exp / "der.json.tmp").is_file():
        os.replace(exp / "der.json.tmp", exp / "der.json")
    return rc, exp, last


def _pid_alive(pid: Optional[int]) -> bool:
    """True while process ``pid`` runs (Windows: OpenProcess + GetExitCodeProcess; never signals the process)."""
    if not pid:
        return False
    if os.name != "nt":
        try:
            os.kill(int(pid), 0)
            return True
        except OSError:
            return False
    k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    h = k32.OpenProcess(0x1000, False, int(pid))  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        code = ctypes.c_ulong()
        ok = k32.GetExitCodeProcess(h, ctypes.byref(code))
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    finally:
        k32.CloseHandle(h)


def run_command_cell(cell: dict, rec: dict, recs: dict[str, dict], root: Path, pythons: dict[str, Path], log: Log,
                     log_prefix: str, save: Any) -> None:
    for name in cell.get("wait_for") or []:
        other = recs.get(f"command|{name}") or {}
        while _pid_alive(other.get("pid")) and other.get("state") == "started":
            log(f"    waiting for background command {name} (pid {other.get('pid')})")
            time.sleep(60)
    subs = {"{pinned}": str(pythons["pinned"]), "{baselines}": str(pythons["baselines"]), "{repo}": str(REPO_ROOT)}
    argv = [subs.get(a, a) for a in cell["argv"]]
    out_log = root / f"{log_prefix}_{cell['name']}.log"
    rec["log"] = out_log.name
    log(f"--- {cell_key(cell)}: {'background ' if cell.get('background') else ''}$ {' '.join(argv)} > {out_log.name}")
    fh = open(out_log, "a", encoding="utf-8")
    fh.write(f"\n===== {now()} {' '.join(argv)}\n")
    fh.flush()
    flags = 0
    if os.name == "nt" and cell.get("background"):
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | 0x08000000  # CREATE_NO_WINDOW
    proc = subprocess.Popen(argv, cwd=str(RUN_CWD), env=subprocess_env("pinned"), stdout=fh, stderr=subprocess.STDOUT,
                            creationflags=flags)
    rec["pid"] = proc.pid
    rec["last_start"] = now()
    if cell.get("background"):
        rec["state"] = "started"
        rec["exit_code"] = None
        save()
        fh.close()
        log(f"    started pid {proc.pid}")
        return
    rec["state"] = "running"
    save()
    rc = proc.wait()
    fh.close()
    rec["exit_code"] = rc
    rec["finished"] = now()
    rec["state"] = "done"  # a command ran once; its own exit code is reported, never retried
    log(f"+++ {cell_key(cell)}: exit {rc} (see {out_log.name})")
    save()


# ----------------------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_grid.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", default=str(DEFAULT_CELLS), help="cell list json (default scripts/grid_d1.json)")
    ap.add_argument("--experiments-root", default=None, help="default pyannote_work/experiments")
    ap.add_argument("--only", nargs="*", default=None, help="restrict to these cell keys / system ids / corpus-subset tags")
    ap.add_argument("--max-attempts", type=int, default=2, help="total attempts per cell across launches (default 2)")
    ap.add_argument("--retry-failed", action="store_true", help="reset the attempt counter of failed cells first")
    ap.add_argument("--dry-run", action="store_true", help="print the plan (skip / run) and exit")
    ap.add_argument("--summary-only", action="store_true", help="no runs: post-process finished folders and write the summary")
    ap.add_argument("--rescore", action="store_true", help="recompute scores_segments.json of the whisperX cells")
    ap.add_argument("--python-pinned", default=None)
    ap.add_argument("--python-baselines", default=None)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    work = find_work_dir()
    root = Path(args.experiments_root).resolve() if args.experiments_root else (work / "experiments" if work else None)
    if root is None or not root.is_dir():
        print(f"[run_grid] ERROR: experiments root not found ({root}); pass --experiments-root", file=sys.stderr)
        return 2
    cells_path = Path(args.cells).resolve()
    grid_obj = load_json(cells_path)
    grid = grid_obj if isinstance(grid_obj, dict) else {}
    all_cells = load_cells(cells_path)
    cells = select_cells(all_cells, args.only)
    log_name, status_name, summary_name = names_for(cells_path)
    data_root = (work / "data") if work else None
    if not cells:
        print("[run_grid] ERROR: no cells selected", file=sys.stderr)
        return 2
    pythons = default_pythons()
    if args.python_pinned:
        pythons["pinned"] = Path(args.python_pinned)
    if args.python_baselines:
        pythons["baselines"] = Path(args.python_baselines)
        os.environ["WPF_PYTHON_BASELINES"] = str(pythons["baselines"])  # the driver reads it
    for label, py in pythons.items():
        if not Path(py).is_file():
            print(f"[run_grid] ERROR: {label} interpreter not found: {py}", file=sys.stderr)
            return 2
    log = Log(root / log_name)
    status_path = root / status_name
    status: dict[str, Any] = load_json(status_path) if status_path.is_file() else {"cells": {}, "launches": []}
    recs: dict[str, dict] = status.setdefault("cells", {})
    status.setdefault("launches", []).append({"started": now(), "argv": sys.argv, "n_cells": len(cells), "pid": os.getpid(),
                                              "cwd": str(RUN_CWD), "cells_file": str(cells_path)})
    status["updated"] = now()

    def save() -> None:
        status["updated"] = now()
        dump_json(status_path, status)

    mode = "dry-run" if args.dry_run else "summary-only" if args.summary_only else "run"
    log(f"=== run_grid launch ({mode}): {len(cells)} cells from {cells_path.name}, root {root}, max attempts {args.max_attempts}, "
        f"pinned {pythons['pinned']}, baselines {pythons['baselines']} ===")

    # resolve the state of every cell from the folders on disk
    for c in cells:
        key = cell_key(c)
        r = recs.setdefault(key, {"key": key, "cell": c, "attempts": 0, "failures": [], "state": "pending"})
        r["cell"] = c
        if c.get("kind") == "command":
            if r.get("state") == "running":
                r["state"] = "pending"  # the launch died while waiting for it: run it again
            if r.get("state") == "started" and not _pid_alive(r.get("pid")):
                r["state"] = "done"
            log(f"  {key}: {r['state']}" + (f" (pid {r.get('pid')})" if r.get("pid") else ""))
            continue
        if r.get("state") == "running":  # a previous launch died mid-cell: the attempt does not count
            r["state"] = "interrupted"
            r["attempts"] = max(0, int(r.get("attempts", 0)) - 1)
            r["failures"].append({"when": now(), "exit_code": None, "exp": r.get("exp_running"), "last_line": "interrupted (launch died)"})
        if args.retry_failed and r.get("state") in ("failed", "gave_up"):
            r["attempts"] = 0
            r["state"] = "pending"
        exp = find_finished(root, c, log)
        if exp is not None:
            r["exp"] = exp.name
            r["state"] = "done"
        else:
            r["exp"] = None
            if r.get("state") in ("done", "waiting"):
                r["state"] = "pending"
            if r["state"] not in ("failed", "gave_up", "interrupted"):
                r["state"] = "pending"
            if r["attempts"] >= args.max_attempts:
                r["state"] = "gave_up"
        log(f"  {key}: {r['state']}" + (f" ({r['exp']})" if r.get("exp") else "") +
            (f", attempts {r['attempts']}" if r["attempts"] else ""))
    save()
    if args.dry_run:
        pending = [cell_key(c) for c in cells if recs[cell_key(c)]["state"] not in ("done", "gave_up", "started")]
        log(f"dry-run: {len(cells) - len(pending)} finished, {len(pending)} to run: {pending}")
        for c in cells:
            if recs[cell_key(c)]["state"] in ("done", "gave_up", "started"):
                continue
            if c.get("kind") == "command":
                log("    $ [command] " + " ".join(c["argv"]) + (" (background)" if c.get("background") else ""))
            elif c.get("kind") == "diarizen":
                log(f"    $ [diarizen] {cell_key(c)} -> <stamp>{folder_suffix(c)}")
            else:
                rd, why = resolve_rttm_from(root, c, all_cells)
                if c.get("rttm_from") and rd is None:
                    log(f"    $ (after source) {cell_key(c)}: {why}")
                    continue
                log("    $ " + " ".join(driver_command(c, pythons, recs[cell_key(c)]["attempts"] + 1, rd)))
        return 0

    if not args.summary_only:
        for round_no in range(1, args.max_attempts + 1):
            for c in cells:
                key = cell_key(c)
                r = recs[key]
                if c.get("kind") == "command":
                    if round_no == 1 and r.get("state") == "pending":
                        run_command_cell(c, r, recs, root, pythons, log, log_name[: -len(".log")], save)
                    continue
                if r["state"] == "done" or r["attempts"] >= round_no:
                    continue
                if r["attempts"] >= args.max_attempts:
                    r["state"] = "gave_up"
                    continue
                rttm_dir, why = resolve_rttm_from(root, c, all_cells)
                if c.get("rttm_from") and rttm_dir is None:
                    r["state"] = "waiting"
                    r["detail"] = why
                    log(f"... {key}: {why}; skipped this round")
                    save()
                    continue
                r.pop("detail", None)
                if c.get("kind") != "diarizen":
                    wait_for_free_stamp(root, c, log)
                r["attempts"] += 1
                r["state"] = "running"
                r["last_start"] = now()
                if rttm_dir is not None:
                    r["rttm_source"] = why
                save()
                log(f"--- {key}: attempt {r['attempts']}/{args.max_attempts} (round {round_no})"
                    + (f" rttm-dir {rttm_dir} ({why})" if rttm_dir is not None else ""))
                try:
                    if c.get("kind") == "diarizen":
                        rc, exp_dir, last = run_diarizen_cell(c, root, data_root, pythons, log, r["attempts"])
                    else:
                        cmd = driver_command(c, pythons, r["attempts"], rttm_dir)
                        rc, exp_dir, last = run_tee(cmd, log, RUN_CWD, subprocess_env("pinned"))
                except KeyboardInterrupt:
                    r["state"] = "interrupted"
                    r["attempts"] -= 1
                    save()
                    log(f"!!! {key}: interrupted by the user; state saved, re-launch to resume")
                    raise
                r["exp_running"] = exp_dir.name if exp_dir else None
                if c.get("kind") == "diarizen":
                    finished = rc == 0 and exp_dir is not None and (exp_dir / "der.json").is_file()
                else:
                    finished = (rc == 0 and exp_dir is not None and (exp_dir / "scores.json").is_file()
                                and ex.read_meta(exp_dir).get("status") == "done")
                if finished:
                    r["exp"] = exp_dir.name  # type: ignore[union-attr]
                    r["state"] = "done"
                    r["finished"] = now()
                    log(f"+++ {key}: done -> {exp_dir.name}  | {last}")  # type: ignore[union-attr]
                else:
                    r["failures"].append({"when": now(), "exit_code": rc, "exp": exp_dir.name if exp_dir else None, "last_line": last})
                    r["state"] = "gave_up" if r["attempts"] >= args.max_attempts else "failed"
                    log(f"!!! {key}: FAILED (exit {rc}, attempt {r['attempts']}/{args.max_attempts}, folder {exp_dir.name if exp_dir else None}) "
                        f"| {last}")
                save()

    # post-process + cross-check + summary
    for c in cells:
        r = recs[cell_key(c)]
        if r["state"] != "done" or c.get("kind") == "command":
            continue
        try:
            if c.get("kind") == "diarizen":
                res = postprocess_diarizen(c, root / r["exp"], n_items(c, data_root) if data_root else None)
            else:
                res = postprocess(c, root / r["exp"], pythons, log, rescore=args.rescore)
        except Exception as exc:  # noqa: BLE001  (never lose the run over a bookkeeping error)
            log(f"!!! {cell_key(c)}: post-processing failed: {type(exc).__name__}: {exc}")
            r["checks"] = {"ok": False, "failed_checks": ["postprocess_exception"], "error": f"{type(exc).__name__}: {exc}"}
            continue
        r.update(res)
        ch = res["checks"]
        log(f"    {cell_key(c)}: checks {'OK' if ch['ok'] else 'FLAGGED ' + ','.join(ch['failed_checks'])}; "
            f"CER {_fmt(res['metrics']['cer'])} cpCER {_fmt(res['metrics']['cpcer'])} dCP {_fmt(res['metrics']['delta_cp'], True)} "
            f"DER {_fmt(res['metrics']['der_c0'])} exact {_fmt(res['metrics'].get('exact_count_rate'))} ref {res['metrics']['n_ref_tokens']}"
            + (f" UNKNOWN words {res['metrics']['unknown_words']}" if res["metrics"].get("unknown_words") is not None else ""))
    extra_recs: list[dict] = []
    for other in grid.get("crosscheck_with") or []:
        op = root / other
        if op.is_file() and op.resolve() != status_path.resolve():
            extra_recs += list((load_json(op).get("cells") or {}).values())
    flags = cer_crosscheck([recs[cell_key(c)] for c in cells], extra_recs)
    for key, msgs in flags.items():
        recs[key]["flags"] = msgs
        for m in msgs:
            log(f"    FLAG {key}: {m}")
    for c in cells:
        if cell_key(c) not in flags:
            recs[cell_key(c)].pop("flags", None)
    save()
    summary_path = root / summary_name
    write_summary(summary_path, cells, recs, flags, root, cells_path, grid)
    print()
    for line in matrix_lines(cells, recs, markdown=False):
        print(line)
    n_done = sum(recs[cell_key(c)]["state"] in ("done", "started") for c in cells)
    bad = [cell_key(c) for c in cells if recs[cell_key(c)]["state"] not in ("done", "started")]
    flagged = [cell_key(c) for c in cells if flags.get(cell_key(c)) or (recs[cell_key(c)].get("checks") and not recs[cell_key(c)]["checks"].get("ok"))]
    log(f"=== {n_done}/{len(cells)} cells done; not done: {bad or 'none'}; flagged: {flagged or 'none'}; summary {summary_path} ===")
    return 0 if not bad and not flagged else 1


if __name__ == "__main__":
    sys.exit(main())
