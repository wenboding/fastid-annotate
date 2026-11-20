"""Experiment folders for the P10 benchmark runs (FORMATS.md §3).

    from wpf.eval.experiment import new_experiment, finalize
    exp = new_experiment("ours-segasr-para", "alimeeting", "eval", "no-regist", list_path=..., files=[...], ...)
    ...  # runner writes exp/sdr/<uri>.sdr.json + <uri>.rttm, the scorer writes scores.json
    finalize(exp, scores_json)

Folder: ``<root>/<YYYYMMDD-HHMM>_p10_<system>_<corpus>-<subset>_<mode>[_clips]/`` (``<mode>`` is ``over-regist-n<N>``
when ``n_over`` is given, so the D3 sweep stays distinguishable) with ``meta.json``, ``sdr/`` and ``log.txt``.
``<root>`` defaults to ``pyannote_work/experiments`` (via ``wpf.env.find_work_dir``). Creating an experiment
whose folder already exists raises ``FileExistsError`` (never write into an existing folder).

``meta.json``: system id, corpus / subset / list name + list sha256, clip manifest sha256 and registration
manifest sha256 + ``n_over`` when used, ``files`` (``"<corpus>/<subset>/<uri>"``, what ``pyeval.score`` reads
to resolve reference subsets), git HEAD of ``pyannote_work``, both ``release/*`` repos and the fork
``pyannote_work/upstream/pyannote-audio``, sha256 of ``pip freeze`` + torch version of every venv used, GPU name,
runner args, and a sha256 config hash of the runner options. Pure stdlib; git / pip / nvidia-smi are queried
through subprocesses (every probe degrades to ``None`` when unavailable).
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

from wpf.env import REPO_ROOT, find_work_dir, sha256_file
from wpf.eval.schema import MODES, SYSTEM_IDS

META_NAME = "meta.json"
META_SCHEMA = "FORMATS.md section 3 (contracts v1)"
_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


# ----------------------------------------------------------------------------------------- probes
def git_head(path: str | os.PathLike) -> dict[str, Any]:
    """``{path, commit, branch, dirty_files, note}`` of the checkout at ``path`` (``commit`` None if unavailable)."""
    path = Path(path)
    info: dict[str, Any] = {"path": str(path), "commit": None, "branch": None, "dirty_files": None, "note": None}
    if not path.is_dir():
        info["note"] = "path not found"
        return info

    def _git(*args: str) -> Optional[str]:
        try:
            p = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return p.stdout.strip() if p.returncode == 0 else None

    if _git("rev-parse", "--is-inside-work-tree") != "true":
        info["note"] = "not a git repository"
        return info
    info["commit"] = _git("rev-parse", "HEAD")
    info["branch"] = _git("rev-parse", "--abbrev-ref", "HEAD")
    status = _git("status", "--porcelain", "--untracked-files=no")
    info["dirty_files"] = len([ln for ln in status.splitlines() if ln.strip()]) if status is not None else None
    if info["commit"] is None:
        info["note"] = "git repository without commits"
    return info


@functools.lru_cache(maxsize=8)
def pip_freeze_sha256(python: str) -> Optional[str]:
    """sha256 of the sorted ``pip freeze`` output of the interpreter ``python`` (None on failure)."""
    try:
        p = subprocess.run([python, "-m", "pip", "freeze", "--disable-pip-version-check"], capture_output=True,
                           text=True, timeout=240)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if p.returncode != 0:
        return None
    lines = sorted(ln.strip() for ln in p.stdout.splitlines() if ln.strip())
    return hashlib.sha256(("\n".join(lines) + "\n").encode("utf-8")).hexdigest()


@functools.lru_cache(maxsize=32)
def python_pkg_version(python: str, dist: str) -> Optional[str]:
    """Installed version of ``dist`` in the interpreter ``python`` (importlib.metadata; no heavy imports)."""
    code = f"import importlib.metadata as m; print(m.version({dist!r}))"
    try:
        p = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return p.stdout.strip() or None if p.returncode == 0 else None


def gpu_name() -> Optional[str]:
    """First GPU name from ``nvidia-smi`` (None when unavailable)."""
    try:
        p = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                           text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return None
    names = [ln.strip() for ln in p.stdout.splitlines() if ln.strip()]
    return names[0] if p.returncode == 0 and names else None


def config_hash(config: Any) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


def repo_states(work: Optional[Path]) -> dict[str, dict[str, Any]]:
    """git HEAD of the harness workspace, both release repos and the fork."""
    repos: dict[str, Path] = {"release/whisper-pyannote-fastid": REPO_ROOT,
                              "release/pyannote-audio-fastid": REPO_ROOT.parent / "pyannote-audio-fastid"}
    if work is not None:
        repos["pyannote_work"] = work
        repos["fork upstream/pyannote-audio"] = work / "upstream" / "pyannote-audio"
    return {k: git_head(v) for k, v in repos.items()}


def venv_states(pythons: dict[str, str | os.PathLike]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for label, py in pythons.items():
        py = str(py)
        if not Path(py).is_file():
            out[label] = {"python": py, "pip_freeze_sha256": None, "torch": None, "note": "interpreter not found"}
            continue
        out[label] = {"python": py, "pip_freeze_sha256": pip_freeze_sha256(py), "torch": python_pkg_version(py, "torch")}
    return out


# ----------------------------------------------------------------------------------------- naming / I/O
def experiments_root(root: str | os.PathLike | None = None) -> Path:
    if root is not None:
        return Path(root)
    work = find_work_dir()
    if work is None:
        raise FileNotFoundError("pyannote_work/ not found; pass root= (or set WPF_WORK_DIR)")
    return work / "experiments"


def mode_tag(mode: str, n_over: Optional[int] = None) -> str:
    return f"{mode}-n{int(n_over)}" if mode == "over-regist" and n_over is not None else mode


def clips_suffix(clips: bool | str) -> str:
    """Folder suffix of a clip run: ``True`` -> ``_clips`` (clip protocol v1), a tag string -> ``_<tag>`` (e.g. ``"clips2"``
    = utterance-aligned clip protocol v2), ``False`` / ``""`` -> no suffix (whole meetings)."""
    if isinstance(clips, str):
        return f"_{_NAME_RE.sub('-', clips)}" if clips else ""
    return "_clips" if clips else ""


def experiment_name(system: str, corpus: str, subset: str, mode: str, clips: bool | str = False,
                    n_over: Optional[int] = None, when: Optional[_dt.datetime] = None) -> str:
    when = when or _dt.datetime.now()
    parts = [f"{when:%Y%m%d-%H%M}", "p10", system, f"{corpus}-{subset}", mode_tag(mode, n_over)]
    name = "_".join(_NAME_RE.sub("-", p) for p in parts)
    return name + clips_suffix(clips)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=str)
        fh.write("\n")


def read_meta(exp_dir: str | os.PathLike) -> dict[str, Any]:
    with open(Path(exp_dir) / META_NAME, encoding="utf-8") as fh:
        return json.load(fh)


def update_meta(exp_dir: str | os.PathLike, **fields: Any) -> dict[str, Any]:
    meta = read_meta(exp_dir)
    meta.update(fields)
    write_json(Path(exp_dir) / META_NAME, meta)
    return meta


def log_line(exp_dir: str | os.PathLike, message: str) -> None:
    with open(Path(exp_dir) / "log.txt", "a", encoding="utf-8") as fh:
        fh.write(f"{_dt.datetime.now().isoformat(timespec='seconds')} {message}\n")


def _file_ref(path: str | os.PathLike | None) -> Optional[dict[str, Any]]:
    if path is None:
        return None
    p = Path(path)
    return {"path": str(p), "sha256": sha256_file(p) if p.is_file() else None}


def new_experiment(system: str, corpus: str, subset: str, mode: str, clips: bool | str = False,
                   root: str | os.PathLike | None = None, *, n_over: Optional[int] = None,
                   list_name: Optional[str] = None, list_path: str | os.PathLike | None = None,
                   files: Optional[list[str]] = None, clip_manifest: str | os.PathLike | None = None,
                   registration: str | os.PathLike | None = None, runner_args: Optional[dict[str, Any]] = None,
                   config: Optional[dict[str, Any]] = None, pythons: Optional[dict[str, str | os.PathLike]] = None,
                   purpose: str = "", when: Optional[_dt.datetime] = None,
                   extra: Optional[dict[str, Any]] = None) -> Path:
    """Create the experiment folder (+ ``meta.json``, ``sdr/``, ``log.txt``) and return its path.

    ``files`` are ``"<corpus>/<subset>/<uri>"`` strings (clip ids for clip runs); ``pythons`` maps a label to an
    interpreter whose ``pip freeze`` sha256 / torch version are recorded (``None`` = no venv probing).
    ``clips``: ``True`` = clip protocol v1 (folder suffix ``_clips``); a tag string such as ``"clips2"`` = another clip
    protocol (suffix ``_clips2``, recorded as ``meta.clips_tag``; ``meta.clips`` stays a bool).
    Raises ``FileExistsError`` when the folder exists and ``ValueError`` for unknown ids.
    """
    if system not in SYSTEM_IDS:
        raise ValueError(f"system {system!r} not in FORMATS.md section 6: {sorted(SYSTEM_IDS)}")
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {sorted(MODES)}")
    if mode != "no-regist" and registration is None:
        raise ValueError(f"mode {mode} needs a registration manifest")
    root_dir = experiments_root(root)
    exp_dir = root_dir / experiment_name(system, corpus, subset, mode, clips, n_over, when)
    if exp_dir.exists():
        raise FileExistsError(f"experiment folder exists: {exp_dir} (never written into; retry in a minute)")
    exp_dir.mkdir(parents=True)
    (exp_dir / "sdr").mkdir()
    (exp_dir / "log.txt").write_text("", encoding="utf-8")

    work = find_work_dir()
    list_ref = _file_ref(list_path)
    now = when or _dt.datetime.now()
    meta: dict[str, Any] = {
        "exp_id": exp_dir.name,
        "schema": META_SCHEMA,
        "system": system,
        "corpus": corpus,
        "subset": subset,
        "mode": mode,
        "n_over": n_over,
        "clips": bool(clips),
        "purpose": purpose,
        "list": {"name": list_name or (Path(list_path).stem if list_path else None),
                 "path": list_ref["path"] if list_ref else None, "sha256": list_ref["sha256"] if list_ref else None,
                 "n_files": len(files) if files is not None else None},
        "files": list(files or []),
        "clip_manifest": _file_ref(clip_manifest),
        "registration": ({**_file_ref(registration), "n_over": n_over} if registration is not None else None),  # type: ignore[arg-type]
        "git": repo_states(work),
        "venvs": venv_states(pythons) if pythons else {},
        "gpu": gpu_name(),
        "runner_args": runner_args or {},
        "config": config or {},
        "config_hash": config_hash(config or {}),
        "created": now.isoformat(timespec="seconds"),
        "argv": list(sys.argv),
        "host": {"node": platform.node(), "platform": platform.platform(), "python": sys.version.split()[0]},
        "work_dir": str(work) if work else None,
        "status": "created",
    }
    if isinstance(clips, str) and clips:
        meta["clips_tag"] = clips
    if extra:
        meta.update(extra)
    write_json(exp_dir / META_NAME, meta)
    log_line(exp_dir, f"created {exp_dir.name} (system {system}, {corpus}/{subset}, mode {mode_tag(mode, n_over)}"
                      f"{(', ' + (clips if isinstance(clips, str) else 'clips')) if clips else ''}, "
                      f"config_hash {meta['config_hash'][:12]})")
    return exp_dir


def finalize(exp_dir: str | os.PathLike, scores_json: str | os.PathLike,
             extra: Optional[dict[str, Any]] = None) -> Path:
    """Copy ``scores_json`` to ``<exp>/scores.json``, mark the experiment done and record the pooled numbers."""
    exp_dir = Path(exp_dir)
    src, dst = Path(scores_json), exp_dir / "scores.json"
    if not src.is_file():
        raise FileNotFoundError(f"scores file not found: {src}")
    if src.resolve() != dst.resolve():
        shutil.copyfile(src, dst)
    with open(dst, encoding="utf-8") as fh:
        scores = json.load(fh)
    pooled = scores.get("pooled") or {}
    summary = {k: pooled.get(k) for k in ("cer", "cpcer", "delta_cp", "sacer", "delta_sa", "n_files", "n_ref_tokens")}
    summary.update({"view": scores.get("view"), "n_scored": scores.get("n_scored"),
                    "excluded_counts": scores.get("excluded_counts")})
    fields: dict[str, Any] = {"status": "done", "finished": _dt.datetime.now().isoformat(timespec="seconds"),
                              "scores": summary}
    if extra:
        fields.update(extra)
    update_meta(exp_dir, **fields)
    log_line(exp_dir, f"finalized: {json.dumps(summary, ensure_ascii=False, default=str)}")
    return dst
