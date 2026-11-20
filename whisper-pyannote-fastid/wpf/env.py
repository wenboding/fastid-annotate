"""Process environment and default workspace paths for the ``ours-*`` systems (no torch import).

Call :func:`prepare_environment` BEFORE anything imports ``pyannote.audio``: it registers the FFmpeg
DLL directory (Windows, ``os.add_dll_directory``; also exported as ``PYANNOTE_FFMPEG_DLL_DIR`` which the
fork honours) and sets the hygiene variables ``HF_HUB_OFFLINE=1``, ``PYANNOTE_METRICS_ENABLED=false``,
``USE_TF=0`` (all ``setdefault``: an explicit environment wins).

Workspace discovery (:func:`find_work_dir`): the models, calibration files and benchmark data live in
the ``pyannote_work/`` workspace next to this repo. It is found from ``$WPF_WORK_DIR``, then
``./pyannote_work`` (the documented way to run: from ``Sound_Process/`` with
``PYTHONPATH=release/whisper-pyannote-fastid``), then the current directory itself, then
``<repo>/../../pyannote_work``. Every CLI path option can override the defaults derived from it.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

REPO_ROOT: Path = Path(__file__).resolve().parents[1]
WORK_DIR_ENV = "WPF_WORK_DIR"
MODEL_CONFIG_REL = Path("models") / "speaker-diarization-community-1" / "config.yaml"
CALIB_REL = Path("eval") / "calib"
DATA_REL = Path("data")
FFMPEG_DLL_REL = Path("ffmpeg71") / "bin"

_DLL_HANDLE: Any = None  # keep the add_dll_directory handle alive for the process lifetime


def find_work_dir() -> Optional[Path]:
    """Locate the ``pyannote_work/`` workspace (see module docstring); ``None`` if not found."""
    candidates: list[Path] = []
    env = os.environ.get(WORK_DIR_ENV)
    if env:
        candidates.append(Path(env).expanduser())
    cwd = Path.cwd()
    candidates += [cwd / "pyannote_work", cwd, REPO_ROOT.parents[1] / "pyannote_work"]
    for cand in candidates:
        if (cand / MODEL_CONFIG_REL).is_file():
            return cand.resolve()
    return None


def _work_path(rel: Path) -> Optional[Path]:
    work = find_work_dir()
    return (work / rel) if work else None


def default_model_config() -> Optional[Path]:
    return _work_path(MODEL_CONFIG_REL)


def default_data_root() -> Optional[Path]:
    return _work_path(DATA_REL)


def default_calib_dir() -> Optional[Path]:
    return _work_path(CALIB_REL)


def default_ffmpeg_dll_dir() -> Optional[Path]:
    return _work_path(FFMPEG_DLL_REL)


def prepare_environment(ffmpeg_dll_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    """Register the FFmpeg DLL dir and set the hygiene env vars; returns what was applied."""
    global _DLL_HANDLE
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    dll_dir = ffmpeg_dll_dir or os.environ.get("PYANNOTE_FFMPEG_DLL_DIR") or default_ffmpeg_dll_dir()
    applied: dict[str, Any] = {"ffmpeg_dll_dir": None, "add_dll_directory": False}
    if dll_dir and Path(dll_dir).is_dir():
        dll_dir = str(Path(dll_dir).resolve())
        os.environ.setdefault("PYANNOTE_FFMPEG_DLL_DIR", dll_dir)
        applied["ffmpeg_dll_dir"] = dll_dir
        if hasattr(os, "add_dll_directory") and _DLL_HANDLE is None:
            _DLL_HANDLE = os.add_dll_directory(dll_dir)
            applied["add_dll_directory"] = True
    applied["env"] = {k: os.environ.get(k) for k in
                      ("PYANNOTE_METRICS_ENABLED", "HF_HUB_OFFLINE", "USE_TF", "PYANNOTE_FFMPEG_DLL_DIR")}
    return applied


# ---------------------------------------------------------------------------- provenance helpers

def git_state(path: str | os.PathLike) -> dict[str, Any]:
    """``{"commit": <short sha>|None, "dirty": bool|None}`` of the git checkout at ``path``."""
    try:
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return {"commit": head, "dirty": bool(dirty)}
    except Exception:  # noqa: BLE001  (git missing, not a repo, timeout)
        return {"commit": None, "dirty": None}


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 20) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fp:
            for block in iter(lambda: fp.read(chunk), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def pkg_version(name: str) -> Optional[str]:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def config_hash(cfg: Any) -> str:
    """16-hex-char sha256 of a JSON-serialisable config (sorted keys, ASCII) -> ``meta.config_hash``."""
    import json

    return hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:16]
