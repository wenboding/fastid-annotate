"""Voiceprint enrollment from a registration manifest (FORMATS.md §8 + B4 audit fields), cached on disk.

A manifest row carries ``roster`` (``{name: wav relative to <data-root>/<corpus>/}``) and ``enroll_spans``
(``{name: [[start, end], ...]}`` in that wav). For each speaker the spans are cut and concatenated (at most
``max_s`` = 30 s, the fork's ``Voiceprint.max_duration``) and enrolled with the fork's ``Voiceprint`` pipeline
built from the local community-1 model dir. The result is cached as PYVP bytes
(``VoiceprintOutput.to_bytes()``) under ``<cache-root>/voiceprints/<corpus>_<subset>_<source>/<name>.pyvp``
(+ ``.json`` sidecar with provenance) so every speaker is enrolled once, whatever ``n_over`` rows use it.

Failure handling (``wpf.cli enroll``): with ``isolate_failures`` a speaker the fork refuses (typically
``ValueError: no usable enrollment window ...`` when the enrollment audio is almost entirely overlapped) is
recorded in ``info["failures"]`` and the remaining speakers are still enrolled; with ``min_clean_ratio_fallback``
the refused speaker is retried once with that relaxed ``Voiceprint.min_clean_ratio`` (fork default 0.5) and the
sidecar gets a ``fallback`` block + the cache dir a ``_fallbacks.json`` list, in the format
``scripts/enroll_registration.py`` (D3) established, so such voiceprints stay auditable. ``wpf.cli run`` keeps the
strict behaviour (a missing / refused voiceprint fails the file).

Runners must use only ``roster`` + ``enroll_spans`` (B4 rule); the other fields are audit metadata.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from wpf.audio import cut_spans, load_audio
from wpf.env import default_model_config, prepare_environment

log = logging.getLogger("wpf.enroll")

MAX_ENROLL_S = 30.0
VOICEPRINT_DIRNAME = "voiceprints"
PYVP_SUFFIX = ".pyvp"
FALLBACKS_FILE = "_fallbacks.json"
STANDARD_MIN_CLEAN_RATIO = 0.5  # fork default (Voiceprint.min_clean_ratio)
FALLBACK_NOTE = "same audio / spans / model; only the Voiceprint window-selection strictness was relaxed"


# ----------------------------------------------------------------------------------- manifest

def load_manifest(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fp:
        for n, line in enumerate(fp, 1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            for k in ("uri", "mode", "n_over", "roster", "enroll_spans", "corpus", "subset", "source"):
                if k not in row:
                    raise ValueError(f"{path}:{n}: registration row lacks '{k}'")
            rows.append(row)
    return rows


def select_row(rows: list[dict[str, Any]], uri: str, mode: str, n_over: int) -> dict[str, Any]:
    """The unique row for (uri, mode, n_over); ``match-regist`` implies ``n_over == 0``."""
    hits = [r for r in rows if r["uri"] == uri and r["mode"] == mode and int(r["n_over"]) == int(n_over)]
    if not hits:
        avail = sorted({(r["mode"], int(r["n_over"])) for r in rows if r["uri"] == uri})
        raise KeyError(f"no registration row for uri={uri} mode={mode} n_over={n_over}; available: {avail}")
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} registration rows for uri={uri} mode={mode} n_over={n_over}")
    return hits[0]


def enrollment_key(row: dict[str, Any]) -> str:
    return f"{row['corpus']}_{row['subset']}_{row['source']}"


def voiceprint_path(cache_root: str | Path, row: dict[str, Any], name: str) -> Path:
    return Path(cache_root) / VOICEPRINT_DIRNAME / enrollment_key(row) / f"{name}{PYVP_SUFFIX}"


# ----------------------------------------------------------------------------------- enroller

class Enroller:
    """The fork's ``Voiceprint`` pipeline from the local model dir (loaded once)."""

    def __init__(self, model_config: str | Path | None = None, device: str = "cuda", max_s: float = MAX_ENROLL_S):
        prepare_environment()
        import torch
        from pyannote.audio.pipelines import Voiceprint

        cfg = Path(model_config) if model_config else default_model_config()
        if cfg is None or not Path(cfg).is_file():
            raise FileNotFoundError(f"model config.yaml not found: {cfg}")
        self.model_dir = Path(cfg).resolve().parent
        self.max_s = float(max_s)
        spec = lambda sub: {"checkpoint": str(self.model_dir), "subfolder": sub}  # noqa: E731
        t0 = time.perf_counter()
        self.pipeline = Voiceprint(embedding=spec("embedding"), segmentation=spec("segmentation"),
                                   plda=spec("plda"), strict=False, max_duration=self.max_s)
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.pipeline.to(self.device)
        self.model_tag = self.pipeline.model_tag
        self.load_s = time.perf_counter() - t0
        self._torch = torch

    @property
    def min_clean_ratio(self) -> float:
        return float(getattr(self.pipeline, "min_clean_ratio", STANDARD_MIN_CLEAN_RATIO))

    def enroll(self, samples: np.ndarray, sample_rate: int, min_clean_ratio: Optional[float] = None) -> Any:
        """Float32 mono clip -> ``VoiceprintOutput`` (CUDA-synchronised).

        ``min_clean_ratio`` temporarily overrides ``Voiceprint.min_clean_ratio`` (read by the fork at call time)
        for this call only; the standard value is restored afterwards.
        """
        torch = self._torch
        wav = torch.from_numpy(np.ascontiguousarray(samples, dtype=np.float32))[None, :]
        saved = self.pipeline.min_clean_ratio
        if min_clean_ratio is not None:
            self.pipeline.min_clean_ratio = float(min_clean_ratio)
        try:
            if self.device.type == "cuda":
                torch.cuda.synchronize()
            out = self.pipeline({"waveform": wav, "sample_rate": int(sample_rate)})
            if self.device.type == "cuda":
                torch.cuda.synchronize()
        finally:
            self.pipeline.min_clean_ratio = saved
        return out


# ----------------------------------------------------------------------------------- cache

def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _update_fallbacks_file(cache_dir: Path, entry: dict[str, Any]) -> None:
    """``<cache dir>/_fallbacks.json``: one record per fallback voiceprint (same layout as scripts/enroll_registration.py)."""
    fb_path = cache_dir / FALLBACKS_FILE
    records: list[dict[str, Any]] = []
    if fb_path.is_file():
        try:
            with open(fb_path, "r", encoding="utf-8") as fp:
                records = json.load(fp)
        except (OSError, ValueError):
            records = []
    records = [x for x in records if x.get("speaker") != entry["speaker"]] + [entry]
    with open(fb_path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(records, fp, ensure_ascii=False, indent=1)
        fp.write("\n")


def _write_sidecar(path: Path, sidecar: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(sidecar, fp, ensure_ascii=False, indent=1)


def ensure_voiceprints(
    row: dict[str, Any],
    data_root: str | Path,
    cache_root: str | Path,
    enroller_factory: Callable[[], Enroller],
    max_s: float = MAX_ENROLL_S,
    force: bool = False,
    isolate_failures: bool = False,
    min_clean_ratio_fallback: Optional[float] = None,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Return ``({name: pyvp bytes}, info)`` for every roster speaker of ``row``, enrolling what is not cached.

    ``enroller_factory`` is called at most once (only when something must be enrolled). With the defaults the
    first refused speaker raises (``wpf.cli run`` behaviour); ``isolate_failures`` records it in
    ``info["failures"]`` instead and continues; ``min_clean_ratio_fallback`` retries a refused speaker once with
    that ``Voiceprint.min_clean_ratio`` and flags the sidecar (``fallback``) + ``_fallbacks.json``.
    """
    data_root, cache_root = Path(data_root), Path(cache_root)
    roster: dict[str, str] = row["roster"]
    spans: dict[str, list[list[float]]] = row["enroll_spans"]
    enroller: Optional[Enroller] = None
    blobs: dict[str, bytes] = {}
    per_speaker: dict[str, dict[str, Any]] = {}
    failures: dict[str, dict[str, Any]] = {}
    fallbacks: list[dict[str, Any]] = []
    t_total = time.perf_counter()
    n_cached = n_enrolled = 0
    enroll_s = 0.0
    extended = isolate_failures or min_clean_ratio_fallback is not None

    for name in sorted(roster):
        target = voiceprint_path(cache_root, row, name)
        if target.is_file() and not force:
            blobs[name] = target.read_bytes()
            n_cached += 1
            side = target.with_suffix(".json")
            per_speaker[name] = {"cached": True, "path": str(target)}
            if side.is_file():
                try:
                    with open(side, "r", encoding="utf-8") as fp:
                        per_speaker[name].update({k: v for k, v in json.load(fp).items()
                                                  if k in ("clip_s", "num_windows", "quality", "model_tag")})
                except (OSError, ValueError):
                    pass
            continue
        try:
            if name not in spans:
                raise KeyError(f"no enroll_spans for roster speaker {name}")
            wav = data_root / row["corpus"] / roster[name]
            if not wav.is_file():
                raise FileNotFoundError(f"enrollment wav not found: {wav}")
            if enroller is None:
                enroller = enroller_factory()
            audio = load_audio(wav)
            clip = cut_spans(audio.samples, audio.sample_rate, spans[name], max_s=max_s)
            if len(clip) < audio.sample_rate:  # < 1 s of audio: refuse silently-bad enrollment
                raise ValueError(f"{name}: only {len(clip) / audio.sample_rate:.2f} s of enrollment audio after cutting")
            t0 = time.perf_counter()
            fallback: Optional[dict[str, Any]] = None
            try:
                vp = enroller.enroll(clip, audio.sample_rate)
            except Exception as exc:  # noqa: BLE001  (the fork refuses the clip)
                if min_clean_ratio_fallback is None:
                    raise
                standard_error = _error_text(exc)
                log.warning("%s: standard enrollment refused (%s); retrying with min_clean_ratio %s", name, standard_error,
                            min_clean_ratio_fallback)
                try:
                    vp = enroller.enroll(clip, audio.sample_rate, min_clean_ratio=min_clean_ratio_fallback)
                except Exception as exc2:  # noqa: BLE001
                    exc2.standard_error = standard_error  # type: ignore[attr-defined]
                    raise
                fallback = {"min_clean_ratio": float(min_clean_ratio_fallback),
                            "standard_min_clean_ratio": enroller.min_clean_ratio, "standard_error": standard_error,
                            "note": FALLBACK_NOTE}
            dt = time.perf_counter() - t0
            enroll_s += dt
            blob = vp.to_bytes()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(blob)
            sidecar = {
                "speaker": name, "corpus": row["corpus"], "subset": row["subset"], "source": row["source"],
                "wav": str(roster[name]), "spans": spans[name],
                "clip_s": round(len(clip) / audio.sample_rate, 3), "max_s": max_s,
                "num_windows": int(vp.num_windows), "quality": float(vp.quality),
                "quality_components": {k: float(v) for k, v in (vp.quality_components or {}).items()},
                "model_tag": vp.model_tag, "enroll_s": round(dt, 3),
                "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "pipeline": "pyannote.audio.pipelines.Voiceprint(strict=False) from the local community-1 model dir",
            }
            if fallback is not None:
                sidecar["fallback"] = fallback
            _write_sidecar(target.with_suffix(".json"), sidecar)
            blobs[name] = blob
            n_enrolled += 1
            per_speaker[name] = {"cached": False, "path": str(target), "clip_s": sidecar["clip_s"],
                                 "num_windows": sidecar["num_windows"], "quality": round(sidecar["quality"], 4),
                                 "model_tag": vp.model_tag, "enroll_s": sidecar["enroll_s"]}
            if fallback is not None:
                per_speaker[name]["fallback"] = fallback
                record = {"speaker": name, "min_clean_ratio": fallback["min_clean_ratio"], "quality": round(sidecar["quality"], 4),
                          "num_windows": sidecar["num_windows"], "standard_error": fallback["standard_error"]}
                fallbacks.append(record)
                _update_fallbacks_file(target.parent, dict(record, created_utc=sidecar["created_utc"]))
                log.warning("enrolled %s with FALLBACK min_clean_ratio %s: %.1f s audio, %d windows, quality %.3f", name,
                            fallback["min_clean_ratio"], sidecar["clip_s"], vp.num_windows, vp.quality)
            else:
                log.info("enrolled %s: %.1f s audio, %d windows, quality %.3f, %.2f s", name, sidecar["clip_s"],
                         vp.num_windows, vp.quality, dt)
        except Exception as exc:  # noqa: BLE001
            if not isolate_failures:
                raise
            failure: dict[str, Any] = {"error": getattr(exc, "standard_error", None) or _error_text(exc)}
            if getattr(exc, "standard_error", None):
                failure["fallback_min_clean_ratio"] = min_clean_ratio_fallback
                failure["fallback_error"] = _error_text(exc)
            failures[name] = failure
            per_speaker[name] = {"cached": False, "failed": True, **failure}
            log.error("enrollment of %s FAILED: %s", name, failure["error"])

    info: dict[str, Any] = {
        "key": enrollment_key(row), "cache_dir": str(Path(cache_root) / VOICEPRINT_DIRNAME / enrollment_key(row)),
        "n_voiceprints": len(blobs), "n_cached": n_cached, "n_enrolled": n_enrolled,
        "enroll_s": round(enroll_s, 3), "enroller_load_s": round(enroller.load_s, 3) if enroller else 0.0,
        "wall_s": round(time.perf_counter() - t_total, 3), "max_s": max_s, "speakers": per_speaker,
    }
    if extended or fallbacks or failures:  # keep the default (wpf.cli run) info byte-for-byte as before
        info.update({"n_fallback": len(fallbacks), "fallback": fallbacks, "n_failed": len(failures), "failures": failures,
                     "min_clean_ratio_fallback": min_clean_ratio_fallback, "isolate_failures": isolate_failures})
    return blobs, info
