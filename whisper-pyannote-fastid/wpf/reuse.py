"""Reuse mode: re-run only the registration overlay from a finished ``no-regist`` output.

The registration grid (n_over x enrollment source x corpus x {whole, clips}) changes nothing upstream of the
``Identify`` overlay: ASR, diarization and word assignment are identical for every roster. Every ``wpf.cli run``
therefore saves ``<out>/<uri>.centroids.npz`` next to the ``sdr.json`` / ``rttm``: the pipeline's per-speaker
centroids (``DiarizeOutput.speaker_embeddings``, rows in ``speaker_diarization.labels()`` = ``SPEAKER_XX`` order),
the labels, the model tag every voiceprint must carry and provenance. ``wpf.cli run --mode match-regist|over-regist
--reuse <no-regist dir>`` loads those three files, looks the voiceprints up in the enrollment cache, runs the SAME
fork functions ``Identify.apply`` runs after diarization (``cosine_scores`` -> ``match_voiceprints`` with
``exclusive_matching=True, matching_threshold=0``), applies the frozen operating point (:mod:`wpf.identify`) and
relabels the saved segments / words. The RTTM and the npz are copied byte for byte; ``load_s``/``asr_s``/``diar_s``/
``assign_s``/``peak_vram_mb``/``warm`` are copied from the source and flagged in ``meta.reused``; ``ident_s`` is
measured; ``total_s = source total_s - source ident_s + ident_s``.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from wpf.diarize import DIARIZATION_CLASS, IDENTIFY_CLASS
from wpf.env import config_hash, prepare_environment
from wpf.eval.schema import load_sdr
from wpf.identify import (
    ASSIGN_RULES,
    DEFAULT_ASSIGN_RULE,
    OperatingPoint,
    apply_operating_point,
    identification_config,
    policy_meta,
    relabel,
    rematch_eligible_first,
)

CENTROIDS_SUFFIX = ".centroids.npz"
CENTROIDS_FORMAT = 1
REUSABLE_SYSTEMS = ("ours-wordassign", "ours-wordassign-vadfilter")
COPIED_TIMING_KEYS = ("load_s", "asr_s", "diar_s", "assign_s", "peak_vram_mb", "warm")


# ----------------------------------------------------------------------------------- npz I/O

def centroids_path(out_dir: str | Path, uri: str) -> Path:
    return Path(out_dir) / f"{uri}{CENTROIDS_SUFFIX}"


def save_centroids(
    path: str | Path,
    uri: str,
    labels: Sequence[str],
    centroids: np.ndarray,
    model_tag: Optional[str],
    embedding_tag12: Optional[str] = None,
    extra: Optional[dict[str, Any]] = None,
) -> Path:
    """Write ``<uri>.centroids.npz`` (``np.savez``: format, uri, labels, centroids, model_tag, embedding_tag12, meta)."""
    centroids = np.asarray(centroids)
    if centroids.ndim != 2 or centroids.shape[0] < len(labels):
        raise ValueError(f"centroids must be (K >= {len(labels)}, D), got shape {centroids.shape}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(extra or {})
    meta.setdefault("created_utc", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    buf = io.BytesIO()
    np.savez(buf, format=np.int32(CENTROIDS_FORMAT), uri=np.array(str(uri)), labels=np.array([str(x) for x in labels], dtype=str),
             centroids=centroids, model_tag=np.array(model_tag or ""), embedding_tag12=np.array(embedding_tag12 or ""),
             meta=np.array(json.dumps(meta, ensure_ascii=False, sort_keys=True)))
    path.write_bytes(buf.getvalue())
    return path


@dataclass
class Centroids:
    uri: str
    labels: list[str]
    centroids: np.ndarray
    model_tag: str
    embedding_tag12: str
    meta: dict[str, Any]
    path: str
    raw_bytes: bytes = b""

    @property
    def n_speakers(self) -> int:
        return len(self.labels)


def load_centroids(path: str | Path) -> Centroids:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"centroids file not found: {path} (produce it with a `wpf.cli run` of this version)")
    raw = path.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        fmt = int(z["format"])
        if fmt != CENTROIDS_FORMAT:
            raise ValueError(f"{path}: unsupported centroids format {fmt}")
        labels = [str(x) for x in z["labels"].tolist()]
        cents = np.asarray(z["centroids"])
        out = Centroids(uri=str(z["uri"]), labels=labels, centroids=cents, model_tag=str(z["model_tag"]),
                        embedding_tag12=str(z["embedding_tag12"]), meta=json.loads(str(z["meta"])) if str(z["meta"]) else {},
                        path=str(path), raw_bytes=raw)
    if out.centroids.ndim != 2 or out.centroids.shape[0] < len(out.labels):
        raise ValueError(f"{path}: centroids shape {out.centroids.shape} does not match {len(out.labels)} labels")
    return out


# ----------------------------------------------------------------------------------- overlay

@dataclass
class OverlayResult:
    entries: list[dict[str, Any]]            # one per diarized speaker, same fields as IdentifyOutput.voiceprints[]
    raw_scores: np.ndarray                   # (K, N) float32 cosine (NaN on ineligible rows)
    roster_labels: list[str]                 # column order
    speaker_labels: list[str]                # row order
    matches: dict[int, int] = field(default_factory=dict)


def warm_up() -> float:
    """Import the fork's scoring module (torch etc.) now so that ``ident_s`` later measures matching only; returns seconds."""
    prepare_environment()
    t0 = time.perf_counter()
    import pyannote.audio.pipelines.speaker_identification  # noqa: F401

    return time.perf_counter() - t0


def _voiceprint_object(value: Any) -> Any:
    """bytes -> VoiceprintOutput; everything else through the fork's ``_load_voiceprint``."""
    from pyannote.audio.pipelines.speaker_identification import VoiceprintOutput, _load_voiceprint

    if isinstance(value, (bytes, bytearray)):
        return VoiceprintOutput.from_bytes(bytes(value))
    return _load_voiceprint(value)


def overlay_from_centroids(
    centroids: np.ndarray,
    speaker_labels: Sequence[str],
    voiceprints: Mapping[str, Any],
    expected_model_tag: Optional[str] = None,
    matching_threshold: float = 0.0,
    exclusive: bool = True,
) -> OverlayResult:
    """The post-diarization part of the fork's ``Identify.apply``, on saved centroids (same functions, same order)."""
    prepare_environment()
    from pyannote.audio.pipelines.speaker_identification import cosine_scores, match_voiceprints, validate_roster

    labels = list(voiceprints.keys())
    validate_roster(labels)
    roster = {label: _voiceprint_object(value) for label, value in voiceprints.items()}
    if expected_model_tag:
        for label, vp in roster.items():
            if vp.model_tag != expected_model_tag:
                raise ValueError(f'voiceprint "{label}" was enrolled with a different model (tag mismatch):\n'
                                 f"  voiceprint: {vp.model_tag}\n  centroids:  {expected_model_tag}")
    speaker_labels = [str(s) for s in speaker_labels]
    K, N = len(speaker_labels), len(roster)
    centroids = np.asarray(centroids)
    if centroids.ndim != 2 or centroids.shape[0] < K:
        raise ValueError(f"centroids shape {centroids.shape} does not cover {K} speakers")
    voiceprint_matrix = (np.stack([roster[label].embedding for label in labels]) if N > 0
                         else np.zeros((0, centroids.shape[1] if centroids.size else 0)))

    raw_scores, confidence, eligible = cosine_scores(centroids, voiceprint_matrix)
    confidence_precise = np.zeros_like(confidence)
    if confidence.size and np.any(eligible):
        confidence_precise[eligible] = 100.0 * (raw_scores[eligible].astype(np.float64) + 1.0) / 2.0
    matches = match_voiceprints(confidence_precise, eligible, matching_threshold=matching_threshold, exclusive=exclusive)
    matched_labels = {speaker_labels[k]: labels[n] for k, n in matches.items()}

    entries: list[dict[str, Any]] = []
    for k, speaker in enumerate(speaker_labels):
        match = matched_labels.get(speaker)
        if match is not None:
            n = matches[k]
            entry_confidence, entry_raw, reason = int(confidence[k, n]), float(raw_scores[k, n]), None
        else:
            entry_confidence = entry_raw = None
            if not eligible[k]:
                reason = "no_embedding"
            elif N == 0:
                reason = "not_assigned"
            else:
                best = int(np.argmax(confidence[k]))
                reason = "below_threshold" if confidence[k, best] < matching_threshold else "not_assigned"
        entries.append({"diarization_speaker": speaker, "speaker": match if match is not None else speaker, "match": match,
                        "confidence": entry_confidence, "raw_score": entry_raw, "reason": reason})
    return OverlayResult(entries=entries, raw_scores=np.asarray(raw_scores), roster_labels=labels, speaker_labels=speaker_labels,
                         matches={int(k): int(n) for k, n in matches.items()})


def raw_scores_table(rows: Sequence[str], cols: Sequence[str], raw_scores: Any) -> dict[str, Any]:
    """JSON-safe ``{"rows", "cols", "cosine"}`` (4 decimals; non-finite -> null)."""
    table = []
    for row in np.asarray(raw_scores, dtype=np.float64).reshape(len(rows), -1) if len(rows) else []:
        table.append([round(float(x), 4) if math.isfinite(float(x)) else None for x in row])
    return {"rows": list(rows), "cols": list(cols), "cosine": table}


# ----------------------------------------------------------------------------------- result

@dataclass
class ReuseOutput:
    result: dict[str, Any]
    rttm_bytes: bytes
    rttm_md5: str
    centroids_bytes: bytes
    source_sdr: str
    source_sdr_sha256: str


def build_reused_result(
    source: dict[str, Any],
    cents: Centroids,
    voiceprints: Mapping[str, Any],
    op: OperatingPoint,
    mode: str,
    n_over: Optional[int] = None,
    enrollment: Optional[dict[str, Any]] = None,
    provenance: Optional[dict[str, Any]] = None,
    assign_rule: str = DEFAULT_ASSIGN_RULE,
) -> dict[str, Any]:
    """FORMATS §2 dict for ``mode`` from a ``no-regist`` ``sdr.json`` dict + its centroids (no audio, no models).

    ``assign_rule``: ``post-filter`` (default, FORMATS §5) or ``eligible-first`` (see :mod:`wpf.identify`).
    """
    if mode not in ("match-regist", "over-regist"):
        raise ValueError(f"reuse needs a registration mode, got {mode!r}")
    if assign_rule not in ASSIGN_RULES:
        raise ValueError(f"assign_rule must be one of {ASSIGN_RULES}, got {assign_rule!r}")
    if source.get("mode") != "no-regist":
        raise ValueError(f"--reuse needs a no-regist source, got mode {source.get('mode')!r}")
    if source.get("system") not in REUSABLE_SYSTEMS:
        raise ValueError(f"cannot reuse outputs of system {source.get('system')!r}")
    if cents.uri and cents.uri != source["uri"]:
        raise ValueError(f"centroids uri {cents.uri!r} != sdr uri {source['uri']!r}")
    if op.model_tag and cents.embedding_tag12 and op.model_tag != cents.embedding_tag12:
        raise ValueError(f"operating point frozen for embedding tag {op.model_tag}, centroids come from {cents.embedding_tag12}")
    if not voiceprints:
        raise ValueError("reuse needs a non-empty voiceprint roster")

    t0 = time.perf_counter()
    ov = overlay_from_centroids(cents.centroids, cents.labels, voiceprints, expected_model_tag=cents.model_tag or None)
    entries = ov.entries
    if assign_rule == "eligible-first":
        entries = rematch_eligible_first(ov.entries, ov.raw_scores, ov.roster_labels, op.threshold_raw)
    identification, details = apply_operating_point(entries, op)
    segments = relabel(source["segments"], identification)
    words = relabel(source.get("words") or [], identification)
    ident_s = time.perf_counter() - t0

    st = source["timing"]
    timing = {k: st[k] for k in COPIED_TIMING_KEYS}
    timing["ident_s"] = ident_s
    timing["total_s"] = float(st["total_s"]) - float(st.get("ident_s", 0.0)) + ident_s

    meta = copy.deepcopy(source.get("meta") or {})
    cfg = copy.deepcopy(meta.get("config") or {})
    cfg["mode"] = mode
    cfg["identification"] = identification_config(op, assign_rule)
    # a direct registration run loads the Identify pipeline class (same diarization, overlay only); mirror that so the
    # reused output gets the same config_hash as the direct run with this roster/operating point
    pipe = ((cfg.get("diarization") or {}).get("pipeline_config") or {}).get("pipeline")
    if isinstance(pipe, dict) and pipe.get("name") == DIARIZATION_CLASS:
        pipe["name"] = IDENTIFY_CLASS
    meta["config"] = cfg
    meta["config_hash"] = config_hash(cfg) if cfg.get("asr") else meta.get("config_hash")
    meta["identification_policy"] = policy_meta(op, assign_rule)
    meta["identification_details"] = details
    meta["roster"] = {"n_voiceprints": len(voiceprints), "labels": sorted(voiceprints), "n_diar_speakers": len(cents.labels),
                      "n_identified": sum(v is not None for v in identification.values())}
    meta["raw_scores"] = raw_scores_table(ov.speaker_labels, ov.roster_labels, ov.raw_scores)
    meta["enrollment"] = enrollment
    meta.setdefault("stats", {})["n_identified"] = meta["roster"]["n_identified"]
    meta["reused"] = {
        "reused": True, "source_mode": source["mode"], "source_system": source["system"],
        "copied_timing_keys": list(COPIED_TIMING_KEYS), "source_timing": {k: st.get(k) for k in st},
        "ident_s": "measured here (fork cosine_scores + match_voiceprints on the saved centroids, threshold post-filter, relabelling)",
        "total_s": "source total_s - source ident_s + ident_s", "centroids_file": Path(cents.path).name,
        "centroids_meta": cents.meta, "n_over": n_over, **(provenance or {}),
    }
    meta["timing_semantics"] = (str(meta.get("timing_semantics", "")) + " REUSE: load_s/asr_s/diar_s/assign_s/peak_vram_mb/warm "
                                "copied from the no-regist source run (meta.reused); ident_s measured; total_s = source total_s - "
                                "source ident_s + ident_s.").strip()
    return {
        "uri": source["uri"], "system": source["system"], "mode": mode, "audio_s": source["audio_s"],
        "segments": segments, "words": words, "diarization_rttm": source["diarization_rttm"],
        "identification": identification, "timing": timing, "meta": meta,
    }


def reuse_file(
    source_dir: str | Path,
    uri: str,
    voiceprints: Mapping[str, Any],
    op: OperatingPoint,
    mode: str,
    n_over: Optional[int] = None,
    enrollment: Optional[dict[str, Any]] = None,
    assign_rule: str = DEFAULT_ASSIGN_RULE,
) -> ReuseOutput:
    """Load ``<uri>.sdr.json`` + ``<uri>.centroids.npz`` + ``<uri>.rttm`` from ``source_dir`` and build the reused output."""
    source_dir = Path(source_dir)
    sdr_path = source_dir / f"{uri}.sdr.json"
    if not sdr_path.is_file():
        raise FileNotFoundError(f"source sdr.json not found: {sdr_path}")
    sdr_bytes = sdr_path.read_bytes()
    source = load_sdr(sdr_path)
    if source.get("uri") != uri:
        raise ValueError(f"{sdr_path}: uri {source.get('uri')!r} != {uri!r}")
    cents = load_centroids(centroids_path(source_dir, uri))
    rttm_path = source_dir / source["diarization_rttm"]
    if not rttm_path.is_file():
        raise FileNotFoundError(f"source rttm not found: {rttm_path}")
    rttm_bytes = rttm_path.read_bytes()
    provenance = {"source_dir": str(source_dir), "source_sdr": sdr_path.name, "source_sdr_sha256": hashlib.sha256(sdr_bytes).hexdigest(),
                  "source_rttm_md5": hashlib.md5(rttm_bytes).hexdigest()}
    result = build_reused_result(source, cents, voiceprints, op, mode, n_over=n_over, enrollment=enrollment, provenance=provenance,
                                 assign_rule=assign_rule)
    return ReuseOutput(result=result, rttm_bytes=rttm_bytes, rttm_md5=provenance["source_rttm_md5"], centroids_bytes=cents.raw_bytes,
                       source_sdr=str(sdr_path), source_sdr_sha256=provenance["source_sdr_sha256"])
