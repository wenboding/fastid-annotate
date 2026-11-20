"""``ours-wordassign``: faster-whisper words -> community-1 fork (fast+E) exclusive diarization -> word
assignment -> turns, with the ``Identify`` overlay + frozen thresholding in the registration modes.

Order per file (FORMATS.md §2 timing keys, CUDA-synchronised at every boundary):
decode -> ``asr_s`` -> ``diar_s`` (diarization; in registration modes the fork's Identify overlay, i.e. the
K x N cosine + Hungarian, runs inside the same call) -> ``assign_s`` (word assignment + turns) -> ``ident_s``
(threshold post-filter + relabelling). ``load_s`` is reported on the first file only (``warm=false``).
``peak_vram_mb`` = ``torch.cuda.max_memory_allocated`` since the start of the file: PyTorch allocator only,
CTranslate2 (whisper) memory is not included. Enrollment is an offline step: its time goes to ``meta``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

from wpf import __version__ as WPF_VERSION
from wpf.asr import WhisperASR
from wpf.assign import ASSIGN_POLICY, DEFAULT_FILL_NEAREST_S, DEFAULT_TURN_GAP_S, assign_and_build, segments_from_annotation
from wpf.audio import load_audio
from wpf.diarize import Diarizer, rttm_text
from wpf.env import REPO_ROOT, config_hash, git_state, pkg_version, prepare_environment
from wpf.identify import (
    ASSIGN_RULES,
    DEFAULT_ASSIGN_RULE,
    OperatingPoint,
    apply_operating_point,
    identification_config,
    load_operating_point,
    policy_meta,
    relabel,
    rematch_eligible_first,
)
from wpf.reuse import centroids_path, raw_scores_table, save_centroids

log = logging.getLogger("wpf.pipeline")

SYSTEM_ID = "ours-wordassign"
SYSTEM_ID_VADFILTER = "ours-wordassign-vadfilter"  # FORMATS §6 ablation: faster-whisper's built-in vad_filter
MODES = ("no-regist", "match-regist", "over-regist")
WORD_KEYS = ("start", "end", "word", "speaker", "prob")


def system_id(vad_mode: str) -> str:
    """``ours-wordassign`` for the default full-coverage chunking, ``ours-wordassign-vadfilter`` for ``--vad-mode filter``."""
    return SYSTEM_ID_VADFILTER if vad_mode == "filter" else SYSTEM_ID

TIMING_SEMANTICS = (
    "wall times (time.perf_counter) with torch.cuda.synchronize() at every stage boundary. "
    "asr_s = faster-whisper batched transcription of the in-memory waveform; diar_s = community-1 fork pipeline "
    "on the same waveform (registration modes: Identify.apply, which includes the K x N cosine scoring + "
    "Hungarian overlay); assign_s = word->speaker assignment + turn building; ident_s = threshold post-filter "
    "+ relabelling (0 in no-regist); total_s = whole run() incl. decoding. load_s = one-time model loading "
    "(whisper + diarization), reported on the instance's first file only (warm=false), 0 afterwards. "
    "peak_vram_mb = torch.cuda.max_memory_allocated (reset at the start of run()): PyTorch allocator only; "
    "CTranslate2 whisper memory is NOT included. Enrollment (offline) is reported in meta.enrollment."
)


class OursWordAssign:
    """Loads ASR + diarization once; :meth:`run` returns the FORMATS.md §2 dict for one file."""

    def __init__(
        self,
        mode: str = "no-regist",
        language: Optional[str] = "zh",
        asr_batch: int = 16,
        counting_v2: bool = False,
        model_config: str | Path | None = None,
        device: str = "cuda",
        fill_nearest_s: float = DEFAULT_FILL_NEAREST_S,
        turn_gap_s: float = DEFAULT_TURN_GAP_S,
        thresholds: str | Path | None = None,
        calib: str | Path | None = None,
        asr_model: str = "large-v3",
        compute_type: str = "float16",
        beam_size: int = 5,
        vad_mode: str = "chunk",
        assign_rule: str = DEFAULT_ASSIGN_RULE,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if assign_rule not in ASSIGN_RULES:
            raise ValueError(f"assign_rule must be one of {ASSIGN_RULES}, got {assign_rule!r}")
        self.assign_rule = assign_rule
        self.env = prepare_environment()
        import torch

        self._torch = torch
        self.mode = mode
        self.regist = mode != "no-regist"
        self.vad_mode = vad_mode
        self.system = system_id(vad_mode)
        self.device = device
        self._cuda = device.startswith("cuda") and torch.cuda.is_available()
        self.fill_nearest_s = float(fill_nearest_s)
        self.turn_gap_s = float(turn_gap_s)

        t0 = time.perf_counter()
        log.info("loading faster-whisper %s (%s, %s)", asr_model, device, compute_type)
        self.asr = WhisperASR(model_size=asr_model, device=device, compute_type=compute_type, language=language,
                              batch_size=asr_batch, beam_size=beam_size, vad_mode=vad_mode)
        log.info("whisper loaded in %.1f s; loading diarization (identify=%s, counting_v2=%s)",
                 self.asr.load_s, self.regist, counting_v2)
        self.diarizer = Diarizer(model_config=model_config, counting_v2=counting_v2, identify=self.regist, device=device)
        log.info("diarization loaded in %.1f s: %s", self.diarizer.load_s, self.diarizer.describe())
        self.models_info = self.diarizer.models()  # file hashes, computed once
        self.op: Optional[OperatingPoint] = None
        if self.regist:
            self.op = load_operating_point(thresholds, calib)
            tag12 = self.models_info.get("embedding_tag12")
            if self.op.model_tag and tag12 and self.op.model_tag != tag12:
                raise ValueError(f"operating point was frozen for embedding tag {self.op.model_tag}, "
                                 f"loaded embedding is {tag12}")
            log.info("operating point: raw cosine >= %.4f (%s), confidence a=%.4f b=%.4f",
                     self.op.threshold_raw, self.op.threshold_key, self.op.a, self.op.b)
        self._sync()
        self.load_s = time.perf_counter() - t0
        self._n_runs = 0
        self._static_meta = self._build_static_meta()

    # ------------------------------------------------------------------------------ helpers
    def _sync(self) -> None:
        if self._cuda:
            self._torch.cuda.synchronize()

    def config(self) -> dict[str, Any]:
        """Everything that determines the output (hashed into ``meta.config_hash``; no absolute paths)."""
        cfg: dict[str, Any] = {
            "system": self.system, "mode": self.mode,
            "asr": self.asr.config(),
            "diarization": {"pipeline_config": self.diarizer.portable_config,
                            "models": {k: v for k, v in self.models_info.items() if k.endswith("sha256")},
                            "fork_commit": self.diarizer.fork_state().get("commit"),
                            "num_speakers": None, "min_speakers": None, "max_speakers": None},
            "assignment": {"policy": ASSIGN_POLICY, "fill_nearest_s": self.fill_nearest_s, "turn_gap_s": self.turn_gap_s,
                           "diarization_used": "exclusive_speaker_diarization"},
            "identification": None if self.op is None else identification_config(self.op, self.assign_rule),
        }
        return cfg

    def _build_static_meta(self) -> dict[str, Any]:
        torch = self._torch
        cfg = self.config()
        chash = config_hash(cfg)
        device_desc = self.device
        if self._cuda:
            i = torch.cuda.current_device()
            device_desc = f"cuda:{i} {torch.cuda.get_device_name(i)}"
        fork = self.diarizer.fork_state()
        return {
            "asr": self.asr.describe(),
            "diarization": self.diarizer.describe(),
            "device": device_desc,
            "config_hash": chash,
            "config": cfg,
            "models": {**self.models_info, "whisper_repo": self.asr.config()["repo"]},
            "pyannote_fork": fork,
            "release_repo": {"path": str(REPO_ROOT), "wpf_version": WPF_VERSION, **git_state(REPO_ROOT)},
            "versions": {k: pkg_version(k) for k in ("faster-whisper", "ctranslate2", "pyannote.audio", "pyannote.core",
                                                     "torch", "torchaudio", "torchcodec", "soundfile", "numpy", "scipy")}
                        | {"python": sys.version.split()[0]},
            "environment": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "PYANNOTE_METRICS_ENABLED",
                                                           "PYANNOTE_FFMPEG_DLL_DIR", "CUDA_VISIBLE_DEVICES")},
            "assignment": {"policy": ASSIGN_POLICY, "fill_nearest_s": self.fill_nearest_s, "turn_gap_s": self.turn_gap_s,
                           "diarization_used": "exclusive_speaker_diarization", "words_extra_keys": ["prob"]},
            "identification_policy": None if self.op is None else policy_meta(self.op, self.assign_rule),
            "timing_semantics": TIMING_SEMANTICS,
            "load_s_once": self.load_s,
            "load_breakdown_s": {"whisper": self.asr.load_s, "diarization": self.diarizer.load_s},
        }

    # ------------------------------------------------------------------------------ run one file
    def run(
        self,
        wav_path: str | os.PathLike,
        uri: str,
        voiceprints: Optional[dict[str, bytes]] = None,
        enrollment: Optional[dict[str, Any]] = None,
    ) -> tuple[dict[str, Any], str, Optional[dict[str, Any]]]:
        """Process one file. Returns ``(sdr dict, rttm text, centroids payload for save_centroids | None)``; nothing is written."""
        torch = self._torch
        if self.regist and not voiceprints:
            raise ValueError(f"{self.mode} needs a non-empty voiceprint roster for {uri}")
        if not self.regist and voiceprints:
            raise ValueError("no-regist mode takes no voiceprints")
        warm = self._n_runs > 0
        self._sync()
        if self._cuda:
            torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()

        audio = load_audio(wav_path)
        t_dec = time.perf_counter()

        # 1. ASR
        asr = self.asr.transcribe(audio.samples)
        self._sync()
        t_asr = time.perf_counter()

        # 2. diarization (+ Identify overlay in registration modes)
        diar = self.diarizer.run(audio.pyannote_file(uri), voiceprints=voiceprints)
        self._sync()
        t_diar = time.perf_counter()

        # 3. word -> speaker assignment on the EXCLUSIVE diarization, then turns
        exclusive = segments_from_annotation(diar.exclusive_speaker_diarization)
        words, turns, assign_stats = assign_and_build(asr.words, exclusive, fill_nearest_s=self.fill_nearest_s,
                                                      turn_gap_s=self.turn_gap_s)
        t_assign = time.perf_counter()

        # 4. identification post-filter + relabelling (overlay only; diarization untouched)
        identification: Optional[dict[str, Optional[str]]] = None
        ident_details: Optional[list[dict[str, Any]]] = None
        if self.regist:
            entries = diar.voiceprint_entries or []
            if self.assign_rule == "eligible-first":
                entries = rematch_eligible_first(entries, diar.raw_scores, diar.roster_labels or [], self.op.threshold_raw)
            identification, ident_details = apply_operating_point(entries, self.op)
            turns = relabel(turns, identification)
            words = relabel(words, identification)
        t_ident = time.perf_counter()

        rttm = rttm_text(diar.speaker_diarization)
        t_end = time.perf_counter()
        peak_mb = torch.cuda.max_memory_allocated() / 2**20 if self._cuda else 0.0

        timing = {
            "load_s": 0.0 if warm else self.load_s,
            "asr_s": t_asr - t_dec,
            "diar_s": t_diar - t_asr,
            "assign_s": t_assign - t_diar,
            "ident_s": t_ident - t_assign,
            "total_s": t_end - t_start,
            "peak_vram_mb": peak_mb,
            "warm": warm,
        }
        segments = [{"start": t["start"], "end": t["end"], "speaker": t["speaker"], "text": t["text"]} for t in turns]
        out_words = [{k: w[k] for k in WORD_KEYS if k in w} for w in words]

        meta = dict(self._static_meta)
        meta["audio"] = audio.describe()
        meta["asr_info"] = asr.info
        meta["timing_breakdown"] = {"decode_s": t_dec - t_start, "asr_s_inner": asr.asr_s, "diar_s_inner": diar.diar_s,
                                    "rttm_s": t_end - t_ident}
        meta["stats"] = {"n_asr_segments": len(asr.segments), "n_words": len(out_words), "n_segments": len(segments),
                         "n_diar_speakers": diar.n_speakers, "n_diar_turns": sum(1 for _ in diar.speaker_diarization.itertracks()),
                         "n_exclusive_turns": len(exclusive), "n_turn_speakers": len({s["speaker"] for s in segments}),
                         "assign_counts": assign_stats["assign_counts"]}
        meta["clustering_info"] = diar.clustering_info
        if self.regist:
            meta["identification_details"] = ident_details
            meta["roster"] = {"n_voiceprints": len(voiceprints or {}), "labels": sorted(voiceprints or {}),
                              "n_diar_speakers": diar.n_speakers, "n_identified": sum(v is not None for v in identification.values())}
            if diar.raw_scores is not None and diar.roster_labels:
                spk_labels = [e["diarization_speaker"] for e in (diar.voiceprint_entries or [])]
                meta["raw_scores"] = raw_scores_table(spk_labels, diar.roster_labels, diar.raw_scores)
            meta["enrollment"] = enrollment
        result = {
            "uri": uri,
            "system": self.system,
            "mode": self.mode,
            "audio_s": audio.duration_s,
            "segments": segments,
            "words": out_words,
            "diarization_rttm": f"{uri}.rttm",
            "identification": identification,
            "timing": timing,
            "meta": meta,
        }
        centroids = None
        if diar.speaker_embeddings is not None and diar.speaker_labels is not None:
            centroids = {"uri": uri, "labels": diar.speaker_labels, "centroids": diar.speaker_embeddings,
                         "model_tag": self.diarizer.model_tag, "embedding_tag12": self.models_info.get("embedding_tag12"),
                         "extra": {"system": self.system, "mode": self.mode, "config_hash": meta["config_hash"],
                                   "fork_commit": meta["pyannote_fork"].get("commit"), "n_speakers": diar.n_speakers,
                                   "centroids_dtype": str(diar.speaker_embeddings.dtype),
                                   "source": "DiarizeOutput.speaker_embeddings (rows in speaker_diarization.labels() order)"}}
        self._n_runs += 1
        return result, rttm, centroids


def write_outputs(
    result: dict[str, Any],
    rttm: str | bytes,
    out_dir: str | os.PathLike,
    centroids: Optional[dict[str, Any]] = None,
    centroids_bytes: Optional[bytes] = None,
) -> tuple[Path, Path, Optional[Path]]:
    """Write ``<uri>.sdr.json``, ``<uri>.rttm`` (UTF-8, LF, strict JSON without NaN) and ``<uri>.centroids.npz``.

    ``rttm`` as ``bytes`` is copied verbatim (reuse mode); ``centroids`` is the payload returned by
    :meth:`OursWordAssign.run`, ``centroids_bytes`` an existing npz to copy.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rttm_path = out_dir / result["diarization_rttm"]
    if isinstance(rttm, (bytes, bytearray)):
        rttm_path.write_bytes(bytes(rttm))
    else:
        with open(rttm_path, "w", encoding="utf-8", newline="\n") as fp:
            fp.write(rttm)
    sdr_path = out_dir / f"{result['uri']}.sdr.json"
    with open(sdr_path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=1, allow_nan=False)
        fp.write("\n")
    npz_path: Optional[Path] = None
    if centroids is not None:
        npz_path = save_centroids(centroids_path(out_dir, result["uri"]), centroids["uri"], centroids["labels"], centroids["centroids"],
                                  centroids.get("model_tag"), centroids.get("embedding_tag12"), centroids.get("extra"))
    elif centroids_bytes:
        npz_path = centroids_path(out_dir, result["uri"])
        npz_path.write_bytes(centroids_bytes)
    return sdr_path, rttm_path, npz_path
