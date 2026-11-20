"""community-1 fork diarization (fast+E defaults) and the ``Identify`` overlay, from the LOCAL model dir.

The pipeline is built from ``<model_dir>/config.yaml`` with the ``$model/<sub>`` references expanded to the
local checkpoint the way ``Pipeline.from_pretrained`` does (``_expand_model_refs`` / ``build_config`` are
copies of the harness's ``pyeval/run.py`` logic: this repo must not import the harness).

Defaults (FORMATS.md §6, "community-1 fork fast+E (V2 off)"): constructor kwargs ``fast_embeddings=True,
segmentation_batch_size=128`` on top of the shipped config (``VBxClustering``, ``embedding_exclude_overlap``,
``embedding_batch_size 32``; instantiated ``clustering: threshold 0.6 / Fa 0.07 / Fb 0.8``,
``segmentation.min_duration_off 0.0``). ``counting_v2=True`` switches to ``VBxClusteringV2`` with
``min_cluster_mass 2, min_cluster_duration 3.0, min_active_ratio 0.2``. No min/max speakers (lead decision).

``identify=True`` loads ``pyannote.audio.pipelines.Identify`` with the SAME kwargs (it subclasses
``SpeakerDiarization`` and runs it untouched: overlay only), so the diarization is byte-identical between the
no-regist and registration modes. ``calibration`` / ``operating_point`` are not implemented in the fork
(they raise); thresholding is done afterwards in :mod:`wpf.identify`.
"""

from __future__ import annotations

import base64
import copy
import io
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

from wpf.env import default_model_config, git_state, pkg_version, prepare_environment, sha256_file

DIARIZATION_CLASS = "pyannote.audio.pipelines.SpeakerDiarization"
IDENTIFY_CLASS = "pyannote.audio.pipelines.Identify"

#: fast+E (levers A-E of the fork): per-chunk embedding path + large segmentation batches.
DEFAULT_PIPELINE_KWARGS: dict[str, Any] = {"fast_embeddings": True, "segmentation_batch_size": 128}

#: ``--counting-v2``: VBxClusteringV2 instantiated parameters (min_active_ratio is REQUIRED with V2).
V2_CLUSTERING = "VBxClusteringV2"
V2_CLUSTERING_PARAMS: dict[str, Any] = {
    "threshold": 0.6, "Fa": 0.07, "Fb": 0.8,
    "min_cluster_mass": 2, "min_cluster_duration": 3.0, "min_active_ratio": 0.2,
}


# ----------------------------------------------------------------------------------- config

def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursive dict merge (override wins); returns a new dict."""
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _expand_model_refs(obj: Any, model_dir: Path, token: Optional[str] = None) -> Any:
    """Replace ``$model/<sub>`` strings the way ``Pipeline.from_pretrained`` does for local checkpoints."""
    if isinstance(obj, dict):
        return {k: _expand_model_refs(v, model_dir, token) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_model_refs(v, model_dir, token) for v in obj]
    if isinstance(obj, str) and obj.startswith("$model/"):
        return {
            "checkpoint": str(model_dir),
            "revision": None,
            "subfolder": "/".join(obj.split("/")[1:]),
            "token": token,
            "cache_dir": None,
        }
    return obj


def read_model_config(model_config_path: Path) -> dict[str, Any]:
    with open(model_config_path, "r", encoding="utf-8") as fp:
        return yaml.safe_load(fp)


def build_config(
    model_config_path: Path,
    pipeline_kwargs: Optional[dict[str, Any]] = None,
    params: Optional[dict[str, Any]] = None,
    pipeline_class: Optional[str] = None,
    expand: bool = True,
) -> dict[str, Any]:
    """Load ``config.yaml`` and apply constructor / instantiated-parameter overrides.

    With ``expand`` the ``$model`` references are replaced by the local model directory (so the working
    directory does not matter); without it the config stays portable (used for the config hash).
    """
    cfg_path = Path(model_config_path)
    config = read_model_config(cfg_path)
    if expand:
        config = _expand_model_refs(config, cfg_path.parent)
    pipeline = config.setdefault("pipeline", {})
    if pipeline_class:
        pipeline["name"] = pipeline_class
    pp = pipeline.setdefault("params", {})
    pp.update(pipeline_kwargs or {})
    if params:
        config["params"] = deep_merge(config.get("params", {}) or {}, params)
    return config


def resolve_overrides(counting_v2: bool = False, pipeline_kwargs: Optional[dict[str, Any]] = None,
                      params: Optional[dict[str, Any]] = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Constructor kwargs + instantiated params for (fast+E, optional V2 counting) plus user overrides."""
    kw = dict(DEFAULT_PIPELINE_KWARGS)
    pr: dict[str, Any] = {}
    if counting_v2:
        kw["clustering"] = V2_CLUSTERING
        pr["clustering"] = dict(V2_CLUSTERING_PARAMS)
    kw.update(pipeline_kwargs or {})
    if params:
        pr = deep_merge(pr, params)
    return kw, pr


def _json_scalar(v: Any) -> Any:
    """numpy scalars -> python; non-finite floats -> their string form (strict JSON has no inf/nan)."""
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and not np.isfinite(v):
        return str(v)
    return v


def rttm_text(annotation: Any) -> str:
    """``Annotation.write_rttm`` serialisation (LF, 3-decimal times) as a string."""
    buf = io.StringIO()
    annotation.write_rttm(buf)
    return buf.getvalue()


# ----------------------------------------------------------------------------------- runner

@dataclass
class DiarizeResult:
    speaker_diarization: Any                  # pyannote.core.Annotation
    exclusive_speaker_diarization: Any        # pyannote.core.Annotation (no overlaps)
    diar_s: float
    n_speakers: int
    clustering_info: dict[str, Any] = field(default_factory=dict)
    voiceprint_entries: Optional[list[dict[str, Any]]] = None   # Identify only: one entry per diarized speaker
    raw_scores: Optional[np.ndarray] = None                      # Identify only: (K, N) cosine matrix
    roster_labels: Optional[list[str]] = None
    speaker_embeddings: Optional[np.ndarray] = None              # (K, D) centroids in speaker_labels order (saved as npz)
    speaker_labels: Optional[list[str]] = None                   # speaker_diarization.labels() (sorted SPEAKER_XX)


class Diarizer:
    """Loads the pipeline once; :meth:`run` diarizes an in-memory file (CUDA-synchronised timing)."""

    def __init__(
        self,
        model_config: str | Path | None = None,
        counting_v2: bool = False,
        identify: bool = False,
        device: str = "cuda",
        pipeline_kwargs: Optional[dict[str, Any]] = None,
        params: Optional[dict[str, Any]] = None,
    ):
        prepare_environment()
        import torch
        from pyannote.audio import Pipeline

        self._torch = torch
        cfg_path = Path(model_config) if model_config else default_model_config()
        if cfg_path is None or not Path(cfg_path).is_file():
            raise FileNotFoundError(f"model config.yaml not found: {cfg_path} (set WPF_WORK_DIR or --model-config)")
        self.model_config_path = Path(cfg_path).resolve()
        self.model_dir = self.model_config_path.parent
        self.counting_v2 = bool(counting_v2)
        self.identify = bool(identify)
        self.pipeline_kwargs, self.params = resolve_overrides(counting_v2, pipeline_kwargs, params)
        self.pipeline_class = IDENTIFY_CLASS if identify else DIARIZATION_CLASS
        config = build_config(self.model_config_path, self.pipeline_kwargs, self.params, self.pipeline_class)

        t0 = time.perf_counter()
        pipeline = Pipeline.from_pretrained(config)
        if pipeline is None:
            raise RuntimeError("Pipeline.from_pretrained returned None")
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        pipeline.to(self.device)
        # versioned model tag (weights + PLDA + precision) every voiceprint must carry; Identify computes it
        # itself, for SpeakerDiarization we call the same fork function so saved centroids carry it too
        if identify:
            self.model_tag: str = pipeline.model_tag
        else:
            from pyannote.audio.pipelines.speaker_identification import PRECISION, compute_model_tag

            self.model_tag = compute_model_tag(pipeline._embedding.model_, pipeline.plda, plda=pipeline._plda,
                                               precision=getattr(pipeline._embedding, "precision", None) or PRECISION)
        self.pipeline = pipeline
        self.load_s = time.perf_counter() - t0

        self.portable_config = build_config(self.model_config_path, self.pipeline_kwargs, self.params,
                                            self.pipeline_class, expand=False)
        self.parameters = pipeline.parameters(instantiated=True)

    # ------------------------------------------------------------------------------ description
    def _sync(self) -> None:
        if self.device.type == "cuda":
            self._torch.cuda.synchronize()

    def fork_state(self) -> dict[str, Any]:
        import pyannote.audio as pa

        pa_file = Path(pa.__file__).resolve()
        repo = pa_file.parents[3]  # <repo>/src/pyannote/audio/__init__.py
        return {"path": str(repo), "version": getattr(pa, "__version__", None) or pkg_version("pyannote.audio"),
                **git_state(repo)}

    def models(self) -> dict[str, Any]:
        emb = self.model_dir / "embedding" / "pytorch_model.bin"
        emb_sha = sha256_file(emb)
        return {
            "model_dir": str(self.model_dir),
            "config_yaml_sha256": sha256_file(self.model_config_path),
            "segmentation_sha256": sha256_file(self.model_dir / "segmentation" / "pytorch_model.bin"),
            "embedding_sha256": emb_sha,
            "embedding_tag12": emb_sha[:12] if emb_sha else None,
            "plda_sha256": sha256_file(self.model_dir / "plda" / "plda.npz"),
            "xvec_transform_sha256": sha256_file(self.model_dir / "plda" / "xvec_transform.npz"),
            "identify_model_tag": self.model_tag,
        }

    def describe(self) -> str:
        fork = self.fork_state()
        flags = ", ".join(f"{k}={v}" for k, v in self.pipeline_kwargs.items())
        v2 = " + VBxClusteringV2 counting" if self.counting_v2 else " (V2 off)"
        cls = "Identify overlay" if self.identify else "SpeakerDiarization"
        return f"community-1 fork {fork.get('commit')} fast+E ({flags}){v2}, {cls}, pyannote.audio {fork.get('version')}"

    # ------------------------------------------------------------------------------ inference
    def run(self, file: dict[str, Any], voiceprints: Optional[dict[str, Any]] = None) -> DiarizeResult:
        """``file`` = ``{"waveform", "sample_rate", "uri"}``; ``voiceprints`` = ``{name: bytes|b64|VoiceprintOutput}``.

        Registration modes need ``identify=True`` and a non-empty roster; the fork then runs the closed-set
        Hungarian matching (``exclusive_matching=True, matching_threshold=0.0``) after the (untouched)
        diarization. Its raw-score entries are returned for :func:`wpf.identify.apply_operating_point`.
        """
        self._sync()
        t0 = time.perf_counter()
        if voiceprints:
            if not self.identify:
                raise ValueError("voiceprints given but the pipeline was loaded with identify=False")
            # the fork accepts VoiceprintOutput / base64 PYVP strings / paths, not raw bytes
            roster = {name: (base64.b64encode(v).decode("ascii") if isinstance(v, (bytes, bytearray)) else v)
                      for name, v in voiceprints.items()}
            out = self.pipeline.apply(dict(file), voiceprints=roster, exclusive_matching=True,
                                      matching_threshold=0.0)
        else:
            if self.identify:
                raise ValueError("identify=True pipeline needs a non-empty voiceprint roster")
            out = self.pipeline.apply(dict(file))
        self._sync()
        diar_s = time.perf_counter() - t0

        info = dict(getattr(out, "clustering_info", None) or {})
        if not info and getattr(out, "clustering", None) is not None:
            info = dict(getattr(out.clustering, "info", {}) or {})
        info = {k: _json_scalar(v) for k, v in info.items() if isinstance(v, (int, float, str, bool, type(None), np.generic))}
        return DiarizeResult(
            speaker_diarization=out.speaker_diarization,
            exclusive_speaker_diarization=out.exclusive_speaker_diarization,
            diar_s=diar_s,
            n_speakers=len(out.speaker_diarization.labels()),
            clustering_info=info,
            voiceprint_entries=[dict(e) for e in out.voiceprints] if voiceprints else None,
            raw_scores=np.asarray(out.raw_scores) if voiceprints and getattr(out, "raw_scores", None) is not None else None,
            roster_labels=list(voiceprints.keys()) if voiceprints else None,
            speaker_embeddings=np.asarray(out.speaker_embeddings) if getattr(out, "speaker_embeddings", None) is not None else None,
            speaker_labels=list(out.speaker_diarization.labels()),
        )
