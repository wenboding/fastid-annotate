# The MIT License (MIT)
#
# Copyright (c) 2021-2025 CNRS
# Copyright (c) 2025- pyannoteAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Speaker identification layer on top of the community-1 diarization pipeline

* `Voiceprint` -- enrollment pipeline: one single-speaker clip in, one
  `VoiceprintOutput` out (PLAN section 5.1).
* `Identify` -- `SpeakerDiarization` subclass that overlays voiceprint matches
  on top of an untouched diarization (PLAN sections 5.2-5.5; decisions 5/6/11).

v1 scope (P4.1): `scoring="cosine"` only, no calibration, no AS-norm, no
thresholds.json. The `confidence` values produced here are an UNCALIBRATED
placeholder (`round(100 * (cosine + 1) / 2)`); proper calibration lands in
P4.3.
"""

import base64
import datetime
import hashlib
import json
import math
import os
import struct
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Text, Union

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from pyannote.audio import Audio, Inference, Model, Pipeline
from pyannote.audio.core.io import AudioFile
from pyannote.audio.core.plda import PLDA
from pyannote.audio.pipelines.speaker_diarization import (
    DiarizeOutput,
    SpeakerDiarization,
    batchify,
)
from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
from pyannote.audio.pipelines.utils import (
    PipelineModel,
    PipelinePLDA,
    SpeakerDiarizationMixin,
    get_model,
    get_plda,
)
from pyannote.audio.utils.signal import binarize

# ----------------------------------------------------------------------------------------
# model tag (PLAN section 5.1.8 + section 12 amendment: hash state_dict tensors)
# ----------------------------------------------------------------------------------------

EMBEDDING_MODEL_NAME = "wespeaker-voxceleb-resnet34-LM"

#: this fork only runs the embedding trunk in float32 for now; fp16 voiceprints
#: (P8) will carry "fp16" here and are NOT interchangeable with fp32 ones.
PRECISION = "fp32"


def hash_state_dict(model: torch.nn.Module) -> str:
    """SHA-256 over the model's state_dict tensors (sorted keys, raw bytes)

    Per PLAN section 12 ("Model tag"), the hash covers the *weights*, not the
    checkpoint file: for each key in sorted order, the UTF-8 key bytes followed
    by the raw native-order bytes (little-endian on all supported platforms) of the (CPU, contiguous) tensor.
    """
    hasher = hashlib.sha256()
    state_dict = model.state_dict()
    for key in sorted(state_dict.keys()):
        value = state_dict[key]
        if not isinstance(value, torch.Tensor):
            continue
        hasher.update(key.encode("utf-8"))
        array = value.detach().cpu().contiguous().numpy()
        hasher.update(np.ascontiguousarray(array).tobytes())
    return hasher.hexdigest()


def _resolve_plda_npz_path(plda_spec: Any) -> Optional[Path]:
    """Locate the raw `plda.npz` file referenced by a PLDA pipeline spec"""
    if isinstance(plda_spec, (str, Path)):
        path = Path(plda_spec)
        if path.is_file() and path.suffix == ".npz":
            return path
        if path.is_dir():
            candidate = path / "plda.npz"
            if candidate.is_file():
                return candidate
    elif isinstance(plda_spec, Mapping):
        checkpoint = plda_spec.get("checkpoint", None)
        if checkpoint is not None and os.path.isdir(str(checkpoint)):
            subfolder = plda_spec.get("subfolder", None)
            base = Path(str(checkpoint))
            candidate = (base / subfolder if subfolder else base) / "plda.npz"
            if candidate.is_file():
                return candidate
    return None


def hash_plda(plda_spec: Any, plda: Optional[PLDA] = None) -> str:
    """SHA-256 of `plda.npz` (file bytes), with a documented fallback

    When the spec does not resolve to a local `plda.npz` (e.g. a `PLDA`
    instance was passed directly), fall back to hashing the eigenvalue vector
    `psi` derived from it, prefixed with ``psi-`` so the two hash flavours can
    never collide silently. Both `Voiceprint` and `Identify` use this same
    helper, so tags stay comparable within this codebase.
    """
    path = _resolve_plda_npz_path(plda_spec)
    if path is not None:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    if plda is None:
        raise ValueError("cannot hash PLDA: no local plda.npz and no PLDA instance")
    psi = np.ascontiguousarray(plda._plda_psi, dtype=np.float64)
    return "psi-" + hashlib.sha256(psi.tobytes()).hexdigest()


def compute_model_tag(
    embedding_model: torch.nn.Module,
    plda_spec: Any,
    plda: Optional[PLDA] = None,
    precision: str = PRECISION,
) -> str:
    """Build the versioned model tag stored in every voiceprint

    Format (PLAN section 5.1.8)::

        wespeaker-voxceleb-resnet34-LM|weights:<sha256>|plda:<sha256>|precision:fp32
    """
    weights_hash = hash_state_dict(embedding_model)
    plda_hash = hash_plda(plda_spec, plda=plda)
    return (
        f"{EMBEDDING_MODEL_NAME}|weights:{weights_hash}"
        f"|plda:{plda_hash}|precision:{precision}"
    )


# ----------------------------------------------------------------------------------------
# VoiceprintOutput
# ----------------------------------------------------------------------------------------

#: PYVP v1 transport header: magic, version, reserved, emb_dim, plda_dim,
#: num_windows, quality (float32)
_PYVP_MAGIC = b"PYVP"
_PYVP_HEADER = struct.Struct("<4sBBHHIf")


@dataclass
class VoiceprintOutput:
    """Output of the `Voiceprint` enrollment pipeline

    Attributes
    ----------
    embedding : (dimension,) float32 np.ndarray
        UN-normalised mean of the kept windows' unit-length embedding vectors,
        so its norm carries the window agreement (norm quality term). Scoring
        must always re-normalise it.
    plda_sum : (lda_dimension,) float32 np.ndarray
        Sum of the kept windows' PLDA-space transforms (sufficient statistic
        for multi-observation PLDA scoring; unused by the v1 cosine backend).
    num_windows : int
        Number of windows that survived the cleaning / outlier steps.
    quality : float
        Overall quality in [0, 1] (provisional weighting; see
        `quality_components`). Below 0.3 a warning was emitted at enrollment.
    quality_components : dict
        Each term clipped to [0, 1]:
        * "norm": (||mean|| - 0.5) / 0.5, clipped;
        * "duration": min(clean_seconds, 10) / 10;
        * "overlap": 1 - overlap_ratio.
    model_tag : str
        See `compute_model_tag`. `Identify` refuses voiceprints whose tag
        (precision included) does not match its own models.
    version : int
        Storage format version (1).
    metadata : dict
        Extra provenance for the JSON sidecar (source duration, created-at,
        uri, ...). Not part of the base64 transport form.
    """

    embedding: np.ndarray
    plda_sum: np.ndarray
    num_windows: int
    quality: float
    quality_components: dict[str, float] = field(default_factory=dict)
    model_tag: str = ""
    version: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------ NPZ + JSON

    def save_npz(self, path: Union[str, Path]) -> None:
        """Save as versioned NPZ + JSON metadata sidecar (decision 10)

        `foo.npz` gets a `foo.json` sidecar next to it.
        """
        path = Path(path)
        np.savez(
            path,
            embedding=self.embedding.astype(np.float32),
            plda_sum=self.plda_sum.astype(np.float32),
            num_windows=np.int64(self.num_windows),
            quality=np.float32(self.quality),
            quality_components=np.frombuffer(
                json.dumps(self.quality_components, sort_keys=True).encode("utf-8"),
                dtype=np.uint8,
            ),
            model_tag=np.frombuffer(self.model_tag.encode("utf-8"), dtype=np.uint8),
            version=np.int64(self.version),
        )

        precision = self.model_tag.rsplit("precision:", 1)[-1] if self.model_tag else ""
        sidecar = {
            "model_tag": self.model_tag,
            "precision": precision,
            "version": self.version,
            "num_windows": self.num_windows,
            "quality": float(self.quality),
            "quality_components": self.quality_components,
            "created_at": self.metadata.get(
                "created_at",
                datetime.datetime.now(datetime.timezone.utc).isoformat(),
            ),
        }
        for key, value in self.metadata.items():
            sidecar.setdefault(key, value)
        with open(path.with_suffix(".json"), "w", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=2, sort_keys=True)

    @classmethod
    def load_npz(cls, path: Union[str, Path]) -> "VoiceprintOutput":
        """Load from the versioned NPZ (+ JSON sidecar when present)"""
        path = Path(path)
        with np.load(path) as data:
            version = int(data["version"])
            if version != 1:
                raise ValueError(f"unsupported voiceprint NPZ version: {version}")
            output = cls(
                embedding=np.asarray(data["embedding"], dtype=np.float32),
                plda_sum=np.asarray(data["plda_sum"], dtype=np.float32),
                num_windows=int(data["num_windows"]),
                quality=float(data["quality"]),
                quality_components=json.loads(
                    bytes(np.asarray(data["quality_components"], dtype=np.uint8)).decode(
                        "utf-8"
                    )
                ),
                model_tag=bytes(
                    np.asarray(data["model_tag"], dtype=np.uint8)
                ).decode("utf-8"),
                version=version,
            )
        sidecar_path = path.with_suffix(".json")
        if sidecar_path.is_file():
            with open(sidecar_path, "r", encoding="utf-8") as f:
                sidecar = json.load(f)
            output.metadata = {
                key: value
                for key, value in sidecar.items()
                if key
                not in (
                    "model_tag",
                    "precision",
                    "version",
                    "num_windows",
                    "quality",
                    "quality_components",
                )
            }
        return output

    # ------------------------------------------------------------------ transport

    def to_bytes(self) -> bytes:
        """PYVP v1 binary transport form (PLAN section 5.1.8)"""
        embedding = np.ascontiguousarray(self.embedding, dtype="<f4")
        plda_sum = np.ascontiguousarray(self.plda_sum, dtype="<f4")
        tag = self.model_tag.encode("utf-8")
        if len(tag) > 0xFFFF:
            raise ValueError("model tag too long for PYVP v1")
        header = _PYVP_HEADER.pack(
            _PYVP_MAGIC,
            self.version,
            0,
            embedding.shape[0],
            plda_sum.shape[0],
            self.num_windows,
            np.float32(self.quality),
        )
        return (
            header
            + embedding.tobytes()
            + plda_sum.tobytes()
            + struct.pack("<H", len(tag))
            + tag
        )

    def serialize(self) -> dict[str, str]:
        """Base64 transport form: ``{"voiceprint": <base64 PYVP v1>}``"""
        return {"voiceprint": base64.b64encode(self.to_bytes()).decode("ascii")}

    @classmethod
    def from_bytes(cls, blob: bytes) -> "VoiceprintOutput":
        if len(blob) < _PYVP_HEADER.size:
            raise ValueError("truncated PYVP blob")
        magic, version, _, emb_dim, plda_dim, num_windows, quality = (
            _PYVP_HEADER.unpack_from(blob, 0)
        )
        if magic != _PYVP_MAGIC:
            raise ValueError("not a PYVP voiceprint (bad magic)")
        if version != 1:
            raise ValueError(f"unsupported PYVP version: {version}")
        offset = _PYVP_HEADER.size
        embedding = np.frombuffer(blob, dtype="<f4", count=emb_dim, offset=offset)
        offset += 4 * emb_dim
        plda_sum = np.frombuffer(blob, dtype="<f4", count=plda_dim, offset=offset)
        offset += 4 * plda_dim
        (tag_length,) = struct.unpack_from("<H", blob, offset)
        offset += 2
        if offset + tag_length > len(blob):
            raise ValueError("truncated PYVP blob (model tag)")
        model_tag = blob[offset : offset + tag_length].decode("utf-8")
        if offset + tag_length != len(blob):
            raise ValueError("PYVP blob has trailing bytes")
        return cls(
            embedding=np.array(embedding, dtype=np.float32),
            plda_sum=np.array(plda_sum, dtype=np.float32),
            num_windows=int(num_windows),
            quality=float(quality),
            quality_components={},  # not part of the transport form
            model_tag=model_tag,
            version=int(version),
        )

    @classmethod
    def deserialize(
        cls, serialized: Union[str, Mapping, "VoiceprintOutput"]
    ) -> "VoiceprintOutput":
        """Rebuild a voiceprint from `serialize()` output (or base64 string)"""
        if isinstance(serialized, VoiceprintOutput):
            return serialized
        if isinstance(serialized, Mapping):
            serialized = serialized["voiceprint"]
        if not isinstance(serialized, str):
            raise TypeError(
                f"cannot deserialize voiceprint from {type(serialized).__name__}"
            )
        try:
            blob = base64.b64decode(serialized.encode("ascii"), validate=True)
        except Exception as e:
            raise ValueError(f"invalid base64 voiceprint: {e}") from e
        return cls.from_bytes(blob)


def _load_voiceprint(value: Any) -> VoiceprintOutput:
    """Accept VoiceprintOutput | base64 str | {"voiceprint": ...} | path to NPZ"""
    if isinstance(value, VoiceprintOutput):
        return value
    if isinstance(value, Mapping):
        return VoiceprintOutput.deserialize(value)
    if isinstance(value, Path):
        try:
            return VoiceprintOutput.load_npz(value)
        except (FileNotFoundError, OSError) as e:
            raise ValueError(f"cannot load voiceprint NPZ {value}: {e}") from e
    if isinstance(value, str):
        if value.endswith(".npz") or os.path.isfile(value):
            try:
                return VoiceprintOutput.load_npz(value)
            except (FileNotFoundError, OSError) as e:
                raise ValueError(f"cannot load voiceprint NPZ {value}: {e}") from e
        return VoiceprintOutput.deserialize(value)
    raise TypeError(f"unsupported voiceprint type: {type(value).__name__}")


# ----------------------------------------------------------------------------------------
# pure helpers (unit-testable without any model)
# ----------------------------------------------------------------------------------------


def validate_roster(
    labels: list[str],
    num_speakers: Optional[int] = None,
    min_speakers: Optional[int] = None,
    max_speakers: Optional[int] = None,
) -> None:
    """API-mirroring validation of the voiceprint roster (PLAN section 5.5)

    Raises
    ------
    ValueError
        * more than 50 voiceprints
        * a label starting with "SPEAKER_" (reserved for diarization)
        * `num_speakers` combined with `min_speakers` / `max_speakers`
        * more voiceprints than the allowed number of speakers
          (PLAN section 12: N_voiceprints > max_speakers)
    """
    if len(labels) > 50:
        raise ValueError(
            f"at most 50 voiceprints are supported (got {len(labels)})"
        )

    for label in labels:
        if label.startswith("SPEAKER_"):
            raise ValueError(
                f'voiceprint label "{label}" is invalid: the "SPEAKER_" prefix '
                f"is reserved for unmatched diarization speakers"
            )

    if num_speakers is not None and (
        min_speakers is not None or max_speakers is not None
    ):
        raise ValueError(
            "num_speakers is exclusive with min_speakers / max_speakers"
        )

    effective_max = num_speakers if num_speakers is not None else max_speakers
    if effective_max is not None and len(labels) > effective_max:
        raise ValueError(
            f"got {len(labels)} voiceprints but at most {effective_max} speakers "
            f"were requested (N_voiceprints > max_speakers)"
        )


def cosine_scores(
    centroids: np.ndarray, voiceprint_embeddings: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """v1 "cosine" scoring backend (PLAN section 5.2)

    Parameters
    ----------
    centroids : (K, dimension) np.ndarray
        Per-speaker centroids (`DiarizeOutput.speaker_embeddings` rows,
        raw means -- L2-normalised here).
    voiceprint_embeddings : (N, dimension) np.ndarray
        Voiceprint embeddings (un-normalised means of unit vectors --
        L2-normalised here).

    Returns
    -------
    raw_scores : (K, N) float32 np.ndarray
        Cosine similarities; NaN on rows whose centroid is (near) zero.
    confidence : (K, N) float64 np.ndarray
        UNCALIBRATED placeholder confidence `round(100 * (s + 1) / 2)`;
        0 on zero-centroid rows. Calibration lands in P4.3.
    eligible : (K,) bool np.ndarray
        False for zero-centroid rows (||c|| < 1e-6, e.g. padding), which must
        stay UNKNOWN (PLAN section 5.3).
    """
    centroids = np.asarray(centroids, dtype=np.float64)
    voiceprint_embeddings = np.asarray(voiceprint_embeddings, dtype=np.float64)

    K = centroids.shape[0]
    N = voiceprint_embeddings.shape[0]

    centroid_norms = np.linalg.norm(centroids, axis=1)
    eligible = centroid_norms >= 1e-6

    voiceprint_norms = np.linalg.norm(voiceprint_embeddings, axis=1)
    if np.any(voiceprint_norms < 1e-6):
        raise ValueError("voiceprint embedding has (near) zero norm")
    unit_voiceprints = voiceprint_embeddings / voiceprint_norms[:, None]

    raw_scores = np.full((K, N), np.nan, dtype=np.float32)
    if np.any(eligible) and N > 0:
        unit_centroids = (
            centroids[eligible] / centroid_norms[eligible][:, None]
        )
        raw_scores[eligible] = (unit_centroids @ unit_voiceprints.T).astype(
            np.float32
        )

    confidence = np.zeros((K, N), dtype=np.float64)
    if np.any(eligible) and N > 0:
        confidence[eligible] = np.round(
            100.0 * (raw_scores[eligible].astype(np.float64) + 1.0) / 2.0
        )

    return raw_scores, confidence, eligible


def match_voiceprints(
    confidence: np.ndarray,
    eligible: np.ndarray,
    matching_threshold: float = 0.0,
    exclusive: bool = True,
) -> dict[int, int]:
    """Assign diarized speakers to voiceprints (PLAN section 5.4)

    Parameters
    ----------
    confidence : (K, N) np.ndarray
        Confidence matrix (0-100 scale).
    eligible : (K,) bool np.ndarray
        Rows allowed to match (zero-centroid rows are excluded).
    matching_threshold : float, optional
        Pairs with confidence strictly below this value are rejected.
        Defaults to 0.0 (closed-set behaviour).
    exclusive : bool, optional
        When True (default), one-to-one Hungarian assignment
        (`linear_sum_assignment(maximize=True)`); K > N leaves speakers
        unmatched, N > K leaves voiceprints unused. When False, independent
        per-speaker argmax (`duplicates="keep"`: several speakers may match
        the same voiceprint).

    Returns
    -------
    matches : dict[int, int]
        Mapping from speaker row index to voiceprint column index.
    """
    confidence = np.asarray(confidence, dtype=np.float64)
    K, N = confidence.shape
    eligible = np.asarray(eligible, dtype=bool)

    matches: dict[int, int] = {}
    if N == 0 or K == 0 or not np.any(eligible):
        return matches

    eligible_rows = np.flatnonzero(eligible)

    if exclusive:
        sub = confidence[eligible_rows]
        rows, cols = linear_sum_assignment(sub, maximize=True)
        for r, c in zip(rows, cols):
            if sub[r, c] >= matching_threshold:
                matches[int(eligible_rows[r])] = int(c)
    else:
        for k in eligible_rows:
            n = int(np.argmax(confidence[k]))
            if confidence[k, n] >= matching_threshold:
                matches[int(k)] = n

    return matches


def display_mapping(
    labels: list[str],
    matched_labels: Mapping[str, str],
    unknown_label: Optional[str] = None,
) -> dict[str, str]:
    """Display labels for identification[] entries (decision 5)

    Matched speakers show their voiceprint label. Unmatched speakers keep
    their canonical `SPEAKER_XX` label unless `unknown_label` is set, in which
    case they are relabeled `{unknown_label}_00`, `{unknown_label}_01`, ... in
    `labels` order -- one per unmatched speaker, NEVER collapsed into a single
    label. This is display-only: the canonical diarization always keeps
    `SPEAKER_XX` + `match=null`.
    """
    mapping: dict[str, str] = {}
    unknown_index = 0
    for label in labels:
        if label in matched_labels:
            mapping[label] = matched_labels[label]
        elif unknown_label is not None:
            mapping[label] = f"{unknown_label}_{unknown_index:02d}"
            unknown_index += 1
        else:
            mapping[label] = label
    return mapping


def strip_annotation(file: AudioFile) -> AudioFile:
    """Shallow copy of `file` without the 'annotation' key

    `SpeakerDiarization.apply` renames hypothesized speakers to reference
    labels when `file["annotation"]` is present; identification must never see
    that (PLAN section 12: `optimal_mapping` belongs to the harness only).
    """
    if isinstance(file, Mapping) and "annotation" in file:
        return {key: value for key, value in file.items() if key != "annotation"}
    return file


# ----------------------------------------------------------------------------------------
# Voiceprint (enrollment)
# ----------------------------------------------------------------------------------------


class Voiceprint(Pipeline):
    """Voiceprint enrollment pipeline (PLAN section 5.1)

    Turns one single-speaker clip (<= `max_duration` seconds, low overlap)
    into a `VoiceprintOutput`.

    Steps
    -----
    1. decode with `Audio(16 kHz, downmix)`; clips longer than `max_duration`
       raise ValueError (or are truncated when `strict=False`);
    2. community-1 segmentation -> per-frame speaker count; a frame is clean
       iff exactly one speaker is active; overlap ratio > `max_overlap_ratio`
       raises (or warns when `strict=False`);
    3. `window_duration` / `window_step` windows via `unfold`; drop windows
       with < `min_clean_ratio` clean frames or fewer active samples than the
       embedding model's `min_num_samples`;
    4. embed windows with the SAME embedding wrapper the diarization pipeline
       uses (`PretrainedSpeakerEmbedding.__call__(waveforms, masks)`), batched;
    5. L2-normalise per window; leave-one-out cosine z-score outlier rejection
       (drop z < -`outlier_z`, always keep >= 3 windows);
    6. voiceprint embedding = UN-normalised mean of the kept unit vectors;
       `plda_sum` = sum of the kept windows' PLDA transforms;
    7. quality in [0, 1] from norm / clean-duration / overlap terms
       (provisional weights 0.5 / 0.3 / 0.2; warning below 0.3).

    Known mismatch (PLAN section 12): the diarization-side fbank CMN is
    computed over each full 10 s chunk regardless of mask, while enrollment
    windows are `window_duration` long -- prefer clips with natural pauses;
    the residual mismatch is accepted in v1.

    Parameters
    ----------
    embedding, segmentation, plda :
        Same formats as `SpeakerDiarization` (see
        `pyannote.audio.pipelines.utils.get_model` / `get_plda`).
    window_duration, window_step : float, optional
        Embedding windows, in seconds. Defaults to 3.0 / 1.5.
    min_clean_ratio : float, optional
        Minimum fraction of clean frames for a window to be kept. Defaults to 0.5.
    max_duration : float, optional
        Maximum clip duration in seconds. Defaults to 30.0.
    max_overlap_ratio : float, optional
        Maximum tolerated ratio of overlapped speech frames among speech
        frames. Defaults to 0.2.
    outlier_z : float, optional
        Leave-one-out cosine z-score below which a window is dropped.
        Defaults to 2.5 (i.e. drop z < -2.5).
    strict : bool, optional
        When False, over-long clips are truncated to `max_duration` and an
        excessive overlap ratio only warns. Defaults to True.
    token : str, optional
        Huggingface token (unused with local checkpoints).
    """

    def __init__(
        self,
        embedding: PipelineModel = {
            "checkpoint": "pyannote/speaker-diarization-community-1",
            "subfolder": "embedding",
        },
        segmentation: PipelineModel = {
            "checkpoint": "pyannote/speaker-diarization-community-1",
            "subfolder": "segmentation",
        },
        plda: PipelinePLDA = {
            "checkpoint": "pyannote/speaker-diarization-community-1",
            "subfolder": "plda",
        },
        window_duration: float = 3.0,
        window_step: float = 1.5,
        min_clean_ratio: float = 0.5,
        max_duration: float = 30.0,
        max_overlap_ratio: float = 0.2,
        outlier_z: float = 2.5,
        strict: bool = True,
        token: Union[Text, None] = None,
        cache_dir: Union[Path, Text, None] = None,
    ):
        super().__init__()

        self.window_duration = window_duration
        self.window_step = window_step
        self.min_clean_ratio = min_clean_ratio
        self.max_duration = max_duration
        self.max_overlap_ratio = max_overlap_ratio
        self.outlier_z = outlier_z
        self.strict = strict

        self.segmentation_model = segmentation
        model: Model = get_model(segmentation, token=token, cache_dir=cache_dir)
        segmentation_duration = model.specifications.duration
        self._segmentation = Inference(
            model,
            duration=segmentation_duration,
            step=0.1 * segmentation_duration,
            skip_aggregation=True,
            batch_size=32,
        )

        self.embedding = embedding
        self._embedding = PretrainedSpeakerEmbedding(
            embedding, token=token, cache_dir=cache_dir
        )
        self._audio = Audio(sample_rate=self._embedding.sample_rate, mono="downmix")

        self.plda = plda
        self._plda = get_plda(plda, token=token, cache_dir=cache_dir)

        self._model_tag: Optional[str] = None

    def default_parameters(self):
        return {}

    @property
    def model_tag(self) -> str:
        """Versioned model tag (computed once, cached)"""
        if self._model_tag is None:
            self._model_tag = compute_model_tag(
                self._embedding.model_, self.plda, plda=self._plda,
                precision=getattr(self._embedding, "precision", None) or PRECISION,
            )
        return self._model_tag

    def apply(self, file: AudioFile, hook: Optional[Callable] = None) -> VoiceprintOutput:
        """Enroll a voiceprint from a single-speaker clip

        Parameters
        ----------
        file : AudioFile
            Single-speaker clip (path, or {"waveform", "sample_rate"} mapping).
        hook : callable, optional
            Progress hook (steps: "segmentation", "embeddings").

        Returns
        -------
        voiceprint : VoiceprintOutput
        """
        sample_rate = self._audio.sample_rate

        # --- decode / normalize to mono 16 kHz float32, in memory ------------------
        if isinstance(file, Mapping) and "waveform" in file:
            waveform = file["waveform"]
            if isinstance(waveform, np.ndarray):
                waveform = torch.from_numpy(np.ascontiguousarray(waveform))
            if waveform.ndim == 1:
                waveform = waveform[None, :]
            if waveform.dtype != torch.float32:
                waveform = waveform.to(torch.float32)
            file = dict(file)
            file["waveform"] = waveform

        file = Audio.validate_file(file)

        if "waveform" not in file:
            file["waveform"], file["sample_rate"] = self._audio(file)
        else:
            waveform, sr = file["waveform"], file["sample_rate"]
            if (
                waveform.shape[0] != 1
                or sr != sample_rate
                or file.get("channel", None) is not None
            ):
                file["waveform"], file["sample_rate"] = (
                    self._audio.downmix_and_resample(
                        waveform, sr, channel=file.get("channel", None)
                    )
                )
        file.pop("channel", None)

        waveform: torch.Tensor = file["waveform"].cpu()
        num_samples = waveform.shape[1]
        source_duration = num_samples / sample_rate

        # --- duration policy --------------------------------------------------------
        if source_duration > self.max_duration + 1e-6:
            if self.strict:
                raise ValueError(
                    f"enrollment clip is {source_duration:.1f}s long, longer than "
                    f"max_duration={self.max_duration:g}s (pass strict=False to "
                    f"truncate instead)"
                )
            num_samples = int(self.max_duration * sample_rate)
            waveform = waveform[:, :num_samples]
            file["waveform"] = waveform

        window_size = int(round(self.window_duration * sample_rate))
        if num_samples < window_size:
            raise ValueError(
                f"enrollment clip is too short "
                f"({num_samples / sample_rate:.2f}s < {self.window_duration:g}s)"
            )

        hook = self.setup_hook(file, hook=hook)

        # --- segmentation -> per-frame speaker count -------------------------------
        segmentations = self._segmentation(file)
        hook("segmentation", segmentations)
        if self._segmentation.model.specifications.powerset:
            binarized = segmentations
        else:
            binarized = binarize(segmentations, onset=0.5, initial_state=False)

        frames = self._segmentation.model.receptive_field
        count = SpeakerDiarizationMixin.speaker_count(
            binarized, frames, warm_up=(0.0, 0.0)
        )
        counts = count.data[:, 0].astype(np.int64)

        num_speech_frames = int(np.sum(counts >= 1))
        num_overlap_frames = int(np.sum(counts >= 2))
        overlap_ratio = num_overlap_frames / max(num_speech_frames, 1)

        if num_speech_frames == 0:
            raise ValueError("no speech detected in enrollment clip")

        if overlap_ratio > self.max_overlap_ratio:
            message = (
                f"enrollment clip has {100 * overlap_ratio:.1f}% overlapped speech "
                f"(> {100 * self.max_overlap_ratio:g}%): the enrollment API expects "
                f"a single speaker without overlap"
            )
            if self.strict:
                raise ValueError(message)
            warnings.warn(message)

        clean = (counts == 1).astype(np.float32)
        frame_step = frames.step
        clean_seconds = float(np.sum(clean) * frame_step)

        # --- windows via unfold -----------------------------------------------------
        window_hop = int(round(self.window_step * sample_rate))
        windows = waveform[0].unfold(0, window_size, window_hop)
        # (num_windows, window_size)
        num_windows_total = windows.shape[0]

        frames_per_window = max(int(round(self.window_duration / frame_step)), 1)
        # first frame whose center falls after t=0
        frame_centers_offset = frames.start + frames.duration / 2

        min_num_samples = self._embedding.min_num_samples

        kept_waveforms: list[torch.Tensor] = []
        kept_masks: list[torch.Tensor] = []
        for w in range(num_windows_total):
            t0 = w * self.window_step
            f0 = max(
                int(math.ceil((t0 - frame_centers_offset) / frame_step)), 0
            )
            window_clean = np.zeros(frames_per_window, dtype=np.float32)
            chunk = clean[f0 : f0 + frames_per_window]
            window_clean[: len(chunk)] = chunk

            clean_ratio = float(np.mean(window_clean))
            active_samples = float(np.sum(window_clean)) * frame_step * sample_rate

            if clean_ratio < self.min_clean_ratio:
                continue
            if active_samples < min_num_samples:
                continue

            kept_waveforms.append(windows[w][None])
            kept_masks.append(torch.from_numpy(window_clean))

        if len(kept_waveforms) == 0:
            raise ValueError(
                "no usable enrollment window: every window had less than "
                f"{100 * self.min_clean_ratio:g}% clean (single-speaker) frames"
            )

        # --- embed windows (same wrapper as the diarization pipeline) --------------
        batch_size = 32
        num_batches = math.ceil(len(kept_waveforms) / batch_size)
        window_embeddings: list[np.ndarray] = []
        hook("embeddings", None, total=num_batches, completed=0)
        for i, batch in enumerate(
            batchify(zip(kept_waveforms, kept_masks), batch_size=batch_size,
                     fillvalue=(None, None)),
            1,
        ):
            waveforms, masks = zip(*filter(lambda b: b[0] is not None, batch))
            waveform_batch = torch.stack(waveforms)
            # (batch, 1, window_size)
            mask_batch = torch.stack(masks)
            # (batch, frames_per_window)
            embedding_batch = self._embedding(waveform_batch, masks=mask_batch)
            window_embeddings.append(embedding_batch)
            hook("embeddings", embedding_batch, total=num_batches, completed=i)

        raw_embeddings = np.vstack(window_embeddings).astype(np.float64)
        # guard against NaN rows (mask too small for the model)
        valid = ~np.any(np.isnan(raw_embeddings), axis=1)
        raw_embeddings = raw_embeddings[valid]
        if raw_embeddings.shape[0] == 0:
            raise ValueError("embedding extraction failed on every window")

        norms = np.linalg.norm(raw_embeddings, axis=1)
        positive = norms >= 1e-6
        raw_embeddings = raw_embeddings[positive]
        norms = norms[positive]
        unit_embeddings = raw_embeddings / norms[:, None]

        # --- leave-one-out cosine z-score outlier rejection -------------------------
        n = unit_embeddings.shape[0]
        keep = np.ones(n, dtype=bool)
        if n >= 4:
            total = np.sum(unit_embeddings, axis=0)
            scores = np.empty(n)
            for i in range(n):
                other = total - unit_embeddings[i]
                other_norm = np.linalg.norm(other)
                scores[i] = (
                    float(unit_embeddings[i] @ (other / other_norm))
                    if other_norm >= 1e-6
                    else 0.0
                )
            std = float(np.std(scores))
            if std > 1e-8:
                z = (scores - float(np.mean(scores))) / std
                keep = z >= -self.outlier_z
                if int(np.sum(keep)) < 3:
                    keep = np.zeros(n, dtype=bool)
                    keep[np.argsort(z)[-3:]] = True

        kept_unit = unit_embeddings[keep]
        kept_raw = raw_embeddings[keep]
        num_windows = int(kept_unit.shape[0])

        # --- centroid (un-normalised mean of unit vectors) + PLDA statistics --------
        mean_vector = np.mean(kept_unit, axis=0)
        embedding = mean_vector.astype(np.float32)

        plda_sum = np.sum(self._plda(kept_raw), axis=0).astype(np.float32)

        # --- quality (each term clipped to [0, 1]; weights provisional) --------------
        mean_norm = float(np.linalg.norm(mean_vector))
        quality_components = {
            "norm": float(np.clip((mean_norm - 0.5) / 0.5, 0.0, 1.0)),
            "duration": float(np.clip(min(clean_seconds, 10.0) / 10.0, 0.0, 1.0)),
            "overlap": float(np.clip(1.0 - overlap_ratio, 0.0, 1.0)),
        }
        quality = float(
            0.5 * quality_components["norm"]
            + 0.3 * quality_components["duration"]
            + 0.2 * quality_components["overlap"]
        )
        if quality < 0.3:
            warnings.warn(
                f"low-quality voiceprint (quality={quality:.2f} < 0.3): "
                f"components={quality_components}"
            )

        return VoiceprintOutput(
            embedding=embedding,
            plda_sum=plda_sum,
            num_windows=num_windows,
            quality=quality,
            quality_components=quality_components,
            model_tag=self.model_tag,
            version=1,
            metadata={
                "uri": str(file.get("uri", "")),
                "source_duration": round(source_duration, 3),
                "clean_seconds": round(clean_seconds, 3),
                "overlap_ratio": round(overlap_ratio, 4),
                "num_windows_total": num_windows_total,
                "created_at": datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat(),
                "provenance": "pyannote.audio Voiceprint v1",
            },
        )


# ----------------------------------------------------------------------------------------
# Identify
# ----------------------------------------------------------------------------------------


@dataclass
class IdentifyOutput(DiarizeOutput):
    """Diarization output + identification overlay (PLAN section 5.5)

    Identification is an OVERLAY ONLY (decision 6): `speaker_diarization`,
    `exclusive_speaker_diarization`, `speaker_embeddings`, `clustering` and
    `chunk_embeddings` are exactly what a plain `SpeakerDiarization` run
    produces -- never changed, merged or split by voiceprint matches.

    Attributes (in addition to `DiarizeOutput`)
    ----------
    identification : list of dict
        One entry per speech turn of `speaker_diarization`:
        {"speaker": display label (voiceprint label when matched, otherwise
        SPEAKER_XX or UNKNOWN_XX in display mode), "start", "end",
        "match": voiceprint label or None,
        "diarization_speaker": canonical SPEAKER_XX}.
    voiceprints : list of dict
        One entry per diarized speaker:
        {"diarization_speaker", "speaker", "match", "confidence",
        "raw_score", "reason"} -- `reason` is None for matched speakers,
        otherwise "no_embedding" (zero centroid), "below_threshold" or
        "not_assigned".
    confidence_matrix : (K, N) np.ndarray
        UNCALIBRATED placeholder confidence `round(100 * (cosine + 1) / 2)`
        (calibration lands in P4.3); rows follow
        `speaker_diarization.labels()` order, columns the voiceprint
        insertion order. Zero-centroid rows are all 0.
    raw_scores : (K, N) np.ndarray
        Raw cosine similarities (NaN on zero-centroid rows).
    clustering_info : dict
        Copy of `clustering.info` diagnostics, plus roster diagnostics
        ("num_voiceprints", "roster_undercount").
    """

    identification: list[dict] = field(default_factory=list)
    voiceprints: list[dict] = field(default_factory=list)
    confidence_matrix: Optional[np.ndarray] = None
    raw_scores: Optional[np.ndarray] = None
    clustering_info: dict[str, Any] = field(default_factory=dict)

    def serialize(self) -> dict[str, Any]:
        """Serialize with the API's camelCase keys (PLAN section 5.5)"""
        base = super().serialize()

        def _clean(value):
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, float) and not math.isfinite(value):
                return None
            return value

        identification = [
            {
                "start": entry["start"],
                "end": entry["end"],
                "speaker": entry["speaker"],
                "match": entry["match"],
                "diarizationSpeaker": entry["diarization_speaker"],
            }
            for entry in self.identification
        ]

        voiceprints = [
            {
                "diarizationSpeaker": entry["diarization_speaker"],
                "speaker": entry["speaker"],
                "match": entry["match"],
                "confidence": _clean(entry["confidence"]),
                "rawScore": _clean(entry["raw_score"]),
                "reason": entry["reason"],
            }
            for entry in self.voiceprints
        ]

        confidence_matrix = (
            None
            if self.confidence_matrix is None
            else [[int(v) for v in row] for row in self.confidence_matrix]
        )
        raw_scores = (
            None
            if self.raw_scores is None
            else [
                [None if not math.isfinite(float(v)) else float(v) for v in row]
                for row in self.raw_scores
            ]
        )

        return {
            "diarization": base["diarization"],
            "exclusiveDiarization": base["exclusive_diarization"],
            "identification": identification,
            "voiceprints": voiceprints,
            "confidenceMatrix": confidence_matrix,
            "rawScores": raw_scores,
            "clusteringInfo": {
                key: _clean(value) for key, value in self.clustering_info.items()
            },
        }


class Identify(SpeakerDiarization):
    """Speaker identification pipeline (diarize, then match voiceprints)

    Runs the parent `SpeakerDiarization` untouched, then scores each diarized
    speaker's centroid against the enrolled voiceprints and overlays the
    matches (decision 6: overlay only -- the diarization itself is
    byte-identical to a plain `SpeakerDiarization` run).

    v1 (P4.1) limitations
    ---------------------
    * `scoring="cosine"` only; `calibration` / `asnorm_cohort` must be None
      (they land in P4.3);
    * `duplicates="keep"` only (`"merge"` reserved for a later iteration);
    * confidence values are an UNCALIBRATED placeholder
      `round(100 * (cosine + 1) / 2)`;
    * when `num_speakers` / `min_speakers` / `max_speakers` trigger the KMeans
      fallback inside the clustering step, identities are scored on KMeans
      centroids (documented behaviour, PLAN section 12).

    Parameters (in addition to `SpeakerDiarization`)
    ----------
    scoring : {"cosine"}, optional
        Scoring backend. Only "cosine" in v1.
    calibration, asnorm_cohort : None
        Reserved for P4.3; must be None in v1.
    unknown_label : str, optional
        When set (e.g. "UNKNOWN"), unmatched speakers get display labels
        `{unknown_label}_00`, `{unknown_label}_01`, ... in the
        `identification` entries -- distinct unknown speakers are NEVER
        collapsed, and `diarization_speaker` always keeps the canonical
        `SPEAKER_XX` (decision 5). Defaults to None (unmatched speakers
        display their `SPEAKER_XX` label).
    duplicates : {"keep"}, optional
        Only "keep" in v1.
    prior : float, optional
        Target prior for the (future) calibrated confidence. Stored but
        unused in v1. Defaults to 0.5.
    """

    def __init__(
        self,
        *,
        scoring: str = "cosine",
        calibration: Any = None,
        asnorm_cohort: Any = None,
        unknown_label: Optional[str] = None,
        duplicates: str = "keep",
        prior: float = 0.5,
        **speaker_diarization_kwargs,
    ):
        if speaker_diarization_kwargs.get("legacy", False):
            raise ValueError("Identify does not support legacy=True")

        super().__init__(**speaker_diarization_kwargs)

        if scoring != "cosine":
            raise ValueError(
                f'only scoring="cosine" is supported in v1 (got "{scoring}")'
            )
        if calibration is not None:
            raise ValueError(
                "calibration is not available yet (lands in P4.3); pass None"
            )
        if asnorm_cohort is not None:
            raise ValueError(
                "asnorm_cohort is not available yet (lands in P4.3); pass None"
            )
        if duplicates != "keep":
            raise ValueError(
                f'only duplicates="keep" is supported in v1 (got "{duplicates}")'
            )
        if not hasattr(self, "_embedding"):
            raise ValueError(
                "Identify requires an embedding-based clustering "
                "(OracleClustering is not supported)"
            )

        self.scoring = scoring
        self.calibration = calibration
        self.asnorm_cohort = asnorm_cohort
        self.unknown_label = unknown_label
        self.duplicates = duplicates
        self.prior = prior

        self._identify_model_tag: Optional[str] = None

    @property
    def model_tag(self) -> str:
        """Versioned model tag (computed once, cached)"""
        if self._identify_model_tag is None:
            self._identify_model_tag = compute_model_tag(
                self._embedding.model_, self.plda, plda=self._plda,
                precision=getattr(self._embedding, "precision", None) or PRECISION,
            )
        return self._identify_model_tag

    def apply(
        self,
        file: AudioFile,
        voiceprints: Mapping[str, Union[str, Path, VoiceprintOutput, Mapping]] = None,
        exclusive_matching: bool = True,
        matching_threshold: float = 0.0,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        operating_point: Optional[str] = None,
        confidence: bool = False,
        turn_level_confidence: bool = False,
        exclusive: bool = False,
        hook: Optional[Callable] = None,
    ) -> IdentifyOutput:
        """Diarize `file` and match diarized speakers against `voiceprints`

        Parameters
        ----------
        file : AudioFile
            Processed file. Its 'annotation' key (if any) is stripped before
            diarization so hypothesized speakers keep canonical SPEAKER_XX
            labels.
        voiceprints : dict
            {label: voiceprint} with at most 50 entries; labels must not start
            with "SPEAKER_". Each voiceprint may be a `VoiceprintOutput`, a
            base64 string (or `serialize()` dict), or a path to a saved NPZ.
        exclusive_matching : bool, optional
            One-to-one Hungarian assignment (default). When False, independent
            per-speaker argmax (several speakers may match the same
            voiceprint).
        matching_threshold : float, optional
            0-100 scale; assigned pairs below it are rejected. Defaults to 0
            (closed-set behaviour).
        num_speakers, min_speakers, max_speakers : int, optional
            Forwarded to diarization. `num_speakers` is exclusive with
            min/max; more voiceprints than the allowed number of speakers
            raises ValueError.
        hook : callable, optional
            Same as `SpeakerDiarization.apply`.

        Returns
        -------
        output : IdentifyOutput
        """
        if operating_point is not None or confidence or turn_level_confidence or exclusive:
            raise NotImplementedError(
                "operating_point / confidence / turn_level_confidence / exclusive "
                "land with calibration in P4.3 (PLAN section 9)"
            )

        if voiceprints is None:
            voiceprints = {}

        # --- validate + deserialize the roster --------------------------------------
        labels = list(voiceprints.keys())
        validate_roster(
            labels,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        if self.unknown_label is not None:
            prefix = f"{self.unknown_label}_"
            for label in labels:
                if label == self.unknown_label or label.startswith(prefix):
                    raise ValueError(
                        f'voiceprint label "{label}" collides with the configured '
                        f'unknown_label "{self.unknown_label}"'
                    )

        roster: dict[str, VoiceprintOutput] = {
            label: _load_voiceprint(value) for label, value in voiceprints.items()
        }

        expected_tag = self.model_tag
        for label, voiceprint in roster.items():
            if voiceprint.model_tag != expected_tag:
                raise ValueError(
                    f'voiceprint "{label}" was enrolled with a different model '
                    f"(tag mismatch, precision included):\n"
                    f"  voiceprint: {voiceprint.model_tag}\n"
                    f"  pipeline:   {expected_tag}"
                )

        # --- diarize (overlay only: reference annotation must not leak) -------------
        output: DiarizeOutput = super().apply(
            strip_annotation(file),
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            hook=hook,
        )

        speaker_labels = list(output.speaker_diarization.labels())
        K = len(speaker_labels)
        N = len(roster)

        if output.speaker_embeddings is None:
            # OracleClustering-style output cannot be scored
            raise ValueError(
                "diarization produced no speaker embeddings; "
                "Identify cannot score voiceprints"
            )

        centroids = np.asarray(output.speaker_embeddings)

        voiceprint_matrix = (
            np.stack([roster[label].embedding for label in labels])
            if N > 0
            else np.zeros((0, centroids.shape[1] if centroids.size else 0))
        )

        # --- score + assign ----------------------------------------------------------
        raw_scores, confidence, eligible = cosine_scores(centroids, voiceprint_matrix)

        # review 2026-08-31: assign on the UNROUNDED confidence so near-ties are
        # resolved by the actual cosine, not integer-bucket arbitration; the
        # reported per-pair confidence stays the rounded matrix.
        confidence_precise = np.zeros_like(confidence)
        if confidence.size and np.any(eligible):
            confidence_precise[eligible] = (
                100.0 * (raw_scores[eligible].astype(np.float64) + 1.0) / 2.0
            )

        matches = match_voiceprints(
            confidence_precise,
            eligible,
            matching_threshold=matching_threshold,
            exclusive=exclusive_matching,
        )
        # {speaker row -> voiceprint column}
        matched_labels = {
            speaker_labels[k]: labels[n] for k, n in matches.items()
        }

        # --- roster diagnostics (decision 11: warn only) -----------------------------
        clustering_info: dict[str, Any] = (
            dict(output.clustering.info) if output.clustering is not None else {}
        )
        clustering_info["num_voiceprints"] = N
        clustering_info["roster_undercount"] = K < N
        if K < N:
            warnings.warn(
                f"diarization found {K} speaker(s) but {N} voiceprint(s) were "
                f"provided (roster undercount): some voiceprints cannot be "
                f"matched. v1 never reshapes the diarization (decision 11)."
            )

        # --- display labels (decision 5: display-only, never collapsed) --------------
        display = display_mapping(
            speaker_labels, matched_labels, unknown_label=self.unknown_label
        )

        # --- identification[] (one entry per speech turn) ----------------------------
        identification = []
        for speech_turn, _, speaker in output.speaker_diarization.itertracks(
            yield_label=True
        ):
            identification.append(
                {
                    "speaker": display[speaker],
                    "start": round(speech_turn.start, 3),
                    "end": round(speech_turn.end, 3),
                    "match": matched_labels.get(speaker, None),
                    "diarization_speaker": speaker,
                }
            )

        # --- voiceprints[] (one entry per diarized speaker) --------------------------
        voiceprint_entries = []
        for k, speaker in enumerate(speaker_labels):
            match = matched_labels.get(speaker, None)
            if match is not None:
                n = matches[k]
                entry_confidence = int(confidence[k, n])
                entry_raw = float(raw_scores[k, n])
                reason = None
            else:
                entry_confidence = None
                entry_raw = None
                if not eligible[k]:
                    reason = "no_embedding"
                elif N == 0:
                    reason = "not_assigned"
                else:
                    best = int(np.argmax(confidence[k]))
                    if confidence[k, best] < matching_threshold:
                        reason = "below_threshold"
                    else:
                        reason = "not_assigned"
            voiceprint_entries.append(
                {
                    "diarization_speaker": speaker,
                    "speaker": display[speaker],
                    "match": match,
                    "confidence": entry_confidence,
                    "raw_score": entry_raw,
                    "reason": reason,
                }
            )

        return IdentifyOutput(
            speaker_diarization=output.speaker_diarization,
            exclusive_speaker_diarization=output.exclusive_speaker_diarization,
            speaker_embeddings=output.speaker_embeddings,
            clustering=output.clustering,
            chunk_embeddings=output.chunk_embeddings,
            identification=identification,
            voiceprints=voiceprint_entries,
            confidence_matrix=confidence,
            raw_scores=raw_scores,
            clustering_info=clustering_info,
        )
