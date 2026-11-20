"""Tests for the output-preserving plumbing (feat/plumbing)

* `ClusteringArtifacts` / `DiarizeOutput.clustering` / `DiarizeOutput.chunk_embeddings`
* `BaseClustering.clean_frame_counts` == what `filter_embeddings` computes
* `TimingHook(cuda_sync=True)` records the "clustering" / "reconstruction" steps
* `legacy=True` still returns an `Annotation`; the early-return path still works
* `PYANNOTE_FFMPEG_DLL_DIR` import guard in `pyannote.audio.core.io`

Run from the worktree root with its `src/` on PYTHONPATH, e.g.

    PYTHONPATH=src python -m pytest -q tests/test_plumbing.py

The pipeline tests need the local `models/speaker-diarization-community-1` checkpoint and
the private 3-min crop; they are skipped when those files are missing.
"""

import os
from pathlib import Path

# Windows: point torchcodec to the FFmpeg DLLs BEFORE pyannote.audio is imported
# (exercises the import guard in pyannote.audio.core.io)
_WORK_DIR = Path(__file__).resolve().parents[3]  # .../pyannote_work
_FFMPEG_DLL_DIR = _WORK_DIR / "ffmpeg71" / "bin"
if _FFMPEG_DLL_DIR.is_dir():
    os.environ.setdefault("PYANNOTE_FFMPEG_DLL_DIR", str(_FFMPEG_DLL_DIR))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pytest
import torch
from pyannote.core import Annotation, SlidingWindow, SlidingWindowFeature

from pyannote.audio.core import io as pa_io
from pyannote.audio.pipelines.clustering import (
    AgglomerativeClustering,
    BaseClustering,
    Clustering,
)
from pyannote.audio.pipelines.speaker_diarization import (
    ClusteringArtifacts,
    DiarizeOutput,
)
from pyannote.audio.pipelines.utils.hook import ArtifactHook, Hooks, TimingHook

MODEL_CONFIG = _WORK_DIR / "models" / "speaker-diarization-community-1" / "config.yaml"
TEST_WAV = _WORK_DIR / "data" / "private" / "wav" / "test" / "private_rec_r1_crop3min.wav"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

needs_assets = pytest.mark.skipif(
    not (MODEL_CONFIG.is_file() and TEST_WAV.is_file()),
    reason="local community-1 checkpoint or test wav missing",
)


# ----------------------------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------------------------


def _load_wav(path: Path) -> dict:
    import wave

    with wave.open(str(path), "rb") as w:
        assert w.getsampwidth() == 2, "expected PCM16"
        n_channels, sr = w.getnchannels(), w.getframerate()
        frames = w.readframes(w.getnframes())
    data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    data = data.reshape(-1, n_channels).mean(axis=1)
    return {"waveform": torch.from_numpy(data)[None], "sample_rate": sr}


@pytest.fixture(scope="module")
def pipeline():
    if not (MODEL_CONFIG.is_file() and TEST_WAV.is_file()):
        pytest.skip("local community-1 checkpoint or test wav missing")
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained(str(MODEL_CONFIG))
    pipe.to(DEVICE)
    return pipe


@pytest.fixture(scope="module")
def diarized(pipeline):
    """Run the pipeline once on the 3-min crop with timing / artifact hooks."""
    file = _load_wav(TEST_WAV)
    file["uri"] = "private_rec_r1_crop3min"
    timing = TimingHook(cuda_sync=True)
    with Hooks(timing, ArtifactHook("segmentation", "embeddings", "clustering")) as hook:
        output = pipeline(file, hook=hook)
    return {"file": file, "output": output, "timing": timing}


# ----------------------------------------------------------------------------------------
# synthetic (no model needed)
# ----------------------------------------------------------------------------------------


def _synthetic_segmentations(seed: int = 0, num_chunks: int = 12, num_frames: int = 50):
    rng = np.random.default_rng(seed)
    data = (rng.random((num_chunks, num_frames, 3)) < 0.4).astype(np.float32)
    data[0] = 0.0  # inactive chunk
    data[1, :, :] = 1.0  # fully overlapping chunk (no clean frame)
    window = SlidingWindow(start=0.0, duration=10.0, step=1.0)
    return SlidingWindowFeature(data, window)


def test_clean_frame_counts_matches_filter_embeddings():
    clustering = AgglomerativeClustering()
    segmentations = _synthetic_segmentations()
    num_chunks, num_frames, num_speakers = segmentations.data.shape

    counts = clustering.clean_frame_counts(segmentations)
    assert counts.shape == (num_chunks, num_speakers)
    assert np.issubdtype(counts.dtype, np.integer)

    # reference implementation (4.0.7 filter_embeddings body)
    single_active = np.sum(segmentations.data, axis=2, keepdims=True) == 1
    expected = np.sum(segmentations.data * single_active, axis=1)
    assert np.array_equal(counts, expected)
    assert counts[0].sum() == 0 and counts[1].sum() == 0

    # selection made by filter_embeddings == selection derived from the counts
    rng = np.random.default_rng(1)
    embeddings = rng.standard_normal((num_chunks, num_speakers, 8))
    embeddings[3, 1] = np.nan  # invalid embedding
    for ratio in (0.0, 0.2, 0.5):
        _, chunk_idx, speaker_idx = clustering.filter_embeddings(
            embeddings, segmentations=segmentations, min_active_ratio=ratio
        )
        active = counts >= ratio * num_frames
        valid = ~np.any(np.isnan(embeddings), axis=2)
        exp_chunk, exp_speaker = np.where(active & valid)
        assert np.array_equal(chunk_idx, exp_chunk)
        assert np.array_equal(speaker_idx, exp_speaker)


def test_min_active_ratio_is_plain_attribute():
    for name in ("AgglomerativeClustering", "KMeansClustering", "OracleClustering"):
        clustering = Clustering[name].value()
        assert isinstance(clustering, BaseClustering)
        assert clustering.min_active_ratio == 0.2
        assert "min_active_ratio" not in clustering.parameters()
        assert "min_active_ratio" not in clustering.parameters(instantiated=True)


def test_timing_hook_exit_without_calls():
    # pipeline failed before any hook call: __exit__ must not raise
    with TimingHook() as hook:
        pass
    assert set(hook.processing_time) == {"total"}

    # step started but never completed
    file = {}
    with pytest.raises(RuntimeError):
        with TimingHook(cuda_sync=True) as hook:
            hook("segmentation", None, file=file, total=3, completed=0)
            raise RuntimeError("boom")
    assert "segmentation" in file["timing"]
    assert file["timing"]["segmentation"] >= 0.0

    # completed / total None calls are ignored
    file = {}
    with TimingHook() as hook:
        hook("segmentation", "artefact", file=file)
    assert set(file["timing"]) == {"total"}


def test_diarize_output_defaults():
    out = DiarizeOutput(
        speaker_diarization=Annotation(uri="x"),
        exclusive_speaker_diarization=Annotation(uri="x"),
    )
    assert out.speaker_embeddings is None
    assert out.clustering is None
    assert out.chunk_embeddings is None
    assert set(out.serialize()) == {"diarization", "exclusive_diarization"}


@pytest.mark.skipif(os.name != "nt", reason="DLL directories are a Windows feature")
def test_ffmpeg_dll_dir_import_guard():
    dll_dir = os.environ.get("PYANNOTE_FFMPEG_DLL_DIR")
    if not (dll_dir and os.path.isdir(dll_dir)):
        pytest.skip("PYANNOTE_FFMPEG_DLL_DIR not set to a directory")
    assert pa_io._ffmpeg_dll_handle is not None
    assert pa_io.TORCHCODEC_AVAILABLE


# ----------------------------------------------------------------------------------------
# real pipeline
# ----------------------------------------------------------------------------------------


@needs_assets
def test_clustering_artifacts_shapes(diarized):
    output: DiarizeOutput = diarized["output"]
    file = diarized["file"]
    assert isinstance(output, DiarizeOutput)

    artifacts = output.clustering
    assert isinstance(artifacts, ClusteringArtifacts)
    assert file["artifact"]["clustering"] is not output.clustering  # ArtifactHook deep-copies
    assert isinstance(file["artifact"]["clustering"], ClusteringArtifacts)

    chunk_embeddings = output.chunk_embeddings
    num_chunks, local_num_speakers, dimension = chunk_embeddings.shape
    assert local_num_speakers == 3 and dimension == 256
    assert np.array_equal(chunk_embeddings, file["artifact"]["embeddings"], equal_nan=True)

    K = artifacts.info["K"]
    assert artifacts.hard_clusters.shape == (num_chunks, 3)
    assert np.issubdtype(artifacts.hard_clusters.dtype, np.integer)
    assert artifacts.soft_clusters.shape == (num_chunks, 3, K)
    assert artifacts.centroids_raw.shape == (K, 256)
    assert artifacts.num_clean_frames.shape == (num_chunks, 3)
    assert np.issubdtype(artifacts.num_clean_frames.dtype, np.integer)
    assert not np.any(np.isnan(artifacts.centroids_raw))

    for key in ("num_train_embeddings", "K", "min_active_ratio"):
        assert key in artifacts.info
    assert artifacts.info["min_active_ratio"] == 0.2
    assert 0 < artifacts.info["num_train_embeddings"] <= num_chunks * 3
    assert K >= 1 and np.max(artifacts.hard_clusters) + 1 <= K

    # speaker_embeddings rows are a re-ordering (possibly zero-padded) of centroids_raw
    labels = output.speaker_diarization.labels()
    assert output.speaker_embeddings.shape == (len(labels), 256)
    for row in output.speaker_embeddings:
        assert np.all(row == 0) or any(np.array_equal(row, c) for c in artifacts.centroids_raw)


@needs_assets
def test_num_clean_frames_matches_filter_embeddings(diarized, pipeline):
    output: DiarizeOutput = diarized["output"]
    segmentations = diarized["file"]["artifact"]["segmentation"]
    _, num_frames, _ = segmentations.data.shape

    counts = pipeline.clustering.clean_frame_counts(segmentations)
    assert np.array_equal(counts, output.clustering.num_clean_frames)

    single_active = np.sum(segmentations.data, axis=2, keepdims=True) == 1
    expected = np.sum(segmentations.data * single_active, axis=1)
    assert np.array_equal(counts, expected)

    ratio = pipeline.clustering.min_active_ratio
    train, chunk_idx, speaker_idx = pipeline.clustering.filter_embeddings(
        output.chunk_embeddings, segmentations=segmentations, min_active_ratio=ratio
    )
    active = counts >= ratio * num_frames
    valid = ~np.any(np.isnan(output.chunk_embeddings), axis=2)
    exp_chunk, exp_speaker = np.where(active & valid)
    assert np.array_equal(chunk_idx, exp_chunk) and np.array_equal(speaker_idx, exp_speaker)
    assert train.shape[0] == output.clustering.info["num_train_embeddings"]


@needs_assets
def test_timing_hook_records_new_steps(diarized):
    timing = diarized["timing"]
    file = diarized["file"]
    assert timing.cuda_sync is True
    recorded = file["timing"]
    assert recorded is timing.processing_time
    for step in ("total", "segmentation", "embeddings", "clustering", "reconstruction"):
        assert step in recorded, step
        assert recorded[step] >= 0.0
    assert recorded["clustering"] + recorded["reconstruction"] < recorded["total"]


@needs_assets
def test_legacy_returns_annotation(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "legacy", True)
    file = _load_wav(TEST_WAV)
    file["uri"] = "legacy"
    output = pipeline(file)
    assert isinstance(output, Annotation)
    assert len(output.labels()) >= 1


@needs_assets
def test_early_return_on_silence(pipeline, monkeypatch):
    silent = {"waveform": torch.zeros(1, 5 * 16000), "sample_rate": 16000, "uri": "silent"}
    steps = []

    def hook(step_name, step_artifact, file=None, total=None, completed=None):
        steps.append(step_name)

    output = pipeline(dict(silent), hook=hook)
    assert isinstance(output, DiarizeOutput)
    assert len(output.speaker_diarization) == 0
    assert len(output.exclusive_speaker_diarization) == 0
    assert output.speaker_embeddings.shape == (0, 256)
    assert output.clustering is None
    assert output.chunk_embeddings is None
    assert "clustering" not in steps and "embeddings" not in steps

    monkeypatch.setattr(pipeline, "legacy", True)
    legacy = pipeline(dict(silent))
    assert isinstance(legacy, Annotation) and len(legacy) == 0
