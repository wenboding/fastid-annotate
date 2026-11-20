"""Tests for lever A: `SpeakerDiarization._ensure_waveform` (feat/speed-preload)

* path input vs in-memory dict on the pinned 16 kHz WAV -> identical RTTM string,
  identical `hard_clusters`, max|delta| chunk embeddings == 0 (same batching now)
* stale `channel` key on an in-memory stereo 44.1 kHz tensor works and equals the
  pre-downmixed equivalent (core/io.py in-memory crop would otherwise re-apply it)
* float64 numpy input works (cast to float32 torch)
* GPU-resident waveform input works
* 44.1 kHz WAV path vs whole-file-resampled dict: identical speaker count and
  `hard_clusters`; RTTM differences are logged, not failed (soft check, PLAN 4.4)
* `legacy=True` path unchanged

Run from the worktree root with its `src/` on PYTHONPATH, e.g.

    PYTHONPATH=src python -m pytest -q tests/test_preload.py

The pipeline tests need the local `models/speaker-diarization-community-1`
checkpoint and the private 3-min crop; they are skipped when missing.
"""

import os
from pathlib import Path

# Windows: point torchcodec to the FFmpeg DLLs BEFORE pyannote.audio is imported
_WORK_DIR = Path(__file__).resolve().parents[3]  # .../pyannote_work
_FFMPEG_DLL_DIR = _WORK_DIR / "ffmpeg71" / "bin"
if _FFMPEG_DLL_DIR.is_dir():
    os.environ.setdefault("PYANNOTE_FFMPEG_DLL_DIR", str(_FFMPEG_DLL_DIR))
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import shutil
import subprocess
import warnings

import numpy as np
import pytest
import torch
import torchaudio
from pyannote.core import Annotation

from pyannote.audio import Audio
from pyannote.audio.pipelines.speaker_diarization import (
    DiarizeOutput,
    SpeakerDiarization,
)

MODEL_CONFIG = _WORK_DIR / "models" / "speaker-diarization-community-1" / "config.yaml"
TEST_WAV = _WORK_DIR / "data" / "private" / "wav" / "test" / "private_rec_r1_crop3min.wav"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

needs_assets = pytest.mark.skipif(
    not (MODEL_CONFIG.is_file() and TEST_WAV.is_file()),
    reason="local community-1 checkpoint or test wav missing",
)


# ----------------------------------------------------------------------------------------
# helpers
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


def _rttm(annotation: Annotation) -> str:
    lines = []
    for segment, _, label in annotation.itertracks(yield_label=True):
        lines.append(
            f"SPEAKER {annotation.uri} 1 {segment.start:.3f} {segment.duration:.3f} "
            f"<NA> <NA> {label} <NA> <NA>"
        )
    return "\n".join(lines) + "\n"


def _assert_chunk_embeddings_identical(a: np.ndarray, b: np.ndarray):
    assert a.shape == b.shape
    assert np.array_equal(np.isnan(a), np.isnan(b))
    valid = ~np.isnan(a)
    assert np.max(np.abs(a[valid] - b[valid])) == 0.0


def _find_ffmpeg():
    local = _WORK_DIR / "ffmpeg71" / "bin" / "ffmpeg.exe"
    if local.is_file():
        return str(local)
    return shutil.which("ffmpeg")


# ----------------------------------------------------------------------------------------
# fixtures
# ----------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def pipeline():
    if not (MODEL_CONFIG.is_file() and TEST_WAV.is_file()):
        pytest.skip("local community-1 checkpoint or test wav missing")
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained(str(MODEL_CONFIG))
    pipe.to(DEVICE)
    return pipe


@pytest.fixture(scope="module")
def ref(pipeline):
    """Reference run: in-memory mono 16 kHz dict (the primary interface)."""
    file = _load_wav(TEST_WAV)
    file["uri"] = TEST_WAV.stem
    output = pipeline(dict(file))
    return {"file": file, "output": output}


@pytest.fixture(scope="module")
def wav44(tmp_path_factory):
    """44.1 kHz mono PCM16 WAV created from the pinned 16 kHz crop with ffmpeg."""
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg not available")
    out = tmp_path_factory.mktemp("preload") / (TEST_WAV.stem + "_44k.wav")
    subprocess.run(
        [ffmpeg, "-y", "-i", str(TEST_WAV), "-ac", "1", "-ar", "44100",
         "-sample_fmt", "s16", str(out)],
        check=True, capture_output=True,
    )
    return out


# ----------------------------------------------------------------------------------------
# synthetic (no model needed)
# ----------------------------------------------------------------------------------------


def test_ensure_waveform_synthetic():
    pipe = SpeakerDiarization.__new__(SpeakerDiarization)  # no models needed
    pipe._audio = Audio(sample_rate=16000, mono="downmix")

    sr = 44100
    t = np.arange(sr, dtype=np.float64) / sr
    stereo = np.stack([np.sin(2 * np.pi * 440 * t), np.zeros_like(t)])

    # numpy float64 stereo 44.1 kHz + stale channel key
    file = {"waveform": stereo, "sample_rate": sr, "channel": 0, "uri": "synthetic"}
    out = pipe._ensure_waveform(file)
    assert out is file
    wf = file["waveform"]
    assert isinstance(wf, torch.Tensor) and wf.dtype == torch.float32
    assert wf.ndim == 2 and wf.shape[0] == 1
    assert file["sample_rate"] == 16000
    assert "channel" not in file

    # equals the reference one-shot op (same order: cast, then channel+downmix+resample)
    ref_wf, ref_sr = pipe._audio.downmix_and_resample(
        torch.from_numpy(stereo).to(torch.float32), sr, channel=0
    )
    assert ref_sr == 16000
    assert torch.equal(wf, ref_wf)

    # already-normalized input is a strict no-op (same tensor object, no copy)
    pipe._ensure_waveform(file)
    assert file["waveform"] is wf

    # 1-D float32 numpy -> (1, num_samples) torch
    file = {"waveform": np.zeros(16000, dtype=np.float32), "sample_rate": 16000}
    pipe._ensure_waveform(file)
    assert isinstance(file["waveform"], torch.Tensor)
    assert file["waveform"].shape == (1, 16000)

    # no `_audio` (OracleClustering): untouched pass-through
    bare = SpeakerDiarization.__new__(SpeakerDiarization)
    f = {"waveform": torch.zeros(1, 10), "sample_rate": 8000, "channel": 1}
    assert bare._ensure_waveform(f) is f
    assert f["sample_rate"] == 8000 and f["channel"] == 1


# ----------------------------------------------------------------------------------------
# real pipeline
# ----------------------------------------------------------------------------------------


@needs_assets
def test_path_equals_in_memory(pipeline, ref):
    """(1) file-path input == in-memory dict input, bit-exact."""
    out_path: DiarizeOutput = pipeline(str(TEST_WAV))
    out_mem: DiarizeOutput = ref["output"]

    assert _rttm(out_path.speaker_diarization) == _rttm(out_mem.speaker_diarization)
    assert _rttm(out_path.exclusive_speaker_diarization) == _rttm(
        out_mem.exclusive_speaker_diarization
    )
    assert np.array_equal(
        out_path.clustering.hard_clusters, out_mem.clustering.hard_clusters
    )
    _assert_chunk_embeddings_identical(out_path.chunk_embeddings, out_mem.chunk_embeddings)
    assert np.array_equal(out_path.speaker_embeddings, out_mem.speaker_embeddings)


@needs_assets
def test_stale_channel_key(pipeline, ref):
    """(2) stereo 44.1 kHz in-memory tensor with a stale `channel` key."""
    mono16 = ref["file"]["waveform"]
    audio44 = torchaudio.functional.resample(mono16, 16000, 44100)
    stereo44 = torch.cat([audio44, torch.zeros_like(audio44)], dim=0)

    file = {
        "waveform": stereo44.clone(),
        "sample_rate": 44100,
        "channel": 0,
        "uri": TEST_WAV.stem,
    }
    out_stale: DiarizeOutput = pipeline(file)

    # normalized in place: mono 16 kHz float32, channel key consumed
    assert "channel" not in file
    wf = file["waveform"]
    assert isinstance(wf, torch.Tensor)
    assert wf.shape[0] == 1 and wf.dtype == torch.float32
    assert file["sample_rate"] == 16000

    # pre-downmixed equivalent
    wf_eq, sr_eq = pipeline._audio.downmix_and_resample(stereo44, 44100, channel=0)
    out_eq: DiarizeOutput = pipeline(
        {"waveform": wf_eq, "sample_rate": sr_eq, "uri": TEST_WAV.stem}
    )

    assert _rttm(out_stale.speaker_diarization) == _rttm(out_eq.speaker_diarization)
    assert np.array_equal(
        out_stale.clustering.hard_clusters, out_eq.clustering.hard_clusters
    )
    _assert_chunk_embeddings_identical(out_stale.chunk_embeddings, out_eq.chunk_embeddings)


@needs_assets
def test_float64_numpy_input(pipeline, ref):
    """(3) float64 numpy waveform works and matches the float32 torch run."""
    wf64 = ref["file"]["waveform"].numpy().astype(np.float64)
    file = {"waveform": wf64, "sample_rate": 16000, "uri": TEST_WAV.stem}
    output: DiarizeOutput = pipeline(file)

    assert isinstance(file["waveform"], torch.Tensor)
    assert file["waveform"].dtype == torch.float32

    out_mem: DiarizeOutput = ref["output"]
    assert _rttm(output.speaker_diarization) == _rttm(out_mem.speaker_diarization)
    assert np.array_equal(
        output.clustering.hard_clusters, out_mem.clustering.hard_clusters
    )
    _assert_chunk_embeddings_identical(output.chunk_embeddings, out_mem.chunk_embeddings)


@needs_assets
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gpu_tensor_input(pipeline, ref):
    """GPU-resident waveform accepted (PLAN 12 fast-path input handling)."""
    file = {
        "waveform": ref["file"]["waveform"].to(DEVICE),
        "sample_rate": 16000,
        "uri": TEST_WAV.stem,
    }
    output: DiarizeOutput = pipeline(file)

    out_mem: DiarizeOutput = ref["output"]
    assert _rttm(output.speaker_diarization) == _rttm(out_mem.speaker_diarization)
    assert np.array_equal(
        output.clustering.hard_clusters, out_mem.clustering.hard_clusters
    )
    _assert_chunk_embeddings_identical(output.chunk_embeddings, out_mem.chunk_embeddings)


@needs_assets
def test_resampled_path_vs_whole_file_dict(pipeline, wav44):
    """(4) 44.1 kHz WAV path vs whole-file-resampled dict (soft check on RTTM)."""
    out_path: DiarizeOutput = pipeline(str(wav44))

    file44 = _load_wav(wav44)
    assert file44["sample_rate"] == 44100
    wf, sr = pipeline._audio.downmix_and_resample(
        file44["waveform"], file44["sample_rate"]
    )
    out_mem: DiarizeOutput = pipeline(
        {"waveform": wf, "sample_rate": sr, "uri": wav44.stem}
    )

    # hard requirements: same speaker count, same hard clusters
    assert len(out_path.speaker_diarization.labels()) == len(
        out_mem.speaker_diarization.labels()
    )
    assert np.array_equal(
        out_path.clustering.hard_clusters, out_mem.clustering.hard_clusters
    )

    # soft check: log any RTTM difference, do not fail (PLAN 4.4, lever A on
    # resampled sources)
    rttm_path = _rttm(out_path.speaker_diarization)
    rttm_mem = _rttm(out_mem.speaker_diarization)
    if rttm_path != rttm_mem:
        diff = [
            f"< {a}    > {b}"
            for a, b in zip(rttm_path.splitlines(), rttm_mem.splitlines())
            if a != b
        ]
        warnings.warn(
            "RTTM differs between 44.1 kHz path and whole-file-resampled dict "
            f"({len(diff)} line(s)):\n" + "\n".join(diff[:20])
        )


@needs_assets
def test_legacy_path_unchanged(pipeline, ref, monkeypatch):
    """(5) legacy=True still returns an Annotation, identical to the default run."""
    monkeypatch.setattr(pipeline, "legacy", True)
    output = pipeline(str(TEST_WAV))
    assert isinstance(output, Annotation)
    assert _rttm(output) == _rttm(ref["output"].speaker_diarization)
