"""Tests for the fast per-chunk embedding path (feat/speed-fast-embeddings, levers B/C/D)

* fast vs legacy bit-exactness on the private 3-min crop AND the full VC Coach R1 file
  (identical RTTM strings, `hard_clusters`, chunk embeddings max|delta| <= 1e-5 (decision 2026-08-31: diagnostic bound),
  centroids equal)
* unfold-vs-`Audio.crop` sample alignment (including the zero-padded tail chunk)
* an all-zero-mask slot inside an active chunk equals `inactive_embedding` exactly
* fully-inactive chunks (crafted silence) are skipped and filled with `inactive_embedding`
* flag off -> `_get_embeddings_per_pair` used, hook totals equal the 4.0.7 values
* fast path falls back to the legacy path when `file["waveform"]` is absent (path input)

Run from the worktree root with its `src/` on PYTHONPATH:

    PYTHONPATH=src python -m pytest -q tests/test_fast_embeddings.py

The pipeline tests need the local `models/speaker-diarization-community-1` checkpoint and
the private wav files; they are skipped when those are missing.
"""

import io
import math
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

import numpy as np
import pytest
import torch
from pyannote.core import Segment

from pyannote.audio import Audio
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization

MODEL_CONFIG = _WORK_DIR / "models" / "speaker-diarization-community-1" / "config.yaml"
CROP_WAV = _WORK_DIR / "data" / "private" / "wav" / "test" / "private_rec_r1_crop3min.wav"
FULL_WAV = _WORK_DIR / "data" / "private" / "wav" / "private_rec_r1.wav"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAMPLE_RATE = 16000
WINDOW_SIZE = 160000  # 10 s window
STEP_SIZE = 16000  # 1 s step (segmentation_step 0.1 x 10 s)

needs_assets = pytest.mark.skipif(
    not (MODEL_CONFIG.is_file() and CROP_WAV.is_file() and FULL_WAV.is_file()),
    reason="local community-1 checkpoint or private wavs missing",
)


# ----------------------------------------------------------------------------------------
# helpers / fixtures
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


def _rttm(annotation) -> str:
    sio = io.StringIO()
    annotation.write_rttm(sio)
    return sio.getvalue()


class TotalsHook:
    """Record hook call counts / totals; keep the final artifact of chosen steps."""

    def __init__(self, capture=("segmentation",)):
        self.capture = tuple(capture)
        self.totals: dict = {}
        self.calls: dict = {}
        self.artifacts: dict = {}

    def __call__(self, step, artifact, file=None, total=None, completed=None):
        self.calls[step] = self.calls.get(step, 0) + 1
        if total is not None:
            self.totals[step] = int(total)
        if completed is None and artifact is not None and step in self.capture:
            data = getattr(artifact, "data", artifact)
            if isinstance(data, np.ndarray):
                self.artifacts[step] = np.array(data, copy=True)


@pytest.fixture(scope="module")
def pipeline():
    if not (MODEL_CONFIG.is_file() and CROP_WAV.is_file()):
        pytest.skip("local community-1 checkpoint or test wav missing")
    from pyannote.audio import Pipeline

    pipe = Pipeline.from_pretrained(str(MODEL_CONFIG))
    pipe.to(DEVICE)
    return pipe


def _run(pipeline, file_dict: dict, fast: bool):
    pipeline.fast_embeddings = fast
    try:
        hook = TotalsHook()
        file = dict(file_dict)
        output = pipeline(file, hook=hook)
        return output, hook
    finally:
        pipeline.fast_embeddings = False


@pytest.fixture(scope="module")
def crop_runs(pipeline):
    file = _load_wav(CROP_WAV)
    file["uri"] = "private_rec_r1_crop3min"
    return {"legacy": _run(pipeline, file, fast=False), "fast": _run(pipeline, file, fast=True)}


@pytest.fixture(scope="module")
def full_runs(pipeline):
    if not FULL_WAV.is_file():
        pytest.skip("full private wav missing")
    file = _load_wav(FULL_WAV)
    file["uri"] = "private_rec_r1"
    return {"legacy": _run(pipeline, file, fast=False), "fast": _run(pipeline, file, fast=True)}


def _assert_equivalent(legacy, fast, label: str) -> float:
    """PLAN 4.4 / 8.6 output-preserving identity between two DiarizeOutput objects."""
    assert _rttm(legacy.speaker_diarization) == _rttm(fast.speaker_diarization), (
        f"{label}: RTTM differs"
    )
    assert _rttm(legacy.exclusive_speaker_diarization) == _rttm(
        fast.exclusive_speaker_diarization
    ), f"{label}: exclusive RTTM differs"
    assert np.array_equal(
        legacy.clustering.hard_clusters, fast.clustering.hard_clusters
    ), f"{label}: hard_clusters differ"
    assert legacy.chunk_embeddings.shape == fast.chunk_embeddings.shape
    delta = float(np.max(np.abs(legacy.chunk_embeddings - fast.chunk_embeddings)))
    assert delta <= 1e-5, f"{label}: max|delta chunk_embeddings| = {delta}"  # decision 2026-08-31: <=1e-5 diagnostic (cuDNN batch-position drift; outputs identity-gated)
    if delta == 0.0:
        assert np.array_equal(legacy.speaker_embeddings, fast.speaker_embeddings), (
            f"{label}: centroids differ although embeddings are bit-exact"
        )
    else:
        cdelta = float(np.max(np.abs(legacy.speaker_embeddings - fast.speaker_embeddings)))
        assert cdelta <= 1e-6, f"{label}: max|delta centroids| = {cdelta}"
    print(f"\n[{label}] max|delta chunk_embeddings| = {delta:.3e}")
    return delta


# ----------------------------------------------------------------------------------------
# model-level: split-forward API and the inactive-embedding constant
# ----------------------------------------------------------------------------------------


@needs_assets
def test_supports_split_forward(pipeline):
    emb = pipeline._embedding
    assert emb.supports_split_forward is True
    inactive = emb.inactive_embedding
    assert inactive.shape == (emb.dimension,)
    assert inactive.device.type == emb.device.type
    assert not torch.isnan(inactive).any()


@needs_assets
def test_zero_mask_slot_equals_inactive_embedding(pipeline):
    """(c) an all-zero-mask slot inside an active chunk == inactive_embedding, exactly."""
    emb = pipeline._embedding
    inactive = emb.inactive_embedding
    g = torch.Generator().manual_seed(0)
    waveforms = 0.1 * torch.randn(2, 1, WINDOW_SIZE, generator=g)
    masks = (torch.rand(2, 3, 589, generator=g) > 0.5).float()
    masks[:, 1, :] = 0.0  # inactive slot inside an active chunk
    frames = emb.forward_frames(waveforms)
    out = emb.forward_embedding(frames, masks)
    assert out.shape == (2, 3, emb.dimension)
    assert torch.equal(out[0, 1], inactive)
    assert torch.equal(out[1, 1], inactive)
    assert not torch.equal(out[0, 0], inactive)

    # pooling of all-zero weights is input-independent: the constant is seg_1(0),
    # i.e. exactly the seg_1 bias for two_emb_layer=False checkpoints
    resnet = emb.model_.resnet
    if isinstance(resnet.seg_2, torch.nn.Identity):
        assert torch.equal(inactive, resnet.seg_1.bias.detach())


@needs_assets
def test_unfold_matches_crop():
    """(b) unfold slices equal Audio.crop samples exactly (incl. the padded tail)."""
    file = _load_wav(CROP_WAV)
    wav = file["waveform"][:, :-3000]  # force a zero-padded tail chunk
    num_samples = wav.shape[1]
    num_complete = (num_samples - WINDOW_SIZE) // STEP_SIZE + 1
    num_chunks = num_complete + 1  # one partial chunk beyond the end
    target = (num_chunks - 1) * STEP_SIZE + WINDOW_SIZE
    padded = torch.nn.functional.pad(wav, (0, target - num_samples))
    chunks = padded.unfold(1, WINDOW_SIZE, STEP_SIZE)[0]
    assert chunks.shape == (num_chunks, WINDOW_SIZE)

    audio = Audio(sample_rate=SAMPLE_RATE, mono="downmix")
    rng = np.random.default_rng(0)
    indices = sorted(set(rng.integers(0, num_chunks - 1, size=4).tolist()) | {num_chunks - 1})
    assert len(indices) >= 5
    for c in indices:
        segment = Segment(c * 1.0, c * 1.0 + 10.0)
        ref, _ = audio.crop(
            {"waveform": wav, "sample_rate": SAMPLE_RATE}, segment, mode="pad"
        )
        assert torch.equal(chunks[c], ref[0]), f"chunk {c} misaligned"


# ----------------------------------------------------------------------------------------
# pipeline-level: bit-exact fast vs legacy
# ----------------------------------------------------------------------------------------


@needs_assets
def test_fast_vs_legacy_crop3min(crop_runs):
    _assert_equivalent(crop_runs["legacy"][0], crop_runs["fast"][0], "crop3min")


@needs_assets
def test_fast_vs_legacy_full(full_runs):
    _assert_equivalent(full_runs["legacy"][0], full_runs["fast"][0], "private_rec_r1")


@needs_assets
def test_inactive_slot_rows_in_pipeline_output(pipeline, crop_runs):
    """(c) pipeline-level: rows of inactive slots inside active chunks == inactive_embedding."""
    output, hook = crop_runs["fast"]
    seg = np.nan_to_num(hook.artifacts["segmentation"], nan=0.0)
    #   (num_chunks, num_frames, 3) binary
    inactive_slots = seg.sum(axis=1) == 0  # (num_chunks, 3)
    active_chunks = seg.sum(axis=(1, 2)) > 0  # (num_chunks,)
    mask = inactive_slots & active_chunks[:, None]
    assert mask.any(), "no inactive slot inside an active chunk in this file"
    inactive_vec = pipeline._embedding.inactive_embedding.cpu().numpy()
    rows = output.chunk_embeddings[mask]
    assert np.array_equal(rows, np.broadcast_to(inactive_vec, rows.shape))


@needs_assets
def test_fully_inactive_chunk_skip(pipeline):
    """(d) crafted silence -> fully-inactive chunks are skipped, output still identical."""
    wav = _load_wav(CROP_WAV)["waveform"]
    silence = torch.zeros(1, 30 * SAMPLE_RATE)
    file = {
        "waveform": torch.cat([wav, silence, wav], dim=1),
        "sample_rate": SAMPLE_RATE,
        "uri": "crop_silence_crop",
    }
    legacy, _ = _run(pipeline, file, fast=False)
    fast, hook = _run(pipeline, file, fast=True)
    _assert_equivalent(legacy, fast, "crop+30s-silence+crop")

    seg = np.nan_to_num(hook.artifacts["segmentation"], nan=0.0)
    fully_inactive = seg.sum(axis=(1, 2)) == 0
    assert fully_inactive.any(), "crafted silence produced no fully-inactive chunk"
    inactive_vec = pipeline._embedding.inactive_embedding.cpu().numpy()
    rows = fast.chunk_embeddings[fully_inactive]
    assert np.array_equal(
        rows.reshape(-1, rows.shape[-1]),
        np.broadcast_to(inactive_vec, (rows.shape[0] * rows.shape[1], rows.shape[-1])),
    )

    # hook totals: ceil(active_chunks / embedding_chunk_batch_size)
    num_active = int((~fully_inactive).sum())
    assert hook.totals["embeddings"] == math.ceil(
        num_active / pipeline.embedding_chunk_batch_size
    )


# ----------------------------------------------------------------------------------------
# dispatch: flag off / fallback, and 4.0.7 hook totals
# ----------------------------------------------------------------------------------------


def _spy(monkeypatch, calls):
    orig_pair = SpeakerDiarization._get_embeddings_per_pair
    orig_chunk = SpeakerDiarization._get_embeddings_per_chunk

    def spy_pair(self, *args, **kwargs):
        calls["pair"] += 1
        return orig_pair(self, *args, **kwargs)

    def spy_chunk(self, *args, **kwargs):
        calls["chunk"] += 1
        return orig_chunk(self, *args, **kwargs)

    monkeypatch.setattr(SpeakerDiarization, "_get_embeddings_per_pair", spy_pair)
    monkeypatch.setattr(SpeakerDiarization, "_get_embeddings_per_chunk", spy_chunk)


@needs_assets
def test_flag_off_uses_per_pair(pipeline, monkeypatch):
    """(e) fast_embeddings=False -> legacy method, 4.0.7 hook totals."""
    calls = {"pair": 0, "chunk": 0}
    _spy(monkeypatch, calls)
    file = _load_wav(CROP_WAV)
    file["waveform"] = file["waveform"][:, : 30 * SAMPLE_RATE]
    file["uri"] = "crop30s"
    _, hook = _run(pipeline, file, fast=False)
    assert calls == {"pair": 1, "chunk": 0}
    num_chunks = hook.artifacts["segmentation"].shape[0]
    assert hook.totals["embeddings"] == math.ceil(
        num_chunks * 3 / pipeline.embedding_batch_size
    )

    calls["pair"] = 0  # reset in place: the spies close over this dict
    calls["chunk"] = 0
    _, _ = _run(pipeline, file, fast=True)
    assert calls == {"pair": 0, "chunk": 1}


@needs_assets
def test_legacy_hook_totals_407(crop_runs):
    """(e) legacy totals on the 3-min crop: ceil(num_chunks * 3 / embedding_batch_size)."""
    _, hook = crop_runs["legacy"]
    num_chunks = hook.artifacts["segmentation"].shape[0]
    assert num_chunks == 171  # 180 s, 10 s window, 1 s step, no orphan
    assert hook.totals["embeddings"] == math.ceil(num_chunks * 3 / 32)
    _, fast_hook = crop_runs["fast"]
    assert fast_hook.totals["embeddings"] <= hook.totals["embeddings"]


@needs_assets
def test_path_input_uses_fast_path_after_lever_a(pipeline, monkeypatch):
    """(f) post-lever-A: _ensure_waveform injects file["waveform"] for path inputs,
    so the fast path applies to them too (updated 2026-08-31 after the lever-A merge)."""
    calls = {"pair": 0, "chunk": 0}
    _spy(monkeypatch, calls)
    pipeline.fast_embeddings = True
    try:
        pipeline(str(CROP_WAV))
    finally:
        pipeline.fast_embeddings = False
    assert calls == {"pair": 0, "chunk": 1}


@needs_assets
def test_fast_falls_back_without_split_forward(pipeline, monkeypatch):
    """(f) wrappers without the split-forward API (SpeechBrain/NeMo/ONNX) -> legacy path."""
    calls = {"pair": 0, "chunk": 0}
    _spy(monkeypatch, calls)
    embedding = pipeline._embedding
    had_cached = "supports_split_forward" in embedding.__dict__
    embedding.__dict__["supports_split_forward"] = False  # overrides cached_property
    pipeline.fast_embeddings = True
    try:
        pipeline(str(CROP_WAV))
    finally:
        pipeline.fast_embeddings = False
        if had_cached:
            embedding.__dict__.pop("supports_split_forward", None)
        else:
            embedding.__dict__.pop("supports_split_forward", None)
    assert calls == {"pair": 1, "chunk": 0}


@needs_assets
def test_default_is_fast(pipeline):
    """Release branch (post-P8, decision 3): fast path on by default; batch sizes untouched;
    ``fast_embeddings=False`` still selects the exact 4.0.7 legacy path (covered above)."""
    fresh = type(pipeline)  # class only; do not instantiate a second pipeline
    import inspect

    sig = inspect.signature(fresh.__init__)
    assert sig.parameters["fast_embeddings"].default is True
    assert sig.parameters["embedding_chunk_batch_size"].default == 32
    assert pipeline.embedding_batch_size == 32  # from config.yaml, meaning unchanged
