"""Tests for P4.1: Voiceprint enrollment + overlay-only Identify (PLAN §5, decisions 5/6/7/8/10/11).

CPU synthetic tests run everywhere; the AliMeeting integration test needs CUDA and the
local pyannote_work data/models layout (marked `gpu`).
"""
import copy
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from pyannote.audio.pipelines.speaker_identification import (
    VoiceprintOutput,
    _load_voiceprint,
    cosine_scores,
    display_mapping,
    match_voiceprints,
    strip_annotation,
    validate_roster,
)

W = Path(__import__("os").environ.get("WPF_WORK_DIR", "pyannote_work"))
MODEL_DIR = W / "models" / "speaker-diarization-community-1"
GPU = torch.cuda.is_available() and MODEL_DIR.is_dir()


def make_vp(dim=256, plda_dim=128, seed=0, tag="m|weights:abc|plda:def|precision:fp32"):
    rng = np.random.default_rng(seed)
    return VoiceprintOutput(
        embedding=rng.normal(size=dim).astype(np.float32),
        plda_sum=rng.normal(size=plda_dim).astype(np.float32),
        num_windows=7,
        quality=0.8125,
        quality_components={"norm": 0.9, "duration": 1.0, "overlap": 0.95},
        model_tag=tag,
        metadata={"uri": "unit-test"},
    )


# ---------------------------------------------------------------- serialization

def test_pyvp_roundtrip_byte_stable():
    vp = make_vp()
    b1, b2 = vp.to_bytes(), vp.to_bytes()
    assert b1 == b2  # byte-stable
    back = VoiceprintOutput.deserialize(vp.serialize())
    assert np.array_equal(back.embedding, vp.embedding)
    assert np.array_equal(back.plda_sum, vp.plda_sum)
    assert back.num_windows == vp.num_windows
    assert back.model_tag == vp.model_tag
    assert abs(back.quality - vp.quality) < 1e-6
    assert back.version == 1


def test_pyvp_rejects_garbage():
    with pytest.raises(ValueError):
        VoiceprintOutput.deserialize("aGVsbG8=")  # valid b64, bad magic
    with pytest.raises(ValueError):
        VoiceprintOutput.deserialize("!!not-base64!!")


def test_npz_roundtrip(tmp_path):
    vp = make_vp()
    p = tmp_path / "alice.npz"
    vp.save_npz(p)
    assert p.is_file() and p.with_suffix(".json").is_file()
    back = VoiceprintOutput.load_npz(p)
    assert np.array_equal(back.embedding, vp.embedding)
    assert back.quality_components == vp.quality_components
    assert back.model_tag == vp.model_tag
    assert back.metadata.get("uri") == "unit-test"
    # _load_voiceprint accepts path, str path, base64 and dict
    assert np.array_equal(_load_voiceprint(p).embedding, vp.embedding)
    assert np.array_equal(_load_voiceprint(str(p)).embedding, vp.embedding)
    assert np.array_equal(
        _load_voiceprint(vp.serialize()["voiceprint"]).embedding, vp.embedding
    )


# ---------------------------------------------------------------- scoring

def test_cosine_scores_known_values_and_zero_centroid_guard():
    v = np.eye(3, 256, dtype=np.float32)  # 3 orthonormal voiceprints
    c = np.zeros((3, 256), dtype=np.float32)
    c[0] = 2.0 * v[0]          # cosine 1.0 with vp0
    c[1] = -0.5 * v[1]         # cosine -1.0 with vp1
    # c[2] stays a zero row (padding) -> ineligible
    raw, conf, eligible = cosine_scores(c, v)
    assert eligible.tolist() == [True, True, False]
    assert raw[0, 0] == pytest.approx(1.0)
    assert conf[0, 0] == 100
    assert raw[1, 1] == pytest.approx(-1.0)
    assert conf[1, 1] == 0
    assert np.all(np.isnan(raw[2]))
    assert np.all(conf[2] == 0)


def test_cosine_scores_rejects_zero_voiceprint():
    with pytest.raises(ValueError):
        cosine_scores(np.eye(2, 8), np.zeros((1, 8)))


# ---------------------------------------------------------------- matching

def test_exclusive_hungarian_beats_greedy():
    # greedy would give row0 -> col0 (90) leaving row1 with 10 (total 100);
    # Hungarian picks row0 -> col1 (80) + row1 -> col0 (85) (total 165)
    conf = np.array([[90.0, 80.0], [85.0, 10.0]])
    eligible = np.array([True, True])
    m = match_voiceprints(conf, eligible, exclusive=True)
    assert m == {0: 1, 1: 0}
    m_greedy = match_voiceprints(conf, eligible, exclusive=False)
    assert m_greedy == {0: 0, 1: 0}  # duplicates allowed in non-exclusive mode


def test_matching_threshold_and_shapes():
    conf = np.array([[90.0, 20.0], [30.0, 25.0], [10.0, 5.0]])
    eligible = np.array([True, True, False])
    m = match_voiceprints(conf, eligible, matching_threshold=28.0, exclusive=True)
    # row2 ineligible; assignment row0->col0 (90), row1->col1 (25 < 28 rejected)
    assert m == {0: 0}
    assert match_voiceprints(np.zeros((0, 0)), np.zeros(0, dtype=bool)) == {}
    assert match_voiceprints(np.zeros((2, 0)), np.array([True, True])) == {}


# ---------------------------------------------------------------- display / validation

def test_display_mapping_never_collapses_unknowns():
    labels = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    matched = {"SPEAKER_01": "alice"}
    d0 = display_mapping(labels, matched, unknown_label=None)
    assert d0 == {"SPEAKER_00": "SPEAKER_00", "SPEAKER_01": "alice", "SPEAKER_02": "SPEAKER_02"}
    d1 = display_mapping(labels, matched, unknown_label="UNKNOWN")
    assert d1["SPEAKER_01"] == "alice"
    assert d1["SPEAKER_00"] == "UNKNOWN_00"
    assert d1["SPEAKER_02"] == "UNKNOWN_01"
    assert d1["SPEAKER_00"] != d1["SPEAKER_02"]  # distinct unknowns, never collapsed


def test_validate_roster_rules():
    validate_roster(["alice", "bob"], max_speakers=2)
    with pytest.raises(ValueError):
        validate_roster([f"spk{i}" for i in range(51)])
    with pytest.raises(ValueError):
        validate_roster(["SPEAKER_bad"])
    with pytest.raises(ValueError):
        validate_roster(["a"], num_speakers=2, min_speakers=1)
    with pytest.raises(ValueError):
        validate_roster(["a", "b", "c"], max_speakers=2)
    with pytest.raises(ValueError):
        validate_roster(["a", "b", "c"], num_speakers=2)


def test_strip_annotation_does_not_mutate_caller():
    from pyannote.core import Annotation
    f = {"uri": "x", "annotation": Annotation(uri="x"), "waveform": 1}
    g = strip_annotation(f)
    assert "annotation" not in g and "annotation" in f
    assert g["waveform"] == 1
    h = {"uri": "y"}
    assert strip_annotation(h) is h  # no copy needed


# ---------------------------------------------------------------- GPU integration

def _load_rttm_speech(rttm_path, spk):
    from pyannote.core import Annotation, Segment
    ann = Annotation()
    for line in open(rttm_path, encoding="utf-8"):
        f = line.split()
        if f[7] == spk:
            ann[Segment(float(f[3]), float(f[3]) + float(f[4]))] = spk
    return ann.get_timeline().support()


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs CUDA + pyannote_work data/models")
def test_alimeeting_enroll_identify_overlay():
    import soundfile as sf
    from pyannote.audio import Pipeline
    from pyannote.audio.pipelines import Identify, Voiceprint

    uri = "R8001_M8004"
    spks = ["N_SPK8013", "N_SPK8014"]
    spec = lambda sub: {"checkpoint": str(MODEL_DIR), "subfolder": sub}
    params = {
        "segmentation": {"min_duration_off": 0.0},
        "clustering": {"threshold": 0.6, "Fa": 0.07, "Fb": 0.8},
    }

    # --- enroll from near-field headsets (independent recordings) ------------
    vp_pipeline = Voiceprint(
        embedding=spec("embedding"), segmentation=spec("segmentation"),
        plda=spec("plda"), strict=False,
    )
    roster = {}
    for spk in spks:
        enroll_root = W / "data" / "alimeeting" / "enroll"
        candidates = sorted(enroll_root.rglob(f"*{spk}*.wav")) or sorted(
            (enroll_root / f"{uri}_{spk}").glob("*.wav")
        )
        assert candidates, f"no enrollment wav found for {spk} under {enroll_root}"
        wav_file = candidates[0]
        # near-field headsets record the WHOLE meeting: cut the wearer's own
        # speech using the per-wearer RTTM shipped next to the wav, up to 30 s
        full, sr = sf.read(wav_file, dtype="float32")
        pieces, got = [], 0.0
        for line in open(wav_file.with_suffix(".rttm"), encoding="utf-8"):
            fld = line.split()
            t0, d = float(fld[3]), float(fld[4])
            if d < 1.0:
                continue
            take = min(d, 30.0 - got)
            pieces.append(full[int(t0 * sr): int((t0 + take) * sr)])
            got += take
            if got >= 30.0:
                break
        assert got > 10.0, f"not enough wearer speech for {spk} ({got:.1f}s)"
        wav = np.concatenate(pieces)
        vp = vp_pipeline({"waveform": torch.from_numpy(wav)[None, :], "sample_rate": sr})
        assert vp.num_windows >= 3 and vp.model_tag
        roster[spk.lower()] = vp

    # round-trip through transport form to exercise the full path
    roster_b64 = {k: v.serialize()["voiceprint"] for k, v in roster.items()}

    # --- identify on the far-field mix ---------------------------------------
    ident = Identify(
        segmentation=spec("segmentation"), embedding=spec("embedding"),
        plda=spec("plda"), clustering="VBxClustering",
        embedding_exclude_overlap=True,
        segmentation_batch_size=32, embedding_batch_size=32,
    ).instantiate(params)
    ident.to(torch.device("cuda"))

    far, sr = sf.read(W / "data" / "alimeeting" / "wav" / "eval" / f"{uri}.wav", dtype="float32")
    file = {"waveform": torch.from_numpy(far)[None, :], "sample_rate": sr, "uri": uri}

    out = ident.apply(dict(file), voiceprints=roster_b64, exclusive_matching=True)

    matched = {e["diarization_speaker"]: e["match"] for e in out.voiceprints if e["match"]}
    assert len(matched) == 2 and len(set(matched.values())) == 2

    # matched clusters overlap the reference speech of their speaker by > 50 %
    rttm = W / "data" / "alimeeting" / "rttm" / "eval" / f"{uri}.rttm"
    for cluster, label in matched.items():
        spk = label.upper()
        ref = _load_rttm_speech(rttm, spk)
        hyp = out.speaker_diarization.label_timeline(cluster).support()
        inter = sum((seg & r).duration for seg in hyp for r in ref.crop(seg))
        assert inter / max(hyp.duration(), 1e-9) > 0.5, (cluster, label, inter, hyp.duration())

    # unmatched clusters keep SPEAKER_XX + match=null
    for e in out.voiceprints:
        if e["match"] is None:
            assert e["speaker"].startswith("SPEAKER_")
    for e in out.identification:
        assert e["diarization_speaker"].startswith("SPEAKER_")

    # --- overlay-only proof: diarization identical to a plain run ------------
    plain = Pipeline.from_pretrained(MODEL_DIR / "config.yaml").to(torch.device("cuda"))
    ref_out = plain(dict(file))
    def rttm_str(ann):
        import io
        buf = io.StringIO(); ann.write_rttm(buf); return buf.getvalue()
    assert rttm_str(out.speaker_diarization) == rttm_str(ref_out.speaker_diarization)
    assert rttm_str(out.exclusive_speaker_diarization) == rttm_str(ref_out.exclusive_speaker_diarization)

    # serialization is camelCase and JSON-clean
    ser = out.serialize()
    assert "identification" in ser and "exclusiveDiarization" in ser
    import json as _json
    _json.dumps(ser)


@pytest.mark.gpu
@pytest.mark.skipif(not GPU, reason="needs CUDA + pyannote_work data/models")
def test_enrollment_embedding_matches_diarization_side():
    """PLAN 5.1.4: one embedding path — the Voiceprint-side wrapper call equals the
    fast split path (forward_frames -> forward_embedding) within the 2026-08-31
    diagnostic bound on a 10 s clean chunk."""
    import soundfile as sf
    from pyannote.audio.pipelines import Voiceprint

    spec = lambda sub: {"checkpoint": str(MODEL_DIR), "subfolder": sub}
    vp = Voiceprint(embedding=spec("embedding"), segmentation=spec("segmentation"),
                    plda=spec("plda"), strict=False)
    wavf = sorted((W / "data" / "alimeeting" / "enroll").rglob("*N_SPK8014*.wav"))[0]
    wav, sr = sf.read(wavf, dtype="float32", start=60 * 16000, frames=10 * 16000)
    w = torch.from_numpy(wav)[None, None, :]
    emb = vp._embedding
    a = np.asarray(emb(w))[0]
    if not getattr(emb, "supports_split_forward", False):
        pytest.skip("wrapper has no split-forward API")
    frames = emb.forward_frames(w)
    ones = torch.ones(1, 1, 589)
    b = emb.forward_embedding(frames, ones).detach().cpu().numpy()[0, 0]
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    assert cos > 1 - 1e-6, cos
    assert np.max(np.abs(a - b)) <= 1e-5, np.max(np.abs(a - b))
