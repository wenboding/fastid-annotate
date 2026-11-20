"""Tests for wpf.baselines.compose_segasr (RTTM + segasr.json -> FORMATS section 2 sdr.json)."""
import json

import pytest

from wpf.baselines.compose_segasr import compose, main, read_rttm
from wpf.eval.schema_whisperx_check import validate_sdr_file

RTTM = ("SPEAKER U 1 6.873 15.580 <NA> <NA> SPEAKER_03 <NA> <NA>\n"
        "SPEAKER U 1 23.633 0.460 <NA> <NA> SPEAKER_01 <NA> <NA>\n"
        "SPEAKER U 1 23.633 0.820 <NA> <NA> SPEAKER_03 <NA> <NA>\n")
SEGASR = [{"start": 23.633, "end": 24.093, "speaker": "SPEAKER_01", "text": "那对"},
          {"start": 6.873, "end": 22.453, "speaker": "SPEAKER_03", "text": "啊嗯咱们今天"},
          {"start": 23.633, "end": 24.453, "speaker": "SPEAKER_03", "text": ""}]


def _setup(tmp_path, with_timing=True):
    rd, sd = tmp_path / "diar", tmp_path / "asr"
    rd.mkdir()
    sd.mkdir()
    (rd / "U.rttm").write_text(RTTM, encoding="utf-8")
    (sd / "U.segasr.json").write_text(json.dumps(SEGASR, ensure_ascii=False), encoding="utf-8")
    if with_timing:
        (rd / "U.timing.json").write_text(json.dumps({"uri": "U", "audio_s": 180.0, "diar_s": 3.3, "load_s": 0.8,
                                                      "peak_vram_mb": 11224.2, "warm": False}), encoding="utf-8")
        (sd / "U.segasr.timing.json").write_text(json.dumps({"uri": "U", "asr_s": 0.6, "read_s": 0.004, "load_s": 2.0,
                                                             "peak_vram_mb": 1464.8, "warm": True}), encoding="utf-8")
        (rd / "meta.json").write_text(json.dumps({"system": "diarizen-large", "model_id": "BUT-FIT/x",
                                                  "model_revision": "6285693ddd5b", "device": "cuda:0"}), encoding="utf-8")
        (sd / "segasr_meta.json").write_text(json.dumps({"system": "paraformer-large-segasr", "model_id": "iic/p",
                                                         "batch_size": 32, "dither": 0.0, "device": "cuda:0 X",
                                                         "min_dur_s": 0.3, "max_chunk_s": 30.0}), encoding="utf-8")
    return rd, sd


def test_read_rttm(tmp_path):
    p = tmp_path / "U.rttm"
    p.write_text(RTTM + "; comment line" + chr(10), encoding="utf-8")
    segs = read_rttm(p)
    assert len(segs) == 3
    assert segs[0] == {"file_id": "U", "start": 6.873, "end": pytest.approx(22.453), "speaker": "SPEAKER_03"}
    assert [s["speaker"] for s in segs] == ["SPEAKER_03", "SPEAKER_01", "SPEAKER_03"]


def test_compose_full(tmp_path):
    rd, sd = _setup(tmp_path)
    out = tmp_path / "sdr"
    assert main(["--system", "diarizen-large-para", "--rttm-dir", str(rd), "--segasr-dir", str(sd), "--out", str(out)]) == 0
    p = out / "U.sdr.json"
    assert validate_sdr_file(p) == []
    obj = json.loads(p.read_text(encoding="utf-8"))
    assert obj["system"] == "diarizen-large-para" and obj["mode"] == "no-regist" and obj["identification"] is None
    assert obj["audio_s"] == 180.0 and obj["meta"]["audio_s_source"] == "diarization timing.json"
    assert [s["start"] for s in obj["segments"]] == [6.873, 23.633, 23.633]  # sorted by start
    assert obj["segments"][0]["text"] == "啊嗯咱们今天" and obj["words"] == []
    assert obj["timing"]["diar_s"] == 3.3 and obj["timing"]["asr_s"] == 0.6
    assert obj["timing"]["total_s"] == pytest.approx(3.904) and obj["timing"]["load_s"] == pytest.approx(2.8)
    assert obj["timing"]["peak_vram_mb"] == 11224.2 and obj["timing"]["warm"] is False
    assert obj["meta"]["n_rttm_segments"] == 3 and obj["meta"]["n_segasr_rows"] == 3 and obj["meta"]["n_empty_text"] == 1
    assert obj["meta"]["rttm_matches_segasr"] is True and "BUT-FIT/x@6285693d" in obj["meta"]["diarization"]
    assert (out / "U.rttm").read_text(encoding="utf-8") == RTTM


def test_compose_without_timing_uses_fallbacks(tmp_path):
    rd, sd = _setup(tmp_path, with_timing=False)
    out = tmp_path / "sdr"
    obj = compose("U", "ours-segasr-para", rd / "U.rttm", sd / "U.segasr.json", out)
    assert obj["audio_s"] == 24.453 and obj["meta"]["audio_s_source"].startswith("last segment end")
    assert obj["timing"]["total_s"] == 0.0 and obj["meta"]["device"] == "unknown"
    assert validate_sdr_file(out / "U.sdr.json") == []
    obj2 = compose("U", "ours-segasr-para", rd / "U.rttm", sd / "U.segasr.json", out, audio_s=200.0)
    assert obj2["audio_s"] == 200.0 and obj2["meta"]["audio_s_source"] == "--audio-s"


def test_compose_rejects_bad_inputs(tmp_path):
    rd, sd = _setup(tmp_path, with_timing=False)
    with pytest.raises(ValueError):
        compose("U", "whisperx-pyannote31", rd / "U.rttm", sd / "U.segasr.json", tmp_path / "o")
    (rd / "V.rttm").write_text(RTTM, encoding="utf-8")  # RTTM file id U != uri V
    with pytest.raises(ValueError):
        compose("V", "diarizen-large-para", rd / "V.rttm", sd / "U.segasr.json", tmp_path / "o")


def test_compose_clamps_segments_beyond_audio(tmp_path):
    """DiariZen can end a segment a few ms past the clip end; compose clamps it so the schema holds."""
    rd, sd = _setup(tmp_path)
    (rd / "U.timing.json").write_text(json.dumps({"uri": "U", "audio_s": 24.2, "diar_s": 1.0}), encoding="utf-8")
    out = tmp_path / "sdr"
    assert main(["--system", "diarizen-large-para", "--rttm-dir", str(rd), "--segasr-dir", str(sd), "--out", str(out)]) == 0
    p = out / "U.sdr.json"
    assert validate_sdr_file(p) == []
    obj = json.loads(p.read_text(encoding="utf-8"))
    assert max(s["end"] for s in obj["segments"]) == pytest.approx(24.2)
    assert obj["meta"]["n_segments_clamped_to_audio"] == 1
