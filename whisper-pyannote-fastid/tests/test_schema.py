"""CPU tests for wpf.eval.schema (FORMATS.md §2 validator, all systems + registration modes)."""

from __future__ import annotations

import copy
import json

import pytest

from wpf.eval import schema
from wpf.eval.schema import validate_sdr, validate_sdr_file
from wpf.eval import schema_whisperx_check as legacy


def ours(mode="no-regist"):
    obj = {
        "uri": "R8001_M8004", "system": "ours-wordassign", "mode": mode, "audio_s": 100.0,
        "segments": [{"start": 0.5, "end": 3.0, "speaker": "SPEAKER_00", "text": "今天"},
                     {"start": 3.0, "end": 4.0, "speaker": "SPEAKER_01", "text": "好"}],
        "words": [{"start": 0.5, "end": 1.0, "word": "今", "speaker": "SPEAKER_00"},
                  {"start": 1.0, "end": 3.0, "word": "天", "speaker": "SPEAKER_00"},
                  {"start": 3.0, "end": 4.0, "word": "好", "speaker": "SPEAKER_01"}],
        "diarization_rttm": "R8001_M8004.rttm", "identification": None,
        "timing": {"load_s": 0, "asr_s": 1, "diar_s": 1, "assign_s": 0, "ident_s": 0, "total_s": 2,
                   "peak_vram_mb": 10, "warm": True},
        "meta": {"asr": "x"},
    }
    if mode != "no-regist":
        obj["identification"] = {"SPEAKER_00": "SPK8013", "SPEAKER_01": None}
        for s in obj["segments"] + obj["words"]:
            if s["speaker"] == "SPEAKER_00":
                s["speaker"] = "SPK8013"
    return obj


def test_valid_no_regist():
    assert validate_sdr(ours()) == []


@pytest.mark.parametrize("mode", ["match-regist", "over-regist"])
def test_valid_registration_modes(mode):
    assert validate_sdr(ours(mode)) == []


@pytest.mark.parametrize("mode", ["no-regist", "match-regist", "over-regist"])
def test_vadfilter_ablation_id_is_an_ours_system(mode):
    obj = ours(mode)
    obj["system"] = "ours-wordassign-vadfilter"
    assert validate_sdr(obj) == []
    assert "ours-wordassign-vadfilter" in schema.OURS_IDS and "ours-wordassign-vadfilter" not in schema.BASELINE_IDS


def test_system_id_follows_vad_mode():
    from wpf.pipeline import SYSTEM_ID, SYSTEM_ID_VADFILTER, system_id

    assert system_id("chunk") == SYSTEM_ID == "ours-wordassign"
    assert system_id("filter") == SYSTEM_ID_VADFILTER == "ours-wordassign-vadfilter"
    assert {SYSTEM_ID, SYSTEM_ID_VADFILTER} <= schema.OURS_IDS


def test_legacy_alias_is_the_same_function():
    assert legacy.validate_sdr is validate_sdr and legacy.validate_sdr_file is validate_sdr_file
    assert legacy.SYSTEM_IDS == schema.SYSTEM_IDS


def test_identification_required_in_regist_mode():
    obj = ours("match-regist")
    obj["identification"] = None
    assert any("must be an object" in e for e in validate_sdr(obj))


def test_identification_forbidden_in_no_regist():
    obj = ours()
    obj["identification"] = {"SPEAKER_00": None}
    assert any("must be null in no-regist" in e for e in validate_sdr(obj))


def test_identified_speaker_must_be_relabelled():
    obj = ours("match-regist")
    obj["segments"][0]["speaker"] = "SPEAKER_00"  # identified as SPK8013 but label not applied
    assert any("not relabelled" in e for e in validate_sdr(obj))


def test_unknown_names_rejected_in_regist_mode():
    obj = ours("match-regist")
    obj["segments"][1]["speaker"] = "SPK9999"
    assert any("neither SPEAKER_XX" in e for e in validate_sdr(obj))
    obj = ours("match-regist")
    obj["words"][2]["speaker"] = "UNKNOWN"  # allowed
    assert validate_sdr(obj) == []


def test_identification_keys_and_values():
    obj = ours("match-regist")
    obj["identification"] = {"SPK8013": "SPK8013", "SPEAKER_01": None}
    assert any("not a SPEAKER_XX" in e for e in validate_sdr(obj))
    obj = ours("match-regist")
    obj["identification"] = {"SPEAKER_00": "SPK8013", "SPEAKER_01": "SPK8013"}
    assert any("same name" in e for e in validate_sdr(obj))
    obj = ours("match-regist")
    obj["identification"] = {"SPEAKER_00": "SPEAKER_05", "SPEAKER_01": None}
    assert any("not a registered name" in e for e in validate_sdr(obj))
    obj = ours("match-regist")
    obj["identification"] = {"SPEAKER_00": 5}
    assert any("identification must be null or" in e for e in validate_sdr(obj))


def test_baseline_has_no_identification():
    obj = ours("match-regist")
    obj["system"] = "whisperx-community1"
    assert any("baselines have no identification" in e for e in validate_sdr(obj))


def test_generic_checks():
    obj = ours()
    obj["system"] = "nope"
    obj["mode"] = "x"
    obj["audio_s"] = -1
    del obj["meta"]
    errs = validate_sdr(obj)
    assert any("not in FORMATS" in e for e in errs) and any("mode" in e for e in errs)
    assert any("audio_s" in e for e in errs) and any("missing key 'meta'" in e for e in errs)
    obj = ours()
    obj["segments"] = [{"start": 5.0, "end": 6.0, "speaker": "S", "text": "a"},
                       {"start": 1.0, "end": 200.0, "speaker": "", "text": 3}]
    errs = validate_sdr(obj)
    assert any("not sorted" in e for e in errs) and any("beyond audio_s" in e for e in errs)
    assert any("non-empty string" in e for e in errs) and any("'text' must be a string" in e for e in errs)
    obj = ours()
    obj["timing"]["warm"] = "yes"
    obj["timing"]["asr_s"] = float("nan")
    errs = validate_sdr(obj)
    assert any("warm" in e for e in errs) and any("timing.asr_s" in e for e in errs)
    obj = ours()
    obj["diarization_rttm"] = "../x.rttm"
    assert any("relative path" in e for e in validate_sdr(obj))
    assert validate_sdr([]) == ["top level must be an object"]


def test_file_validation_and_rttm(tmp_path):
    obj = ours()
    p = tmp_path / "R8001_M8004.sdr.json"
    p.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")
    errs = validate_sdr_file(p)
    assert errs and "file not found" in errs[0]
    (tmp_path / "R8001_M8004.rttm").write_text(
        "SPEAKER R8001_M8004 1 0.500 2.500 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
        "SPEAKER R8001_M8004 1 3.000 1.000 <NA> <NA> SPEAKER_01 <NA> <NA>\n", encoding="utf-8")
    assert validate_sdr_file(p) == []
    assert validate_sdr_file(p, check_rttm=False) == []
    (tmp_path / "R8001_M8004.rttm").write_text("SPEAKER other 1 0.5 x <NA> <NA> S <NA> <NA>\nbad line\n", encoding="utf-8")
    errs = validate_sdr_file(p)
    assert any("file id" in e for e in errs) and any("not numeric" in e for e in errs) and any("10 fields" in e for e in errs)
    bad_name = tmp_path / "other.sdr.json"
    bad_name.write_text(json.dumps(obj), encoding="utf-8")
    assert any("!= <uri>.sdr.json" in e for e in validate_sdr_file(bad_name, check_rttm=False))
    nan = tmp_path / "R8001_M8004.sdr.json"
    nan.write_text('{"uri": "R8001_M8004", "audio_s": NaN}', encoding="utf-8")
    assert any("cannot parse" in e for e in validate_sdr_file(nan))


def test_cli_main(tmp_path, capsys):
    obj = ours()
    p = tmp_path / "R8001_M8004.sdr.json"
    p.write_text(json.dumps(obj), encoding="utf-8")
    assert schema.main([str(tmp_path), "--no-rttm"]) == 0
    assert schema.main([str(p)]) == 1  # rttm missing
    out = capsys.readouterr().out
    assert "OK" in out and "INVALID" in out


def test_deepcopy_independence():
    a = ours("over-regist")
    b = copy.deepcopy(a)
    b["identification"]["SPEAKER_00"] = None
    assert validate_sdr(a) == [] and validate_sdr(b)  # b: SPK8013 label no longer a matched name
