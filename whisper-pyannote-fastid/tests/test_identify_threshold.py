"""CPU tests for wpf.identify: threshold post-filter on synthetic raw scores, confidence map, relabelling."""

from __future__ import annotations

import json
import math

import pytest

from wpf.env import find_work_dir
from wpf.identify import (
    EMBEDDED,
    OperatingPoint,
    apply_operating_point,
    confidence_from_cosine,
    load_operating_point,
    relabel,
)

A, B, THR = EMBEDDED["a"], EMBEDDED["b"], EMBEDDED["threshold_raw"]


def test_embedded_constants_match_formats():
    assert abs(THR - 0.6228) < 5e-5
    assert abs(A - 18.0196) < 5e-5 and abs(B + 6.1517) < 5e-5


@pytest.mark.parametrize("cos", [-1.0, -0.3, 0.0, 0.2, 0.3414, 0.6228, 0.8, 1.0])
def test_confidence_is_round_100_sigmoid(cos):
    expected = 100.0 / (1.0 + math.exp(-(A * cos + B)))
    got = confidence_from_cosine(cos, A, B)
    assert isinstance(got, int) and 0 <= got <= 100
    assert abs(got - expected) <= 0.5 + 1e-9


def test_confidence_anchor_values():
    assert confidence_from_cosine(-B / A, A, B) == 50          # llr = 0
    assert confidence_from_cosine(THR, A, B) == 99             # sigmoid(5.0707) = 0.9938
    assert confidence_from_cosine(1.0, A, B) == 100
    assert confidence_from_cosine(-1.0, A, B) == 0


def test_confidence_is_monotone():
    vals = [confidence_from_cosine(c / 100, A, B) for c in range(-100, 101)]
    assert vals == sorted(vals)


def test_half_up_rounding():
    assert confidence_from_cosine(0.0, 0.0, math.log(1.0)) == 50            # exactly 50.0
    # 100*sigmoid(x) = 50.5 -> x = log(50.5/49.5); half-up -> 51
    x = math.log(50.5 / 49.5)
    assert confidence_from_cosine(1.0, x, 0.0) == 51


def _entries():
    return [
        {"diarization_speaker": "SPEAKER_00", "match": "SPK1", "raw_score": 0.80, "reason": None},
        {"diarization_speaker": "SPEAKER_01", "match": "SPK2", "raw_score": 0.55, "reason": None},   # below thr
        {"diarization_speaker": "SPEAKER_02", "match": None, "raw_score": None, "reason": "not_assigned"},
        {"diarization_speaker": "SPEAKER_03", "match": "SPK3", "raw_score": THR, "reason": None},    # == thr accepted
        {"diarization_speaker": "SPEAKER_04", "match": None, "raw_score": None, "reason": "no_embedding"},
    ]


def test_post_filter_rejects_below_threshold_and_keeps_unmatched():
    op = OperatingPoint(threshold_raw=THR, a=A, b=B)
    ident, details = apply_operating_point(_entries(), op)
    assert ident == {"SPEAKER_00": "SPK1", "SPEAKER_01": None, "SPEAKER_02": None, "SPEAKER_03": "SPK3",
                     "SPEAKER_04": None}
    by = {d["speaker"]: d for d in details}
    assert by["SPEAKER_00"]["reason"] == "accepted" and by["SPEAKER_00"]["confidence"] == confidence_from_cosine(0.80, A, B)
    assert by["SPEAKER_01"]["reason"] == "below_threshold" and by["SPEAKER_01"]["candidate"] == "SPK2"
    assert by["SPEAKER_01"]["confidence"] == confidence_from_cosine(0.55, A, B) and not by["SPEAKER_01"]["accepted"]
    assert by["SPEAKER_02"]["reason"] == "not_assigned" and by["SPEAKER_02"]["confidence"] is None
    assert by["SPEAKER_03"]["accepted"]
    assert by["SPEAKER_04"]["reason"] == "no_embedding"


def test_threshold_is_configurable():
    op = OperatingPoint(threshold_raw=0.9, a=A, b=B)
    ident, _ = apply_operating_point(_entries(), op)
    assert all(v is None for v in ident.values())
    op = OperatingPoint(threshold_raw=0.0, a=A, b=B)
    ident, _ = apply_operating_point(_entries(), op)
    assert ident["SPEAKER_01"] == "SPK2"


def test_relabel_only_matched_speakers():
    ident = {"SPEAKER_00": "SPK1", "SPEAKER_01": None}
    segs = [{"start": 0, "end": 1, "speaker": "SPEAKER_00", "text": "a"},
            {"start": 1, "end": 2, "speaker": "SPEAKER_01", "text": "b"},
            {"start": 2, "end": 3, "speaker": "UNKNOWN", "text": "c"}]
    out = relabel(segs, ident)
    assert [s["speaker"] for s in out] == ["SPK1", "SPEAKER_01", "UNKNOWN"]
    assert segs[0]["speaker"] == "SPEAKER_00"  # input untouched


def test_load_embedded_when_no_files():
    op = load_operating_point()
    assert op.threshold_raw == THR and op.a == A and op.b == B
    assert op.source["embedded_only"] is True and op.threshold_key == "cells.e20:t5.threshold_raw"
    assert op.describe()["policy"]


def test_load_from_json_files(tmp_path):
    thr = tmp_path / "thresholds.json"
    cal = tmp_path / "calib.json"
    thr.write_text(json.dumps({"version": "v1", "model_tag": "abc", "operating_point": {"name": "far1_watchlist"},
                               "cells": {"e20:t5": {"threshold_raw": THR, "method": "m"}}}), encoding="utf-8")
    cal.write_text(json.dumps({"version": "v1", "model_tag": "abc", "global_coef": {"a": A, "b": B}}), encoding="utf-8")
    op = load_operating_point(thr, cal)
    assert op.threshold_raw == THR and op.model_tag == "abc"
    assert op.source["thresholds_file"]["sha256"] and op.source["calib_file"]["sha256"]
    # a regenerated calibration that drifted from the frozen numbers is refused in strict mode
    cal.write_text(json.dumps({"global_coef": {"a": A + 1, "b": B}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_operating_point(thr, cal)
    op2 = load_operating_point(thr, cal, strict=False)
    assert op2.a == A + 1
    with pytest.raises(KeyError):
        load_operating_point(thr, cal, cell="e99:t9", strict=False)


def test_load_real_calibration_files_if_present():
    work = find_work_dir()
    if work is None or not (work / "eval" / "calib" / "thresholds_v1.json").is_file():
        pytest.skip("pyannote_work/eval/calib not available")
    op = load_operating_point(work / "eval" / "calib" / "thresholds_v1.json", work / "eval" / "calib" / "calib_v1.json")
    assert op.threshold_raw == THR and op.a == A and op.b == B and op.model_tag == EMBEDDED["model_tag"]
    assert op.source["thresholds_file"]["operating_point"] == "far1_watchlist"
