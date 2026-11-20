"""CPU-only tests for the whisperX baselines (C3/C4): FORMATS.md §2 schema + pure helpers.

* the validator accepts a well-formed record and rejects broken ones;
* the runner's pure helpers (production alignment grouping, pseudo-alignment, output
  building, DataFrame -> RTTM) behave as specified, without loading any model;
* the saved GPU smoke outputs ``outputs/smoke_whisperx/<system>/*.sdr.json`` validate
  (skipped when the smoke has not been run on this machine; ``outputs/`` is git-ignored).
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wpf.baselines import whisperx_runner as wr  # noqa: E402  (imports no torch/whisperx)
from wpf.eval.schema_whisperx_check import validate_sdr, validate_sdr_file  # noqa: E402

SMOKE_DIR = REPO / "outputs" / "smoke_whisperx"
SMOKE_SYSTEMS = ("whisperx-pyannote31", "whisperx-community1")


def _valid_record() -> dict:
    return {
        "uri": "R0000_M0000",
        "system": "whisperx-pyannote31",
        "mode": "no-regist",
        "audio_s": 10.0,
        "segments": [{"start": 0.5, "end": 2.0, "speaker": "SPEAKER_00", "text": "你好。"},
                     {"start": 2.5, "end": 4.0, "speaker": "UNKNOWN", "text": "ok"}],
        "words": [{"start": 0.5, "end": 0.9, "word": "你", "speaker": "SPEAKER_00"}],
        "diarization_rttm": "R0000_M0000.rttm",
        "identification": None,
        "timing": {"load_s": 0.0, "asr_s": 1.0, "diar_s": 1.0, "assign_s": 0.5, "ident_s": 0.0,
                   "total_s": 2.6, "peak_vram_mb": 100.0, "warm": True},
        "meta": {"asr": "x"},
    }


def test_validator_accepts_valid_record():
    assert validate_sdr(_valid_record()) == []


@pytest.mark.parametrize("mutate, needle", [
    (lambda r: r.pop("timing"), "timing"),
    (lambda r: r.update(system="whisperx"), "system"),
    (lambda r: r.update(mode="free"), "mode"),
    (lambda r: r["segments"].reverse(), "sorted"),
    (lambda r: r["segments"][0].update(speaker=None), "speaker"),
    (lambda r: r["segments"][0].update(end=0.1), "start <= end"),
    (lambda r: r["words"][0].update(start=float("nan")), "finite"),
    (lambda r: r.update(identification={"SPEAKER_00": "SPK1"}), "identification"),
    (lambda r: r.update(diarization_rttm="C:/abs/x.rttm"), "relative"),
    (lambda r: r["timing"].update(warm=1), "warm"),
])
def test_validator_rejects_broken_records(mutate, needle):
    rec = copy.deepcopy(_valid_record())
    mutate(rec)
    errors = validate_sdr(rec)
    assert errors and any(needle in e for e in errors), errors


def test_validator_rejects_nan_json_and_bad_rttm(tmp_path):
    rec = _valid_record()
    (tmp_path / "R0000_M0000.rttm").write_text("SPEAKER R0000_M0000 1 0.500 1.500 <NA> <NA> A <NA>\n",
                                               encoding="utf-8")
    p = tmp_path / "R0000_M0000.sdr.json"
    p.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    assert any("10 fields" in e for e in validate_sdr_file(p))
    p.write_text(json.dumps(rec).replace('"asr_s": 1.0', '"asr_s": NaN'), encoding="utf-8")
    assert any("NaN" in e for e in validate_sdr_file(p, check_rttm=False))


def test_production_language_grouping_and_sanitising():
    segs = [{"text": "你好 world"}, {"text": "我们 ok"}, {"text": "hello"}, {"text": "x", "language": "zh"}]
    zh, en = wr.split_by_language(segs)
    assert [s["text"] for s in zh] == ["我们 ok", "x"]  # '我们 ok': 2 CJK >= 2 Latin -> zh
    assert [s["text"] for s in en] == ["你好 world", "hello"]
    kept = wr.sanitize_segments_for_align([{"text": "。，！"}, {"text": "  "}, {"text": "好", "tokens": ["7"]}])
    assert kept == [{"text": "好", "tokens": [7]}]


def test_pseudo_alignment_matches_production_rule():
    out = wr.pseudo_align_one_segment({"start": 1.0, "end": 2.0, "text": "你好, ok"})
    assert [w["word"] for w in out["words"]] == ["你", "好"]
    assert out["words"][0]["start"] == 1.0 and out["words"][-1]["end"] == 2.0
    en = wr.pseudo_align_one_segment({"start": 0.0, "end": 3.0, "text": "hello big world"})
    assert [w["word"] for w in en["words"]] == ["hello", "big", "world"]


def test_safe_align_group_retry_then_pseudo():
    calls = []

    def failing_align(segments, *a, **k):
        calls.append(len(segments))
        raise RuntimeError("boom")

    out, info = wr.safe_align_group(failing_align, "zh", [{"start": 0, "end": 1, "text": "好的"}],
                                    None, None, None, "cpu")
    assert calls == [1, 1] and info["status"] == "pseudo"
    assert [w["word"] for w in out[0]["words"]] == ["好", "的"]


def test_build_segments_and_words_unknown_and_sorting():
    attributed = [
        {"start": 3.0, "end": 4.0, "text": "后", "words": [{"word": "后", "start": 3.0, "end": 3.5}]},
        {"start": 0.0, "end": 2.0, "text": "你好", "speaker": "SPEAKER_01",
         "words": [{"word": "你", "start": 0.0, "end": 0.5, "speaker": "SPEAKER_01"},
                   {"word": "好"}]},  # unaligned word -> dropped
        {"start": float("nan"), "end": float("nan"), "text": "?", "words": []},  # dropped
    ]
    segs, words, stats = wr.build_segments_and_words(attributed, with_words=True)
    assert [s["text"] for s in segs] == ["你好", "后"]
    assert segs[1]["speaker"] == "UNKNOWN" and words[-1]["speaker"] == "UNKNOWN"
    assert [w["word"] for w in words] == ["你", "后"]
    assert stats["words_dropped_no_time"] == 1 and stats["segments_dropped_no_time"] == 1
    segs2, words2, _ = wr.build_segments_and_words(attributed, with_words=False)
    assert words2 == [] and len(segs2) == 2


def test_rttm_from_whisperx_dataframe():
    pd = pytest.importorskip("pandas")
    core = pytest.importorskip("pyannote.core")
    ann = core.Annotation(uri="u1")
    ann[core.Segment(0.5, 2.0), "A"] = "SPEAKER_00"
    ann[core.Segment(1.5, 3.0), "B"] = "SPEAKER_01"
    # exactly how whisperx.diarize.DiarizationPipeline builds its DataFrame
    df = pd.DataFrame(ann.itertracks(yield_label=True), columns=["segment", "label", "speaker"])
    rebuilt = wr.annotation_from_diarize_df(df, "u1")
    assert wr.rttm_text(rebuilt) == wr.rttm_text(ann)
    lines = wr.rttm_text(rebuilt).splitlines()
    assert lines[0].split() == ["SPEAKER", "u1", "1", "0.500", "1.500", "<NA>", "<NA>", "SPEAKER_00",
                                "<NA>", "<NA>"]


@pytest.mark.parametrize("system", SMOKE_SYSTEMS)
def test_saved_smoke_outputs_validate(system):
    files = sorted((SMOKE_DIR / system).glob("*.sdr.json"))
    if not files:
        pytest.skip(f"no smoke output for {system} (run wpf.baselines.run_whisperx on the smoke list)")
    for f in files:
        assert validate_sdr_file(f) == [], f
        rec = json.loads(f.read_text(encoding="utf-8"))
        assert rec["system"] == system and rec["mode"] == "no-regist" and rec["identification"] is None
        assert rec["segments"], "smoke output has no segments"
        assert rec["meta"]["alignment"]["enabled"] is (len(rec["words"]) > 0)
        assert "assign_s" in rec["meta"]["timing_notes"] and "align_s" in rec["meta"]["timing_breakdown"]
