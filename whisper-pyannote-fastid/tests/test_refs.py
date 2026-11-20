"""Synthetic tests for wpf.eval.refs (FORMATS section 1)."""
import json

import pytest

from wpf.eval.refs import (crop_reference, read_jsonl, read_textgrid, registration_labels, speaker_from_tier,
                           textgrid_to_rows, verify_speakers, write_jsonl)

LONG_TG = '''File type = "ooTextFile"
Object class = "TextGrid"

xmin = 0
xmax = 30
tiers? <exists>
size = 2
item []:
\titem [1]:
\t\tclass = "IntervalTier"
\t\tname = "N_SPK8013"
\t\txmin = 0
\t\txmax = 30
\t\tintervals: size = 4
\t\tintervals [1]:
\t\t\txmin = 0
\t\t\txmax = 1.5
\t\t\ttext = ""
\t\tintervals [2]:
\t\t\txmin = 1.5
\t\t\txmax = 4.25
\t\t\ttext = "好嗯，咱們今天用ＰＰＴ。"
\t\tintervals [3]:
\t\t\txmin = 4.25
\t\t\txmax = 5.0
\t\t\ttext = "<sil>"
\t\tintervals [4]:
\t\t\txmin = 5.0
\t\t\txmax = 5.0
\t\t\ttext = "零长度"
\titem [2]:
\t\tclass = "IntervalTier"
\t\tname = "N_SPK8014"
\t\txmin = 0
\t\txmax = 30
\t\tintervals: size = 2
\t\tintervals [1]:
\t\t\txmin = 0
\t\t\txmax = 1.0
\t\t\ttext = "他说 ""好"" 吧？"
\t\tintervals [2]:
\t\t\txmin = 1.0
\t\t\txmax = 30
\t\t\ttext = "   "
'''

SHORT_TG = '''File type = "ooTextFile"
Object class = "TextGrid"

0
10
<exists>
1
"IntervalTier"
"002-F"
0
10
2
0
2.5
"第一句"
2.5
10
""
'''


def test_read_textgrid_long_and_short(tmp_path):
    p = tmp_path / "R1.TextGrid"
    p.write_text(LONG_TG, encoding="utf-8")
    ivs = read_textgrid(p)
    assert [t for _, _, t, _ in ivs] == ["N_SPK8013"] * 4 + ["N_SPK8014"] * 2
    assert ivs[1] == (1.5, 4.25, "N_SPK8013", "好嗯，咱們今天用ＰＰＴ。")
    assert ivs[4][3] == '他说 "好" 吧？'  # doubled quotes unescaped
    q = tmp_path / "S.TextGrid"
    q.write_text(SHORT_TG, encoding="utf-8")
    assert read_textgrid(q) == [(0.0, 2.5, "002-F", "第一句"), (2.5, 10.0, "002-F", "")]


def test_speaker_rules():
    assert speaker_from_tier("alimeeting", "R8001_M8004", "N_SPK8013") == ("SPK8013", "N_SPK8013")
    assert speaker_from_tier("aishell4", "L_R003S01C02", "002-F") == ("L_R003S01C02_002-F", "L_R003S01C02_002-F")
    assert speaker_from_tier("alimeeting", "x", "SPK1") == ("SPK1", "SPK1")


def test_textgrid_to_rows(tmp_path):
    p = tmp_path / "R1.TextGrid"
    p.write_text(LONG_TG, encoding="utf-8")
    rows, st = textgrid_to_rows(p, "R1", "alimeeting")
    assert st["n_intervals"] == 6 and st["n_nonempty"] == 3  # 2 empty, 1 zero-length skipped before counting
    assert st["n_bad_time"] == 1 and st["n_dropped_empty"] == 1  # "<sil>" only
    assert st["filler_marks"] == {"<sil>": 1}
    assert st["speakers"] == {"SPK8013": "N_SPK8013", "SPK8014": "N_SPK8014"}
    assert [r["speaker"] for r in rows] == ["SPK8014", "SPK8013"]  # sorted by start
    assert rows[1] == {"uri": "R1", "speaker": "SPK8013", "start": 1.5, "end": 4.25,
                       "text": "好嗯咱们今天用ppt", "raw_text": "好嗯，咱們今天用ＰＰＴ。"}
    assert rows[0]["text"] == "他说好吧"
    assert st["n_utts"] == 2 and st["n_tokens"] == 8 + 4


def test_verify_speakers_detects_mismatches():
    tg = {"SPK8013": "N_SPK8013", "SPK8014": "N_SPK8014"}
    assert verify_speakers("u", tg, {"N_SPK8013", "N_SPK8014"}, {"SPK8013": "N_SPK8013", "SPK8014": "N_SPK8014"}) == []
    assert verify_speakers("u", tg, {"N_SPK8013"}, None)  # RTTM lacks a speaker
    assert verify_speakers("u", tg, None, {"SPK8013": "N_SPK8013"})  # manifest lacks a speaker
    assert verify_speakers("u", tg, None, {"SPK8013": "N_SPK8013", "SPK8014": "X"})  # wrong RTTM label


def test_registration_labels(tmp_path):
    reg = tmp_path / "registration"
    reg.mkdir()
    rows = [{"uri": "R1", "n_over": 0, "labels": {"SPK1": "N_SPK1"}},
            {"uri": "R1", "n_over": 5, "labels": {"SPK1": "N_SPK1", "SPK9": "N_SPK9"}}]
    write_jsonl(rows, reg / "alimeeting_eval_headset.jsonl")
    write_jsonl(rows[:1], reg / "alimeeting_eval_farfield.jsonl")
    assert registration_labels(reg, "alimeeting", "eval") == {"R1": {"SPK1": "N_SPK1"}}
    write_jsonl([{"uri": "R1", "n_over": 0, "labels": {"SPK2": "N_SPK2"}}], reg / "alimeeting_eval_other.jsonl")
    with pytest.raises(ValueError):
        registration_labels(reg, "alimeeting", "eval")


def test_crop_reference_midpoint_rule():
    rows = [{"uri": "R", "speaker": "A", "start": 0.0, "end": 10.0, "text": "a", "raw_text": "a"},
            {"uri": "R", "speaker": "B", "start": 170.0, "end": 190.0, "text": "b", "raw_text": "b"},   # mid 180 -> out
            {"uri": "R", "speaker": "C", "start": 175.0, "end": 184.0, "text": "c", "raw_text": "c"},   # mid 179.5 -> in
            {"uri": "R", "speaker": "D", "start": 200.0, "end": 201.0, "text": "d", "raw_text": "d"}]
    out = crop_reference(rows, "R_crop", 0.0, 180.0)
    assert [r["speaker"] for r in out] == ["A", "C"]
    assert out[1]["start"] == 175.0 and out[1]["end"] == 180.0 and out[1]["parent_end"] == 184.0
    assert all(r["uri"] == "R_crop" for r in out)
    shifted = crop_reference(rows, "R_w", 100.0, 250.0)
    assert [(r["speaker"], r["start"], r["end"]) for r in shifted] == [("B", 70.0, 90.0), ("C", 75.0, 84.0), ("D", 100.0, 101.0)]


def test_jsonl_roundtrip(tmp_path):
    rows = [{"uri": "R", "text": "好"}, {"uri": "R", "text": "ok"}]
    write_jsonl(rows, tmp_path / "x.jsonl")
    assert (tmp_path / "x.jsonl").read_bytes().count(b"\r") == 0
    assert read_jsonl(tmp_path / "x.jsonl") == rows
    assert json.loads((tmp_path / "x.jsonl").read_text(encoding="utf-8").splitlines()[0])["text"] == "好"
