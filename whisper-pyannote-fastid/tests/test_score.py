"""Synthetic end-to-end tests for wpf.eval.score (views, clips, exclude-spans, registration modes)."""
import json

import pytest

from wpf.eval.score import (drop_in_spans, find_hyp_files, load_exclude_spans, main, midpoint_in_spans,
                            score_experiment)


def _sdr(uri, segments, words, mode="no-regist", system="whisperx-pyannote31", ident=None):
    return {"uri": uri, "system": system, "mode": mode, "audio_s": 100.0, "segments": segments, "words": words,
            "diarization_rttm": f"{uri}.rttm", "identification": ident,
            "timing": {"load_s": 0, "asr_s": 0, "diar_s": 0, "assign_s": 0, "ident_s": 0, "total_s": 0,
                       "peak_vram_mb": 0, "warm": True}, "meta": {}}


def _write_jsonl(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)


@pytest.fixture
def world(tmp_path):
    """One meeting 'M' with two speakers; hypothesis words carry per-character speakers, segments are coarse."""
    refs = tmp_path / "refs"
    ref_rows = [{"uri": "M", "speaker": "SPK1", "start": 1.0, "end": 3.0, "text": "今天我们", "raw_text": "今天，我们。"},
                {"uri": "M", "speaker": "SPK2", "start": 4.0, "end": 6.0, "text": "讨论一下", "raw_text": "讨论一下"},
                {"uri": "M", "speaker": "SPK1", "start": 50.0, "end": 52.0, "text": "好的", "raw_text": "好的"}]
    _write_jsonl(ref_rows, refs / "M.ref.jsonl")
    exp = tmp_path / "exp"
    words = []
    for i, ch in enumerate("今天我们"):
        words.append({"start": 1.0 + i * 0.4, "end": 1.4 + i * 0.4, "word": ch, "speaker": "SPEAKER_00"})
    for i, ch in enumerate("讨论一下"):
        words.append({"start": 4.0 + i * 0.4, "end": 4.4 + i * 0.4, "word": ch, "speaker": "SPEAKER_01"})
    for i, ch in enumerate("好的"):
        words.append({"start": 50.0 + i * 0.4, "end": 50.4 + i * 0.4, "word": ch, "speaker": "SPEAKER_00"})
    segments = [{"start": 1.0, "end": 6.0, "speaker": "SPEAKER_00", "text": "今天我们讨论一下"},
                {"start": 50.0, "end": 52.0, "speaker": "SPEAKER_00", "text": "好的"}]
    _write_json(_sdr("M", segments, words), exp / "sdr" / "M.sdr.json")
    return {"tmp": tmp_path, "refs": refs, "exp": exp, "ref_rows": ref_rows, "words": words, "segments": segments}


def test_find_hyp_files_accepts_sdr_subfolder_or_folder(world):
    assert list(find_hyp_files(world["exp"])) == ["M"]
    assert list(find_hyp_files(world["exp"] / "sdr")) == ["M"]


def test_words_view_perfect_segments_view_penalised(world):
    r = score_experiment(world["exp"], world["refs"], view="words")
    f = r["files"]["M"]
    assert f["cer"] == 0.0 and f["cpcer"] == 0.0 and f["delta_cp"] == 0.0 and f["sacer"] is None
    assert f["cp_assignment"] == {"SPK1": "SPEAKER_00", "SPK2": "SPEAKER_01"}
    assert r["pooled"]["cer"] == 0.0 and r["pooled"]["n_ref_tokens"] == 10 and r["n_scored"] == 1
    r2 = score_experiment(world["exp"], world["refs"], view="segments")
    f2 = r2["files"]["M"]
    assert f2["cer"] == 0.0
    # SPK2's 4 tokens sit under SPEAKER_00: 4 insertions there + 4 deletions for SPK2 -> 80 %
    assert f2["cpcer"] == pytest.approx(80.0) and f2["delta_cp"] == pytest.approx(80.0)
    assert f2["cp_assignment"]["SPK2"] is None


def test_registration_mode_sacer(world):
    exp = world["tmp"] / "exp_reg"
    words = [dict(w, speaker={"SPEAKER_00": "SPK1", "SPEAKER_01": "SPEAKER_01"}[w["speaker"]]) for w in world["words"]]
    _write_json(_sdr("M", world["segments"], words, mode="match-regist", system="ours-wordassign",
                     ident={"SPEAKER_00": "SPK1", "SPEAKER_01": None}), exp / "sdr" / "M.sdr.json")
    r = score_experiment(exp, world["refs"], view="words")
    f = r["files"]["M"]
    assert f["cpcer"] == 0.0
    # SPK2 unidentified: its 4 hyp tokens (SPEAKER_01) are insertions, its 4 ref tokens deletions
    assert f["sacer"] == pytest.approx(80.0) and f["delta_sa"] == pytest.approx(80.0)
    assert f["sa_unmatched_hyp"] == ["SPEAKER_01"] and f["sa_missed_ref"] == ["SPK2"]
    assert r["pooled"]["sacer"] == pytest.approx(80.0) and r["pooled"]["n_files_sa"] == 1
    assert r["modes"] == ["match-regist"]


def test_force_sa_and_empty_words(world):
    r = score_experiment(world["exp"], world["refs"], view="words", force_sa=True)
    assert r["files"]["M"]["sacer"] == pytest.approx(200.0)  # SPEAKER_XX names never match
    exp = world["tmp"] / "exp_nowords"
    _write_json(_sdr("M", world["segments"], [], system="diarizen-large-para"), exp / "sdr" / "M.sdr.json")
    with pytest.raises(ValueError):
        score_experiment(exp, world["refs"], view="words")
    r = score_experiment(exp, world["refs"], view="words", empty_words_ok=True)
    assert r["files"]["M"]["cer"] == pytest.approx(100.0) and r["files"]["M"]["n_hyp_tokens"] == 0


def test_exclude_spans_whole_meeting(world):
    reg = world["tmp"] / "reg.jsonl"
    _write_jsonl([{"uri": "M", "n_over": 0, "exclude_spans": [[0.5, 3.5]]},
                  {"uri": "M", "n_over": 5, "exclude_spans": [[0.5, 3.5], [49.0, 53.0]]}], reg)
    assert load_exclude_spans(reg, 5) == {"M": [[0.5, 3.5], [49.0, 53.0]]}
    with pytest.raises(ValueError):
        load_exclude_spans(reg, 1)
    r = score_experiment(world["exp"], world["refs"], view="words", exclude_spans=load_exclude_spans(reg, 5), n_over=5)
    f = r["files"]["M"]
    assert f["excluded_ref_utts"] == 2 and f["excluded_hyp_items"] == 6
    assert f["n_ref_tokens"] == 4 and f["cer"] == 0.0 and f["ref_speakers"] == ["SPK2"]
    assert r["dropped_in_exclude_spans"] == {"ref_utts": 2, "hyp_items": 6}


def test_midpoint_helpers():
    assert midpoint_in_spans(1.0, 3.0, [[0.5, 3.5]])
    assert not midpoint_in_spans(3.0, 5.0, [[0.5, 3.5]])  # midpoint 4.0 outside although it overlaps
    items = [{"start": 0.0, "end": 1.0}, {"start": 10.0, "end": 11.0}]
    assert drop_in_spans(items, [[9.0, 12.0]]) == ([items[0]], 1)
    assert drop_in_spans(items, [[9.0, 12.0]], offset=100.0) == (items, 0)
    assert drop_in_spans(items, []) == (items, 0)


def test_clips_mode_pools_and_excludes(world):
    tmp = world["tmp"]
    manifest = tmp / "clips.jsonl"
    clips = [{"clip_id": "M_c0000", "uri": "M", "start": 0.0, "end": 45.0},
             {"clip_id": "M_c0001", "uri": "M", "start": 45.0, "end": 90.0},
             {"clip_id": "M_c0002", "uri": "M", "start": 90.0, "end": 135.0}]  # no reference speech
    _write_jsonl(clips, manifest)
    crefs = tmp / "clip_refs"
    _write_jsonl([dict(r, uri="M_c0000") for r in world["ref_rows"][:2]], crefs / "M_c0000.ref.jsonl")
    _write_jsonl([dict(world["ref_rows"][2], uri="M_c0001", start=5.0, end=7.0)], crefs / "M_c0001.ref.jsonl")
    _write_jsonl([], crefs / "M_c0002.ref.jsonl")
    exp = tmp / "exp_clips"
    w0 = [w for w in world["words"] if w["start"] < 45]
    w1 = [dict(w, start=w["start"] - 45, end=w["end"] - 45, speaker="SPEAKER_03") for w in world["words"] if w["start"] >= 45]
    _write_json(_sdr("M_c0000", [], w0), exp / "sdr" / "M_c0000.sdr.json")
    _write_json(_sdr("M_c0001", [], w1 + [{"start": 20.0, "end": 20.3, "word": "嗯", "speaker": "SPEAKER_03"}]),
                exp / "sdr" / "M_c0001.sdr.json")
    _write_json(_sdr("M_c0002", [], []), exp / "sdr" / "M_c0002.sdr.json")
    r = score_experiment(exp, crefs, view="words", clips=manifest)
    assert r["excluded"]["no_ref_tokens"] == ["M_c0002"] and r["n_scored"] == 2
    assert r["files"]["M_c0000"]["cer"] == 0.0 and r["files"]["M_c0001"]["cer"] == pytest.approx(50.0)
    assert r["pooled"]["cer"] == pytest.approx(10.0) and r["pooled"]["n_ref_tokens"] == 10
    # far-field enrollment spans: clips intersecting them are dropped entirely
    reg = tmp / "reg2.jsonl"
    _write_jsonl([{"uri": "M", "n_over": 0, "exclude_spans": [[44.0, 46.0]]}], reg)
    r2 = score_experiment(exp, crefs, view="words", clips=manifest, exclude_spans=load_exclude_spans(reg, 0), n_over=0)
    assert sorted(r2["excluded"]["enroll_overlap"]) == ["M_c0000", "M_c0001"] and r2["n_scored"] == 0
    assert r2["pooled"]["cer"] is None
    # missing hypothesis: error by default, "empty" scores as all deletions
    (exp / "sdr" / "M_c0001.sdr.json").unlink()
    with pytest.raises(FileNotFoundError):
        score_experiment(exp, crefs, view="words", clips=manifest)
    r3 = score_experiment(exp, crefs, view="words", clips=manifest, missing_hyp="empty")
    assert r3["excluded"]["missing_hyp"] == ["M_c0001"] and r3["files"]["M_c0001"]["cer"] == pytest.approx(100.0)


def test_cli_writes_scores_json(world, capsys):
    out = world["tmp"] / "scores.json"
    assert main(["--exp", str(world["exp"]), "--refs", str(world["refs"]), "--view", "segments", "--out", str(out)]) == 0
    r = json.loads(out.read_text(encoding="utf-8"))
    assert r["view"] == "segments" and r["pooled"]["cpcer"] == pytest.approx(80.0)
    assert "cpCER 80.00" in capsys.readouterr().out
