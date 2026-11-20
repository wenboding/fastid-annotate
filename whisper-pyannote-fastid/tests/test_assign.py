"""CPU tests for wpf.assign (word -> speaker by max overlap, nearest fill, previous fallback, turns, text)."""

from __future__ import annotations

import pytest

from wpf.assign import (
    UNKNOWN,
    assign_and_build,
    assign_words,
    build_turns,
    segments_from_annotation,
    sort_words,
)

# exclusive diarization: no overlaps
SEGS = [(0.0, 2.0, "SPEAKER_00"), (2.0, 4.0, "SPEAKER_01"), (6.0, 8.0, "SPEAKER_00"), (20.0, 22.0, "SPEAKER_02")]


def w(start, end, word="x"):
    return {"start": start, "end": end, "word": word, "prob": 0.9}


def test_max_overlap_picks_dominant_segment():
    words = [w(0.5, 1.0), w(1.5, 2.6), w(1.9, 3.9)]  # inside 00; 0.5 s in 00 vs 0.6 s in 01; mostly 01
    out, counts = assign_words(words, SEGS)
    assert [x["speaker"] for x in out] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_01"]
    assert counts == {"overlap": 3, "nearest": 0, "previous": 0, "unknown": 0}
    assert all(x["assign"] == "overlap" for x in out)


def test_tie_goes_to_earliest_segment():
    out, _ = assign_words([w(1.0, 3.0)], SEGS)  # 1 s in SPEAKER_00 and 1 s in SPEAKER_01
    assert out[0]["speaker"] == "SPEAKER_00"


def test_zero_overlap_nearest_within_window():
    out, counts = assign_words([w(4.5, 5.0)], SEGS)  # gap 0.5 to 01 (ends 4.0), 1.0 to 00 (starts 6.0)
    assert out[0]["speaker"] == "SPEAKER_01" and out[0]["assign"] == "nearest"
    assert counts["nearest"] == 1
    out, _ = assign_words([w(5.2, 5.5)], SEGS)  # 0.5 to 00@6.0, 1.2 to 01@4.0
    assert out[0]["speaker"] == "SPEAKER_00"


def test_zero_overlap_beyond_window_uses_previous_speaker():
    words = [w(2.5, 3.0), w(12.0, 13.0)]  # second word: 4 s from any segment
    out, counts = assign_words(words, SEGS, fill_nearest_s=1.0)
    assert [x["speaker"] for x in out] == ["SPEAKER_01", "SPEAKER_01"]
    assert out[1]["assign"] == "previous" and counts["previous"] == 1


def test_no_previous_speaker_gives_unknown_then_recovers():
    words = [w(12.0, 13.0), w(13.5, 14.0), w(21.0, 21.5)]
    out, counts = assign_words(words, SEGS)
    assert [x["speaker"] for x in out] == [UNKNOWN, UNKNOWN, "SPEAKER_02"]
    assert counts == {"overlap": 1, "nearest": 0, "previous": 0, "unknown": 2}


def test_fill_nearest_window_is_configurable():
    out, _ = assign_words([w(12.0, 13.0)], SEGS, fill_nearest_s=10.0)
    assert out[0]["speaker"] == "SPEAKER_00" and out[0]["assign"] == "nearest"  # 6-8 is 4 s away, 20 is 7 s


def test_empty_diarization_all_unknown():
    out, counts = assign_words([w(0, 1), w(1, 2)], [])
    assert [x["speaker"] for x in out] == [UNKNOWN, UNKNOWN] and counts["unknown"] == 2


def test_zero_duration_word_inside_segment_is_nearest_with_zero_gap():
    out, _ = assign_words([w(1.0, 1.0)], SEGS)
    assert out[0]["speaker"] == "SPEAKER_00" and out[0]["assign"] == "nearest"


def test_words_are_copied_not_mutated():
    words = [w(0.5, 1.0)]
    out, _ = assign_words(words, SEGS)
    assert "speaker" not in words[0] and out[0] is not words[0]


def test_bad_inputs():
    with pytest.raises(ValueError):
        assign_words([w(2.0, 1.0)], SEGS)
    with pytest.raises(ValueError):
        assign_words([w(0, 1)], [(3.0, 1.0, "SPEAKER_00")])


# ------------------------------------------------------------------------------------- turns

def test_turns_merge_same_speaker_and_split_on_gap():
    words = [
        dict(w(0.0, 0.5, "今"), speaker="A"), dict(w(0.5, 1.0, "天"), speaker="A"),
        dict(w(2.5, 3.0, "好"), speaker="A"),        # gap 1.5 > 1.0 -> new turn, same speaker
        dict(w(3.0, 3.5, "吗"), speaker="B"),        # speaker change
        dict(w(4.4, 4.9, " ok"), speaker="B"),       # gap 0.9 <= 1.0 -> merge
    ]
    turns = build_turns(words, turn_gap_s=1.0)
    assert [(t["speaker"], t["start"], t["end"], t["text"], t["n_words"]) for t in turns] == [
        ("A", 0.0, 1.0, "今天", 2), ("A", 2.5, 3.0, "好", 1), ("B", 3.0, 4.9, "吗 ok", 2)]


def test_turn_gap_boundary_inclusive_and_configurable():
    words = [dict(w(0.0, 1.0, "a"), speaker="A"), dict(w(2.0, 3.0, "b"), speaker="A")]
    assert len(build_turns(words, turn_gap_s=1.0)) == 1   # gap == 1.0 merges
    assert len(build_turns(words, turn_gap_s=0.5)) == 2


def test_turn_end_is_max_word_end():
    words = [dict(w(0.0, 2.0, "a"), speaker="A"), dict(w(0.5, 1.0, "b"), speaker="A")]
    assert build_turns(words)[0]["end"] == 2.0


def test_text_is_exact_concatenation():
    words = [dict(w(0, 1, " Hello"), speaker="A"), dict(w(1, 2, ","), speaker="A"),
             dict(w(2, 3, " world"), speaker="A"), dict(w(3, 4, "你好"), speaker="A")]
    assert build_turns(words)[0]["text"] == " Hello, world你好"


def test_empty_words_gives_no_turns():
    assert build_turns([]) == []


# ---------------------------------------------------------------------------- end-to-end

def test_assign_and_build_sorts_and_reports_stats():
    words = [w(2.5, 3.0, "b"), w(0.2, 0.7, "a"), w(6.5, 7.0, "c")]
    assigned, turns, stats = assign_and_build(words, SEGS)
    assert [x["word"] for x in assigned] == ["a", "b", "c"]
    assert [(t["speaker"], t["text"]) for t in turns] == [("SPEAKER_00", "a"), ("SPEAKER_01", "b"), ("SPEAKER_00", "c")]
    assert stats["n_words"] == 3 and stats["n_turns"] == 3 and stats["assign_counts"]["overlap"] == 3
    assert stats["n_exclusive_segments"] == len(SEGS)
    assert all(t["start"] <= n["start"] for t, n in zip(turns, turns[1:]))


def test_sort_words_is_stable():
    words = [w(1.0, 2.0, "x"), w(1.0, 2.0, "y"), w(0.0, 1.0, "z")]
    assert [x["word"] for x in sort_words(words)] == ["z", "x", "y"]


def test_segments_from_annotation():
    core = pytest.importorskip("pyannote.core")
    ann = core.Annotation(uri="u")
    ann[core.Segment(5.0, 6.0)] = "SPEAKER_01"
    ann[core.Segment(0.0, 1.0)] = "SPEAKER_00"
    assert segments_from_annotation(ann) == [(0.0, 1.0, "SPEAKER_00"), (5.0, 6.0, "SPEAKER_01")]
