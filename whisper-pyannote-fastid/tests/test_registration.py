"""Synthetic tests for wpf.eval.registration (FORMATS section 8)."""
import numpy as np
import pytest
import soundfile as sf

from wpf.eval.registration import (InsufficientEnrollmentError, build_registration, extras_order,
                                   merge_intervals, select_enrollment, speaker_name, subtract_intervals)

SR = 1000  # enrollment code only reads durations; a low rate keeps the synthetic wavs tiny

# far-field reference segments per meeting (AliMeeting-style labels)
MEETINGS = {
    "R1_M1": {"N_SPK0001": [(1, 3), (4, 4.5), (5, 15), (20, 30), (40, 60)],
              "N_SPK0002": [(2, 8), (30, 55)]},
    "R2_M2": {"N_SPK0003": [(0, 30)], "N_SPK0004": [(30, 60)], "N_SPK0005": [(60, 90)]},
    "R3_M3": {"N_SPK0006": [(0, 25)], "N_SPK0007": [(25, 50)]},
}


def _wav(path, seconds=100.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.zeros(int(seconds * SR), dtype=np.int16), SR, subtype="PCM_16")


def _rttm_line(file_id, s, e, label):
    return f"SPEAKER {file_id} 1 {s:.3f} {e - s:.3f} <NA> <NA> {label} <NA> <NA>\n"


def make_corpus(root, meetings=MEETINGS, corpus="alimeeting", subset="eval", headset=True, skip_headset=()):
    cdir = root / corpus
    (cdir / "lists").mkdir(parents=True, exist_ok=True)
    (cdir / "rttm" / subset).mkdir(parents=True, exist_ok=True)
    (cdir / "lists" / f"{subset}.lst").write_text("".join(u + "\n" for u in meetings), encoding="utf-8")
    for uri, spk in meetings.items():
        _wav(cdir / "wav" / subset / f"{uri}.wav")
        lines = sorted((s, e, lab) for lab, segs in spk.items() for s, e in segs)
        (cdir / "rttm" / subset / f"{uri}.rttm").write_text(
            "".join(_rttm_line(uri, s, e, lab) for s, e, lab in lines), encoding="utf-8")
        if not headset:
            continue
        for lab, segs in spk.items():
            if (uri, lab) in skip_headset:
                continue
            name = lab[2:]  # folder drops N_, files keep it, headset RTTM label drops it
            folder = cdir / "enroll" / f"{uri}_{name}"
            _wav(folder / f"{uri}_{lab}.wav")
            (folder / f"{uri}_{lab}.rttm").write_text(
                "".join(_rttm_line(f"{uri}_{lab}", s, e, name) for s, e in segs), encoding="utf-8")
    return root


@pytest.fixture()
def corpus_root(tmp_path):
    return make_corpus(tmp_path / "data")


def _rows(rows, uri, n):
    return next(r for r in rows if r["uri"] == uri and r["n_over"] == n)


def test_interval_helpers():
    assert merge_intervals([(5, 6), (1, 3), (2, 4), (6, 7), (9, 9)]) == [(1, 4), (5, 7)]
    assert subtract_intervals((0, 10), [(2, 3), (5, 12)]) == [(0, 2), (3, 5)]
    assert subtract_intervals((0, 10), []) == [(0, 10)]
    spans, used, enrollable, parents = select_enrollment([(1, 3), (4, 4.5), (5, 15), (20, 30)], 20.0, 1.0)
    assert spans == [[1, 3], [5, 15], [20, 28]] and used == 20.0 and enrollable == 22.0
    assert parents == [(1, 3), (5, 15), (20, 30)]
    spans, used, enrollable, _ = select_enrollment([(0, 5), (6, 12)], 20.0, 1.0)
    assert spans == [[0, 5], [6, 12]] and used == 11.0 == enrollable  # short speaker: take everything


def test_speaker_name_mapping():
    assert speaker_name("alimeeting", "N_SPK8013") == "SPK8013"
    assert speaker_name("aishell4", "L_R003S01C02_006-M") == "L_R003S01C02_006-M"
    with pytest.raises(ValueError):
        speaker_name("alimeeting", "SPK8013")


def test_headset_manifest_paths_and_spans(corpus_root):
    rows = build_registration("alimeeting", "eval", "eval.lst", "headset", (0,), data_root=corpus_root)
    r = _rows(rows, "R1_M1", 0)
    assert r["mode"] == "match-regist" and r["n_over"] == 0 and r["n_over_actual"] == 0 and r["extras"] == []
    assert r["roster"] == {"SPK0001": "enroll/R1_M1_SPK0001/R1_M1_N_SPK0001.wav",
                           "SPK0002": "enroll/R1_M1_SPK0002/R1_M1_N_SPK0002.wav"}
    assert r["labels"] == {"SPK0001": "N_SPK0001", "SPK0002": "N_SPK0002"}
    assert r["enroll_spans"]["SPK0001"] == [[1, 3], [5, 15], [20, 28]]  # 0.5 s segment skipped
    assert r["enroll_spans"]["SPK0002"] == [[2, 8], [30, 44]]
    assert r["enroll_s"] == {"SPK0001": 20.0, "SPK0002": 20.0}
    assert r["exclude_spans"] == []  # FORMATS 8: headset need not be time-disjoint
    assert list(r)[:3] == ["uri", "mode", "n_over"]


def test_farfield_spans_exclusion_and_overlap(corpus_root):
    rows, table = build_registration("alimeeting", "eval", "eval.lst", "farfield", (0,), data_root=corpus_root,
                                     return_table=True)
    r = _rows(rows, "R1_M1", 0)
    assert r["roster"] == {"SPK0001": "wav/eval/R1_M1.wav", "SPK0002": "wav/eval/R1_M1.wav"}
    assert r["enroll_spans"] == {"SPK0001": [[1, 3], [5, 15], [20, 28]], "SPK0002": [[2, 8], [30, 44]]}
    # full extents of the segments enrollment was drawn from, merged over the meeting's own speakers
    assert r["exclude_spans"] == [[1, 15], [20, 55]]
    assert table["SPK0001"].enrollable_s == 42.0 and table["SPK0002"].enrollable_s == 31.0
    # overlap accounting: SPK0001 [1,3]&(2,8)=1, [5,15]&(2,8)=3 ; SPK0002 [2,8]&{(1,3),(4,4.5),(5,15)}=4.5,
    # [30,44]&(40,60)=4
    assert table["SPK0001"].overlap_s == 4.0 and table["SPK0002"].overlap_s == 8.5

    rows_x, table_x = build_registration("alimeeting", "eval", "eval.lst", "farfield", (0,),
                                         data_root=corpus_root, exclude_overlap=True, return_table=True)
    rx = _rows(rows_x, "R1_M1", 0)
    assert rx["enroll_spans"]["SPK0001"] == [[1, 2], [8, 15], [20, 30], [55, 57]]
    assert rx["enroll_spans"]["SPK0002"] == [[3, 4], [30, 40]]  # only 11 s of single-speaker speech
    assert rx["enroll_s"] == {"SPK0001": 20.0, "SPK0002": 11.0}
    assert table_x["SPK0001"].overlap_s == 0.0 and table_x["SPK0002"].overlap_s == 0.0
    # parents (1,3),(5,15),(20,30),(40,60) + (2,8),(30,55)
    assert rx["exclude_spans"] == [[1, 15], [20, 60]]


def test_over_regist_sampling(corpus_root):
    n_values = (0, 1, 3, 10)
    rows = build_registration("alimeeting", "eval", "eval.lst", "headset", n_values, data_root=corpus_root)
    assert len(rows) == 3 * len(n_values)
    own = {u: {n[2:] for n in spk} for u, spk in MEETINGS.items()}
    everyone = set().union(*own.values())
    for uri in MEETINGS:
        prev = []
        for n in n_values:
            r = _rows(rows, uri, n)
            assert r["mode"] == ("match-regist" if n == 0 else "over-regist")
            assert not set(r["extras"]) & own[uri]  # extras never come from the same meeting
            pool = everyone - own[uri]
            assert r["n_over_actual"] == min(n, len(pool)) == len(r["extras"])
            assert r["extras"][:len(prev)] == prev  # nested across the sweep
            prev = r["extras"]
            assert set(r["roster"]) == own[uri] | set(r["extras"])
            assert list(r["roster"]) == sorted(r["roster"])
            for x in r["extras"]:
                assert r["roster_uri"][x] != uri
                assert r["enroll_spans"][x]  # extras carry their own enrollment spans
    assert _rows(rows, "R2_M2", 10)["n_over_actual"] == 4  # capped at the pool size
    # deterministic, and identical extras for both enrollment sources
    again = build_registration("alimeeting", "eval", "eval.lst", "headset", n_values, data_root=corpus_root)
    far = build_registration("alimeeting", "eval", "eval.lst", "farfield", n_values, data_root=corpus_root)
    assert again == rows
    assert [r["extras"] for r in far] == [r["extras"] for r in rows]
    # the seed matters
    names = {u: sorted(n[2:] for n in spk) for u, spk in MEETINGS.items()}
    orders = {extras_order("R1_M1", names, seed=s)[0:5].__repr__() for s in range(20)}
    assert len(orders) > 1


def test_extras_exclude_farfield_spans_of_other_meeting(corpus_root):
    rows = build_registration("alimeeting", "eval", "eval.lst", "farfield", (5,), data_root=corpus_root)
    r = _rows(rows, "R1_M1", 5)
    # exclude_spans only covers this meeting's own speakers, never the extras' meetings
    assert r["exclude_spans"] == [[1, 15], [20, 55]]
    assert r["roster"]["SPK0003"] == "wav/eval/R2_M2.wav" and r["enroll_spans"]["SPK0003"] == [[0, 20]]


def test_insufficient_enrollment_fails_loudly(tmp_path):
    meetings = {
        "R1_M1": {"N_SPK0001": [(0, 30)], "N_SPK0002": [(30, 36), (36.5, 36.9), (40, 43.5)]},  # 9.5 s >= 1 s
        "R2_M2": {"N_SPK0003": [(0, 5), (10, 14)], "N_SPK0004": [(20, 60)]},  # 9 s
    }
    root = make_corpus(tmp_path / "data", meetings)
    with pytest.raises(InsufficientEnrollmentError) as exc:
        build_registration("alimeeting", "eval", "eval.lst", "farfield", data_root=root)
    msg = str(exc.value)
    assert "2 speaker(s)" in msg and "N_SPK0002" in msg and "N_SPK0003" in msg and "N_SPK0001" not in msg
    # a lower threshold lets it through and records the short enrollment
    rows = build_registration("alimeeting", "eval", "eval.lst", "farfield", (0,), data_root=root,
                              min_enrollable=5.0)
    assert _rows(rows, "R1_M1", 0)["enroll_s"]["SPK0002"] == 9.5


def test_missing_headset_and_corpus_without_headsets(tmp_path):
    root = make_corpus(tmp_path / "data", skip_headset={("R3_M3", "N_SPK0007")})
    with pytest.raises(ValueError, match="R3_M3 N_SPK0007: missing"):
        build_registration("alimeeting", "eval", "eval.lst", "headset", data_root=root)
    a4 = make_corpus(tmp_path / "a4", {"S_R1": {"S_R1_001-M": [(0, 30)]}, "S_R2": {"S_R2_001-F": [(0, 30)]}},
                     corpus="aishell4", subset="test", headset=False)
    with pytest.raises(ValueError, match="no headset"):
        build_registration("aishell4", "test", "test.lst", "headset", data_root=a4)
    rows = build_registration("aishell4", "test", "test.lst", "farfield", (0, 1), data_root=a4)
    r = _rows(rows, "S_R1", 1)
    assert r["roster"] == {"S_R1_001-M": "wav/test/S_R1.wav", "S_R2_001-F": "wav/test/S_R2.wav"}
    assert r["extras"] == ["S_R2_001-F"]
