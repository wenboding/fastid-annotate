"""Synthetic tests for wpf.eval.clips (FORMATS section 7)."""
import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from wpf.eval.clips import (DEFAULT_SEED, clip_reference, clip_rttm, clips_overlapping, cut_clips,
                            make_clip_manifest, plan_clips, read_manifest, stable_hash, verify_sha256,
                            write_manifest)

SR = 16000


def _check_protocol(rows, uri, n_frames, lo=40.0, hi=50.0):
    end_floor = (n_frames * 100 // SR) / 100
    assert [r["clip_id"] for r in rows] == [f"{uri}_c{k:04d}" for k in range(len(rows))]
    prev = 0.0
    for r in rows:
        assert r["uri"] == uri
        assert r["start"] == prev  # contiguous from 0, no gaps / overlaps
        assert lo - 1e-9 <= r["end"] - r["start"] <= hi + 1e-9
        for t in (r["start"], r["end"]):
            frames = t * SR
            assert abs(frames - round(frames)) < 1e-6 and round(frames) % 160 == 0  # 10 ms grid
        prev = r["end"]
    assert prev <= end_floor + 1e-9
    assert end_floor - prev < lo  # remainder < lo dropped


def test_stable_hash_is_sha256_prefix():
    assert stable_hash("R8001_M8004") == int.from_bytes(hashlib.sha256(b"R8001_M8004").digest()[:4], "big")


@pytest.mark.parametrize("seconds", [0.0, 39.99, 40.0, 49.5, 95.0, 1000.0, 1573.85, 2362.945])
def test_plan_clips_protocol(seconds):
    n_frames = int(round(seconds * SR))
    rows = plan_clips("R8001_M8004", n_frames)
    _check_protocol(rows, "R8001_M8004", n_frames)
    if seconds < 40.0:
        assert rows == []
    if seconds == 40.0:
        assert rows == [{"clip_id": "R8001_M8004_c0000", "uri": "R8001_M8004", "start": 0.0, "end": 40.0}]


def test_plan_clips_deterministic_and_seeded():
    n = 1800 * SR
    a = plan_clips("R8001_M8004", n)
    assert a == plan_clips("R8001_M8004", n)
    assert a != plan_clips("R8001_M8004", n, seed=DEFAULT_SEED + 1)
    other = plan_clips("R8003_M8001", n)
    assert [r["end"] - r["start"] for r in a] != [r["end"] - r["start"] for r in other]
    # lengths follow the documented generator exactly
    rng = np.random.default_rng(DEFAULT_SEED + stable_hash("R8001_M8004"))
    expected = [round(float(rng.uniform(40.0, 50.0)) * 100) / 100 for _ in range(3)]
    assert [round(r["end"] - r["start"], 2) for r in a[:3]] == expected


def test_overshoot_remainder_becomes_last_clip_and_short_remainder_dropped():
    uri = next(u for u in (f"U{i}" for i in range(100)) if plan_clips(u, 100 * SR)[0]["end"] >= 41.0)
    first_len = plan_clips(uri, 100 * SR)[0]["end"]
    # remaining span in [lo, drawn length) -> kept as the (only) clip, ending at the file end
    rows = plan_clips(uri, int(round((first_len - 0.5) * SR)))
    assert len(rows) == 1 and rows[0]["end"] == round(first_len - 0.5, 2)
    # first clip fits; the 39.99 s left afterwards is dropped
    rows = plan_clips(uri, int(round((first_len + 39.99) * SR)))
    assert len(rows) == 1 and rows[0]["end"] == first_len


def test_make_manifest_write_verify_and_cut(tmp_path):
    root = tmp_path / "data"
    (root / "toy" / "wav" / "dev").mkdir(parents=True)
    (root / "toy" / "lists").mkdir(parents=True)
    signals = {}
    for uri, secs in (("A1", 131.37), ("B2", 30.0)):
        sig = (np.arange(int(secs * SR)) % 30011 - 15000).astype(np.int16)
        sf.write(str(root / "toy" / "wav" / "dev" / f"{uri}.wav"), sig, SR, subtype="PCM_16")
        signals[uri] = sig
    (root / "toy" / "lists" / "dev.lst").write_text("A1\nB2\n", encoding="utf-8")

    rows = make_clip_manifest("toy", "dev", "dev.lst", data_root=root)
    assert {r["uri"] for r in rows} == {"A1"}  # B2 (30 s) is shorter than one clip
    _check_protocol(rows, "A1", len(signals["A1"]))
    assert rows == make_clip_manifest("toy", "dev", "dev.lst", data_root=root)

    path = tmp_path / "clips" / "toy_dev.clips.jsonl"
    digest = write_manifest(rows, path)
    assert (tmp_path / "clips" / "toy_dev.clips.jsonl.sha256").read_text(encoding="utf-8") == \
        f"{digest} *toy_dev.clips.jsonl\n"
    assert b"\r\n" not in path.read_bytes()
    assert verify_sha256(path) is True
    assert read_manifest(path) == rows

    out = tmp_path / "wav"
    written = cut_clips(path, root / "toy" / "wav" / "dev", out)
    assert len(written) == len(rows)
    for r, w in zip(rows, written):
        data, sr = sf.read(str(w), dtype="int16")
        info = sf.info(str(w))
        assert sr == SR and info.channels == 1 and info.subtype == "PCM_16"
        s, e = round(r["start"] * SR), round(r["end"] * SR)
        np.testing.assert_array_equal(data, signals["A1"][s:e])
    mtimes = [w.stat().st_mtime_ns for w in written]
    cut_clips(path, root / "toy" / "wav" / "dev", out)  # existing complete clips are kept
    assert [w.stat().st_mtime_ns for w in written] == mtimes

    path.write_text(path.read_text(encoding="utf-8").replace('"A1"', '"A9"'), encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        read_manifest(path)


MANIFEST = [
    {"clip_id": "M_c0000", "uri": "M", "start": 0.0, "end": 40.0},
    {"clip_id": "M_c0001", "uri": "M", "start": 40.0, "end": 85.0},  # file end 110 -> remainder dropped
]


def test_clip_reference_midpoint_assignment():
    refs = [
        {"uri": "M", "speaker": "S1", "start": 38.0, "end": 44.0, "text": "a", "raw_text": "A"},  # mid 41
        {"uri": "M", "speaker": "S2", "start": 30.0, "end": 46.0, "text": "b"},  # mid 38 -> clip 0, clamped
        {"uri": "M", "speaker": "S1", "start": 39.0, "end": 41.0, "text": "c"},  # mid exactly 40 -> clip 1
        {"uri": "M", "speaker": "S2", "start": 1.0, "end": 2.0, "text": "d"},
        {"uri": "M", "speaker": "S1", "start": 84.0, "end": 90.0, "text": "e"},  # mid 87 -> dropped remainder
        {"uri": "OTHER", "speaker": "S1", "start": 1.0, "end": 2.0, "text": "f"},
    ]
    out = clip_reference(refs, MANIFEST)
    assert set(out) == {"M_c0000", "M_c0001"}
    c0, c1 = out["M_c0000"], out["M_c0001"]
    assert [r["text"] for r in c0] == ["d", "b"]  # sorted by clip-relative start
    assert [r["text"] for r in c1] == ["c", "a"]
    b = c0[1]
    assert (b["uri"], b["start"], b["end"], b["parent_uri"], b["parent_start"], b["parent_end"]) == \
        ("M_c0000", 30.0, 40.0, "M", 30.0, 46.0)
    a = c1[1]
    assert (a["start"], a["end"], a["raw_text"], a["speaker"]) == (0.0, 4.0, "A", "S1")
    assert c1[0]["start"] == 0.0 and c1[0]["end"] == 1.0
    assert sum(len(v) for v in out.values()) == 4


def test_clip_rttm_clipping(tmp_path):
    rttm = tmp_path / "M.rttm"
    rttm.write_text(
        "SPEAKER M 1 10.000 5.000 <NA> <NA> N_SPK1 <NA> <NA>\n"   # inside clip 0
        "SPEAKER M 1 39.970 5.030 <NA> <NA> N_SPK2 <NA> <NA>\n"   # 0.03 s sliver in clip 0 dropped
        "SPEAKER M 1 38.000 2.050 <NA> <NA> N_SPK1 <NA> <NA>\n"   # 2.0 s + 0.05 s piece (kept)
        "SPEAKER M 1 80.000 20.000 <NA> <NA> N_SPK2 <NA> <NA>\n"  # clipped at 85, remainder dropped
        "SPEAKER M 1 90.000 5.000 <NA> <NA> N_SPK1 <NA> <NA>\n",  # in the dropped remainder
        encoding="utf-8")
    out = clip_rttm(rttm, MANIFEST)
    assert out["M_c0000"] == [
        "SPEAKER M_c0000 1 10.000 5.000 <NA> <NA> N_SPK1 <NA> <NA>",
        "SPEAKER M_c0000 1 38.000 2.000 <NA> <NA> N_SPK1 <NA> <NA>",
    ]
    assert out["M_c0001"] == [
        "SPEAKER M_c0001 1 0.000 0.050 <NA> <NA> N_SPK1 <NA> <NA>",
        "SPEAKER M_c0001 1 0.000 5.000 <NA> <NA> N_SPK2 <NA> <NA>",
        "SPEAKER M_c0001 1 40.000 5.000 <NA> <NA> N_SPK2 <NA> <NA>",
    ]


def test_clips_overlapping():
    assert clips_overlapping(MANIFEST, {"M": [[39.0, 40.0]]}) == {"M_c0000"}  # touching 40 is not overlap
    assert clips_overlapping(MANIFEST, {"M": [[39.0, 40.5]]}) == {"M_c0000", "M_c0001"}
    assert clips_overlapping(MANIFEST, {"M": [[90.0, 95.0]], "X": [[0.0, 100.0]]}) == set()


def test_manifest_rows_serialise_like_formats_example():
    row = plan_clips("R8001_M8004", 100 * SR)[0]
    assert list(row) == ["clip_id", "uri", "start", "end"]
    assert json.loads(json.dumps(row)) == row


# ----------------------------------------------------------------------------------------------- clip protocol v2
from wpf.eval.clips import (busy_intervals, first_free_tick_after, free_tick_ranges, main,  # noqa: E402
                            make_clip_manifest_v2, nearest_free_tick, plan_clips_aligned, read_jsonl,
                            utterance_placement, whole_utterance_check)


def _target_ticks(uri, k=1, seed=DEFAULT_SEED):
    """The first k drawn lengths of the v1/v2 rng for ``uri`` in 10 ms ticks."""
    rng = np.random.default_rng(seed + stable_hash(uri))
    return [int(round(float(rng.uniform(40.0, 50.0)) * 100)) for _ in range(k)]


def _utt(s, e, spk="A", text="hao"):
    return {"uri": "U", "speaker": spk, "start": s, "end": e, "text": text}


def _free_brute(utts, t):
    """t (s) is free iff no utterance has start < t < end (exact via integer ms)."""
    tm = round(t * 1000)
    return not any(round(u["start"] * 1000) < tm < round(u["end"] * 1000) for u in utts)


def test_busy_intervals_and_free_ticks():
    spans = [(1000, 2000), (2000, 3000), (2500, 4000), (5005, 5007), (7000, 7000)]
    assert busy_intervals(spans) == [(1000, 2000), (2000, 4000), (5005, 5007)]  # touching spans are not merged
    assert free_tick_ranges(spans, 1000) == [(0, 100), (200, 200), (400, 500), (501, 1000)]
    assert free_tick_ranges([], 300) == [(0, 300)]
    assert free_tick_ranges([(0, 3000)], 300) == [(0, 0), (300, 300)]  # file start / end always free
    assert free_tick_ranges([(8807, 8809)], 1000) == [(0, 880), (881, 1000)]  # sub-tick gaps never yield a tick inside


def test_nearest_free_tick_window_and_ties():
    ranges = [(0, 100), (200, 200), (400, 500)]
    assert nearest_free_tick(ranges, 150, 450, 300) == 200   # 200 and 400 are both 100 away -> the earlier one
    assert nearest_free_tick(ranges, 150, 450, 330) == 400
    assert nearest_free_tick(ranges, 150, 450, 420) == 420   # target itself is free
    assert nearest_free_tick(ranges, 101, 199, 150) is None  # window without a free tick
    assert first_free_tick_after(ranges, 199) == 200 and first_free_tick_after(ranges, 200) == 400
    assert first_free_tick_after(ranges, 500) is None


def test_v2_snaps_to_nearest_free_time():
    uri = "SNAP"
    T = _target_ticks(uri)[0] / 100  # target end of the first clip (start 0)
    # continuous speech with two short pauses: [T-3.0, T-2.8] and [T+1.0, T+1.2]; the second is nearer the target
    utts = [_utt(0.0, round(T - 3.0, 2)), _utt(round(T - 2.8, 2), round(T + 1.0, 2), "B"), _utt(round(T + 1.2, 2), 160.0)]
    rows, info = plan_clips_aligned(uri, 200 * SR, utts)
    assert rows[0]["start"] == 0.0 and rows[0]["end"] == round(T + 1.0, 2) and rows[0]["extended"] is False
    assert rows[0]["target_end"] == T and info["snaps"][0] == pytest.approx(1.0)
    place = utterance_placement(rows, utts)
    assert place["straddling"] == [] and place["outside"] == []


def test_v2_window_is_35_to_55_seconds():
    uri = "WIN"
    # speech everywhere in the first 80 s except single free points at 34.9, 35.0, 55.0 and 55.1 s
    pts = [34.9, 35.0, 55.0, 55.1]
    edges = [0.0] + pts + [80.0]
    utts = [_utt(a, b, "AB"[i % 2]) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    rows, _ = plan_clips_aligned(uri, 300 * SR, utts)
    T = _target_ticks(uri)[0] / 100
    assert rows[0]["end"] == (35.0 if T - 35.0 <= 55.0 - T else 55.0)  # never 34.9 / 55.1 (outside the window)
    assert not rows[0]["extended"]


def test_v2_extension_when_window_has_no_free_time():
    uri = "EXT"
    # free only at 30 s (before the window) and from 70 s on; the window [35, 55] is fully covered by overlapping speech
    utts = [_utt(0.0, 30.0), _utt(30.0, 50.0, "B"), _utt(45.0, 62.0, "C"), _utt(60.0, 70.0, "A")]
    rows, info = plan_clips_aligned(uri, 200 * SR, utts)
    assert rows[0]["start"] == 0.0 and rows[0]["end"] == 70.0 and rows[0]["extended"] is True
    assert info["extended"] == [f"{uri}_c0000"]
    assert all(not r["extended"] for r in rows[1:])  # silence afterwards -> normal clips
    for r in rows[1:]:
        assert 35.0 <= r["end"] - r["start"] <= 55.0


def test_v2_tail_drop_and_file_end():
    uri = "TAIL"
    T = _target_ticks(uri)[0] / 100
    # no speech: the first clip ends exactly at the target; a remainder of 34.99 s is dropped, 35.00 s is a clip
    rows, info = plan_clips_aligned(uri, int(round((T + 34.99) * SR)), [])
    assert [(r["start"], r["end"]) for r in rows] == [(0.0, T)] and info["tail"] == [T, round(T + 34.99, 2)]
    rows, info = plan_clips_aligned(uri, int(round((T + 35.0) * SR)), [])
    assert [(r["start"], r["end"]) for r in rows] == [(0.0, T), (T, round(T + 35.0, 2))] and info["tail"] is None
    # an utterance in the dropped tail is whole in the tail, never cut
    n = int(round((T + 20.0) * SR))
    utts = [_utt(5.0, 8.0), _utt(round(T + 2.0, 2), round(T + 9.0, 2), "B")]
    rows, info = plan_clips_aligned(uri, n, utts)
    place = utterance_placement(rows, utts, end_s=info["end_s"])
    assert len(place["inside"]) == 1 and place["tail"] == [utts[1]] and place["straddling"] == []
    # shorter than min_len -> no clip at all
    assert plan_clips_aligned(uri, 34 * SR, utts[:1])[0] == []


@pytest.mark.parametrize("case", range(25))
def test_v2_never_splits_an_utterance(case):
    rng = np.random.default_rng(1000 + case)
    dur = float(rng.uniform(60, 900))
    utts, t = [], 0.0
    while t < dur:  # dense overlapping speech with occasional pauses, ms-precision times
        s = round(t + float(rng.exponential(0.4)), 3)
        e = round(s + float(rng.uniform(0.3, 12.0)), 3)
        utts.append(_utt(s, min(e, dur + 1.0), f"S{int(rng.integers(4))}"))
        t = s + float(rng.uniform(0.0, 6.0))
    uri = f"R{case}"
    n_frames = int(round(dur * SR))
    rows, info = plan_clips_aligned(uri, n_frames, utts)
    end_s = (n_frames * 100 // SR) / 100
    place = utterance_placement(rows, utts, end_s=end_s)
    assert place["straddling"] == [] and place["outside"] == []
    assert len(place["inside"]) + len(place["tail"]) == len(utts)
    prev = 0.0
    for r in rows:
        assert r["start"] == prev and r["end"] - r["start"] >= 35.0 - 1e-9
        assert _free_brute(utts, r["end"]) or r["end"] == end_s
        for tt in (r["start"], r["end"]):
            assert abs(tt * 100 - round(tt * 100)) < 1e-6  # 10 ms grid
        if r["extended"]:
            assert r["end"] - r["start"] > 55.0
            window = [round(r["start"] + k / 100, 2) for k in range(3500, 5501)]
            assert not any(_free_brute(utts, w) for w in window if w <= end_s)  # really no free tick in the window
            # and nothing free between the window end and the chosen boundary
            assert not any(_free_brute(utts, round(r["start"] + k / 100, 2))
                           for k in range(5501, int(round((r["end"] - r["start"]) * 100))))
        else:
            assert r["end"] - r["start"] <= 55.0 + 1e-9
        prev = r["end"]
    assert end_s - prev < 35.0
    # same seed -> same plan; the first target equals the v1 draw
    assert plan_clips_aligned(uri, n_frames, utts)[0] == rows
    if rows:
        assert rows[0]["target_end"] == _target_ticks(uri)[0] / 100


def test_utterance_placement_counts_v1_straddles():
    utts = [_utt(1.0, 2.0), _utt(39.0, 41.0, "B"), _utt(84.0, 86.0), _utt(90.0, 95.0, "B"), _utt(40.0, 40.0)]
    place = utterance_placement(MANIFEST, utts)
    assert place["straddling"] == [utts[1], utts[2]]  # 40 s inside (39, 41); the last clip end 85 inside (84, 86)
    assert place["tail"] == [utts[3]]
    assert [cid for cid, _ in place["inside"]] == ["M_c0000", "M_c0001"]  # zero-length at 40 -> the clip starting at 40


def _toy_world(tmp_path, utts_by_uri, secs_by_uri):
    root = tmp_path / "data"
    for sub in ("toy/wav/dev", "toy/lists", "toy/rttm/dev", "_p10/refs/toy_dev"):
        (root / sub).mkdir(parents=True)
    signals = {}
    for uri, secs in secs_by_uri.items():
        sig = (np.arange(int(secs * SR)) % 30011 - 15000).astype(np.int16)
        sf.write(str(root / "toy" / "wav" / "dev" / f"{uri}.wav"), sig, SR, subtype="PCM_16")
        signals[uri] = sig
        rows = [dict(u, uri=uri) for u in utts_by_uri.get(uri, [])]
        (root / "_p10" / "refs" / "toy_dev" / f"{uri}.ref.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        (root / "toy" / "rttm" / "dev" / f"{uri}.rttm").write_text(
            "".join(f"SPEAKER {uri} 1 {r['start']:.3f} {r['end'] - r['start']:.3f} <NA> <NA> {r['speaker']} <NA> <NA>\n"
                    for r in rows), encoding="utf-8")
    (root / "toy" / "lists" / "dev.lst").write_text("".join(u + "\n" for u in secs_by_uri), encoding="utf-8")
    return root, signals


def test_v2_build_cli_end_to_end(tmp_path):
    utts = {"A1": [_utt(0.5, 30.0), _utt(29.0, 47.5, "B"), _utt(46.0, 70.0, "C"), _utt(70.0, 75.0, "A"),
                   _utt(80.0, 90.0, "B", "en en"), _utt(112.0, 118.0, "A", "dui")],
            "B2": [_utt(1.0, 2.0)]}
    root, signals = _toy_world(tmp_path, utts, {"A1": 131.37, "B2": 30.0})
    rows, per = make_clip_manifest_v2("toy", "dev", "dev.lst", data_root=root)
    assert rows == make_clip_manifest("toy", "dev", "dev.lst", data_root=root, align="utterance")
    assert {r["uri"] for r in rows} == {"A1"} and per["B2"]["tail"] == [0.0, 30.0]  # B2 shorter than 35 s
    # (0.5, 70) is one stretch of overlapping speech; 70 s is free because [46, 70] and [70, 75] only touch there
    assert rows[0]["end"] == 70.0 and rows[0]["extended"]
    out_root = root / "_p10" / "clips_v2"
    assert main(["build", "--align", "utterance", "--corpus", "toy", "--subset", "dev", "--list", "dev.lst",
                 "--out-root", str(out_root), "--data-root", str(root)]) == 0
    manifest = out_root / "toy_dev.clips.jsonl"
    assert verify_sha256(manifest) is True and read_manifest(manifest) == rows
    meta = json.loads((out_root / "toy_dev.clips.meta.json").read_text(encoding="utf-8"))
    s = meta["summary"]
    assert meta["protocol"] == "clips-v2-utterance-aligned" and meta["checks"]["straddling_utterances"] == 0
    assert s["n_clips"] == len(rows) and s["n_extended"] == 1 and s["straddling_utterances"] == 0
    assert s["n_ref_tokens"] == s["n_tokens_in_clips"] + s["dropped_tail_tokens"] and s["n_ref_utts"] == 7
    assert meta["v1_comparison"] is None  # no v1 manifest in the toy world
    for r in rows:
        data, _ = sf.read(str(out_root / "wav" / "toy_dev" / f"{r['clip_id']}.wav"), dtype="int16")
        np.testing.assert_array_equal(data, signals["A1"][round(r["start"] * SR):round(r["end"] * SR)])
        assert (out_root / "uem" / "toy_dev" / f"{r['clip_id']}.uem").is_file()
        assert (out_root / "rttm" / "toy_dev" / f"{r['clip_id']}.rttm").is_file()
    assert (out_root / "lists" / "toy_dev.lst").read_text(encoding="utf-8").split() == [r["clip_id"] for r in rows]
    assert meta["checks"]["rttm_segments_cut_by_boundaries"] == 0 and meta["checks"]["rttm_segments_cut_at_utterance_junction"] == 0
    # rebuilding is idempotent; a different manifest is refused without --overwrite
    assert main(["build", "--align", "utterance", "--corpus", "toy", "--subset", "dev", "--list", "dev.lst",
                 "--out-root", str(out_root), "--data-root", str(root), "--no-wav"]) == 0
    assert main(["build", "--align", "utterance", "--corpus", "toy", "--subset", "dev", "--list", "dev.lst",
                 "--out-root", str(out_root), "--data-root", str(root), "--no-wav", "--seed", "7"]) == 2
    assert read_manifest(manifest) == rows
    # the v1 clip folder is never a v2 target
    assert main(["build", "--align", "utterance", "--corpus", "toy", "--subset", "dev", "--list", "dev.lst",
                 "--out-root", str(root / "_p10" / "clips"), "--data-root", str(root), "--no-wav"]) == 2
    # clip references: exact (no clamping), --require-whole passes on v2 and refuses a v1-style manifest
    ref_out = root / "_p10" / "refs" / "clips_v2" / "toy_dev"
    assert main(["refs", "--manifest", str(manifest), "--ref-dir", str(root / "_p10" / "refs" / "toy_dev"),
                 "--out-dir", str(ref_out), "--require-whole"]) == 0
    n_written = 0
    for r in rows:
        for cr in read_jsonl(ref_out / f"{r['clip_id']}.ref.jsonl"):
            assert cr["start"] == round(cr["parent_start"] - r["start"], 3)
            assert cr["end"] == round(cr["parent_end"] - r["start"], 3)
            n_written += 1
    assert n_written == s["n_utts_in_clips"]
    v1_like = tmp_path / "v1.clips.jsonl"
    write_manifest([{"clip_id": "A1_c0000", "uri": "A1", "start": 0.0, "end": 45.0}], v1_like)
    assert whole_utterance_check(read_manifest(v1_like), root / "_p10" / "refs" / "toy_dev")["ok"] is False
    assert main(["refs", "--manifest", str(v1_like), "--ref-dir", str(root / "_p10" / "refs" / "toy_dev"),
                 "--out-dir", str(tmp_path / "x"), "--require-whole"]) == 1
    assert not (tmp_path / "x").exists()
