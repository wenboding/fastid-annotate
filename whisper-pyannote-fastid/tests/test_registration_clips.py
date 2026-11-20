"""Synthetic CPU tests for wpf.eval.registration_clips (per-clip rosters: present / absent / extras / exclusion)."""
import json

import pytest

from wpf.eval.clips import read_manifest, verify_sha256, write_manifest
from wpf.eval.registration_clips import (build_and_write, build_clip_registration, build_clip_row, main,
                                         meeting_speakers, missing_voiceprints, present_speakers)

N_OVER = (0, 1, 2)
# meeting M1 has speakers A, B, C; meeting M2 has D, E.  Extras come from the other meeting (nested permutations).
EXTRAS = {"M1": ["E", "D"], "M2": ["B", "A"]}
SPEAKERS = {"M1": ["A", "B", "C"], "M2": ["D", "E"]}
EXCLUDE = {"M1": [[0.0, 10.0], [100.0, 105.0]], "M2": [[50.0, 60.0]]}  # far-field enrollment spans (meeting time)
CLIPS = [
    {"clip_id": "M1_c0000", "uri": "M1", "start": 0.0, "end": 45.0},     # intersects [0, 10]
    {"clip_id": "M1_c0001", "uri": "M1", "start": 45.0, "end": 90.0},    # clean
    {"clip_id": "M1_c0002", "uri": "M1", "start": 90.0, "end": 135.0},   # intersects [100, 105]; no speech -> skipped
    {"clip_id": "M2_c0000", "uri": "M2", "start": 0.0, "end": 48.0},     # clean
    {"clip_id": "M2_c0001", "uri": "M2", "start": 48.0, "end": 96.0},    # intersects [50, 60]
]
# clip references: (clip_id, speaker, text); M1_c0002 has only an empty-text utterance
REFS = [
    ("M1_c0000", "A", "今天我们"), ("M1_c0000", "B", "好"), ("M1_c0000", "C", ""),   # C has no token -> absent
    ("M1_c0001", "C", "讨论一下"),
    ("M1_c0002", "A", ""),
    ("M2_c0000", "D", "hello world"), ("M2_c0000", "E", "嗯"),
    ("M2_c0001", "E", "对"),
]


def _meeting_rows(source):
    rows = []
    for uri, spk in SPEAKERS.items():
        for n in N_OVER:
            extras = EXTRAS[uri][:n]
            names = spk + extras
            other = "M2" if uri == "M1" else "M1"
            roster = {s: (f"enroll/{uri}_{s}.wav" if s in spk else f"enroll/{other}_{s}.wav") for s in names}
            rows.append({
                "uri": uri, "mode": "match-regist" if n == 0 else "over-regist", "n_over": n, "n_over_actual": len(extras),
                "corpus": "corp", "subset": "sub", "source": source,
                "roster": dict(sorted(roster.items())),
                "enroll_spans": {s: [[1.0, 21.0]] for s in names}, "enroll_s": {s: 20.0 for s in names},
                "roster_uri": {s: (uri if s in spk else other) for s in names}, "labels": {s: f"N_{s}" for s in names},
                "extras": extras, "exclude_spans": EXCLUDE[uri] if source == "farfield" else [],
            })
    return rows


@pytest.fixture
def refs_dir(tmp_path):
    d = tmp_path / "refs"
    d.mkdir()
    by_clip = {}
    for cid, spk, text in REFS:
        by_clip.setdefault(cid, []).append({"uri": cid, "speaker": spk, "start": 1.0, "end": 2.0, "text": text,
                                            "raw_text": text, "parent_uri": cid.split("_c")[0]})
    for cid, rows in by_clip.items():
        (d / f"{cid}.ref.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return d


def test_present_and_meeting_speakers():
    rows = [{"speaker": "A", "text": "今天"}, {"speaker": "B", "text": ""}, {"speaker": "C", "text": "。"}, {"speaker": "A", "text": "ok"}]
    assert present_speakers(rows) == ["A"]  # punctuation-only text has no token
    row = _meeting_rows("headset")[2]  # M1, n_over 2
    assert row["extras"] == ["E", "D"] and meeting_speakers(row) == ["A", "B", "C"]


def test_rows_present_absent_extras_and_exclusion(refs_dir):
    rows, skipped, stats = build_clip_registration(_meeting_rows("farfield"), CLIPS, refs_dir, source="farfield")
    assert [s["clip_id"] for s in skipped] == ["M1_c0002"] and skipped[0]["reason"] == "no_ref_tokens"
    assert stats["n_clips"] == 5 and stats["n_clips_kept"] == 4 and stats["n_rows"] == 4 * len(N_OVER)
    by = {(r["clip_id"], r["n_over"]): r for r in rows}
    r = by[("M1_c0000", 0)]
    assert r["uri"] == "M1_c0000" and r["parent_uri"] == "M1" and r["mode"] == "match-regist"
    assert r["present"] == ["A", "B"] and r["absent_same_meeting"] == ["C"] and r["extras"] == []
    assert list(r["roster"]) == ["A", "B"] and r["n_over_actual"] == 0
    assert r["roster"]["A"] == "enroll/M1_A.wav" and set(r["enroll_spans"]) == {"A", "B"} and set(r["labels"]) == {"A", "B"}
    assert r["exclude_spans"] == EXCLUDE["M1"] and r["excluded_by_enroll_span"] is True
    r2 = by[("M1_c0000", 2)]
    assert list(r2["roster"]) == ["A", "B", "E", "D"]  # present sorted, then extras in the meeting's nested order
    assert r2["mode"] == "over-regist" and r2["n_over_actual"] == 2 and r2["roster"]["E"] == "enroll/M2_E.wav"
    assert by[("M1_c0000", 1)]["extras"] == ["E"]  # nested: n_over 1 is the prefix of n_over 2
    assert "C" not in r2["roster"] and r2["absent_same_meeting"] == ["C"]  # absent speakers are never registered
    r3 = by[("M1_c0001", 0)]
    assert r3["present"] == ["C"] and r3["absent_same_meeting"] == ["A", "B"] and r3["excluded_by_enroll_span"] is False
    assert by[("M2_c0000", 0)]["excluded_by_enroll_span"] is False and by[("M2_c0001", 0)]["excluded_by_enroll_span"] is True
    assert stats["n_clips_excluded_by_enroll_span"] == 2 and stats["clips_with_all_meeting_speakers"] == 1
    assert stats["roster_size_by_n_over"] == {"0": [1, 2], "1": [2, 3], "2": [3, 4]}
    assert stats["present_per_clip"]["histogram"] == {1: 2, 2: 2}
    for row in rows:  # every row is self-consistent
        assert set(row["roster"]) == set(row["present"]) | set(row["extras"])
        assert not (set(row["absent_same_meeting"]) & set(row["roster"]))
        assert set(row["enroll_spans"]) == set(row["roster"])


def test_headset_rows_are_never_excluded(refs_dir):
    rows, _, stats = build_clip_registration(_meeting_rows("headset"), CLIPS, refs_dir, source="headset")
    assert all(r["exclude_spans"] == [] and r["excluded_by_enroll_span"] is False for r in rows)
    assert stats["n_clips_excluded_by_enroll_span"] == 0
    # same rosters as farfield (extras are identical across sources)
    far, _, _ = build_clip_registration(_meeting_rows("farfield"), CLIPS, refs_dir, source="farfield")
    assert [list(r["roster"]) for r in rows] == [list(r["roster"]) for r in far]


def test_errors_on_inconsistent_inputs(refs_dir):
    rows = _meeting_rows("headset")
    with pytest.raises(KeyError):  # clip of an unknown meeting
        build_clip_registration(rows, CLIPS + [{"clip_id": "M9_c0000", "uri": "M9", "start": 0.0, "end": 40.0}], refs_dir)
    with pytest.raises(ValueError):  # reference speaker missing from the meeting roster
        build_clip_row(rows[0], CLIPS[0], ["A", "Z"])
    with pytest.raises(ValueError):  # clip / meeting mismatch
        build_clip_row(rows[0], CLIPS[3], ["A"])
    with pytest.raises(ValueError):  # duplicate n_over row
        build_clip_registration(rows + [rows[0]], CLIPS, refs_dir)
    # a clip without a reference file is skipped, not an error
    (refs_dir / "M2_c0001.ref.jsonl").unlink()
    _, skipped, _ = build_clip_registration(rows, CLIPS, refs_dir)
    assert {s["clip_id"]: s["reason"] for s in skipped} == {"M1_c0002": "no_ref_tokens", "M2_c0001": "no_ref_file"}


def test_build_and_write_cli_and_cache_check(tmp_path, refs_dir, capsys):
    data_root = tmp_path / "data"
    reg_dir = data_root / "_p10" / "registration"
    clips_dir = data_root / "_p10" / "clips"
    write_manifest(_meeting_rows("farfield"), reg_dir / "corp_sub_farfield.jsonl")
    write_manifest(CLIPS, clips_dir / "corp_sub.clips.jsonl")
    meta = build_and_write("corp", "sub", "farfield", data_root, refs=refs_dir)
    out = reg_dir / "clips" / "corp_sub_farfield.jsonl"
    assert out.is_file() and verify_sha256(out) is True and meta["manifest_sha256"] == out.with_name(out.name + ".sha256").read_text().split()[0]
    side = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert side["summary"]["n_rows"] == 12 and [s["clip_id"] for s in side["skipped"]] == ["M1_c0002"]
    assert side["inputs"]["registration"]["sha256"] and side["inputs"]["clips"]["sha256"]
    rows = read_manifest(out)
    assert len(rows) == 12 and all(r["corpus"] == "corp" and r["subset"] == "sub" and r["source"] == "farfield" for r in rows)
    # the rows satisfy wpf.enroll.load_manifest / select_row (what `wpf.cli run --reuse` uses)
    from wpf.enroll import load_manifest, select_row

    loaded = load_manifest(out)
    sel = select_row(loaded, "M1_c0000", "over-regist", 2)
    assert list(sel["roster"]) == ["A", "B", "E", "D"]
    with pytest.raises(KeyError):
        select_row(loaded, "M1_c0002", "match-regist", 0)  # skipped clip has no row
    # cache coverage: nothing cached -> every roster speaker missing; after writing pyvp files -> covered
    cache = data_root / "_p10"
    missing = missing_voiceprints(rows, cache)
    assert missing == {"corp_sub_farfield": ["A", "B", "C", "D", "E"]}
    vp = cache / "voiceprints" / "corp_sub_farfield"
    vp.mkdir(parents=True)
    for n in "ABCDE":
        (vp / f"{n}.pyvp").write_bytes(b"x")
    assert missing_voiceprints(rows, cache) == {}
    assert main(["check-cache", "--manifest", str(out), "--cache-root", str(cache)]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["covered"] is True
    # frozen-manifest guard: a tampered meeting manifest is refused
    (reg_dir / "corp_sub_farfield.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sha256"):
        build_and_write("corp", "sub", "farfield", data_root, refs=refs_dir)


def test_clips_version_2_paths_and_cli(tmp_path, refs_dir):
    """v2 (utterance-aligned clips): inputs from _p10/clips_v2 + refs/clips_v2, output registration/clips_v2; v1 untouched."""
    from wpf.eval.registration_clips import clip_manifest_path, clip_refs_dir, clip_registration_path

    data_root = tmp_path / "data"
    p10 = data_root / "_p10"
    assert clip_manifest_path(data_root, "corp", "sub", 2) == p10 / "clips_v2" / "corp_sub.clips.jsonl"
    assert clip_refs_dir(data_root, "corp", "sub", 2) == p10 / "refs" / "clips_v2" / "corp_sub"
    assert clip_registration_path(data_root, "corp", "sub", "headset", clips_version=2) == \
        p10 / "registration" / "clips_v2" / "corp_sub_headset.jsonl"
    assert clip_manifest_path(data_root, "corp", "sub") == p10 / "clips" / "corp_sub.clips.jsonl"  # v1 default
    with pytest.raises(ValueError):
        clip_manifest_path(data_root, "corp", "sub", 3)
    write_manifest(_meeting_rows("headset"), p10 / "registration" / "corp_sub_headset.jsonl")
    write_manifest(CLIPS, p10 / "clips_v2" / "corp_sub.clips.jsonl")
    import shutil

    shutil.copytree(refs_dir, p10 / "refs" / "clips_v2" / "corp_sub")
    assert main(["build", "--corpus", "corp", "--subset", "sub", "--source", "headset", "--data-root", str(data_root),
                 "--clips-version", "2"]) == 0
    out = p10 / "registration" / "clips_v2" / "corp_sub_headset.jsonl"
    assert verify_sha256(out) is True and len(read_manifest(out)) == 4 * len(N_OVER)
    side = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert side["clips_version"] == 2 and side["inputs"]["clips"]["path"].endswith("corp_sub.clips.jsonl")
    assert "clips_v2" in side["inputs"]["clips"]["path"] and not (p10 / "registration" / "clips").exists()
