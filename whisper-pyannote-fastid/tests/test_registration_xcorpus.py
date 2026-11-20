"""Synthetic CPU tests for wpf.eval.registration_xcorpus (cross-corpus Over-Regist extras + voiceprint cache mapping)."""
import hashlib
import json

import numpy as np
import pytest

from wpf.eval.clips import DEFAULT_SEED, read_manifest, stable_hash, verify_sha256, write_manifest
from wpf.eval.registration_xcorpus import (build_and_write, build_xcorpus_rows, populate_cache, speaker_table,
                                           xcorpus_extras)

N_OVER = (0, 1, 5)
BASE = {"A1": ["A1_001-M", "A1_002-F"], "A2": ["A2_001-M", "A2_002-F", "A2_003-M"]}      # AISHELL-4-style meetings
POOL_MEETINGS = {"R1": ["SPK01", "SPK02", "SPK03"], "R2": ["SPK04", "SPK05", "SPK06"]}  # AliMeeting-test-style


def _rows(meetings, corpus, subset, source, path_fn, label_fn, exclude=True):
    rows = []
    all_names = {u: n for u, n in meetings.items()}
    for uri, spk in meetings.items():
        others = sorted(n for u, ns in all_names.items() if u != uri for n in ns)
        for n in N_OVER:
            extras = others[:n]
            names = sorted(spk + extras)
            owner = {s: (uri if s in spk else next(u for u, ns in meetings.items() if s in ns)) for s in names}
            rows.append({"uri": uri, "mode": "match-regist" if n == 0 else "over-regist", "n_over": n, "n_over_actual": len(extras),
                         "corpus": corpus, "subset": subset, "source": source,
                         "roster": {s: path_fn(owner[s]) for s in names},
                         "enroll_spans": {s: [[1.0, 21.0]] for s in names}, "enroll_s": {s: 20.0 for s in names},
                         "roster_uri": {s: owner[s] for s in names}, "labels": {s: label_fn(s) for s in names},
                         "extras": extras, "exclude_spans": [[0.0, 10.0]] if exclude else []})
    return rows


def base_rows():
    return _rows(BASE, "aishell4", "test", "farfield", lambda u: f"wav/test/{u}.wav", lambda s: s)


def pool_rows():
    return _rows(POOL_MEETINGS, "alimeeting", "test", "farfield", lambda u: f"wav/test/{u}.wav", lambda s: f"N_{s}")


def test_speaker_table_and_permutation():
    table = speaker_table(pool_rows())
    assert sorted(table) == [f"SPK0{i}" for i in range(1, 7)]
    assert table["SPK04"] == {"path": "wav/test/R2.wav", "enroll_spans": [[1.0, 21.0]], "enroll_s": 20.0, "roster_uri": "R2", "label": "N_SPK04"}
    bad = pool_rows()
    bad[0]["enroll_spans"]["SPK01"] = [[2.0, 22.0]]
    with pytest.raises(ValueError, match="inconsistent"):
        speaker_table(bad)
    pool = sorted(table)
    order = xcorpus_extras("A1", pool)
    perm = np.random.default_rng(DEFAULT_SEED + stable_hash("A1")).permutation(len(pool))
    assert order == [pool[i] for i in perm] and sorted(order) == pool  # the documented B4 recipe, a permutation
    assert xcorpus_extras("A1", pool) == order and xcorpus_extras("A2", pool) != order or len(pool) < 3
    assert xcorpus_extras("A1", pool, seed=DEFAULT_SEED + 1) != order


def test_build_rows_keep_meeting_part_and_swap_extras():
    rows, info = build_xcorpus_rows(base_rows(), pool_rows())
    assert info["n_pool"] == 6 and info["n_rows"] == 6 and info["n_meetings"] == 2 and info["capped_rows"] == 0
    by = {(r["uri"], r["n_over"]): r for r in rows}
    base = {(r["uri"], r["n_over"]): r for r in base_rows()}
    for key, r in by.items():
        b = base[key]
        assert r["source"] == "farfield_xcorpus" and r["extras_source"] == "alimeeting_test_farfield"
        assert r["corpus"] == "aishell4" and r["subset"] == "test" and r["mode"] == b["mode"] and r["exclude_spans"] == b["exclude_spans"]
        meeting = BASE[r["uri"]]
        assert all(s in r["roster"] and r["roster"][s] == b["roster"][s] for s in meeting)      # same-meeting part untouched
        assert all(e.startswith("SPK") for e in r["extras"]) and len(r["extras"]) == key[1] == r["n_over_actual"]
        assert set(r["roster"]) == set(meeting) | set(r["extras"]) and list(r["roster"]) == sorted(r["roster"])
        for e in r["extras"]:
            assert r["roster"][e].startswith("../alimeeting/wav/test/R") and r["labels"][e] == f"N_{e}" and r["roster_uri"][e] in ("R1", "R2")
            assert r["enroll_spans"][e] == [[1.0, 21.0]] and r["enroll_s"][e] == 20.0
        assert not any(e in BASE["A1"] + BASE["A2"] for e in r["extras"])                      # never a same-corpus extra
    # nested across n_over, same permutation per meeting
    assert by[("A1", 1)]["extras"] == by[("A1", 5)]["extras"][:1] and by[("A1", 0)]["extras"] == []
    assert by[("A1", 5)]["extras"] == xcorpus_extras("A1", [f"SPK0{i}" for i in range(1, 7)])[:5]
    assert info["roster_size_by_n_over"] == {"0": [2, 3], "1": [3, 4], "5": [7, 8]}
    # name clash between pool and base speakers is refused
    clash = pool_rows()
    for r in clash:
        if "SPK01" in r["roster"]:
            r["roster"]["A1_001-M"] = r["roster"].pop("SPK01")
            for k in ("enroll_spans", "enroll_s", "roster_uri", "labels"):
                r[k]["A1_001-M"] = r[k].pop("SPK01")
            r["extras"] = [e if e != "SPK01" else "A1_001-M" for e in r["extras"]]
    with pytest.raises(ValueError, match="collide"):
        build_xcorpus_rows(base_rows(), clash)


def test_populate_cache_copies_and_verifies(tmp_path):
    cache = tmp_path / "_p10"
    vp = cache / "voiceprints"
    for key, names in (("aishell4_test_farfield", ["A1_001-M", "A2_003-M"]), ("alimeeting_test_farfield", ["SPK01", "SPK02"])):
        (vp / key).mkdir(parents=True)
        for n in names:
            (vp / key / f"{n}.pyvp").write_bytes(f"vp-{n}".encode())
            (vp / key / f"{n}.json").write_text(json.dumps({"speaker": n, "quality": 0.7}), encoding="utf-8")
    (vp / "alimeeting_test_farfield" / "_fallbacks.json").write_text(json.dumps([{"speaker": "SPK02", "min_clean_ratio": 0.25}]), encoding="utf-8")
    prov = populate_cache(cache, "aishell4_test_farfield_xcorpus", {"aishell4_test_farfield": ["A1_001-M", "A2_003-M"],
                                                                     "alimeeting_test_farfield": ["SPK01", "SPK02"]})
    tgt = vp / "aishell4_test_farfield_xcorpus"
    assert sorted(p["name"] for p in prov) == ["A1_001-M", "A2_003-M", "SPK01", "SPK02"]
    for p in prov:
        assert (tgt / f"{p['name']}.pyvp").read_bytes() == f"vp-{p['name']}".encode() and p["sha256"] == hashlib.sha256(f"vp-{p['name']}".encode()).hexdigest()
        side = json.loads((tgt / f"{p['name']}.json").read_text(encoding="utf-8"))
        assert side["xcorpus_copy"]["from"] == f"{p['from']}/{p['name']}.pyvp" and side["quality"] == 0.7
    assert json.loads((tgt / "_fallbacks.json").read_text(encoding="utf-8"))[0]["speaker"] == "SPK02"
    assert json.loads((tgt / "_provenance.json").read_text(encoding="utf-8"))["n_files"] == 4
    # idempotent; a differing existing target is an error; a missing source is an error
    populate_cache(cache, "aishell4_test_farfield_xcorpus", {"alimeeting_test_farfield": ["SPK01"]})
    (tgt / "SPK01.pyvp").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="different bytes"):
        populate_cache(cache, "aishell4_test_farfield_xcorpus", {"alimeeting_test_farfield": ["SPK01"]})
    with pytest.raises(FileNotFoundError):
        populate_cache(cache, "aishell4_test_farfield_xcorpus", {"alimeeting_test_farfield": ["SPK99"]})


def test_build_and_write_end_to_end_with_clips(tmp_path):
    data_root = tmp_path / "data"
    reg = data_root / "_p10" / "registration"
    write_manifest(base_rows(), reg / "aishell4_test_farfield.jsonl")
    write_manifest(pool_rows(), reg / "alimeeting_test_farfield.jsonl")
    vp = data_root / "_p10" / "voiceprints"
    for key, names in (("aishell4_test_farfield", BASE["A1"] + BASE["A2"]), ("alimeeting_test_farfield", [f"SPK0{i}" for i in range(1, 7)])):
        (vp / key).mkdir(parents=True)
        for n in names:
            (vp / key / f"{n}.pyvp").write_bytes(f"vp-{n}".encode())
    clips = [{"clip_id": "A1_c0000", "uri": "A1", "start": 0.0, "end": 45.0}, {"clip_id": "A2_c0000", "uri": "A2", "start": 20.0, "end": 65.0}]
    write_manifest(clips, data_root / "_p10" / "clips" / "aishell4_test.clips.jsonl")
    refs = data_root / "_p10" / "refs" / "clips" / "aishell4_test"
    refs.mkdir(parents=True)
    (refs / "A1_c0000.ref.jsonl").write_text(json.dumps({"uri": "A1_c0000", "speaker": "A1_001-M", "start": 1.0, "end": 2.0, "text": "今天"}) + "\n", encoding="utf-8")
    (refs / "A2_c0000.ref.jsonl").write_text(json.dumps({"uri": "A2_c0000", "speaker": "A2_003-M", "start": 1.0, "end": 2.0, "text": "好"}) + "\n", encoding="utf-8")
    meta = build_and_write(data_root)
    out = reg / "aishell4_test_farfield_xcorpus.jsonl"
    assert out.is_file() and verify_sha256(out) is True and meta["manifest_sha256"] == out.with_name(out.name + ".sha256").read_text().split()[0]
    assert meta["extras_source"] == "alimeeting_test_farfield" and meta["cache"]["n_files"] == 11 and meta["cache"]["from"] == {"aishell4_test_farfield": 5, "alimeeting_test_farfield": 6}
    rows = read_manifest(out)
    assert len(rows) == 6 and all(r["source"] == "farfield_xcorpus" for r in rows)
    # the rows resolve the populated cache through wpf.enroll (same key rule) without any enrollment
    from wpf.enroll import ensure_voiceprints, load_manifest, select_row, voiceprint_path

    loaded = load_manifest(out)
    row = select_row(loaded, "A1", "over-regist", 5)
    e = row["extras"][0]  # 5 of the 6 pool speakers are drawn; check one that is in this roster
    assert voiceprint_path(data_root / "_p10", row, e).parent.name == "aishell4_test_farfield_xcorpus"
    blobs, info = ensure_voiceprints(row, data_root, data_root / "_p10", lambda: pytest.fail("enrollment must not run"))
    assert info["n_cached"] == 7 and info["n_enrolled"] == 0 and blobs[e] == f"vp-{e}".encode() and blobs["A1_001-M"] == b"vp-A1_001-M"
    # per-clip manifest derived with the cross-corpus rows, extras_source propagated
    clip_rows = read_manifest(reg / "clips" / "aishell4_test_farfield_xcorpus.jsonl")
    assert len(clip_rows) == 2 * len(N_OVER) and all(r["extras_source"] == "alimeeting_test_farfield" and r["source"] == "farfield_xcorpus" for r in clip_rows)
    c = next(r for r in clip_rows if r["clip_id"] == "A1_c0000" and r["n_over"] == 5)
    assert c["present"] == ["A1_001-M"] and c["absent_same_meeting"] == ["A1_002-F"] and c["extras"] == row["extras"]
    assert set(c["roster"]) == {"A1_001-M"} | set(row["extras"]) and c["excluded_by_enroll_span"] is True   # clip [0, 45] meets [0, 10]
    clip_meta = json.loads((reg / "clips" / "aishell4_test_farfield_xcorpus.meta.json").read_text(encoding="utf-8"))
    assert clip_meta["extras_source"] == "alimeeting_test_farfield" and meta["clips"]["manifest_sha256"] == clip_meta["manifest_sha256"]
