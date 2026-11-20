"""CPU tests for scripts/run_grid_d3.py: cell planning (done / waiting / blocked / ready), D3 folder naming incl. the
eligible-first ablation axis, identification statistics and one mocked end-to-end pass (runner + scorer replaced by a fake
that writes the expected files) with the post-filter / eligible-first delta rows."""
import datetime as dt
import json
import sys
import wave
from pathlib import Path

import pytest

from wpf.eval import experiment as ex
from wpf.eval.clips import write_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_grid_d3 as g  # noqa: E402

GRID = {"system": "ours-wordassign", "n_over": [0, 1, 50], "variants": ["whole", "clips"], "assign": ["post-filter", "eligible-first"],
        "primary_assign": "post-filter", "max_voiceprints": 50, "blocked_reason": "blocked: fork max_voiceprints (C1b not merged)",
        "view": "words", "exclude_spans_sources": ["farfield"],
        "manifests": [{"corpus": "corp", "subset": "sub", "source": "headset"}, {"corpus": "corp", "subset": "sub", "source": "farfield"}]}
URIS = ["M1", "M2"]
SPK = {"M1": ["A", "B"], "M2": ["C", "D"]}


@pytest.fixture(autouse=True)
def no_probes(monkeypatch):
    monkeypatch.setattr(ex, "pip_freeze_sha256", lambda py: "f" * 64)
    monkeypatch.setattr(ex, "python_pkg_version", lambda py, dist: "0.0-test")
    monkeypatch.setattr(ex, "gpu_name", lambda: "TestGPU")


def _wav(path: Path, seconds: float = 2.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def _meeting_rows(source, n_extras_at_50=50):
    rows = []
    pool = [f"X{i:02d}" for i in range(60)]
    for uri in URIS:
        for n in GRID["n_over"]:
            extras = pool[: (n if n < 50 else n_extras_at_50)]
            names = SPK[uri] + extras
            rows.append({"uri": uri, "mode": "match-regist" if n == 0 else "over-regist", "n_over": n, "n_over_actual": len(extras),
                         "corpus": "corp", "subset": "sub", "source": source, "roster": {s: f"wav/sub/{uri}.wav" for s in names},
                         "enroll_spans": {s: [[0.0, 1.0]] for s in names}, "enroll_s": {s: 1.0 for s in names},
                         "roster_uri": {s: uri for s in names}, "labels": {s: s for s in names}, "extras": extras,
                         "exclude_spans": [[0.0, 0.5]] if source == "farfield" else []})
    return rows


@pytest.fixture
def world(tmp_path):
    data_root = tmp_path / "data"
    p10 = data_root / "_p10"
    (data_root / "corp" / "lists").mkdir(parents=True)
    (data_root / "corp" / "lists" / "sub.lst").write_text("M1\nM2\n", encoding="utf-8")
    for u in URIS:
        _wav(data_root / "corp" / "wav" / "sub" / f"{u}.wav")
    for source in ("headset", "farfield"):
        write_manifest(_meeting_rows(source), p10 / "registration" / f"corp_sub_{source}.jsonl")
    (p10 / "refs" / "corp_sub").mkdir(parents=True)
    for u in URIS:
        (p10 / "refs" / "corp_sub" / f"{u}.ref.jsonl").write_text(
            json.dumps({"uri": u, "speaker": SPK[u][0], "start": 1.0, "end": 2.0, "text": "今天"}) + "\n", encoding="utf-8")
    vp = p10 / "voiceprints"
    for source in ("headset", "farfield"):
        d = vp / f"corp_sub_{source}"
        d.mkdir(parents=True)
        for s in [s for u in URIS for s in SPK[u]] + [f"X{i:02d}" for i in range(60)]:
            (d / f"{s}.pyvp").write_bytes(b"vp")
    exps = tmp_path / "experiments"
    exps.mkdir()
    return {"data_root": data_root, "exps": exps, "p10": p10}


def _source_folder(exps: Path, name="20260930-1200_p10_ours-wordassign_corp-sub_no-regist", complete=True, uris=URIS):
    src = exps / name
    (src / "sdr").mkdir(parents=True)
    for u in uris:
        sdr = {"uri": u, "system": "ours-wordassign", "mode": "no-regist", "audio_s": 2.0, "segments": [], "words": [],
               "diarization_rttm": f"{u}.rttm", "identification": None, "timing": {}, "meta": {"config_hash": "abc"}}
        (src / "sdr" / f"{u}.sdr.json").write_text(json.dumps(sdr), encoding="utf-8")
        (src / "sdr" / f"{u}.centroids.npz").write_bytes(b"npz")
        (src / "sdr" / f"{u}.rttm").write_text("", encoding="utf-8")
    (src / "meta.json").write_text(json.dumps({"status": "done" if complete else "running", "config_hash": "srccfg"}), encoding="utf-8")
    if complete:
        (src / "scores.json").write_text("{}", encoding="utf-8")
    return src


def test_cells_naming_and_selection():
    cells = g.build_cells(GRID)
    assert len(cells) == 2 * 3 * 2 * 2  # manifests x n_over x {whole, clips} x {post-filter, eligible-first}
    assert [c.id for c in cells[:4]] == ["corp_sub_headset:n0", "corp_sub_headset:n0:eligfirst", "corp_sub_headset:n0:clips",
                                         "corp_sub_headset:n0:clips:eligfirst"]
    c0, e0 = cells[0], cells[1]
    assert c0.mode == "match-regist" and not c0.clips and c0.assign == "post-filter"
    assert e0.assign == "eligible-first" and e0.mode_tag == "match-regist-n0-headset-eligfirst"
    assert cells[4].mode == "over-regist" and cells[4].mode_tag == "over-regist-n1-headset"
    assert c0.source_pattern == "*_p10_ours-wordassign_corp-sub_no-regist" and cells[2].source_pattern.endswith("_no-regist_clips")
    assert e0.source_pattern == c0.source_pattern  # twins share the D1 source
    assert c0.exp_pattern == "*_p10_ours-wordassign_corp-sub_match-regist-n0-headset"
    assert e0.exp_pattern == "*_p10_ours-wordassign_corp-sub_match-regist-n0-headset-eligfirst"
    assert cells[3].exp_pattern == "*_p10_ours-wordassign_corp-sub_match-regist-n0-headset-eligfirst_clips"
    # --only semantics: a bare cell id selects whole + clips and both assign rules; suffixes narrow
    assert [x.id for x in g.select_cells(cells, ["corp_sub_headset:n1"])] == [
        "corp_sub_headset:n1", "corp_sub_headset:n1:eligfirst", "corp_sub_headset:n1:clips", "corp_sub_headset:n1:clips:eligfirst"]
    assert [x.id for x in g.select_cells(cells, ["corp_sub_farfield:n50:clips"])] == [
        "corp_sub_farfield:n50:clips", "corp_sub_farfield:n50:clips:eligfirst"]
    assert [x.id for x in g.select_cells(cells, ["corp_sub_headset:n0:eligfirst"])] == [
        "corp_sub_headset:n0:eligfirst", "corp_sub_headset:n0:clips:eligfirst"]
    assert len(g.build_cells(GRID, include_clips=False)) == 12
    assert len(g.build_cells({**GRID, "assign": ["post-filter"]})) == 12
    with pytest.raises(ValueError):
        g.build_cells({**GRID, "assign": ["nope"]})
    when = dt.datetime(2026, 10, 1, 3, 4)
    assert g.d3_experiment_name("ours-wordassign", "corp", "sub", "over-regist", True, 10, "farfield", when) == \
        "20261001-0304_p10_ours-wordassign_corp-sub_over-regist-n10-farfield_clips"
    assert g.d3_experiment_name("ours-wordassign", "corp", "sub", "over-regist", True, 10, "farfield", when, assign="eligible-first") == \
        "20261001-0304_p10_ours-wordassign_corp-sub_over-regist-n10-farfield-eligfirst_clips"
    assert g.d3_experiment_name("ours-wordassign", "corp", "sub", "match-regist", False, 0, "headset", when) == \
        "20261001-0304_p10_ours-wordassign_corp-sub_match-regist-n0-headset"
    # the patch is scoped: outside the context the standard name is restored
    with g.d3_naming("headset", "eligible-first"):
        assert ex.experiment_name("ours-wordassign", "corp", "sub", "match-regist", False, 0, when).endswith("match-regist-n0-headset-eligfirst")
    assert ex.experiment_name("ours-wordassign", "corp", "sub", "match-regist", False, 0, when).endswith("_match-regist")


def test_cross_corpus_source_naming_and_summary_column():
    grid = {**GRID, "manifests": GRID["manifests"] + [{"corpus": "aishell4", "subset": "test", "source": "farfield_xcorpus",
                                                       "extras_source": "alimeeting_test_farfield"}]}
    cells = g.build_cells(grid, include_clips=False)
    x = [c for c in cells if c.source == "farfield_xcorpus" and c.n_over == 1 and c.assign == "post-filter"][0]
    assert x.id == "aishell4_test_farfield_xcorpus:n1" and x.extras_source == "alimeeting_test_farfield"
    assert x.mode_tag == "over-regist-n1-farfield-xcorpus" and x.exp_pattern == "*_p10_ours-wordassign_aishell4-test_over-regist-n1-farfield-xcorpus"
    assert x.source_pattern == "*_p10_ours-wordassign_aishell4-test_no-regist"   # same D1 source as the same-corpus cells
    twin = [c for c in cells if c.source == "farfield_xcorpus" and c.n_over == 1 and c.assign == "eligible-first"][0]
    assert twin.mode_tag == "over-regist-n1-farfield-xcorpus-eligfirst"
    when = dt.datetime(2026, 10, 1, 3, 4)
    assert g.d3_experiment_name("ours-wordassign", "aishell4", "test", "over-regist", False, 5, "farfield_xcorpus", when) == \
        "20261001-0304_p10_ours-wordassign_aishell4-test_over-regist-n5-farfield-xcorpus"
    assert g.folder_token("farfield_xcorpus") == "farfield-xcorpus" and g.folder_token("headset") == "headset"
    paths = g.manifest_paths(Path("D"), x)
    assert paths["meeting"].name == "aishell4_test_farfield_xcorpus.jsonl" and paths["clip_registration"].name == "aishell4_test_farfield_xcorpus.jsonl"
    assert paths["clip_manifest"].name == "aishell4_test.clips.jsonl" and paths["refs"].name == "aishell4_test"
    # the same-corpus AISHELL-4 cells stay in the grid, labelled; summary rows carry the extras column
    same_grid = {**grid, "manifests": grid["manifests"] + [{"corpus": "aishell4", "subset": "test", "source": "farfield",
                                                            "extras_source": "same_corpus (label-artefact illustration)"}]}
    same = [c for c in g.build_cells(same_grid, include_clips=False)
            if c.corpus == "aishell4" and c.source == "farfield" and c.n_over == 1 and c.assign == "post-filter"][0]
    assert same.extras_source == "same_corpus (label-artefact illustration)" and same.exp_pattern.endswith("_over-regist-n1-farfield")
    recs = [{"id": c.id, "corpus": c.corpus, "subset": c.subset, "source": c.source, "n_over": c.n_over, "clips": False, "assign": c.assign,
             "extras_source": c.extras_source, "status": "waiting", "detail": "waiting: x"} for c in (x, twin, same)]
    table = g.summary_rows(recs)
    assert [(r["source"], r["extras_source"], r["assign"]) for r in table] == [
        ("farfield", "same_corpus (label-artefact illustration)", "post-filter"),
        ("farfield_xcorpus", "alimeeting_test_farfield", "post-filter"), ("farfield_xcorpus", "alimeeting_test_farfield", "eligible-first"),
        ("farfield_xcorpus", "alimeeting_test_farfield", g.DELTA_LABEL)]
    md = g.summary_markdown(table)
    assert "| aishell4-test | farfield | same-corpus (artefact) | 1 | post-filter |" in md
    assert "| aishell4-test | farfield_xcorpus | alimeeting_test_farfield | 1 | post-filter |" in md
    assert md.splitlines()[0].startswith("| corpus | source | extras | n_over | assign |")


def test_plan_statuses(world):
    data_root, exps = world["data_root"], world["exps"]
    cell0 = g.Cell("corp", "sub", "headset", 0, False)
    cell0e = g.Cell("corp", "sub", "headset", 0, False, assign="eligible-first")
    # no D1 folder -> waiting
    rec = g.plan_cell(cell0, data_root, exps, GRID, None, False, None)
    assert rec["status"] == "waiting" and "no D1 folder" in rec["detail"] and rec["assign"] == "post-filter"
    # folder without scores.json -> waiting (still running)
    _source_folder(exps, complete=False)
    rec = g.plan_cell(cell0, data_root, exps, GRID, None, False, None)
    assert rec["status"] == "waiting" and "no scores.json" in rec["detail"]
    # superseded folders are ignored
    sup = _source_folder(exps, name="20260930-1300_p10_ours-wordassign_corp-sub_no-regist")
    (sup / "meta.json").write_text(json.dumps({"status": "superseded"}), encoding="utf-8")
    assert g.plan_cell(cell0, data_root, exps, GRID, None, False, None)["status"] == "waiting"
    # complete folder -> ready (newest complete one chosen); the eligible-first twin is ready on the same source
    src = _source_folder(exps, name="20260930-1400_p10_ours-wordassign_corp-sub_no-regist")
    rec = g.plan_cell(cell0, data_root, exps, GRID, None, False, None)
    assert rec["status"] == "ready" and rec["source_dir"] == str(src) and rec["_uris"] == URIS and rec["n_files"] == 2
    rece = g.plan_cell(cell0e, data_root, exps, GRID, None, False, None)
    assert rece["status"] == "ready" and rece["source_dir"] == str(src) and rece["assign"] == "eligible-first"
    # the clips pattern never matches the whole-meeting folder
    assert g.plan_cell(g.Cell("corp", "sub", "headset", 0, True), data_root, exps, GRID, None, False, None)["status"] == "blocked"
    # roster > 50 -> blocked, never truncated (52 = 2 speakers + 50 extras); both assign rules
    for a in ("post-filter", "eligible-first"):
        rec = g.plan_cell(g.Cell("corp", "sub", "headset", 50, False, assign=a), data_root, exps, GRID, None, False, None)
        assert rec["status"] == "blocked" and rec["detail"].startswith("blocked: fork max_voiceprints (C1b not merged)") and "52" in rec["detail"]
    # missing voiceprint -> blocked
    (world["p10"] / "voiceprints" / "corp_sub_farfield" / "C.pyvp").unlink()
    rec = g.plan_cell(g.Cell("corp", "sub", "farfield", 0, False), data_root, exps, GRID, None, False, None)
    assert rec["status"] == "blocked" and "voiceprint cache incomplete" in rec["detail"] and '"C"' in rec["detail"]
    # source missing a uri -> waiting
    (src / "sdr" / "M2.centroids.npz").unlink()
    rec = g.plan_cell(cell0, data_root, exps, GRID, None, False, None)
    assert rec["status"] == "waiting" and "lacks" in rec["detail"]
    # done folder -> done (skipped), stale folder listed; the eligible-first twin is NOT satisfied by the post-filter folder and vice versa
    done = exps / "20260930-1500_p10_ours-wordassign_corp-sub_match-regist-n0-headset"
    (done / "sdr").mkdir(parents=True)
    (done / "scores.json").write_text(json.dumps({"pooled": {"cer": 10.0, "sacer": 12.5, "delta_sa": 2.5}, "n_scored": 2}), encoding="utf-8")
    (done / "meta.json").write_text(json.dumps({"assign_rule": "post-filter"}), encoding="utf-8")
    (exps / "20260930-1450_p10_ours-wordassign_corp-sub_match-regist-n0-headset").mkdir()
    done_e = exps / "20260930-1600_p10_ours-wordassign_corp-sub_match-regist-n0-headset-eligfirst"
    (done_e / "sdr").mkdir(parents=True)
    (done_e / "scores.json").write_text(json.dumps({"pooled": {"cer": 10.0, "sacer": 11.0, "delta_sa": 1.0}, "n_scored": 2}), encoding="utf-8")
    (done_e / "meta.json").write_text(json.dumps({"assign_rule": "eligible-first"}), encoding="utf-8")
    rec = g.plan_cell(cell0, data_root, exps, GRID, None, False, None)
    assert rec["status"] == "done" and rec["exp_dir"] == str(done) and rec["scores"]["sacer"] == 12.5 and rec["assign_rule_meta"] == "post-filter"
    assert rec["stale_folders"] == ["20260930-1450_p10_ours-wordassign_corp-sub_match-regist-n0-headset"]
    rece = g.plan_cell(cell0e, data_root, exps, GRID, None, False, None)
    assert rece["status"] == "done" and rece["exp_dir"] == str(done_e) and rece["scores"]["sacer"] == 11.0 and rece["stale_folders"] == []
    # uris from a flat source (smoke): stems without a registration row are skipped; only M1 is planned, so the missing
    # voiceprint of M2's speaker C (removed above) does not block the cell
    flat = exps / "smoke_no_regist"
    flat.mkdir()
    for u in ("M1", "M1_crop"):
        (flat / f"{u}.sdr.json").write_text("{}", encoding="utf-8")
        (flat / f"{u}.centroids.npz").write_bytes(b"x")
    rec = g.plan_cell(g.Cell("corp", "sub", "farfield", 1, False), data_root, exps, GRID, flat, True, None)
    assert rec["status"] == "ready" and rec["_uris"] == ["M1"] and rec["skipped_uris"] == [{"uri": "M1_crop", "reason": "no registration row for this uri"}]
    assert set(rec["_rows_by_uri"]) == {"M1"}


def _fake_sdr(uri, ident, details, cols, cosine, mode="over-regist", assign_rule=None):
    policy = {"threshold_raw": 0.6}
    if assign_rule:
        policy["assign_rule"] = assign_rule
    return {"uri": uri, "system": "ours-wordassign", "mode": mode, "audio_s": 2.0, "segments": [], "words": [],
            "diarization_rttm": f"{uri}.rttm", "identification": ident, "timing": {},
            "meta": {"identification_details": details, "identification_policy": policy,
                     "raw_scores": {"rows": list(ident), "cols": cols, "cosine": cosine}}}


def test_identification_stats(tmp_path):
    exp = tmp_path / "exp"
    (exp / "sdr").mkdir(parents=True)
    rows = {"M1": {"uri": "M1", "roster": {"A": "", "B": "", "X00": ""}, "extras": ["X00"]},
            "C1": {"uri": "C1", "present": ["C"], "absent_same_meeting": ["D"], "roster": {"C": "", "X00": ""}, "extras": ["X00"]},
            "E1": {"uri": "E1", "roster": {"A": "", "B": "", "X00": ""}, "extras": ["X00"]}}
    # M1 (post-filter): SPEAKER_00 -> A (0.8 accepted), SPEAKER_01 -> X00 false accept (0.7), SPEAKER_02 candidate B rejected (0.5)
    det = [{"speaker": "SPEAKER_00", "name": "A", "candidate": "A", "raw_score": 0.8, "accepted": True, "reason": "accepted"},
           {"speaker": "SPEAKER_01", "name": "X00", "candidate": "X00", "raw_score": 0.7, "accepted": True, "reason": "accepted"},
           {"speaker": "SPEAKER_02", "name": None, "candidate": "B", "raw_score": 0.5, "accepted": False, "reason": "below_threshold"}]
    cos = [[0.8, 0.1, 0.2], [0.3, 0.2, 0.7], [0.1, 0.5, 0.65]]
    (exp / "sdr" / "M1.sdr.json").write_text(json.dumps(_fake_sdr("M1", {"SPEAKER_00": "A", "SPEAKER_01": "X00", "SPEAKER_02": None},
                                                                  det, ["A", "B", "X00"], cos)), encoding="utf-8")
    st = g.identification_stats(exp, ["M1"], rows, clips=False)
    s, f = st["summary"], st["per_file"]["M1"]
    assert f["identified_correct"] == ["A"] and f["false_accepts"] == ["X00"] and f["missed_truth"] == ["B"] and f["unknown_kept"] == ["SPEAKER_02"]
    assert f["unknown_reasons"] == {"below_threshold": 1} and f["mean_raw_accepted"] == 0.75 and f["mean_raw_rejected"] == 0.5
    assert f["extra_pairs"] == 3 and f["extra_pairs_above_threshold"] == 2 and f["max_extra_cosine"] == 0.7
    assert s["n_truth"] == 2 and s["n_identified_correct"] == 1 and s["n_false_accepts"] == 1 and s["n_false_accepts_extras"] == 1
    assert s["n_unknown_kept"] == 1 and s["unknown_below_threshold"] == 1 and s["identified_fraction"] == 0.5
    assert s["far_like_per_diar_speaker"] == round(1 / 3, 4) and s["threshold_raw"] == 0.6 and s["assign_rule"] == "post-filter"
    # clips: truth = present speakers only
    (exp / "sdr" / "C1.sdr.json").write_text(json.dumps(_fake_sdr("C1", {"SPEAKER_00": "C"}, [
        {"speaker": "SPEAKER_00", "name": "C", "candidate": "C", "raw_score": 0.9, "accepted": True, "reason": "accepted"}],
        ["C", "X00"], [[0.9, 0.2]])), encoding="utf-8")
    st = g.identification_stats(exp, ["C1"], rows, clips=True)
    assert st["summary"]["n_truth"] == 1 and st["summary"]["n_identified_correct"] == 1 and st["summary"]["n_false_accepts"] == 0
    assert st["summary"]["mean_raw_rejected"] is None and st["summary"]["n_extra_pairs_above_threshold"] == 0
    # eligible-first details: unmatched speakers carry best_candidate / best_raw_score instead of a rejected candidate
    det_e = [{"speaker": "SPEAKER_00", "name": "A", "candidate": "A", "raw_score": 0.8, "accepted": True, "reason": "accepted"},
             {"speaker": "SPEAKER_01", "name": None, "candidate": None, "raw_score": None, "accepted": False, "reason": "not_assigned",
              "best_candidate": "A", "best_raw_score": 0.65},
             {"speaker": "SPEAKER_02", "name": None, "candidate": None, "raw_score": None, "accepted": False, "reason": "below_threshold"}]
    (exp / "sdr" / "E1.sdr.json").write_text(json.dumps(_fake_sdr("E1", {"SPEAKER_00": "A", "SPEAKER_01": None, "SPEAKER_02": None},
                                                                  det_e, ["A", "B", "X00"], cos, assign_rule="eligible-first")), encoding="utf-8")
    st = g.identification_stats(exp, ["E1"], rows, clips=False)
    s, f = st["summary"], st["per_file"]["E1"]
    assert s["assign_rule"] == "eligible-first" and f["mean_raw_rejected"] == 0.65 and s["n_rejected_pairs"] == 1
    assert f["unknown_reasons"] == {"not_assigned": 1, "below_threshold": 1} and s["n_false_accepts"] == 0 and s["n_identified_correct"] == 1


def test_main_end_to_end_with_fake_runner(world, tmp_path, monkeypatch):
    data_root, exps = world["data_root"], world["exps"]
    _source_folder(exps)
    grid_path = tmp_path / "grid.json"
    grid_path.write_text(json.dumps(GRID), encoding="utf-8")
    calls = []

    def fake_run(cmd, log, cwd, env):
        calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("fake\n", encoding="utf-8")
        if "wpf.cli" in cmd:
            out = Path(cmd[cmd.index("--out") + 1])
            lst = Path(cmd[cmd.index("--list") + 1])
            assign = cmd[cmd.index("--assign") + 1]
            assert assign in ("post-filter", "eligible-first")
            assert ("eligfirst" in out.parent.name) == (assign == "eligible-first")
            assert cmd[cmd.index("--reuse") + 1].endswith("no-regist/sdr") and cmd[cmd.index("--device") + 1] == "cpu"
            for ln in lst.read_text(encoding="utf-8").splitlines():
                uri = ln.split("\t")[0]
                if assign == "post-filter" or uri == "M1":
                    sdr = _fake_sdr(uri, {"SPEAKER_00": SPK[uri][0]}, [{"speaker": "SPEAKER_00", "name": SPK[uri][0], "candidate": SPK[uri][0],
                                                                        "raw_score": 0.8, "accepted": True, "reason": "accepted"}],
                                    [SPK[uri][0], "X00"], [[0.8, 0.3]], assign_rule=None if assign == "post-filter" else assign)
                else:  # eligible-first leaves M2 unmatched in this fake world
                    sdr = _fake_sdr(uri, {"SPEAKER_00": None}, [{"speaker": "SPEAKER_00", "name": None, "candidate": None, "raw_score": None,
                                                                 "accepted": False, "reason": "not_assigned", "best_candidate": SPK[uri][0],
                                                                 "best_raw_score": 0.61}], [SPK[uri][0], "X00"], [[0.61, 0.3]], assign_rule=assign)
                (out / f"{uri}.sdr.json").write_text(json.dumps(sdr), encoding="utf-8")
            return 0
        if "wpf.eval.score" in cmd:
            assert "--force-sa" in cmd and cmd[cmd.index("--view") + 1] == "words"
            exp = cmd[cmd.index("--exp") + 1]
            if "farfield" in exp:
                assert "--exclude-spans" in cmd and cmd[cmd.index("--n-over") + 1] == "1"
            else:
                assert "--exclude-spans" not in cmd
            sacer = 13.5 if "eligfirst" in exp else 12.0
            out = Path(cmd[cmd.index("--out") + 1])
            out.write_text(json.dumps({"pooled": {"cer": 10.0, "cpcer": 11.0, "delta_cp": 1.0, "sacer": sacer, "delta_sa": sacer - 10.0,
                                                  "n_ref_tokens": 4},
                                       "files": {"M1": {}, "M2": {}}, "n_scored": 2, "n_targets": 2, "view": "words",
                                       "excluded_counts": {"no_ref_tokens": 0, "enroll_overlap": 0, "missing_hyp": 0}}), encoding="utf-8")
            return 0
        raise AssertionError(cmd)

    status_out = exps / "_grid_d3_status.json"
    rc = g.main(["--grid", str(grid_path), "--data-root", str(data_root), "--experiments-root", str(exps), "--no-clips",
                 "--only", "corp_sub_headset:n0", "corp_sub_farfield:n1", "corp_sub_headset:n50", "--python-pinned", "python"], run=fake_run)
    assert rc == 0
    status = json.loads(status_out.read_text(encoding="utf-8"))
    by = {c["id"]: c for c in status["cells"]}
    assert status["counts"] == {"done": 4, "blocked": 2}
    assert status["counts_by_assign"] == {"eligible-first": {"done": 2, "blocked": 1}, "post-filter": {"done": 2, "blocked": 1}}
    assert by["corp_sub_headset:n50"]["status"] == "blocked" and by["corp_sub_headset:n50:eligfirst"]["status"] == "blocked"
    head = by["corp_sub_headset:n0"]
    exp_dir = Path(head["exp_dir"])
    assert exp_dir.name.endswith("_p10_ours-wordassign_corp-sub_match-regist-n0-headset") and exp_dir.parent == exps
    assert (exp_dir / "scores.json").is_file() and (exp_dir / "ident_stats.json").is_file() and (exp_dir / "files.lst").is_file()
    meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["status"] == "done" and meta["reused"] is True and meta["mode"] == "match-regist" and meta["n_over"] == 0
    assert meta["assign_rule"] == "post-filter" and meta["config"]["assign_rule"] == "post-filter" and meta["assign_role"] == "primary rule"
    assert meta["registration"]["sha256"] and meta["config"]["source_experiment"].endswith("_no-regist") and meta["config"]["reused"] is True
    assert meta["identification_summary"]["n_identified_correct"] == 2 and meta["identification_summary"]["n_truth"] == 4
    assert meta["commands"]["runner"][meta["commands"]["runner"].index("--assign") + 1] == "post-filter"
    assert meta["der_note"].startswith("DER not recomputed")
    assert head["scores"]["sacer"] == 12.0 and head["ident"]["n_false_accepts"] == 0 and head["ident"]["n_missed_truth"] == 2
    twin = by["corp_sub_headset:n0:eligfirst"]
    twin_dir = Path(twin["exp_dir"])
    assert twin_dir.name.endswith("_match-regist-n0-headset-eligfirst") and twin["status"] == "done" and twin["assign"] == "eligible-first"
    tmeta = json.loads((twin_dir / "meta.json").read_text(encoding="utf-8"))
    assert tmeta["assign_rule"] == "eligible-first" and tmeta["assign_role"].startswith("ablation twin") and tmeta["config"]["assign_rule"] == "eligible-first"
    assert tmeta["commands"]["runner"][tmeta["commands"]["runner"].index("--assign") + 1] == "eligible-first"
    assert twin["scores"]["sacer"] == 13.5 and twin["ident"]["n_identified_correct"] == 1 and twin["ident"]["mean_raw_rejected"] == 0.61
    far = by["corp_sub_farfield:n1"]
    assert Path(far["exp_dir"]).name.endswith("_over-regist-n1-farfield") and far["status"] == "done"
    assert Path(by["corp_sub_farfield:n1:eligfirst"]["exp_dir"]).name.endswith("_over-regist-n1-farfield-eligfirst")
    assert len(calls) == 8  # 4 cells x (runner + scorer)
    # summary table: one row per assign rule + a delta row per (corpus, source, n_over)
    table = status["summary_table"]
    rows_n0 = [r for r in table if r["corpus_subset"] == "corp-sub" and r["source"] == "headset" and r["n_over"] == 0]
    assert [r["assign"] for r in rows_n0] == ["post-filter", "eligible-first", g.DELTA_LABEL]
    delta = rows_n0[2]["whole"]
    assert delta["status"] == "delta" and delta["sacer"] == -1.5 and delta["delta_sa"] == -1.5 and delta["cer"] == 0.0
    assert delta["identified"] == "2/4 vs 1/4" and delta["n_identified_delta"] == 1.0 and delta["false_accepts"] == "0 vs 0"
    assert rows_n0[2]["clips"] is None and rows_n0[0]["whole"]["identified"] == "2/4"
    rows_n50 = [r for r in table if r["n_over"] == 50 and r["source"] == "headset"]
    assert rows_n50[2]["whole"]["status"] == "delta n/a"  # both twins blocked -> no delta
    md = g.summary_markdown(table)
    assert "| corp-sub | headset | same-corpus | 0 | post-filter | done | 12.00 |" in md
    assert "| corp-sub | headset | same-corpus | 0 | delta post-elig | delta | -1.50 | -1.50 | +0.00 | 2/4 vs 1/4 |" in md
    assert all(r["extras_source"] == "same_corpus" for r in table) and head["extras_source"] == "same_corpus"
    assert meta["extras_source"] == "same_corpus" and meta["config"]["extras_source"] == "same_corpus"
    # resumable: a second pass skips the done cells and runs nothing
    calls.clear()
    rc = g.main(["--grid", str(grid_path), "--data-root", str(data_root), "--experiments-root", str(exps), "--no-clips",
                 "--only", "corp_sub_headset:n0", "corp_sub_farfield:n1", "--python-pinned", "python"], run=fake_run)
    assert rc == 0 and calls == []
    status = json.loads(status_out.read_text(encoding="utf-8"))
    assert all(c["status"] == "done" and "skipped" in c["detail"] for c in status["cells"])
    assert (exps / "_grid_d3_status.md").is_file()


def test_clips_version_2_cells_paths_and_naming(tmp_path):
    """Clip protocol v2: clip cells use clips_v2 data + `_clips2` folders / `:clips2` ids; whole cells are unchanged."""
    v1 = g.build_cells(GRID)
    v2 = g.build_cells(GRID, clips_version=2)
    assert len(v2) == len(v1) and g.build_cells({**GRID, "clips_version": 2}) == v2
    assert [c.id for c in v2 if not c.clips] == [c.id for c in v1 if not c.clips]
    assert all(c.clips_version == 2 for c in v2 if c.clips) and all(c.clips_version == 1 for c in v2 if not c.clips)
    c = next(x for x in v2 if x.clips and x.assign == "post-filter")
    assert c.id == "corp_sub_headset:n0:clips2" and c.suffix == "_clips2" and c.clips_tag == "clips2"
    assert c.source_pattern == "*_p10_ours-wordassign_corp-sub_no-regist_clips2"
    assert c.exp_pattern == "*_p10_ours-wordassign_corp-sub_match-regist-n0-headset_clips2"
    assert next(x for x in v1 if x.clips).clips_tag is True and v1[0].clips_tag is False
    p = g.manifest_paths(tmp_path, c)
    p10 = tmp_path / "_p10"
    assert p["clip_registration"] == p10 / "registration" / "clips_v2" / "corp_sub_headset.jsonl"
    assert p["clip_manifest"] == p10 / "clips_v2" / "corp_sub.clips.jsonl" and p["refs"] == p10 / "refs" / "clips_v2" / "corp_sub"
    assert p["wav_dir"] == p10 / "clips_v2" / "wav" / "corp_sub" and p["meeting"] == p10 / "registration" / "corp_sub_headset.jsonl"
    assert g.manifest_paths(tmp_path, next(x for x in v1 if x.clips))["clip_manifest"] == p10 / "clips" / "corp_sub.clips.jsonl"
    # --only: bare ids select the v2 twins; ':clips2' narrows
    assert [x.id for x in g.select_cells(v2, ["corp_sub_headset:n1"])] == [
        "corp_sub_headset:n1", "corp_sub_headset:n1:eligfirst", "corp_sub_headset:n1:clips2", "corp_sub_headset:n1:clips2:eligfirst"]
    assert [x.id for x in g.select_cells(v2, ["corp_sub_farfield:n50:clips2"])] == [
        "corp_sub_farfield:n50:clips2", "corp_sub_farfield:n50:clips2:eligfirst"]
    when = dt.datetime(2026, 10, 1, 3, 4)
    assert g.d3_experiment_name("ours-wordassign", "corp", "sub", "over-regist", "clips2", 10, "farfield", when,
                                assign="eligible-first") == "20261001-0304_p10_ours-wordassign_corp-sub_over-regist-n10-farfield-eligfirst_clips2"
    import fnmatch
    v1c = next(x for x in v1 if x.clips)
    assert not fnmatch.fnmatch("20261005-0100_p10_ours-wordassign_corp-sub_match-regist-n0-headset_clips2", v1c.exp_pattern)
    assert not fnmatch.fnmatch("20261005-0100_p10_ours-wordassign_corp-sub_no-regist_clips2", v1c.source_pattern)
    assert not fnmatch.fnmatch("20261005-0100_p10_ours-wordassign_corp-sub_no-regist_clips", c.source_pattern)
    with pytest.raises(ValueError):
        g.build_cells(GRID, clips_version=3)


def test_main_clips_version_2_end_to_end_with_fake_runner(world, tmp_path):
    data_root, exps, p10 = world["data_root"], world["exps"], world["p10"]
    clips = [{"clip_id": f"{u}_c0000", "uri": u, "start": 0.0, "end": 2.0, "target_end": 45.0, "extended": False} for u in URIS]
    write_manifest(clips, p10 / "clips_v2" / "corp_sub.clips.jsonl")
    for c in clips:
        _wav(p10 / "clips_v2" / "wav" / "corp_sub" / f"{c['clip_id']}.wav")
        (p10 / "refs" / "clips_v2" / "corp_sub").mkdir(parents=True, exist_ok=True)
        (p10 / "refs" / "clips_v2" / "corp_sub" / f"{c['clip_id']}.ref.jsonl").write_text(
            json.dumps({"uri": c["clip_id"], "speaker": SPK[c["uri"]][0], "start": 0.5, "end": 1.0, "text": "今天"}) + "\n",
            encoding="utf-8")
    from wpf.eval.registration_clips import build_clip_registration

    rows, _, _ = build_clip_registration(_meeting_rows("headset"), clips, p10 / "refs" / "clips_v2" / "corp_sub", source="headset")
    write_manifest(rows, p10 / "registration" / "clips_v2" / "corp_sub_headset.jsonl")
    src = _source_folder(exps, name="20261005-0100_p10_ours-wordassign_corp-sub_no-regist_clips2", uris=[c["clip_id"] for c in clips])
    _source_folder(exps, name="20261003-2241_p10_ours-wordassign_corp-sub_no-regist_clips", uris=[c["clip_id"] for c in clips])
    grid_path = tmp_path / "grid.json"
    grid_path.write_text(json.dumps(GRID), encoding="utf-8")
    calls = []

    def fake_run(cmd, log, cwd, env):
        calls.append(cmd)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("fake\n", encoding="utf-8")
        if "wpf.cli" in cmd:
            assert cmd[cmd.index("--reuse") + 1] == (src / "sdr").as_posix()
            assert cmd[cmd.index("--registration") + 1].endswith("registration/clips_v2/corp_sub_headset.jsonl")
            out = Path(cmd[cmd.index("--out") + 1])
            for ln in Path(cmd[cmd.index("--list") + 1]).read_text(encoding="utf-8").splitlines():
                uri, wav = ln.split("\t")
                assert "/clips_v2/wav/corp_sub/" in wav
                name = SPK[uri.split("_c")[0]][0]
                sdr = _fake_sdr(uri, {"SPEAKER_00": name}, [{"speaker": "SPEAKER_00", "name": name, "candidate": name, "raw_score": 0.8,
                                                             "accepted": True, "reason": "accepted"}], [name], [[0.8]], mode="match-regist")
                (out / f"{uri}.sdr.json").write_text(json.dumps(sdr), encoding="utf-8")
            return 0
        if "wpf.eval.score" in cmd:
            assert cmd[cmd.index("--clips") + 1].endswith("clips_v2/corp_sub.clips.jsonl")
            assert cmd[cmd.index("--refs") + 1].endswith("refs/clips_v2/corp_sub")
            Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(
                {"pooled": {"cer": 10.0, "cpcer": 11.0, "delta_cp": 1.0, "sacer": 12.0, "delta_sa": 2.0, "n_ref_tokens": 4},
                 "files": {c["clip_id"]: {} for c in clips}, "n_scored": 2, "n_targets": 2, "view": "words",
                 "excluded_counts": {"no_ref_tokens": 0, "enroll_overlap": 0, "missing_hyp": 0}}), encoding="utf-8")
            return 0
        raise AssertionError(cmd)

    rc = g.main(["--grid", str(grid_path), "--data-root", str(data_root), "--experiments-root", str(exps), "--clips-version", "2",
                 "--only", "corp_sub_headset:n0:clips2", "--python-pinned", "python"], run=fake_run)
    assert rc == 0 and len(calls) == 4  # post-filter + eligible-first twin, runner + scorer each
    status_out = exps / "_grid_d3_clips2_status.json"
    assert status_out.is_file() and (exps / "_grid_d3_clips2_status.md").is_file() and not (exps / "_grid_d3_status.json").exists()
    status = json.loads(status_out.read_text(encoding="utf-8"))
    by = {c["id"]: c for c in status["cells"]}
    assert set(by) == {"corp_sub_headset:n0:clips2", "corp_sub_headset:n0:clips2:eligfirst"}
    cell = by["corp_sub_headset:n0:clips2"]
    assert cell["status"] == "done" and cell["clips_version"] == 2 and cell["source_dir"] == str(src)
    exp_dir = Path(cell["exp_dir"])
    assert exp_dir.name.endswith("_p10_ours-wordassign_corp-sub_match-regist-n0-headset_clips2")
    meta = json.loads((exp_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["clips"] is True and meta["clips_tag"] == "clips2" and meta["config"]["clips_version"] == 2
    assert meta["clip_manifest"]["path"].endswith("corp_sub.clips.jsonl") and "clips_v2" in meta["clip_manifest"]["path"]
    assert Path(by["corp_sub_headset:n0:clips2:eligfirst"]["exp_dir"]).name.endswith("-headset-eligfirst_clips2")
