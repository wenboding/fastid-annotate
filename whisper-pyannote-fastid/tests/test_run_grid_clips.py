"""CPU tests for scripts/run_grid.py clip handling: v1 grids keep their cell keys / folder names / commands, clip protocol v2
(D2v2, ``grid_d2v2.json``) gets ``|clips2`` keys, ``_clips2`` folders, ``--clips-version 2`` and its own token expectations,
and finished folders of the two protocols are never mixed up."""
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import run_grid as rg  # noqa: E402

PY = {"pinned": Path("pinned-python"), "baselines": Path("baselines-python")}

V1_D2_KEYS = [
    "ours-wordassign|alimeeting-eval|no-regist|clips", "ours-wordassign|alimeeting-test|no-regist|clips",
    "ours-wordassign|aishell4-test|no-regist|clips", "command|d3_clips_pass1",
    "diarizen-v2|alimeeting-eval|diar|clips", "diarizen-v2|alimeeting-test|diar|clips", "diarizen-v2|aishell4-test|diar|clips",
    "ours-segasr-para|alimeeting-eval|no-regist|clips", "diarizen-large-para|alimeeting-eval|no-regist|clips",
    "ours-segasr-para|alimeeting-test|no-regist|clips", "diarizen-large-para|alimeeting-test|no-regist|clips",
    "ours-segasr-para|aishell4-test|no-regist|clips", "diarizen-large-para|aishell4-test|no-regist|clips",
    "whisperx-pyannote31|alimeeting-eval|no-regist|clips", "whisperx-community1|alimeeting-eval|no-regist|clips",
    "whisperx-pyannote31|alimeeting-test|no-regist|clips", "whisperx-community1|alimeeting-test|no-regist|clips",
    "whisperx-pyannote31|aishell4-test|no-regist|clips", "whisperx-community1|aishell4-test|no-regist|clips",
    "ours-segasr-whisper|alimeeting-eval|no-regist|clips", "ours-segasr-whisper|alimeeting-test|no-regist",
    "ours-segasr-whisper|aishell4-test|no-regist", "command|d3_clips_final"]


def test_v1_grids_unchanged():
    cells = rg.load_cells(REPO / "scripts" / "grid_d2.json")
    assert [rg.cell_key(c) for c in cells] == V1_D2_KEYS  # = the keys of experiments/_grid_d2_status.json
    assert not any("clips_version" in c for c in cells)
    c = cells[0]
    assert rg.folder_suffix(c) == "_p10_ours-wordassign_alimeeting-eval_no-regist_clips" and rg.corpus_tag(c) == "alimeeting-eval clips"
    assert rg.folder_suffix(cells[4]) == "_p10_diarizen-v2_alimeeting-eval_clips_diar"
    cmd = rg.driver_command(c, PY, 1)
    assert cmd[cmd.index("--clips") + 1] == "alimeeting_eval" and "--clips-version" not in cmd
    whole = next(x for x in cells if rg.cell_key(x) == "ours-segasr-whisper|alimeeting-test|no-regist")
    assert rg.folder_suffix(whole) == "_p10_ours-segasr-whisper_alimeeting-test_no-regist" and "--clips" not in rg.driver_command(whole, PY, 1)
    d1 = rg.load_cells(REPO / "scripts" / "grid_d1.json")
    assert all(not rg.cell_key(x).endswith("clips") and "clips_version" not in x for x in d1)


def test_v2_grid_cells_keys_commands_and_expectations():
    v1 = rg.load_cells(REPO / "scripts" / "grid_d2.json")
    v2 = rg.load_cells(REPO / "scripts" / "grid_d2v2.json")
    keys = [rg.cell_key(c) for c in v2]
    v1_clip = [k for k in V1_D2_KEYS if k.endswith("|clips")]
    assert [k for k in keys if not k.startswith("command|")] == [k + "2" for k in v1_clip]  # same 19 clip cells, '|clips2'
    assert [k for k in keys if k.startswith("command|")] == ["command|d3_clips2_pass1", "command|d3_clips2_final"]
    for c in v2:
        if c["kind"] == "command":
            assert c["argv"][-2:] == ["--clips-version", "2"]
            continue
        assert c["clips"] is True and c["clips_version"] == 2 and rg.clip_label(c) == "clips2"
        assert rg.folder_suffix(c).endswith("_clips2" if c["kind"] == "system" else "_clips2_diar")
        assert rg.corpus_tag(c).endswith(" clips2")
        assert c["expected_ref_tokens"] == {"alimeeting-eval": 80518, "alimeeting-test": 207706, "aishell4-test": 180253}[rg.base_tag(c)]
        assert c["expected_no_ref"] == {"alimeeting-eval": 0, "alimeeting-test": 0, "aishell4-test": 4}[rg.base_tag(c)]
        if c["kind"] == "system":
            cmd = rg.driver_command(c, PY, 1)
            assert cmd[cmd.index("--clips") + 1] == rg.clip_tag(c) and cmd[cmd.index("--clips-version") + 1] == "2"
    # cell order / systems / merge gaps / rttm sources mirror the v1 clip cells
    strip = lambda c: {k: v for k, v in c.items() if k not in ("purpose", "clips_version", "expected_ref_tokens", "expected_no_ref")}
    v1c = [strip(c) for c in v1 if c.get("clips")]
    v2c = [strip(c) for c in v2 if c.get("clips")]
    assert v1c == v2c
    with pytest.raises(ValueError):
        rg._apply_clip_protocol({"clips": True, "corpus": "x", "subset": "y"}, {"clips_version": 3})


def _meta(p: Path, status="done", merge_gap=None, extra=None):
    p.mkdir(parents=True)
    (p / "meta.json").write_text(json.dumps({"status": status, "merge_gap": merge_gap, **(extra or {})}), encoding="utf-8")
    (p / "scores.json").write_text("{}", encoding="utf-8")
    (p / "sdr").mkdir()
    (p / "sdr" / "X_c0000.rttm").write_text("", encoding="utf-8")
    return p


def test_finished_folders_never_mix_protocols(tmp_path):
    root = tmp_path / "exps"
    v1 = rg.load_cells(REPO / "scripts" / "grid_d2.json")
    v2 = rg.load_cells(REPO / "scripts" / "grid_d2v2.json")
    wa1, wa2 = v1[0], v2[0]
    f1 = _meta(root / "20261003-2241_p10_ours-wordassign_alimeeting-eval_no-regist_clips")
    assert rg.find_finished(root, wa1) == f1 and rg.find_finished(root, wa2) is None
    f2 = _meta(root / "20261004-0900_p10_ours-wordassign_alimeeting-eval_no-regist_clips2")
    assert rg.find_finished(root, wa1) == f1 and rg.find_finished(root, wa2) == f2
    # a v2 cascade takes its RTTMs from the v2 ours-wordassign folder, a v1 cascade from the v1 folder
    casc1 = next(c for c in v1 if rg.cell_key(c) == "ours-segasr-para|alimeeting-eval|no-regist|clips")
    casc2 = next(c for c in v2 if rg.cell_key(c) == "ours-segasr-para|alimeeting-eval|no-regist|clips2")
    assert rg.resolve_rttm_from(root, casc1, v1)[0] == f1 / "sdr"
    assert rg.resolve_rttm_from(root, casc2, v2)[0] == f2 / "sdr"
    # DiariZen clip folders: _clips_diar vs _clips2_diar
    dz1 = next(c for c in v1 if c["kind"] == "diarizen")
    dz2 = next(c for c in v2 if c["kind"] == "diarizen")
    d1 = root / "20261003-2322_p10_diarizen-v2_alimeeting-eval_clips_diar"
    d1.mkdir()
    (d1 / "meta.json").write_text("{}", encoding="utf-8")
    (d1 / "der.json").write_text("{}", encoding="utf-8")
    assert rg.find_finished(root, dz1) == d1 and rg.find_finished(root, dz2) is None
    dzc2 = next(c for c in v2 if rg.cell_key(c) == "diarizen-large-para|alimeeting-eval|no-regist|clips2")
    assert rg.resolve_rttm_from(root, dzc2, v2)[0] is None  # waits for the v2 DiariZen run
    # superseded v1 folders are ignored (v1 summary must be rebuilt before marking)
    rg.ex.update_meta(f1, status="superseded_by_clips_v2")
    assert rg.find_finished(root, wa1) is None and rg.find_finished(root, wa2) == f2


def _sdr(uri):
    return {"uri": uri, "system": "ours-wordassign", "mode": "no-regist", "audio_s": 40.0,
            "segments": [{"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "hao"}],
            "words": [{"start": 1.0, "end": 2.0, "word": "hao", "speaker": "SPEAKER_00"}],
            "diarization_rttm": f"{uri}.rttm", "identification": None,
            "timing": {"load_s": 0, "asr_s": 0, "diar_s": 0, "assign_s": 0, "ident_s": 0, "total_s": 0, "peak_vram_mb": 0,
                       "warm": True}, "meta": {}}


def test_postprocess_uses_v2_expectations(tmp_path):
    v2 = rg.load_cells(REPO / "scripts" / "grid_d2v2.json")
    cell = next(c for c in v2 if rg.cell_key(c) == "ours-wordassign|aishell4-test|no-regist|clips2")
    exp = tmp_path / "20261004-1000_p10_ours-wordassign_aishell4-test_no-regist_clips2"
    (exp / "sdr").mkdir(parents=True)
    uris = [f"U_c{k:04d}" for k in range(6)]
    for u in uris:
        (exp / "sdr" / f"{u}.sdr.json").write_text(json.dumps(_sdr(u)), encoding="utf-8")
        (exp / "sdr" / f"{u}.rttm").write_text(f"SPEAKER {u} 1 1.000 1.000 <NA> <NA> SPEAKER_00 <NA> <NA>\n", encoding="utf-8")
    (exp / "log.txt").write_text("", encoding="utf-8")
    der = {"der_c0": 10.0, "fa": 1.0, "miss": 2.0, "conf": 7.0, "n_files": 6, "exact_count_rate": 50.0}
    (exp / "meta.json").write_text(json.dumps({"status": "done", "merge_gap": None, "list": {"n_files": 6}, "der": der}),
                                   encoding="utf-8")
    (exp / "der.json").write_text(json.dumps({"per_dataset": {"aishell4": {"pooled": {}, "per_file": [
        {"uri": u, "der_c0": 10.0} for u in uris]}}}), encoding="utf-8")

    def scores(n_ref, no_ref):
        files = {u: {"cer": 1.0, "cpcer": 1.0, "delta_cp": 0.0} for u in uris[: 6 - no_ref]}
        (exp / "scores.json").write_text(json.dumps({"pooled": {"cer": 1.0, "cpcer": 1.0, "delta_cp": 0.0, "n_ref_tokens": n_ref},
                                                     "n_scored": 6 - no_ref, "n_targets": 6, "systems": ["ours-wordassign"],
                                                     "excluded_counts": {"no_ref_tokens": no_ref}, "files": files, "view": "words"}),
                                         encoding="utf-8")

    scores(180253, 4)
    log = rg.Log(tmp_path / "grid.log")
    res = rg.postprocess(cell, exp, PY, log)
    assert res["checks"]["ok"], res["checks"]["failed_checks"]
    assert res["checks"]["ref_tokens_expected"] == 180253 and res["checks"]["no_ref_expected"] == 4
    scores(179921, 6)  # the v1 numbers are wrong for a v2 cell
    res = rg.postprocess(cell, exp, PY, log)
    assert set(res["checks"]["failed_checks"]) == {"file_count_ok", "ref_tokens_ok"}
    # the same folder judged as a v1 cell expects the v1 constants
    v1cell = dict(cell, clips_version=1)
    v1cell.pop("expected_ref_tokens")
    v1cell.pop("expected_no_ref")
    res = rg.postprocess(v1cell, exp, PY, log)
    assert res["checks"]["ok"] and res["checks"]["ref_tokens_expected"] == 179921
