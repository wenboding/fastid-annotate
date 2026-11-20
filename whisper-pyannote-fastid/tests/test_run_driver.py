"""CPU tests for wpf.eval.experiment, wpf.segasr (ASR runner mocked) and scripts/run_system.py (runners mocked)."""
import datetime as dt
import hashlib
import json
import sys
import wave
from pathlib import Path

import pytest

from wpf import segasr
from wpf.eval import experiment as ex
from wpf.eval.schema import validate_sdr_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_system  # noqa: E402

RTTM = {"A": ("SPEAKER A 1 1.000 2.000 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
              "SPEAKER A 1 4.000 2.000 <NA> <NA> SPEAKER_01 <NA> <NA>\n"),
        "B": ("SPEAKER B 1 1.000 2.000 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
              "SPEAKER B 1 4.000 2.000 <NA> <NA> SPEAKER_01 <NA> <NA>\n")}
SEGS = [{"start": 1.0, "end": 3.0, "speaker": "SPEAKER_00", "text": "今天我们"},
        {"start": 4.0, "end": 6.0, "speaker": "SPEAKER_01", "text": "讨论一下"}]


def _wav(path: Path, seconds: float = 8.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * int(16000 * seconds))
    return path


def _jsonl(rows, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _ref_rows(uri):
    return [{"uri": uri, "speaker": "SPK1", "start": 1.0, "end": 3.0, "text": "今天我们", "raw_text": "今天我们"},
            {"uri": uri, "speaker": "SPK2", "start": 4.0, "end": 6.0, "text": "讨论一下", "raw_text": "讨论一下"}]


@pytest.fixture(autouse=True)
def no_probes(monkeypatch):
    """Keep the tests hermetic: no pip freeze / nvidia-smi / interpreter probes."""
    monkeypatch.setattr(ex, "pip_freeze_sha256", lambda py: "f" * 64)
    monkeypatch.setattr(ex, "python_pkg_version", lambda py, dist: "0.0-test")
    monkeypatch.setattr(ex, "gpu_name", lambda: "TestGPU")


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / "data"
    lists = root / "alimeeting" / "lists"
    lists.mkdir(parents=True)
    (lists / "eval.lst").write_text("A\n# comment\n\nB\n", encoding="utf-8")
    for u in "AB":
        _wav(root / "alimeeting" / "wav" / "eval" / f"{u}.wav")
        _jsonl(_ref_rows(u), root / "_p10" / "refs" / "alimeeting_eval" / f"{u}.ref.jsonl")
    clips = root / "_p10" / "clips"
    rows = [{"clip_id": "A_c0000", "uri": "A", "start": 0.0, "end": 45.0},
            {"clip_id": "A_c0001", "uri": "A", "start": 45.0, "end": 90.0}]
    man = _jsonl(rows, clips / "alimeeting_eval.clips.jsonl")
    man.with_name(man.name + ".sha256").write_text(f"{hashlib.sha256(man.read_bytes()).hexdigest()} *{man.name}\n")
    for r in rows:
        _wav(clips / "wav" / "alimeeting_eval" / f"{r['clip_id']}.wav")
        _jsonl(_ref_rows(r["clip_id"]), root / "_p10" / "refs" / "clips" / "alimeeting_eval" / f"{r['clip_id']}.ref.jsonl")
    (clips / "lists").mkdir()
    (clips / "lists" / "alimeeting_eval.lst").write_text("A_c0000\nA_c0001\n", encoding="utf-8")
    reg = [{"uri": u, "mode": "match-regist", "n_over": 0, "corpus": "alimeeting", "subset": "eval", "source": "headset",
            "roster": {"SPK1": "x.wav", "SPK2": "y.wav"}, "enroll_spans": {}, "exclude_spans": []} for u in "AB"]
    _jsonl(reg, root / "_p10" / "registration" / "alimeeting_eval_headset.jsonl")
    return root


@pytest.fixture
def rttm_dir(tmp_path):
    d = tmp_path / "rttm_flat"
    d.mkdir()
    for u, text in RTTM.items():
        (d / f"{u}.rttm").write_text(text, encoding="utf-8")
    return d


# ------------------------------------------------------------------------------------------ experiment.py
def test_experiment_naming_meta_and_reject_existing(tmp_path, data_root):
    when = dt.datetime(2026, 9, 30, 12, 34)
    kw = dict(root=tmp_path / "exps", list_name="eval", list_path=data_root / "alimeeting" / "lists" / "eval.lst",
              files=["alimeeting/eval/A", "alimeeting/eval/B"], config={"a": 1}, pythons={"pinned": sys.executable},
              runner_args={"language": "zh"}, when=when)
    exp = ex.new_experiment("ours-segasr-para", "alimeeting", "eval", "no-regist", **kw)
    assert exp.name == "20260930-1234_p10_ours-segasr-para_alimeeting-eval_no-regist"
    assert (exp / "sdr").is_dir() and (exp / "log.txt").is_file()
    meta = ex.read_meta(exp)
    assert meta["system"] == "ours-segasr-para" and meta["corpus"] == "alimeeting" and meta["subset"] == "eval"
    assert meta["list"]["name"] == "eval" and meta["list"]["n_files"] == 2
    assert meta["list"]["sha256"] == hashlib.sha256((data_root / "alimeeting/lists/eval.lst").read_bytes()).hexdigest()
    assert meta["files"] == ["alimeeting/eval/A", "alimeeting/eval/B"]
    assert "release/whisper-pyannote-fastid" in meta["git"] and "release/pyannote-audio-fastid" in meta["git"]
    assert meta["venvs"]["pinned"] == {"python": sys.executable, "pip_freeze_sha256": "f" * 64, "torch": "0.0-test"}
    assert meta["gpu"] == "TestGPU" and meta["config_hash"] == ex.config_hash({"a": 1})
    assert meta["runner_args"] == {"language": "zh"} and meta["status"] == "created" and meta["clip_manifest"] is None
    with pytest.raises(FileExistsError):
        ex.new_experiment("ours-segasr-para", "alimeeting", "eval", "no-regist", **kw)
    with pytest.raises(ValueError):
        ex.new_experiment("nope", "alimeeting", "eval", "no-regist", root=tmp_path / "exps")
    with pytest.raises(ValueError):  # registration modes need a manifest
        ex.new_experiment("ours-wordassign", "alimeeting", "eval", "match-regist", root=tmp_path / "exps")


def test_experiment_clips_and_over_regist_names(tmp_path, data_root):
    when = dt.datetime(2026, 9, 30, 12, 35)
    man = data_root / "_p10" / "clips" / "alimeeting_eval.clips.jsonl"
    exp = ex.new_experiment("whisperx-pyannote31", "alimeeting", "eval", "no-regist", clips=True, root=tmp_path / "e",
                            clip_manifest=man, when=when)
    assert exp.name == "20260930-1235_p10_whisperx-pyannote31_alimeeting-eval_no-regist_clips"
    assert ex.read_meta(exp)["clip_manifest"]["sha256"] == hashlib.sha256(man.read_bytes()).hexdigest()
    reg = data_root / "_p10" / "registration" / "alimeeting_eval_headset.jsonl"
    exp2 = ex.new_experiment("ours-wordassign", "alimeeting", "test", "over-regist", root=tmp_path / "e", n_over=10,
                             registration=reg, when=when)
    assert exp2.name == "20260930-1235_p10_ours-wordassign_alimeeting-test_over-regist-n10"
    meta = ex.read_meta(exp2)
    assert meta["registration"] == {"path": str(reg), "sha256": hashlib.sha256(reg.read_bytes()).hexdigest(), "n_over": 10}


def test_finalize_copies_scores(tmp_path):
    exp = ex.new_experiment("diarizen-large-para", "aishell4", "test", "no-regist", root=tmp_path / "e")
    scores = tmp_path / "s.json"
    scores.write_text(json.dumps({"view": "segments", "n_scored": 3, "excluded_counts": {"no_ref_tokens": 0},
                                  "pooled": {"cer": 10.5, "cpcer": 12.0, "delta_cp": 1.5, "sacer": None, "delta_sa": None,
                                             "n_files": 3, "n_ref_tokens": 100}}), encoding="utf-8")
    out = ex.finalize(exp, scores, extra={"der": {"der_c0": 9.9}})
    assert out == exp / "scores.json" and out.is_file()
    meta = ex.read_meta(exp)
    assert meta["status"] == "done" and meta["scores"]["cer"] == 10.5 and meta["scores"]["view"] == "segments"
    assert meta["der"] == {"der_c0": 9.9} and "finalized" in (exp / "log.txt").read_text(encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        ex.finalize(exp, tmp_path / "missing.json")


# ------------------------------------------------------------------------------------------ segasr helpers
def _harness_layout(root: Path) -> Path:
    exp = root / "20260930-1000_p10_fork_alimeeting_eval"
    (exp / "rttm" / "alimeeting").mkdir(parents=True)
    (exp / "rttm" / "alimeeting" / "A.rttm").write_text(RTTM["A"], encoding="utf-8")
    (exp / "timing.json").write_text(json.dumps({"load_s": 0.8, "warmup_s": 1.0, "decode_path": "in-memory", "files": {
        "alimeeting/A": {"total_s": 2.5, "duration_s": 100.0, "peak_vram_mb": 1500.0, "n_speakers": 2,
                         "stages": {"segmentation": 0.5}}}}), encoding="utf-8")
    (exp / "meta.json").write_text(json.dumps({
        "exp_id": exp.name, "config_hash": "abc", "upstream": {"commit": "afddccf08604e89f", "branch": "work/main"},
        "pipeline": {"constructor_kwargs": {"fast_embeddings": True, "segmentation_batch_size": 128, "token": "<redacted>",
                                            "cache_dir": None, "segmentation": {"checkpoint": "C:/models", "token": "x"}}},
        "runtime": {"torch": "2.8.0+cu128", "pyannote.audio": "4.0.7", "cuda": {"device_name": "RTX"}}}), encoding="utf-8")
    return exp


def test_find_rttm_and_timing_layouts(tmp_path):
    exp = _harness_layout(tmp_path)
    rttm = exp / "rttm" / "alimeeting" / "A.rttm"
    assert segasr.find_rttm(exp / "rttm", "A", "alimeeting") == rttm
    assert segasr.find_rttm(exp / "rttm", "A") == rttm  # unique glob
    assert segasr.find_rttm(exp / "rttm" / "alimeeting", "A") == rttm
    with pytest.raises(FileNotFoundError):
        segasr.find_rttm(exp / "rttm", "Z")
    timing, src = segasr.find_diar_timing(rttm, "A")
    assert src == str(exp / "timing.json")
    assert timing["diar_s"] == 2.5 and timing["audio_s"] == 100.0 and timing["warm"] is True
    assert timing["load_s"] == 0.8 and timing["peak_vram_mb"] == 1500.0
    meta = segasr.find_diar_meta(rttm)
    assert meta["system"] == "community-1 fork work/main@afddccf (fast_embeddings=True, segmentation_batch_size=128)"
    assert meta["device"] == "RTX" and meta["exp_id"] == exp.name and meta["versions"]["torch"] == "2.8.0+cu128"
    # DiariZen experiment layout: rttm/<corpus>/ + timing/<uri>.timing.json + meta.json
    dz = tmp_path / "dz"
    (dz / "rttm" / "alimeeting").mkdir(parents=True)
    (dz / "timing").mkdir()
    (dz / "rttm" / "alimeeting" / "B.rttm").write_text(RTTM["B"], encoding="utf-8")
    (dz / "timing" / "B.timing.json").write_text(json.dumps({"uri": "B", "diar_s": 3.3, "audio_s": 50.0, "warm": True}))
    (dz / "meta.json").write_text(json.dumps({"system": "diarizen-large-v2", "model_id": "BUT-FIT/x",
                                              "model_revision": "027b3e22aa", "device": "cuda:0"}))
    timing, src = segasr.find_diar_timing(dz / "rttm" / "alimeeting" / "B.rttm", "B")
    assert src == str(dz / "timing" / "B.timing.json") and timing["diar_s"] == 3.3
    assert segasr.find_diar_meta(dz / "rttm" / "alimeeting" / "B.rttm")["system"] == "diarizen-large-v2"
    # flat DiariZen layout and nothing at all
    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "C.rttm").write_text("", encoding="utf-8")
    (flat / "C.timing.json").write_text(json.dumps({"diar_s": 1.0, "audio_s": 5.0}))
    assert segasr.find_diar_timing(flat / "C.rttm", "C")[0]["diar_s"] == 1.0
    (flat / "D.rttm").write_text("", encoding="utf-8")
    assert segasr.find_diar_timing(flat / "D.rttm", "D") == (None, None) and segasr.find_diar_meta(flat / "D.rttm") == {}


def _fake_asr_run(calls):
    """Stand-in for the ASR subprocess: writes C6-format outputs from the spans (whisper or paraformer meta)."""
    def run(cmd, log, cwd, env):
        calls.append(cmd)
        assert env["PYTHONIOENCODING"] == "utf-8" and str(segasr.REPO_ROOT) in env["PYTHONPATH"]
        module = cmd[2]
        spans_dir, out = Path(cmd[cmd.index("--spans") + 1]), Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        if module.endswith("whisper_segments_runner"):
            meta = {"system": "whisper-segasr", "engine": "faster-whisper", "model_id": "large-v3", "compute_type": "float16",
                    "options": {"language": cmd[cmd.index("--language") + 1], "beam_size": 5, "vad_filter": False,
                                "condition_on_previous_text": False}, "batch_size": 1, "min_dur_s": 0.3,
                    "max_chunk_s": 30.0, "device": "cuda:0"}
        else:
            assert cmd[cmd.index("--batch-size") + 1] == "32"
            meta = {"system": "paraformer-large-segasr", "model_id": "iic/p", "batch_size": 32, "dither": 0.0,
                    "min_dur_s": 0.3, "max_chunk_s": 30.0, "device": "cuda:0"}
        (out / "segasr_meta.json").write_text(json.dumps(meta), encoding="utf-8")
        for uri, _ in segasr.read_list(Path(cmd[cmd.index("--list") + 1])):
            spans = json.loads((spans_dir / f"{uri}.spans.json").read_text(encoding="utf-8"))
            rows = [{**s, "text": t} for s, t in zip(spans, ["今天我们", "讨论一下"])]
            (out / f"{uri}.segasr.json").write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
            (out / f"{uri}.segasr.timing.json").write_text(json.dumps(
                {"asr_s": 0.5, "read_s": 0.01, "load_s": 1.0, "peak_vram_mb": None, "warm": False}), encoding="utf-8")
        return 0
    return run


def test_run_segasr_mocked_whisper_without_diar_timing(tmp_path, rttm_dir, monkeypatch):
    lst = tmp_path / "files.lst"
    lst.write_text(f"A\t{_wav(tmp_path / 'A.wav')}\n", encoding="utf-8")
    calls = []
    pythons = {"pinned": Path(sys.executable), "baselines": Path(sys.executable)}
    monkeypatch.chdir(tmp_path)
    out = Path("exp") / "sdr"  # relative to the caller's cwd; the runner subprocess has cwd=REPO_ROOT
    summary = segasr.run_segasr(rttm_dir, lst, "whisper", "ours-segasr-whisper", out, pythons=pythons,
                                run=_fake_asr_run(calls))
    out = tmp_path / "exp" / "sdr"
    assert len(calls) == 1 and calls[0][2] == "wpf.baselines.whisper_segments_runner"
    for flag in ("--spans", "--out", "--list"):
        assert Path(calls[0][calls[0].index(flag) + 1]).is_absolute()
    assert (tmp_path / "exp" / "segasr" / "spans" / "A.spans.json").is_file()  # default work dir next to sdr/
    assert validate_sdr_file(out / "A.sdr.json") == [] and (out / "A.rttm").is_file()
    obj = json.loads((out / "A.sdr.json").read_text(encoding="utf-8"))
    assert obj["system"] == "ours-segasr-whisper" and [s["text"] for s in obj["segments"]] == ["今天我们", "讨论一下"]
    assert obj["meta"]["asr"].startswith("faster-whisper large-v3 float16 per diarized segment")
    assert obj["meta"]["diar_timing_source"] is None and "diar_s unavailable" in obj["meta"]["timing_note"]
    assert obj["timing"]["diar_s"] == 0.0 and obj["timing"]["asr_s"] == 0.5 and obj["timing"]["peak_vram_mb"] == 0.0
    assert obj["audio_s"] == 8.0 and obj["meta"]["audio_s_source"] == "wav"
    assert summary["files"]["A"]["n_segments"] == 2 and (out / "segasr_run.json").is_file()
    # idempotent: existing ASR outputs are not recomputed
    segasr.run_segasr(rttm_dir, lst, "whisper", "ours-segasr-whisper", out, pythons=pythons, run=_fake_asr_run(calls))
    assert len(calls) == 1
    with pytest.raises(ValueError):
        segasr.run_segasr(rttm_dir, lst, "para", "ours-segasr-whisper", out, pythons=pythons, run=_fake_asr_run(calls))


def test_run_segasr_mocked_para_with_harness_timing(tmp_path):
    exp = _harness_layout(tmp_path / "experiments")
    lst = tmp_path / "files.lst"
    lst.write_text(f"A\t{_wav(tmp_path / 'A.wav')}\n", encoding="utf-8")
    calls = []
    out = tmp_path / "out"
    segasr.run_segasr(exp / "rttm", lst, "para", "ours-segasr-para", out, corpus="alimeeting",
                      pythons={"pinned": Path(sys.executable), "baselines": Path(sys.executable)}, run=_fake_asr_run(calls))
    assert calls[0][2] == "wpf.baselines.paraformer_runner"
    obj = json.loads((out / "A.sdr.json").read_text(encoding="utf-8"))
    assert validate_sdr_file(out / "A.sdr.json") == []
    assert obj["timing"]["diar_s"] == 2.5 and obj["timing"]["total_s"] == pytest.approx(2.5 + 0.5 + 0.01)
    assert obj["audio_s"] == 100.0 and obj["meta"]["diar_timing_source"] == str(exp / "timing.json")
    assert obj["meta"]["diarization"].startswith("community-1 fork work/main@afddccf")
    assert obj["meta"]["diarization_source"]["exp_id"] == exp.name and obj["meta"]["asr"].startswith("Paraformer-large")
    assert (out / "segasr_work" / "spans" / "A.spans.json").is_file()


# ------------------------------------------------------------------------------------------ run_system.py
def test_build_wav_list_whole_and_clips(data_root):
    items, info = run_system.build_wav_list(data_root, "alimeeting", "eval")
    assert [u for u, _ in items] == ["A", "B"] and all(w.is_file() for _, w in items)
    assert info["list_name"] == "eval" and len(info["list_sha256"]) == 64 and info["clip_manifest"] is None
    man = data_root / "_p10" / "clips" / "alimeeting_eval.clips.jsonl"
    items, info = run_system.build_wav_list(data_root, "alimeeting", "eval", clips=man)
    assert [u for u, _ in items] == ["A_c0000", "A_c0001"] and info["clip_manifest_sha256"] == info["list_sha256"]
    items, _ = run_system.build_wav_list(data_root, "alimeeting", "eval", list_name="alimeeting_eval", clips=man)
    assert len(items) == 2
    with pytest.raises(ValueError):
        run_system.build_wav_list(data_root, "alimeeting", "test", clips=man)  # manifest tag mismatch
    with pytest.raises(FileNotFoundError):
        run_system.build_wav_list(data_root, "alimeeting", "test")  # no test.lst
    man.with_name(man.name + ".sha256").write_text("0" * 64 + f" *{man.name}\n")
    with pytest.raises(ValueError):
        run_system.build_wav_list(data_root, "alimeeting", "eval", clips=man)


def test_check_sha256_accepts_raw_or_lf_normalised_sidecar(tmp_path):
    lst = tmp_path / "eval.lst"
    lst.write_bytes(b"A\r\nB\r\n")  # harness lists are CRLF on disk, their sidecar hashes the LF content
    raw, lf = hashlib.sha256(b"A\r\nB\r\n").hexdigest(), hashlib.sha256(b"A\nB\n").hexdigest()
    assert run_system.check_sha256(lst) == raw  # no sidecar
    lst.with_name("eval.lst.sha256").write_text(f"{lf} *C:/x/eval.lst\n")
    assert run_system.check_sha256(lst) == raw  # LF sidecar accepted, raw digest returned
    lst.with_name("eval.lst.sha256").write_text(f"{raw} *eval.lst\n")
    assert run_system.check_sha256(lst) == raw
    lst.with_name("eval.lst.sha256").write_text("0" * 64 + " *eval.lst\n")
    with pytest.raises(ValueError):
        run_system.check_sha256(lst)


def test_find_rttm_dir(tmp_path):
    root = tmp_path / "experiments"
    old = _harness_layout(root)
    new = root / "20260930-1100_p10_fork_alimeeting_eval"
    (new / "rttm" / "alimeeting").mkdir(parents=True)
    (new / "rttm" / "alimeeting" / "A.rttm").write_text(RTTM["A"], encoding="utf-8")
    assert run_system.find_rttm_dir(root, "ours-segasr-para", "alimeeting", "eval") == new / "rttm" / "alimeeting"
    assert run_system.find_rttm_dir(root, "ours-segasr-para", "alimeeting", "test") is None
    dz = root / "20260930-0945_p10_diarizen-v2_alimeeting-eval_diar"
    (dz / "rttm" / "alimeeting").mkdir(parents=True)
    (dz / "rttm" / "alimeeting" / "A.rttm").write_text(RTTM["A"], encoding="utf-8")
    assert run_system.find_rttm_dir(root, "diarizen-large-para", "alimeeting", "eval") == dz / "rttm" / "alimeeting"
    assert old.name < new.name


def _fake_driver_run(calls):
    """Stand-in for the driver's subprocesses: runners write sdr.json + rttm, the scorer runs in-process."""
    def _sdr(uri, system, mode="no-regist", words=False, ident=None):
        segs = [dict(s) for s in SEGS]
        if ident:
            for s in segs:
                s["speaker"] = ident.get(s["speaker"]) or s["speaker"]
        wds = []
        if words:
            for s in segs:
                for k, ch in enumerate(s["text"]):
                    wds.append({"start": s["start"] + 0.1 * k, "end": s["start"] + 0.1 * (k + 1), "word": ch, "speaker": s["speaker"]})
        return {"uri": uri, "system": system, "mode": mode, "audio_s": 8.0, "segments": segs, "words": wds,
                "diarization_rttm": f"{uri}.rttm", "identification": ident,
                "timing": {"load_s": 0, "asr_s": 0, "diar_s": 0, "assign_s": 0, "ident_s": 0, "total_s": 0,
                           "peak_vram_mb": 0, "warm": True}, "meta": {"fake": True}}

    def run(cmd, log, cwd, env):
        calls.append(cmd)
        module = cmd[2] if cmd[1] == "-m" else None
        if module == "wpf.eval.score":
            from wpf.eval.score import main as score_main

            return score_main(cmd[3:])
        if module == "pyeval.score":
            return 1  # never expected in these tests
        if module == "wpf.baselines.run_whisperx":
            system, lst, words = "whisperx-" + cmd[cmd.index("--diarization") + 1], cmd[cmd.index("--list") + 1], True
        elif module == "wpf.segasr":
            system, lst, words = cmd[cmd.index("--system-id") + 1], cmd[cmd.index("--wav-list") + 1], False
        elif module == "wpf.cli":
            vad = cmd[cmd.index("--vad-mode") + 1] if "--vad-mode" in cmd else "chunk"
            system = "ours-wordassign-vadfilter" if vad == "filter" else "ours-wordassign"
            lst, words = cmd[cmd.index("--list") + 1], True
        else:
            raise AssertionError(cmd)
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        mode = cmd[cmd.index("--mode") + 1] if "--mode" in cmd else "no-regist"
        ident = {"SPEAKER_00": "SPK1", "SPEAKER_01": "SPK2"} if mode != "no-regist" else None
        for uri, _ in segasr.read_list(Path(lst)):
            (out / f"{uri}.sdr.json").write_text(json.dumps(_sdr(uri, system, mode, words, ident), ensure_ascii=False),
                                                 encoding="utf-8")
            (out / f"{uri}.rttm").write_text(RTTM.get(uri, RTTM["A"]).replace(" A ", f" {uri} "), encoding="utf-8")
        return 0
    return run


def _common(data_root, tmp_path):
    return ["--data-root", str(data_root), "--experiments-root", str(tmp_path / "exps"), "--no-der",
            "--python-pinned", sys.executable, "--python-baselines", sys.executable]


def test_run_system_dry_run_creates_nothing(data_root, tmp_path, rttm_dir, capsys):
    rc = run_system.main(["--system", "ours-segasr-para", "--corpus", "alimeeting", "--subset", "eval",
                          "--rttm-dir", str(rttm_dir), "--dry-run", *_common(data_root, tmp_path)])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["n_files"] == 2 and plan["view"] == "segments" and plan["refs_exist"] is True
    assert "wpf.segasr" in plan["runner"] and "--asr" in plan["runner"] and "wpf.eval.score" in plan["score"]
    assert plan["experiment"].endswith("_p10_ours-segasr-para_alimeeting-eval_no-regist")
    assert not (tmp_path / "exps").exists()


def test_run_system_errors(data_root, tmp_path, capsys):
    common = _common(data_root, tmp_path)
    # registration mode on a baseline / missing manifest / cascade on clips without --rttm-dir / no diarization run
    assert run_system.main(["--system", "whisperx-pyannote31", "--corpus", "alimeeting", "--subset", "eval",
                            "--mode", "match-regist", "--registration", "alimeeting_eval_headset", *common]) == 2
    assert run_system.main(["--system", "ours-wordassign", "--corpus", "alimeeting", "--subset", "eval",
                            "--mode", "over-regist", "--registration", "alimeeting_eval_headset", *common]) == 2
    assert run_system.main(["--system", "diarizen-large-para", "--corpus", "alimeeting", "--subset", "eval",
                            "--clips", "alimeeting_eval", *common]) == 2
    assert run_system.main(["--system", "ours-segasr-para", "--corpus", "alimeeting", "--subset", "eval", *common]) == 2
    assert not (tmp_path / "exps").exists()


def test_run_system_cascade_end_to_end_mocked(data_root, tmp_path, rttm_dir):
    calls = []
    rc = run_system.main(["--system", "ours-segasr-para", "--corpus", "alimeeting", "--subset", "eval",
                          "--rttm-dir", str(rttm_dir), "--purpose", "test", *_common(data_root, tmp_path)],
                         run=_fake_driver_run(calls))
    assert rc == 0
    exps = list((tmp_path / "exps").iterdir())
    assert len(exps) == 1 and exps[0].name.endswith("_p10_ours-segasr-para_alimeeting-eval_no-regist")
    exp = exps[0]
    assert [c[2] for c in calls] == ["wpf.segasr", "wpf.eval.score"]
    assert calls[0][calls[0].index("--work") + 1] == str(exp / "segasr")
    assert (exp / "files.lst").read_text(encoding="utf-8").count("\n") == 2
    scores = json.loads((exp / "scores.json").read_text(encoding="utf-8"))
    assert scores["view"] == "segments" and scores["n_scored"] == 2 and scores["pooled"]["cer"] == 0.0
    meta = ex.read_meta(exp)
    assert meta["status"] == "done" and meta["scores"]["cpcer"] == 0.0 and meta["rttm_dir"] == str(rttm_dir)
    assert meta["commands"]["runner"] == calls[0] and meta["der"] is None and meta["purpose"] == "test"
    log = (exp / "log.txt").read_text(encoding="utf-8")
    assert "CER 0.00 cpCER 0.00 dCP 0.00" in log and "DER not computed" in log


def test_run_system_whisperx_clips_and_wordassign_registration(data_root, tmp_path):
    calls = []
    common = _common(data_root, tmp_path)
    rc = run_system.main(["--system", "whisperx-community1", "--corpus", "alimeeting", "--subset", "eval",
                          "--clips", "alimeeting_eval", *common], run=_fake_driver_run(calls))
    assert rc == 0
    exp = next((tmp_path / "exps").glob("*_clips"))
    assert exp.name.endswith("_p10_whisperx-community1_alimeeting-eval_no-regist_clips")
    assert "--clips" in calls[1] and calls[1][calls[1].index("--view") + 1] == "words"
    scores = json.loads((exp / "scores.json").read_text(encoding="utf-8"))
    assert scores["n_scored"] == 2 and scores["pooled"]["cpcer"] == 0.0
    assert ex.read_meta(exp)["clip_manifest"]["sha256"] == ex.read_meta(exp)["list"]["sha256"]

    calls.clear()
    rc = run_system.main(["--system", "ours-wordassign", "--corpus", "alimeeting", "--subset", "eval", "--mode",
                          "match-regist", "--registration", "alimeeting_eval_headset", *common],
                         run=_fake_driver_run(calls))
    assert rc == 0
    runner, score = calls
    assert runner[2:4] == ["wpf.cli", "run"] and runner[runner.index("--mode") + 1] == "match-regist"
    assert runner[runner.index("--n-over") + 1] == "0" and "--data-root" in runner
    assert score[score.index("--exclude-spans") + 1].endswith("alimeeting_eval_headset.jsonl")
    exp = next(p for p in (tmp_path / "exps").iterdir() if "wordassign" in p.name)
    assert exp.name.endswith("_p10_ours-wordassign_alimeeting-eval_match-regist")
    scores = json.loads((exp / "scores.json").read_text(encoding="utf-8"))
    assert scores["pooled"]["sacer"] == 0.0 and scores["pooled"]["delta_sa"] == 0.0
    assert ex.read_meta(exp)["registration"]["n_over"] == 0


def test_run_system_runner_failure_marks_experiment_failed(data_root, tmp_path, rttm_dir):
    def failing(cmd, log, cwd, env):
        return 3

    rc = run_system.main(["--system", "ours-segasr-whisper", "--corpus", "alimeeting", "--subset", "eval",
                          "--rttm-dir", str(rttm_dir), *_common(data_root, tmp_path)], run=failing)
    assert rc == 1
    exp = next((tmp_path / "exps").iterdir())
    meta = ex.read_meta(exp)
    assert meta["status"] == "failed" and meta["failed_step"] == "runner" and meta["exit_code"] == 3


def test_run_system_merge_gap_passthrough_and_vadfilter(data_root, tmp_path, rttm_dir):
    calls = []
    common = _common(data_root, tmp_path)
    # cascades: --merge-gap is appended to the wpf.segasr command and recorded in meta / config (D1 merge-gap standard)
    rc = run_system.main(["--system", "diarizen-large-para", "--corpus", "alimeeting", "--subset", "eval",
                          "--rttm-dir", str(rttm_dir), "--merge-gap", "1.0", *common], run=_fake_driver_run(calls))
    assert rc == 0
    runner = calls[0]
    assert runner[2] == "wpf.segasr" and runner[runner.index("--merge-gap") + 1] == "1.0"
    exp = next(p for p in (tmp_path / "exps").iterdir() if "diarizen-large-para" in p.name)
    meta = ex.read_meta(exp)
    assert meta["merge_gap"] == 1.0 and meta["config"]["merge_gap"] == 1.0 and meta["runner_args"]["merge_gap"] == 1.0
    assert meta["commands"]["runner"] == runner
    # refused for non-cascades (nothing created), negative values refused
    n_before = len(list((tmp_path / "exps").iterdir()))
    assert run_system.main(["--system", "whisperx-pyannote31", "--corpus", "alimeeting", "--subset", "eval",
                            "--merge-gap", "1.0", *common], run=_fake_driver_run(calls)) == 2
    assert run_system.main(["--system", "ours-segasr-para", "--corpus", "alimeeting", "--subset", "eval",
                            "--rttm-dir", str(rttm_dir), "--merge-gap", "-1", *common], run=_fake_driver_run(calls)) == 2
    assert len(list((tmp_path / "exps").iterdir())) == n_before
    # the vadfilter ablation runs wpf.cli with --vad-mode filter; folder + sdr carry the ablation id, words view
    calls.clear()
    rc = run_system.main(["--system", "ours-wordassign-vadfilter", "--corpus", "alimeeting", "--subset", "eval", *common],
                         run=_fake_driver_run(calls))
    assert rc == 0
    runner = calls[0]
    assert runner[2:4] == ["wpf.cli", "run"] and runner[runner.index("--vad-mode") + 1] == "filter"
    exp = next(p for p in (tmp_path / "exps").iterdir() if "vadfilter" in p.name)
    assert exp.name.endswith("_p10_ours-wordassign-vadfilter_alimeeting-eval_no-regist")
    meta = ex.read_meta(exp)
    assert meta["merge_gap"] is None and meta["scores"]["view"] == "words" and "merge_gap" not in meta["config"]
    scores = json.loads((exp / "scores.json").read_text(encoding="utf-8"))
    assert scores["systems"] == ["ours-wordassign-vadfilter"]
    # the default system keeps the plain command (no --vad-mode)
    calls.clear()
    assert run_system.main(["--system", "ours-wordassign", "--corpus", "alimeeting", "--subset", "test", "--list", "eval",
                            *common], run=_fake_driver_run(calls)) in (0, 2)  # test.lst absent -> 2 before any run
    assert not calls or "--vad-mode" not in calls[0]


# ------------------------------------------------------------------------------------------ clip protocol v2 (D2v2)
def _v2_clip_world(data_root: Path) -> Path:
    clips = data_root / "_p10" / "clips_v2"
    rows = [{"clip_id": "A_c0000", "uri": "A", "start": 0.0, "end": 47.3, "target_end": 45.0, "extended": False},
            {"clip_id": "A_c0001", "uri": "A", "start": 47.3, "end": 110.0, "target_end": 92.1, "extended": True}]
    man = _jsonl(rows, clips / "alimeeting_eval.clips.jsonl")
    man.with_name(man.name + ".sha256").write_text(f"{hashlib.sha256(man.read_bytes()).hexdigest()} *{man.name}\n")
    for r in rows:
        _wav(clips / "wav" / "alimeeting_eval" / f"{r['clip_id']}.wav")
        _jsonl(_ref_rows(r["clip_id"]), data_root / "_p10" / "refs" / "clips_v2" / "alimeeting_eval" / f"{r['clip_id']}.ref.jsonl")
    (clips / "lists").mkdir()
    (clips / "lists" / "alimeeting_eval.lst").write_text("A_c0000\nA_c0001\n", encoding="utf-8")
    return man


def test_run_system_clips_version_2(data_root, tmp_path, capsys):
    man = _v2_clip_world(data_root)
    common = _common(data_root, tmp_path)
    calls = []
    rc = run_system.main(["--system", "whisperx-community1", "--corpus", "alimeeting", "--subset", "eval",
                          "--clips", "alimeeting_eval", "--clips-version", "2", *common], run=_fake_driver_run(calls))
    assert rc == 0
    exp = next((tmp_path / "exps").glob("*_clips2"))
    assert exp.name.endswith("_p10_whisperx-community1_alimeeting-eval_no-regist_clips2")
    assert all("clips_v2" in ln and "wav" in ln for ln in (exp / "files.lst").read_text(encoding="utf-8").splitlines())
    score = calls[1]
    assert score[score.index("--refs") + 1] == str(data_root.resolve() / "_p10" / "refs" / "clips_v2" / "alimeeting_eval")
    assert score[score.index("--clips") + 1] == str(man.resolve())
    meta = ex.read_meta(exp)
    assert meta["clips"] is True and meta["clips_tag"] == "clips2" and meta["config"]["clips_version"] == 2
    assert meta["clip_manifest"]["path"] == str(man.resolve()) and meta["list"]["n_files"] == 2
    assert json.loads((exp / "scores.json").read_text(encoding="utf-8"))["n_scored"] == 2
    # the version is inferred from a manifest path under clips_v2; a contradicting --clips-version is refused
    calls.clear()
    assert run_system.main(["--system", "ours-wordassign", "--corpus", "alimeeting", "--subset", "eval",
                            "--clips", str(man), *common], run=_fake_driver_run(calls)) == 0
    assert next((tmp_path / "exps").glob("*_ours-wordassign_*")).name.endswith("_no-regist_clips2")
    n = len(list((tmp_path / "exps").iterdir()))
    assert run_system.main(["--system", "whisperx-pyannote31", "--corpus", "alimeeting", "--subset", "eval",
                            "--clips", str(man), "--clips-version", "1", *common]) == 2
    assert run_system.main(["--system", "whisperx-pyannote31", "--corpus", "alimeeting", "--subset", "eval",
                            "--clips-version", "2", *common]) == 2
    assert len(list((tmp_path / "exps").iterdir())) == n
    # clip DER paths follow the protocol; v1 keeps data/_p10/clips
    der = run_system.clip_der_command(Path("py"), exp, "alimeeting", man, data_root, 2)
    assert der[der.index("--ref-rttm") + 1] == str(data_root / "_p10" / "clips_v2" / "rttm" / "alimeeting_eval")
    assert der[der.index("--uem") + 1] == str(data_root / "_p10" / "clips_v2" / "uem" / "alimeeting_eval")
    v1 = run_system.clip_der_command(Path("py"), exp, "alimeeting", data_root / "_p10" / "clips" / "alimeeting_eval.clips.jsonl",
                                     data_root)
    assert v1[v1.index("--ref-rttm") + 1] == str(data_root / "_p10" / "clips" / "rttm" / "alimeeting_eval")
    # dry run names the v2 folder; the v1 dry run is unchanged (no clips_version in its config)
    capsys.readouterr()
    assert run_system.main(["--system", "whisperx-pyannote31", "--corpus", "alimeeting", "--subset", "eval",
                            "--clips", "alimeeting_eval", "--clips-version", "2", "--dry-run", *common]) == 0
    assert json.loads(capsys.readouterr().out)["experiment"].endswith("_no-regist_clips2")
    assert run_system.main(["--system", "whisperx-pyannote31", "--corpus", "alimeeting", "--subset", "eval",
                            "--clips", "alimeeting_eval", "--dry-run", *common]) == 0
    plan_v1 = json.loads(capsys.readouterr().out)
    assert plan_v1["experiment"].endswith("_no-regist_clips") and "clips_v2" not in json.dumps(plan_v1)
