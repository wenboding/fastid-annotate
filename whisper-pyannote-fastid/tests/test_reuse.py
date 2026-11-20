"""CPU tests for the reuse path (wpf.reuse + `wpf.cli run --reuse`) with synthetic centroids / voiceprints.

Needs the fork (`pyannote.audio.pipelines.speaker_identification`) for `VoiceprintOutput`, `cosine_scores` and
`match_voiceprints`; skipped when it cannot be imported. No audio, no models, no GPU.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from wpf.env import prepare_environment
from wpf.eval.schema import validate_sdr, validate_sdr_file
from wpf.identify import EMBEDDED, OperatingPoint, confidence_from_cosine
from wpf.reuse import (
    build_reused_result,
    centroids_path,
    load_centroids,
    overlay_from_centroids,
    raw_scores_table,
    reuse_file,
    save_centroids,
)

prepare_environment()
si = pytest.importorskip("pyannote.audio.pipelines.speaker_identification")

TAG = "unit-model|weights:abc|plda:def|precision:fp32"
URI = "U0001"
A, B, THR = EMBEDDED["a"], EMBEDDED["b"], EMBEDDED["threshold_raw"]
RTTM = ("SPEAKER U0001 1 0.500 2.500 <NA> <NA> SPEAKER_00 <NA> <NA>\n"
        "SPEAKER U0001 1 3.000 1.000 <NA> <NA> SPEAKER_01 <NA> <NA>\n"
        "SPEAKER U0001 1 4.000 2.000 <NA> <NA> SPEAKER_02 <NA> <NA>\n")


def unit(v):
    return v / np.linalg.norm(v)


def make_vp(embedding, tag=TAG):
    return si.VoiceprintOutput(embedding=np.asarray(embedding, dtype=np.float32), plda_sum=np.zeros(128, dtype=np.float32),
                               num_windows=5, quality=0.8, quality_components={}, model_tag=tag, metadata={})


@pytest.fixture
def world(tmp_path):
    """3 centroids (SPEAKER_00..02) + 4 voiceprints: A~00, B~01, C~02 and X (unrelated)."""
    rng = np.random.default_rng(7)
    base = [unit(rng.normal(size=256)) for _ in range(4)]
    centroids = np.stack([0.9 * base[0], 1.1 * base[1], 0.8 * base[2]]).astype(np.float32)
    vps = {"A": make_vp(0.7 * unit(base[0] + 0.05 * rng.normal(size=256))),
           "B": make_vp(0.7 * unit(base[1] + 0.05 * rng.normal(size=256))),
           "C": make_vp(0.7 * unit(base[2] + 0.05 * rng.normal(size=256))),
           "X": make_vp(0.7 * base[3])}
    blobs = {k: v.to_bytes() for k, v in vps.items()}
    src = tmp_path / "no-regist"
    src.mkdir()
    sdr = {
        "uri": URI, "system": "ours-wordassign", "mode": "no-regist", "audio_s": 10.0,
        "segments": [{"start": 0.5, "end": 2.5, "speaker": "SPEAKER_00", "text": "今天"},
                     {"start": 3.0, "end": 4.0, "speaker": "SPEAKER_01", "text": "好"},
                     {"start": 4.0, "end": 6.0, "speaker": "SPEAKER_02", "text": "吗"}],
        "words": [{"start": 0.5, "end": 1.0, "word": "今", "speaker": "SPEAKER_00", "prob": 0.9},
                  {"start": 1.0, "end": 2.5, "word": "天", "speaker": "SPEAKER_00", "prob": 0.9},
                  {"start": 3.0, "end": 4.0, "word": "好", "speaker": "SPEAKER_01", "prob": 0.9},
                  {"start": 4.0, "end": 6.0, "word": "吗", "speaker": "SPEAKER_02", "prob": 0.9}],
        "diarization_rttm": f"{URI}.rttm", "identification": None,
        "timing": {"load_s": 12.5, "asr_s": 30.0, "diar_s": 5.0, "assign_s": 0.01, "ident_s": 0.0, "total_s": 35.5,
                   "peak_vram_mb": 1600.0, "warm": False},
        "meta": {"asr": "fw", "diarization": "c1", "config_hash": "0123456789abcdef", "pyannote_fork": {"commit": "afddccf"},
                 "config": {"system": "ours-wordassign", "mode": "no-regist", "asr": {"x": 1}, "diarization": {"y": 2},
                            "assignment": {"z": 3}, "identification": None},
                 "stats": {"n_segments": 3, "n_words": 4, "n_diar_speakers": 3}, "timing_semantics": "unit"},
    }
    (src / f"{URI}.sdr.json").write_text(json.dumps(sdr, ensure_ascii=False), encoding="utf-8")
    (src / f"{URI}.rttm").write_bytes(RTTM.encode("utf-8"))
    save_centroids(centroids_path(src, URI), URI, ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"], centroids, TAG, embedding_tag12="",
                   extra={"system": "ours-wordassign"})
    expected_cos = {"SPEAKER_00": float(unit(centroids[0]) @ unit(vps["A"].embedding)),
                    "SPEAKER_01": float(unit(centroids[1]) @ unit(vps["B"].embedding)),
                    "SPEAKER_02": float(unit(centroids[2]) @ unit(vps["C"].embedding))}
    return {"src": src, "centroids": centroids, "vps": vps, "blobs": blobs, "sdr": sdr, "expected_cos": expected_cos, "tmp": tmp_path}


def test_centroids_roundtrip(world):
    c = load_centroids(centroids_path(world["src"], URI))
    assert c.uri == URI and c.labels == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"] and c.model_tag == TAG
    assert c.centroids.dtype == np.float32 and np.array_equal(c.centroids, world["centroids"])
    assert c.meta["system"] == "ours-wordassign" and "created_utc" in c.meta and c.raw_bytes
    with pytest.raises(ValueError):
        save_centroids(world["tmp"] / "bad.npz", URI, ["a", "b"], np.zeros((1, 4)), TAG)
    with pytest.raises(FileNotFoundError):
        load_centroids(world["tmp"] / "missing.npz")


def test_overlay_matches_fork_functions(world):
    ov = overlay_from_centroids(world["centroids"], ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"], world["blobs"], TAG)
    assert ov.roster_labels == ["A", "B", "C", "X"] and ov.raw_scores.shape == (3, 4)
    by = {e["diarization_speaker"]: e for e in ov.entries}
    assert {k: v["match"] for k, v in by.items()} == {"SPEAKER_00": "A", "SPEAKER_01": "B", "SPEAKER_02": "C"}
    for spk, cos in world["expected_cos"].items():
        assert by[spk]["raw_score"] == pytest.approx(cos, abs=1e-6)
        assert by[spk]["confidence"] == int(round(100 * (cos + 1) / 2))  # fork placeholder confidence
    # identical to calling the fork directly
    vm = np.stack([world["vps"][k].embedding for k in ("A", "B", "C", "X")])
    raw, conf, elig = si.cosine_scores(world["centroids"], vm)
    assert np.array_equal(np.nan_to_num(raw), np.nan_to_num(ov.raw_scores)) and elig.all()
    precise = np.zeros_like(conf)
    precise[elig] = 100.0 * (raw[elig].astype(np.float64) + 1.0) / 2.0
    assert si.match_voiceprints(precise, elig, 0.0, True) == ov.matches


def test_overlay_edge_cases(world):
    blobs = world["blobs"]
    # zero centroid row -> ineligible -> no_embedding
    cents = world["centroids"].copy()
    cents[1] = 0.0
    ov = overlay_from_centroids(cents, ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"], blobs, TAG)
    by = {e["diarization_speaker"]: e for e in ov.entries}
    assert by["SPEAKER_01"]["match"] is None and by["SPEAKER_01"]["reason"] == "no_embedding"
    assert by["SPEAKER_00"]["match"] == "A" and by["SPEAKER_02"]["match"] == "C"
    assert raw_scores_table(ov.speaker_labels, ov.roster_labels, ov.raw_scores)["cosine"][1] == [None] * 4
    # more speakers than voiceprints -> one not_assigned
    ov = overlay_from_centroids(world["centroids"], ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"], {"A": blobs["A"]}, TAG)
    reasons = sorted(e["reason"] or "matched" for e in ov.entries)
    assert reasons == ["matched", "not_assigned", "not_assigned"]
    # model tag mismatch / reserved label / too many
    with pytest.raises(ValueError, match="tag mismatch"):
        overlay_from_centroids(world["centroids"], ["SPEAKER_00"], blobs, "other-tag")
    with pytest.raises(ValueError):
        overlay_from_centroids(world["centroids"], ["SPEAKER_00"], {"SPEAKER_05": blobs["A"]}, TAG)
    with pytest.raises(ValueError):
        overlay_from_centroids(world["centroids"], ["SPEAKER_00"], {f"S{i}": blobs["A"] for i in range(51)}, TAG)
    # base64 / VoiceprintOutput inputs are accepted like bytes
    import base64
    ov2 = overlay_from_centroids(world["centroids"], ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"],
                                 {"A": base64.b64encode(blobs["A"]).decode("ascii"), "B": world["vps"]["B"]}, TAG)
    assert {e["diarization_speaker"]: e["match"] for e in ov2.entries} == {"SPEAKER_00": "A", "SPEAKER_01": "B", "SPEAKER_02": None}


def test_reuse_file_builds_valid_output(world):
    op = OperatingPoint(threshold_raw=THR, a=A, b=B, model_tag=None)
    out = reuse_file(world["src"], URI, world["blobs"], op, "match-regist", n_over=0, enrollment={"n_cached": 4, "n_enrolled": 0})
    r = out.result
    assert validate_sdr(r) == []
    assert r["mode"] == "match-regist" and r["system"] == "ours-wordassign" and r["uri"] == URI and r["audio_s"] == 10.0
    assert r["identification"] == {"SPEAKER_00": "A", "SPEAKER_01": "B", "SPEAKER_02": "C"}
    assert [s["speaker"] for s in r["segments"]] == ["A", "B", "C"]
    assert [w["speaker"] for w in r["words"]] == ["A", "A", "B", "C"]
    assert [s["text"] for s in r["segments"]] == ["今天", "好", "吗"]  # text untouched
    det = {d["speaker"]: d for d in r["meta"]["identification_details"]}
    for spk, cos in world["expected_cos"].items():
        assert det[spk]["raw_score"] == pytest.approx(cos, abs=1e-6) and det[spk]["accepted"]
        assert det[spk]["confidence"] == confidence_from_cosine(cos, A, B)
    # timing: copied keys + measured ident_s + derived total_s
    t, st = r["timing"], world["sdr"]["timing"]
    for k in ("load_s", "asr_s", "diar_s", "assign_s", "peak_vram_mb", "warm"):
        assert t[k] == st[k]
    assert t["ident_s"] >= 0 and t["total_s"] == pytest.approx(st["total_s"] - st["ident_s"] + t["ident_s"])
    m = r["meta"]
    assert m["reused"]["reused"] is True and m["reused"]["source_mode"] == "no-regist"
    assert m["reused"]["source_sdr_sha256"] == hashlib.sha256((world["src"] / f"{URI}.sdr.json").read_bytes()).hexdigest()
    assert m["config"]["mode"] == "match-regist" and m["config"]["identification"]["threshold_raw"] == THR
    assert m["config_hash"] != "0123456789abcdef" and len(m["config_hash"]) == 16
    assert m["roster"] == {"n_voiceprints": 4, "labels": ["A", "B", "C", "X"], "n_diar_speakers": 3, "n_identified": 3}
    assert m["raw_scores"]["rows"] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"] and m["raw_scores"]["cols"] == ["A", "B", "C", "X"]
    assert m["enrollment"] == {"n_cached": 4, "n_enrolled": 0} and m["stats"]["n_identified"] == 3
    assert "REUSE" in m["timing_semantics"]
    # byte-identical copies
    assert out.rttm_bytes == RTTM.encode("utf-8") and out.rttm_md5 == hashlib.md5(RTTM.encode()).hexdigest()
    assert out.centroids_bytes == centroids_path(world["src"], URI).read_bytes()


def test_reuse_eligible_first_rule(world):
    op = OperatingPoint(threshold_raw=THR, a=A, b=B, model_tag=None)
    pf = reuse_file(world["src"], URI, world["blobs"], op, "match-regist", n_over=0).result
    ef = reuse_file(world["src"], URI, world["blobs"], op, "match-regist", n_over=0, assign_rule="eligible-first").result
    assert validate_sdr(ef) == []
    # every genuine pair is far above the threshold: both rules agree on the results
    assert ef["identification"] == pf["identification"] and ef["segments"] == pf["segments"] and ef["words"] == pf["words"]
    assert [(d["speaker"], d["name"], d["raw_score"]) for d in ef["meta"]["identification_details"]] == \
           [(d["speaker"], d["name"], d["raw_score"]) for d in pf["meta"]["identification_details"]]
    # ... but the rule is recorded and hashed
    assert "assign_rule" not in pf["meta"]["config"]["identification"] and "assign_rule" not in pf["meta"]["identification_policy"]
    assert ef["meta"]["config"]["identification"]["assign_rule"] == "eligible-first"
    assert ef["meta"]["identification_policy"]["assign_rule"] == "eligible-first"
    assert ef["meta"]["config_hash"] != pf["meta"]["config_hash"]
    with pytest.raises(ValueError, match="assign_rule"):
        reuse_file(world["src"], URI, world["blobs"], op, "match-regist", assign_rule="nope")


def test_reuse_threshold_rejects_and_keeps_labels(world):
    op = OperatingPoint(threshold_raw=0.999, a=A, b=B, model_tag=None)
    r = reuse_file(world["src"], URI, world["blobs"], op, "over-regist", n_over=1).result
    assert validate_sdr(r) == []
    assert r["identification"] == {"SPEAKER_00": None, "SPEAKER_01": None, "SPEAKER_02": None}
    assert [s["speaker"] for s in r["segments"]] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    assert all(d["reason"] == "below_threshold" and d["candidate"] for d in r["meta"]["identification_details"])


def test_reuse_refuses_bad_sources(world):
    op = OperatingPoint(threshold_raw=THR, a=A, b=B, model_tag=None)
    with pytest.raises(ValueError, match="registration mode"):
        reuse_file(world["src"], URI, world["blobs"], op, "no-regist")
    with pytest.raises(FileNotFoundError):
        reuse_file(world["src"], "nope", world["blobs"], op, "match-regist")
    with pytest.raises(ValueError, match="non-empty"):
        reuse_file(world["src"], URI, {}, op, "match-regist")
    # embedding tag of the operating point must match the centroids' when both are known
    sdr = dict(world["sdr"])
    c = load_centroids(centroids_path(world["src"], URI))
    c.embedding_tag12 = "deadbeef0000"
    with pytest.raises(ValueError, match="embedding tag"):
        build_reused_result(sdr, c, world["blobs"], OperatingPoint(threshold_raw=THR, a=A, b=B, model_tag="6f10ff60898a"), "match-regist")
    # a registration-mode source cannot be reused (segments already relabelled)
    sdr2 = dict(sdr, mode="match-regist", identification={"SPEAKER_00": "A"})
    with pytest.raises(ValueError, match="no-regist source"):
        build_reused_result(sdr2, load_centroids(centroids_path(world["src"], URI)), world["blobs"], op, "match-regist")
    # baseline systems are not reusable
    sdr3 = dict(sdr, system="whisperx-community1")
    with pytest.raises(ValueError, match="cannot reuse"):
        build_reused_result(sdr3, load_centroids(centroids_path(world["src"], URI)), world["blobs"], op, "match-regist")
    # vadfilter ablation outputs are reusable and keep their system id
    sdr4 = dict(sdr, system="ours-wordassign-vadfilter")
    r = build_reused_result(sdr4, load_centroids(centroids_path(world["src"], URI)), world["blobs"], op, "match-regist")
    assert r["system"] == "ours-wordassign-vadfilter" and validate_sdr(r) == []


def test_cli_reuse_end_to_end(world, tmp_path):
    """`wpf.cli run --reuse` with a cached roster: no models, no audio decoding; outputs validate; RTTM/npz copied."""
    sf = pytest.importorskip("soundfile")
    from wpf import cli

    data_root = tmp_path / "data"
    (data_root / "corp").mkdir(parents=True)
    wav = data_root / "corp" / "u.wav"
    sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000)
    cache = tmp_path / "_p10" / "voiceprints" / "corp_sub_head"
    cache.mkdir(parents=True)
    for name in ("A", "B", "C", "X"):
        (cache / f"{name}.pyvp").write_bytes(world["blobs"][name])
    row = {"uri": URI, "mode": "over-regist", "n_over": 1, "corpus": "corp", "subset": "sub", "source": "head",
           "roster": {n: "u.wav" for n in ("A", "B", "C", "X")}, "enroll_spans": {n: [[0.0, 0.5]] for n in ("A", "B", "C", "X")}}
    reg = tmp_path / "reg.jsonl"
    reg.write_text(json.dumps(row) + "\n", encoding="utf-8")
    lst = tmp_path / "list.tsv"
    lst.write_text(f"{URI}\t{wav}\n", encoding="utf-8")
    out = tmp_path / "over-regist-reuse"
    rc = cli.main(["run", "--list", str(lst), "--out", str(out), "--mode", "over-regist", "--registration", str(reg), "--n-over", "1",
                   "--reuse", str(world["src"]), "--data-root", str(data_root), "--cache-root", str(tmp_path / "_p10")])
    assert rc == 0
    assert validate_sdr_file(out / f"{URI}.sdr.json") == []
    r = json.loads((out / f"{URI}.sdr.json").read_text(encoding="utf-8"))
    assert r["mode"] == "over-regist" and r["identification"] == {"SPEAKER_00": "A", "SPEAKER_01": "B", "SPEAKER_02": "C"}
    assert (out / f"{URI}.rttm").read_bytes() == RTTM.encode("utf-8")
    assert (out / f"{URI}.centroids.npz").read_bytes() == centroids_path(world["src"], URI).read_bytes()
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["files"][0]["ok"] and meta["files"][0]["rttm_md5"] == hashlib.md5(RTTM.encode()).hexdigest()
    assert meta["reuse"]["source_dir"] == str(world["src"]) and meta["system"] == "ours-wordassign"
    assert r["meta"]["enrollment"]["n_cached"] == 4 and r["meta"]["enrollment"]["n_enrolled"] == 0
    # --reuse in no-regist mode is refused
    assert cli.main(["run", "--list", str(lst), "--out", str(tmp_path / "x"), "--reuse", str(world["src"])]) == 2
