"""CPU tests for `wpf.enroll.ensure_voiceprints` failure isolation / min_clean_ratio fallback and `wpf.cli enroll` (fake enroller)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from wpf import cli
from wpf.enroll import FALLBACKS_FILE, ensure_voiceprints, voiceprint_path

sf = pytest.importorskip("soundfile")

TAG = "unit|weights:x|plda:y|precision:fp32"


class FakeVP:
    def __init__(self, name, windows):
        self.num_windows = windows
        self.quality = 0.3 if windows < 5 else 0.8
        self.quality_components = {"norm": 0.5, "duration": 1.0, "overlap": 1.0}
        self.model_tag = TAG
        self._name = name

    def to_bytes(self):
        return f"PYVP-{self._name}-{self.num_windows}".encode()


class FakeEnroller:
    """Refuses `bad` speakers at the standard ratio; `hopeless` speakers always; honours min_clean_ratio."""

    load_s = 0.1
    model_tag = TAG
    min_clean_ratio = 0.5

    def __init__(self, bad=(), hopeless=()):
        self.bad, self.hopeless = set(bad), set(hopeless)
        self.calls = []
        self.current = None

    def enroll(self, samples, sample_rate, min_clean_ratio=None):
        self.calls.append((self.current, min_clean_ratio))
        if self.current in self.hopeless:
            raise ValueError("no speech detected in enrollment clip")
        if self.current in self.bad and min_clean_ratio is None:
            raise ValueError("no usable enrollment window: every window had less than 50% clean (single-speaker) frames")
        return FakeVP(self.current, 2 if min_clean_ratio is not None else 12)


class TrackingFactory:
    """Sets `enroller.current` from the wav file name (one wav per speaker) by wrapping load_audio order."""

    def __init__(self, enroller):
        self.enroller = enroller
        self.made = 0

    def __call__(self):
        self.made += 1
        return self.enroller


@pytest.fixture
def world(tmp_path, monkeypatch):
    data_root = tmp_path / "data"
    (data_root / "corp").mkdir(parents=True)
    names = ["A", "B", "C", "D"]
    for n in names:
        sf.write(str(data_root / "corp" / f"{n}.wav"), np.zeros(32000, dtype=np.float32), 16000)
    row = {"uri": "U", "mode": "match-regist", "n_over": 0, "corpus": "corp", "subset": "sub", "source": "head",
           "roster": {n: f"{n}.wav" for n in names}, "enroll_spans": {n: [[0.0, 1.5]] for n in names}}
    enroller = FakeEnroller(bad={"B"}, hopeless={"D"})

    # make the fake enroller know which speaker is being enrolled: hook load_audio
    import wpf.enroll as en
    real_load = en.load_audio

    def tracking_load(path):
        enroller.current = Path(path).stem
        return real_load(path)

    monkeypatch.setattr(en, "load_audio", tracking_load)
    return {"row": row, "data_root": data_root, "cache": tmp_path / "_p10", "enroller": enroller, "names": names}


def test_default_behaviour_raises_on_first_refusal(world):
    with pytest.raises(ValueError, match="no usable enrollment window"):
        ensure_voiceprints(world["row"], world["data_root"], world["cache"], TrackingFactory(world["enroller"]))
    # A (sorted first) was written before the failure, B..D were not
    assert voiceprint_path(world["cache"], world["row"], "A").is_file()
    assert not voiceprint_path(world["cache"], world["row"], "B").is_file()


def test_isolation_records_failures_and_continues(world):
    blobs, info = ensure_voiceprints(world["row"], world["data_root"], world["cache"], TrackingFactory(world["enroller"]),
                                     isolate_failures=True)
    assert sorted(blobs) == ["A", "C"] and info["n_enrolled"] == 2 and info["n_failed"] == 2 and info["n_fallback"] == 0
    assert set(info["failures"]) == {"B", "D"}
    assert info["failures"]["B"]["error"].startswith("ValueError: no usable enrollment window")
    assert info["failures"]["D"]["error"] == "ValueError: no speech detected in enrollment clip"
    assert "fallback_error" not in info["failures"]["B"] and info["speakers"]["B"]["failed"] is True
    assert not voiceprint_path(world["cache"], world["row"], "B").is_file()
    assert "n_fallback" in info and info["isolate_failures"] is True


def test_fallback_retries_once_and_flags_sidecar(world):
    blobs, info = ensure_voiceprints(world["row"], world["data_root"], world["cache"], TrackingFactory(world["enroller"]),
                                     isolate_failures=True, min_clean_ratio_fallback=0.25)
    assert sorted(blobs) == ["A", "B", "C"] and info["n_fallback"] == 1 and info["n_failed"] == 1
    # the fallback call used the relaxed ratio exactly once for B; D was tried standard + fallback and still failed
    calls = world["enroller"].calls
    assert calls.count(("B", None)) == 1 and calls.count(("B", 0.25)) == 1
    assert calls.count(("D", None)) == 1 and calls.count(("D", 0.25)) == 1
    assert ("A", None) in calls and ("A", 0.25) not in calls
    fb = info["fallback"][0]
    assert fb["speaker"] == "B" and fb["min_clean_ratio"] == 0.25 and fb["num_windows"] == 2
    assert fb["standard_error"].startswith("ValueError: no usable enrollment window")
    # sidecar format mirrors scripts/enroll_registration.py
    side = json.loads(voiceprint_path(world["cache"], world["row"], "B").with_suffix(".json").read_text(encoding="utf-8"))
    assert side["fallback"] == {"min_clean_ratio": 0.25, "standard_min_clean_ratio": 0.5,
                                "standard_error": fb["standard_error"],
                                "note": "same audio / spans / model; only the Voiceprint window-selection strictness was relaxed"}
    assert side["num_windows"] == 2 and side["speaker"] == "B"
    side_a = json.loads(voiceprint_path(world["cache"], world["row"], "A").with_suffix(".json").read_text(encoding="utf-8"))
    assert "fallback" not in side_a
    fbs = json.loads((voiceprint_path(world["cache"], world["row"], "B").parent / FALLBACKS_FILE).read_text(encoding="utf-8"))
    assert [x["speaker"] for x in fbs] == ["B"] and fbs[0]["min_clean_ratio"] == 0.25 and "created_utc" in fbs[0]
    # D: both attempts recorded
    f = info["failures"]["D"]
    assert f["error"] == "ValueError: no speech detected in enrollment clip" and f["fallback_min_clean_ratio"] == 0.25
    assert f["fallback_error"] == "ValueError: no speech detected in enrollment clip"
    # a second call finds A/B/C cached (fallback voiceprint included) and only retries D
    factory = TrackingFactory(world["enroller"])
    blobs2, info2 = ensure_voiceprints(world["row"], world["data_root"], world["cache"], factory, isolate_failures=True)
    assert sorted(blobs2) == ["A", "B", "C"] and info2["n_cached"] == 3 and info2["n_enrolled"] == 0 and set(info2["failures"]) == {"D"}
    assert info2["speakers"]["B"]["cached"] is True
    # the strict default still raises on D (wpf.cli run behaviour unchanged)
    with pytest.raises(ValueError, match="no speech detected"):
        ensure_voiceprints(world["row"], world["data_root"], world["cache"], TrackingFactory(world["enroller"]))


def test_default_info_shape_unchanged_when_nothing_special_happens(world):
    row = dict(world["row"], roster={"A": "A.wav", "C": "C.wav"}, enroll_spans={"A": [[0, 1.5]], "C": [[0, 1.5]]})
    _, info = ensure_voiceprints(row, world["data_root"], world["cache"], TrackingFactory(world["enroller"]))
    assert set(info) == {"key", "cache_dir", "n_voiceprints", "n_cached", "n_enrolled", "enroll_s", "enroller_load_s", "wall_s",
                         "max_s", "speakers"}


def test_cli_enroll_isolation_and_fallback(world, tmp_path, monkeypatch, capsys):
    import wpf.enroll as en

    monkeypatch.setattr(en, "Enroller", lambda *a, **k: world["enroller"])
    reg = tmp_path / "reg.jsonl"
    reg.write_text(json.dumps(world["row"]) + "\n", encoding="utf-8")
    common = ["--registration", str(reg), "--data-root", str(world["data_root"]), "--cache-root", str(world["cache"]), "--device", "cpu"]
    rc = cli.main(["enroll", *common])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 1 and out["n_failed"] == 2 and set(out["failures"]["corp_sub_head"]) == {"B", "D"}
    assert out["n_enrolled"] == 2 and out["fallback"] == {}
    # retry with the fallback: B is recovered (flagged), D still fails -> exit 1 with D only
    rc = cli.main(["enroll", *common, "--min-clean-ratio-fallback", "0.25"])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 1 and set(out["failures"]["corp_sub_head"]) == {"D"} and out["n_fallback"] == 1
    assert out["fallback"]["corp_sub_head"][0]["speaker"] == "B" and out["min_clean_ratio_fallback"] == 0.25
    # once D is enrollable, everything is cached / enrolled -> exit 0
    world["enroller"].hopeless = set()
    rc = cli.main(["enroll", *common])
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert rc == 0 and out["n_failed"] == 0 and out["n_cached"] == 3 and out["n_enrolled"] == 1
