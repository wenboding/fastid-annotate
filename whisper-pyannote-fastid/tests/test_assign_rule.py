"""CPU tests for the `--assign` rules (wpf.identify): post-filter (default) vs eligible-first on synthetic raw scores."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from wpf.identify import (
    ASSIGN_RULES,
    DEFAULT_ASSIGN_RULE,
    EMBEDDED,
    OperatingPoint,
    apply_operating_point,
    eligible_first_matches,
    identification_config,
    policy_meta,
    rematch_eligible_first,
)

A, B, THR = EMBEDDED["a"], EMBEDDED["b"], EMBEDDED["threshold_raw"]
OP = OperatingPoint(threshold_raw=THR, a=A, b=B)


def fork_entries(R, speakers, roster):
    """Emulate the fork's closed-set result (Hungarian over ALL pairs, matching_threshold 0) -> entries."""
    R = np.asarray(R, dtype=np.float64)
    eligible = np.isfinite(R).all(axis=1) if R.shape[1] else np.ones(len(speakers), bool)
    matches = {}
    if eligible.any() and R.shape[1]:
        rows = np.flatnonzero(eligible)
        conf = 100.0 * (R[rows] + 1.0) / 2.0
        r, c = linear_sum_assignment(conf, maximize=True)
        matches = {int(rows[i]): int(j) for i, j in zip(r, c)}
    out = []
    for k, spk in enumerate(speakers):
        if k in matches:
            n = matches[k]
            out.append({"diarization_speaker": spk, "speaker": roster[n], "match": roster[n],
                        "confidence": int(round(100 * (R[k, n] + 1) / 2)), "raw_score": float(R[k, n]), "reason": None})
        else:
            out.append({"diarization_speaker": spk, "speaker": spk, "match": None, "confidence": None, "raw_score": None,
                        "reason": "no_embedding" if not eligible[k] else "not_assigned"})
    return out


# D3 prep report §9 (R8008_M8013 headset, n_over >= 5): SPK8049 is re-routed from SPEAKER_03 (0.642) to SPEAKER_02 (0.628)
# because an extra E (0.60 with SPEAKER_03, 0.30 with SPEAKER_02) maximises the closed-set total; SPEAKER_03 then gets
# E, which the operating point rejects.
SPEAKERS = ["SPEAKER_02", "SPEAKER_03"]
ROSTER = ["SPK8049", "E"]
R_D3 = np.array([[0.628, 0.30],
                 [0.642, 0.60]])


def test_post_filter_reproduces_the_rerouting():
    entries = fork_entries(R_D3, SPEAKERS, ROSTER)
    assert {e["diarization_speaker"]: e["match"] for e in entries} == {"SPEAKER_02": "SPK8049", "SPEAKER_03": "E"}
    ident, details = apply_operating_point(entries, OP)
    assert ident == {"SPEAKER_02": "SPK8049", "SPEAKER_03": None}
    by = {d["speaker"]: d for d in details}
    assert by["SPEAKER_02"]["raw_score"] == pytest.approx(0.628) and by["SPEAKER_02"]["accepted"]
    assert by["SPEAKER_03"]["reason"] == "below_threshold" and by["SPEAKER_03"]["candidate"] == "E"
    assert "best_candidate" not in by["SPEAKER_03"]  # fork entries carry no extra fields -> details unchanged


def test_eligible_first_keeps_the_0642_pair():
    entries = rematch_eligible_first(fork_entries(R_D3, SPEAKERS, ROSTER), R_D3, ROSTER, THR)
    by = {e["diarization_speaker"]: e for e in entries}
    assert by["SPEAKER_03"]["match"] == "SPK8049" and by["SPEAKER_03"]["raw_score"] == pytest.approx(0.642)
    assert by["SPEAKER_03"]["confidence"] == int(round(100 * (0.642 + 1) / 2)) and by["SPEAKER_03"]["reason"] is None
    assert by["SPEAKER_02"]["match"] is None and by["SPEAKER_02"]["reason"] == "not_assigned"  # eligible pair lost to SPEAKER_03
    assert by["SPEAKER_02"]["best_candidate"] == "SPK8049" and by["SPEAKER_02"]["best_raw_score"] == pytest.approx(0.628)
    ident, details = apply_operating_point(entries, OP)
    assert ident == {"SPEAKER_02": None, "SPEAKER_03": "SPK8049"}
    d02 = next(d for d in details if d["speaker"] == "SPEAKER_02")
    assert d02["candidate"] is None and d02["best_candidate"] == "SPK8049" and d02["best_raw_score"] == pytest.approx(0.628)
    assert d02["best_confidence"] == OP.confidence(0.628) and d02["reason"] == "not_assigned"
    assert all(d["accepted"] == (d["name"] is not None) for d in details)


def test_both_rules_agree_when_every_pair_is_clear():
    speakers = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    roster = ["A", "B", "C", "X"]
    R = np.array([[0.87, 0.25, 0.02, 0.18],
                  [0.14, 0.80, 0.43, 0.06],
                  [0.24, 0.34, 0.79, 0.14]])
    pf_entries = fork_entries(R, speakers, roster)
    ef_entries = rematch_eligible_first(pf_entries, R, roster, THR)
    key = lambda es: [(e["diarization_speaker"], e["match"], None if e["raw_score"] is None else round(e["raw_score"], 9)) for e in es]  # noqa: E731
    assert key(pf_entries) == key(ef_entries)
    assert apply_operating_point(pf_entries, OP) == apply_operating_point(ef_entries, OP)
    assert apply_operating_point(ef_entries, OP)[0] == {"SPEAKER_00": "A", "SPEAKER_01": "B", "SPEAKER_02": "C"}


def test_eligible_first_matches_core():
    R = np.array([[0.70, 0.65],
                  [0.66, 0.10]])  # both rows want col 0; closed-set gives {0: 1, 1: 0} (0.65 + 0.66 > 0.70 + 0.10)
    assert eligible_first_matches(R, [True, True], 0.0) == {0: 1, 1: 0}
    # with threshold 0.6228 the pair (1, 1) is forbidden: maximum cardinality keeps both rows -> {0: 1, 1: 0} still
    assert eligible_first_matches(R, [True, True], THR) == {0: 1, 1: 0}
    # raise the threshold above 0.65: only (0,0) and (1,0) remain -> single column -> the higher cosine wins
    assert eligible_first_matches(R, [True, True], 0.655) == {0: 0}
    # ineligible rows and NaN rows are never matched
    assert eligible_first_matches(R, [False, True], 0.0) == {1: 0}
    assert eligible_first_matches(np.array([[np.nan, np.nan], [0.9, 0.1]]), [True, True], THR) == {1: 0}
    # nothing eligible / empty shapes
    assert eligible_first_matches(np.array([[0.1, 0.2]]), [True], THR) == {}
    assert eligible_first_matches(np.zeros((0, 3)), [], THR) == {} and eligible_first_matches(np.zeros((2, 0)), [True, True], THR) == {}
    with pytest.raises(ValueError):
        eligible_first_matches(np.zeros(3), [True], THR)


def test_rematch_reasons_and_edge_cases():
    speakers = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]
    roster = ["A", "B"]
    R = np.array([[np.nan, np.nan],   # ineligible (zero centroid)
                  [0.30, 0.40],       # every pair below threshold
                  [0.90, 0.10]])
    entries = fork_entries(R, speakers, roster)
    assert entries[0]["reason"] == "no_embedding"
    out = rematch_eligible_first(entries, R, roster, THR)
    assert [e["match"] for e in out] == [None, None, "A"]
    assert out[0]["reason"] == "no_embedding" and "best_candidate" not in out[0]
    assert out[1]["reason"] == "below_threshold" and out[1]["best_candidate"] == "B" and out[1]["best_raw_score"] == pytest.approx(0.40)
    ident, details = apply_operating_point(out, OP)
    assert ident == {"SPEAKER_00": None, "SPEAKER_01": None, "SPEAKER_02": "A"}
    assert {d["speaker"]: d["reason"] for d in details} == {"SPEAKER_00": "no_embedding", "SPEAKER_01": "below_threshold", "SPEAKER_02": "accepted"}
    # empty roster
    out = rematch_eligible_first(fork_entries(np.zeros((2, 0)), speakers[:2], []), np.zeros((2, 0)), [], THR)
    assert [e["reason"] for e in out] == ["not_assigned", "not_assigned"]
    # no speakers
    assert rematch_eligible_first([], np.zeros((0, 2)), roster, THR) == []


def test_config_and_policy_recording():
    assert ASSIGN_RULES == ("post-filter", "eligible-first") and DEFAULT_ASSIGN_RULE == "post-filter"
    default = identification_config(OP)
    assert "assign_rule" not in default and identification_config(OP, "post-filter") == default  # hash unchanged for default runs
    ef = identification_config(OP, "eligible-first")
    assert ef["assign_rule"] == "eligible-first" and {k: v for k, v in ef.items() if k != "assign_rule"} == default
    assert policy_meta(OP) == OP.describe() and "assign_rule" not in policy_meta(OP, "post-filter")
    pm = policy_meta(OP, "eligible-first")
    assert pm["assign_rule"] == "eligible-first" and "BEFORE" in pm["assign_rule_detail"]
    with pytest.raises(ValueError):
        identification_config(OP, "nope")
