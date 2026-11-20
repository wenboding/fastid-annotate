"""CPU tests for wpf.chunking.plan_chunks (full-coverage clips <= chunk_s, cuts at silences / low-probability frames)."""

from __future__ import annotations

import numpy as np
import pytest

from wpf.chunking import TAIL_S, normalize_for_vad, plan_chunks, silences_from_probs

F = 0.032  # frame length (512 samples at 16 kHz)


def probs_from_regions(total_s, speech, speech_p=0.95, silence_p=0.02):
    """Frame probabilities: ``speech`` regions high, everything else low."""
    n = int(np.ceil(total_s / F))
    p = np.full(n, silence_p, dtype=np.float32)
    t = (np.arange(n) + 0.5) * F
    for s, e in speech:
        p[(t >= s) & (t < e)] = speech_p
    return p


def check_cover(plan, total, chunk_s=30.0, contiguous=True):
    clips = plan.clips
    assert clips == sorted(clips, key=lambda c: c["start"])
    for c in clips:
        assert 0 <= c["start"] < c["end"] <= total + 1e-9
        assert c["end"] - c["start"] <= chunk_s + 1e-9
    for a, b in zip(clips, clips[1:]):
        assert b["start"] >= a["end"] - 1e-9
    if contiguous:
        assert clips[0]["start"] == 0 and total - clips[-1]["end"] <= TAIL_S + 1e-9  # tail truncation only
        for a, b in zip(clips, clips[1:]):
            assert abs(b["start"] - a["end"]) < 1e-9
        assert total - plan.covered_s <= TAIL_S + 1e-6 and plan.dropped_s <= TAIL_S + 1e-6
    return clips


def test_short_signal_single_clip():
    plan = plan_chunks(probs_from_regions(20.0, [(1, 5)]), F, 20.0)
    assert plan.clips == [{"start": 0.0, "end": 20.0}]
    assert plan.n_silence_cuts == plan.n_soft_cuts == plan.n_hard_splits == 0


def test_silences_from_probs_min_length():
    p = probs_from_regions(10.0, [(0, 3), (3.2, 6), (7, 10)])  # gaps 3.0-3.2 (0.2 s) and 6-7 (1 s)
    sil = silences_from_probs(p, F, 0.15, 0.3)
    assert len(sil) == 1 and abs(sil[0][0] - 6.0) < F and abs(sil[0][1] - 7.0) < F
    assert len(silences_from_probs(p, F, 0.15, 0.1)) == 2
    assert silences_from_probs(np.zeros(0), F) == []


def test_cuts_in_longest_late_silence():
    # silences 10-10.5 (early), 22-24 (2 s, late), 27-27.4 (late, shorter) -> cut at 23
    p = probs_from_regions(50.0, [(0, 10), (10.5, 22), (24, 27), (27.4, 50)])
    plan = plan_chunks(p, F, 50.0)
    clips = check_cover(plan, 50.0)
    assert abs(clips[0]["end"] - 23.0) < F and len(clips) == 2
    assert plan.n_silence_cuts == 1 and plan.n_soft_cuts == 0


def test_soft_cut_at_lowest_probability_frame():
    # continuous speech, one dip to 0.3 at t=25 (no silence anywhere)
    p = probs_from_regions(50.0, [(0, 50)])
    k = int(25.0 / F)
    p[k] = 0.3
    plan = plan_chunks(p, F, 50.0)
    clips = check_cover(plan, 50.0)
    assert abs(clips[0]["end"] - (k + 0.5) * F) < 1e-6
    assert plan.n_soft_cuts == 1 and plan.n_silence_cuts == 0 and plan.n_forced_cuts == 0


def test_early_silence_preferred_over_high_probability_soft_cut():
    # silence at 8-9 (early, >= min_clip_s), late window all 0.95 -> cut at 8.5, then the rest
    p = probs_from_regions(50.0, [(0, 8), (9, 50)])
    plan = plan_chunks(p, F, 50.0)
    clips = check_cover(plan, 50.0)
    assert abs(clips[0]["end"] - 8.5) < F and plan.n_early_silence_cuts == 1
    # second clip [8.5, 38.5] has no silence and no dip -> forced cut at the (first) minimum
    assert plan.n_forced_cuts == 1 and len(clips) == 3


def test_forced_cut_on_continuous_speech_takes_latest_minimum():
    p = probs_from_regions(70.0, [(0, 70)])  # all frames equal -> ties -> latest frame of the late window
    plan = plan_chunks(p, F, 70.0)
    clips = check_cover(plan, 70.0)
    assert plan.n_forced_cuts == 2 and plan.n_hard_splits == 0
    assert all(c["end"] - c["start"] >= 29.9 for c in clips[:-1])


def test_no_probabilities_hard_splits():
    plan = plan_chunks(np.zeros(0), F, 65.0)
    clips = check_cover(plan, 65.0)
    assert len(clips) == 3 and plan.n_hard_splits == 2


def test_tiny_overrun_truncated_instead_of_split():
    p = probs_from_regions(30.02, [(0, 30.02)])
    plan = plan_chunks(p, F, 30.02)
    assert plan.clips == [{"start": 0.0, "end": 30.0}] and abs(plan.dropped_s - 0.02) < 1e-9
    p = probs_from_regions(30.06, [(0, 30.06)])  # beyond the tail tolerance -> a real cut
    plan = plan_chunks(p, F, 30.06)
    assert len(plan.clips) == 2 and check_cover(plan, 30.06)


def test_drop_long_silence_keeps_margins():
    p = probs_from_regions(65.0, [(0, 10), (40, 60)])  # 30 s silence, 5 s trailing silence
    plan = plan_chunks(p, F, 65.0, drop_silence_s=10.0, margin_s=1.0)
    clips = check_cover(plan, 65.0, contiguous=False)
    assert abs(clips[0]["start"]) < 1e-9 and abs(clips[0]["end"] - 11.0) < F
    assert abs(clips[1]["start"] - 39.0) < F and abs(clips[1]["end"] - 65.0) < 1e-9
    assert abs(plan.dropped_s - 28.0) < 2 * F
    plan2 = plan_chunks(p, F, 65.0, drop_silence_s=None)
    check_cover(plan2, 65.0)


def test_leading_and_trailing_long_silences_dropped():
    p = probs_from_regions(60.0, [(20, 30)])
    plan = plan_chunks(p, F, 60.0, drop_silence_s=10.0, margin_s=2.0)
    assert len(plan.clips) == 1
    assert abs(plan.clips[0]["start"] - 18.0) < F and abs(plan.clips[0]["end"] - 32.0) < F


def test_random_signals_always_covered():
    rng = np.random.default_rng(0)
    for _ in range(300):
        total = float(rng.uniform(0.5, 400))
        n = int(np.ceil(total / F))
        p = rng.uniform(0, 1, n).astype(np.float32)
        if rng.uniform() < 0.3:
            p = (p > 0.5).astype(np.float32) * 0.95 + 0.02  # blocky speech / silence
        plan = plan_chunks(p, F, total)
        check_cover(plan, total)
        assert plan.n_hard_splits == 0


def test_normalize_for_vad():
    x = (np.sin(np.linspace(0, 100, 16000)) * 0.01).astype(np.float32)
    y = normalize_for_vad(x, -14.0)
    assert y.dtype == np.float32 and np.abs(y).max() <= 1.0
    assert 20 * np.log10(np.sqrt(np.mean(y ** 2))) == pytest.approx(-14.0, abs=0.6)  # clipping shaves a little
    assert np.array_equal(normalize_for_vad(np.zeros(10, dtype=np.float32)), np.zeros(10, dtype=np.float32))
