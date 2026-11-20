"""Tests for wpf.eval.sdr_metrics (FORMATS section 4): closed-form cases, exhaustive-permutation cross-check,
kaldialign vs numpy DP equality, meeteval cpWER doctest examples."""
import itertools
import random

import pytest

from wpf.eval.sdr_metrics import (HAVE_KALDIALIGN, cer, cpcer, delta_cp, delta_sa, edit_distance, edit_distance_np,
                                  pool, rate, sacer, score_items, tokens_by_speaker, tokens_in_order)


def _c(**kw):
    return {"err": kw.get("sub", 0) + kw.get("ins", 0) + kw.get("del", 0), "sub": kw.get("sub", 0),
            "ins": kw.get("ins", 0), "del": kw.get("del", 0), "ref_len": kw["ref_len"], "hyp_len": kw["hyp_len"]}


# ------------------------------------------------------------------------------------ edit distance
def test_edit_distance_closed_form():
    assert edit_distance(list("abc"), list("abc")) == _c(ref_len=3, hyp_len=3)
    assert edit_distance(list("abc"), list("axc")) == _c(sub=1, ref_len=3, hyp_len=3)
    assert edit_distance(list("abc"), list("abcd")) == _c(ins=1, ref_len=3, hyp_len=4)
    assert edit_distance(list("abcd"), list("abc")) == _c(**{"del": 1}, ref_len=4, hyp_len=3)
    assert edit_distance([], list("ab")) == _c(ins=2, ref_len=0, hyp_len=2)
    assert edit_distance(list("ab"), []) == _c(**{"del": 2}, ref_len=2, hyp_len=0)
    assert edit_distance([], []) == _c(ref_len=0, hyp_len=0)
    assert edit_distance(list("kitten"), list("sitting"))["err"] == 3
    assert edit_distance(list("今天我们讨论"), list("今天他们讨论了"))["err"] == 2


def test_edit_distance_np_matches_kaldialign_random():
    assert HAVE_KALDIALIGN
    rng = random.Random(1234)
    alphabet = list("abcd今天我们")
    for _ in range(300):
        n, m = rng.randint(0, 12), rng.randint(0, 12)
        r = [rng.choice(alphabet) for _ in range(n)]
        h = [rng.choice(alphabet) for _ in range(m)]
        a, b = edit_distance(r, h), edit_distance_np(r, h)
        assert a["err"] == b["err"] and a["ref_len"] == b["ref_len"] == n and a["hyp_len"] == b["hyp_len"] == m
        # ins - del is fixed by the lengths; sub + ins + del == err for both
        assert a["ins"] - a["del"] == m - n == b["ins"] - b["del"]
        assert b["sub"] + b["ins"] + b["del"] == b["err"]


def test_edit_distance_np_backtrace_counts_are_consistent():
    d = edit_distance_np(list("abcdef"), list("abxdefg"))
    assert d == _c(sub=1, ins=1, ref_len=6, hyp_len=7)


# ------------------------------------------------------------------------------------ cpCER closed form
def test_cpcer_identical_is_zero():
    ref = {"A": list("今天我们"), "B": list("讨论一下")}
    out = cpcer(ref, ref)
    assert out["err"] == 0 and rate(out) == 0.0 and out["assignment"] == {"A": "A", "B": "B"}


def test_cpcer_permuted_labels_is_zero_but_sacer_is_not():
    ref = {"A": list("今天我们"), "B": list("讨论一下")}
    hyp = {"B": list("今天我们"), "A": list("讨论一下")}
    cp = cpcer(ref, hyp)
    assert cp["err"] == 0 and cp["assignment"] == {"A": "B", "B": "A"}
    sa = sacer(ref, hyp)
    assert sa["err"] == 8 and rate(sa) == 100.0 and sa["ref_len"] == 8
    # wrong / unknown names: everything is insertion + deletion
    hyp2 = {"SPEAKER_00": list("今天我们"), "SPEAKER_01": list("讨论一下")}
    assert cpcer(ref, hyp2)["err"] == 0
    sa2 = sacer(ref, hyp2)
    assert sa2["ins"] == 8 and sa2["del"] == 8 and sa2["err"] == 16 and rate(sa2) == 200.0
    assert sa2["unmatched_hyp"] == ["SPEAKER_00", "SPEAKER_01"] and sa2["missed_ref"] == ["A", "B"]


def test_cpcer_extra_hyp_speaker_is_pure_insertion():
    ref = {"A": list("abcd"), "B": list("efgh")}
    hyp = {"x": list("abcd"), "y": list("efgh"), "z": list("ijk")}
    out = cpcer(ref, hyp)
    assert out["ins"] == 3 and out["del"] == 0 and out["sub"] == 0 and out["err"] == 3
    assert out["unmatched_hyp"] == ["z"] and out["ref_len"] == 8 and out["hyp_len"] == 11
    assert rate(out) == pytest.approx(37.5)


def test_cpcer_missing_ref_speaker_is_pure_deletion():
    ref = {"A": list("abcd"), "B": list("efgh"), "C": list("ij")}
    hyp = {"x": list("efgh"), "y": list("abcd")}
    out = cpcer(ref, hyp)
    assert out["del"] == 2 and out["ins"] == 0 and out["err"] == 2
    assert out["assignment"] == {"A": "y", "B": "x", "C": None}


def test_cpcer_empty_sides():
    assert cpcer({}, {})["err"] == 0 and rate(cpcer({}, {})) is None
    assert cpcer({"A": list("abc")}, {})["del"] == 3
    assert cpcer({}, {"x": list("abc")})["ins"] == 3


def test_cpcer_prefers_permutation_that_minimises_total():
    # matching by name would cost 8; the permutation costs 2
    ref = {"A": list("aaaa"), "B": list("bbbb")}
    hyp = {"A": list("bbbc"), "B": list("aaac")}
    out = cpcer(ref, hyp)
    assert out["err"] == 2 and out["assignment"] == {"A": "B", "B": "A"}
    assert sacer(ref, hyp)["err"] == 8


# ------------------------------------------------------------------------------------ meeteval examples
def test_meeteval_cpwer_doctest_examples():
    """The toy cases from meeteval's ``cp_word_error_rate`` doctests (word tokens)."""
    r = {"0": "a b c".split(), "1": "d e f".split()}
    out = cpcer(r, {"0": "a b c".split(), "1": "d e f".split()})
    assert out["err"] == 0 and out["ref_len"] == 6
    out = cpcer(r, {"0": "d e f".split(), "1": "a b c".split()})
    assert out["err"] == 0 and out["assignment"] == {"0": "1", "1": "0"}
    out = cpcer(r, {"0": "a b c".split(), "1": "d e f".split(), "2": "g h i".split()})
    assert out["err"] == 3 and out["ins"] == 3 and rate(out) == pytest.approx(50.0) and out["unmatched_hyp"] == ["2"]
    out = cpcer({"0": "a b c".split(), "1": "d e f".split(), "2": "g h i".split()},
                {"0": "a b c".split(), "1": "d e f".split()})
    assert out["err"] == 3 and out["del"] == 3 and rate(out) == pytest.approx(100.0 / 3) and out["assignment"]["2"] is None
    # one hypothesis stream carrying two speakers' words: cpWER charges 3 insertions (matched pair) + 3
    # deletions (unmatched reference speaker) = 100 % (the case ORC-WER was invented for)
    out = cpcer({"0": "a b c".split(), "1": "d e f".split()}, {"0": "a b c d e f".split()})
    assert out["err"] == 6 and out["del"] == 3 and out["ins"] == 3 and rate(out) == pytest.approx(100.0)


# ------------------------------------------------------------------------------------ exhaustive cross-check
def _brute_force_cp(ref, hyp):
    rk, hk = list(ref), list(hyp)
    best = None
    for r_sub in range(len(rk) + 1):
        for r_sel in itertools.combinations(range(len(rk)), r_sub):
            if r_sub > len(hk):
                continue
            for h_sel in itertools.permutations(range(len(hk)), r_sub):
                cost = sum(edit_distance_np(ref[rk[i]], hyp[hk[j]])["err"] for i, j in zip(r_sel, h_sel))
                cost += sum(len(ref[rk[i]]) for i in range(len(rk)) if i not in r_sel)
                cost += sum(len(hyp[hk[j]]) for j in range(len(hk)) if j not in h_sel)
                best = cost if best is None else min(best, cost)
    return best if best is not None else 0


@pytest.mark.parametrize("seed", range(25))
def test_cpcer_equals_exhaustive_search(seed):
    rng = random.Random(seed)
    alphabet = list("ab今天")
    K, N = rng.randint(0, 6), rng.randint(0, 6)
    if K > 4 and N > 4:
        N = 4  # keep the brute force fast
    ref = {f"R{i}": [rng.choice(alphabet) for _ in range(rng.randint(0, 5))] for i in range(K)}
    hyp = {f"H{j}": [rng.choice(alphabet) for _ in range(rng.randint(0, 5))] for j in range(N)}
    out = cpcer(ref, hyp)
    assert out["err"] == _brute_force_cp(ref, hyp)
    assert out["sub"] + out["ins"] + out["del"] == out["err"]
    assert out["ins"] - out["del"] == out["hyp_len"] - out["ref_len"]
    # the assignment reported reproduces the cost
    cost = sum(edit_distance_np(ref[r], hyp[h])["err"] for r, h in out["assignment"].items() if h is not None)
    cost += sum(len(ref[r]) for r, h in out["assignment"].items() if h is None)
    cost += sum(len(hyp[h]) for h in out["unmatched_hyp"])
    assert cost == out["err"]


# ------------------------------------------------------------------------------------ CER / deltas / pooling
def test_cer_and_deltas():
    ref = {"A": list("今天我们"), "B": list("讨论一下")}
    hyp = {"x": list("今天我们讨论一下")}
    c = cer(ref["A"] + ref["B"], hyp["x"])
    assert c["err"] == 0
    cp = cpcer(ref, hyp)
    assert cp["err"] == 8  # matched speaker: 4 insertions; other ref speaker: 4 deletions
    assert delta_cp(cp, c) == pytest.approx(100.0)
    sa = sacer(ref, hyp)
    assert delta_sa(sa, c) == pytest.approx(200.0)
    assert delta_cp(cp, {"err": 0, "ref_len": 0}) is None


def test_pool_is_sum_of_edits_over_sum_of_ref_tokens():
    a = _c(sub=1, ref_len=10, hyp_len=10)
    b = _c(ins=3, ref_len=30, hyp_len=33)
    p = pool([a, b])
    assert p["err"] == 4 and p["ref_len"] == 40 and rate(p) == pytest.approx(10.0)
    assert rate(a) == 10.0 and rate(b) == 10.0


# ------------------------------------------------------------------------------------ items helpers
def test_tokens_from_items_sorted_by_start_and_normalised():
    items = [{"start": 5.0, "end": 6.0, "speaker": "B", "text": "ＰＰＴ。"},
             {"start": 1.0, "end": 2.0, "speaker": "A", "text": "今天，我們"},
             {"start": 3.0, "end": 4.0, "speaker": "A", "text": "<sil>"}]
    assert tokens_in_order(items) == ["今", "天", "我", "们", "ppt"]
    assert tokens_by_speaker(items) == {"A": ["今", "天", "我", "们"], "B": ["ppt"]}
    words = [{"start": 0.1, "end": 0.2, "speaker": "S0", "word": "今"}, {"start": 0.2, "end": 0.3, "speaker": "S0", "word": "天"}]
    assert tokens_in_order(words, "word") == ["今", "天"]


def test_score_items_end_to_end():
    ref = [{"uri": "u", "speaker": "SPK1", "start": 0.0, "end": 1.0, "text": "今天我们"},
           {"uri": "u", "speaker": "SPK2", "start": 2.0, "end": 3.0, "text": "讨论一下"}]
    hyp = [{"start": 0.0, "end": 1.0, "speaker": "SPEAKER_00", "text": "今天，我們"},
           {"start": 2.0, "end": 3.0, "speaker": "SPEAKER_01", "text": "讨论一下吧"}]
    out = score_items(ref, hyp, "text", with_sa=True)
    assert out["cer"] == pytest.approx(12.5) and out["cpcer"] == pytest.approx(12.5) and out["delta_cp"] == 0.0
    assert out["sacer"] == pytest.approx((8 + 9) / 8 * 100) and out["sa_unmatched_hyp"] == ["SPEAKER_00", "SPEAKER_01"]
    assert out["n_ref_tokens"] == 8 and out["n_hyp_tokens"] == 9
    assert out["cp_assignment"] == {"SPK1": "SPEAKER_00", "SPK2": "SPEAKER_01"}
    hyp_named = [dict(h, speaker=s) for h, s in zip(hyp, ["SPK1", "SPK2"])]
    out2 = score_items(ref, hyp_named, "text", with_sa=True)
    assert out2["sacer"] == pytest.approx(12.5) and out2["delta_sa"] == 0.0
    out3 = score_items(ref, hyp, "text", with_sa=False)
    assert out3["sacer"] is None and out3["delta_sa"] is None
