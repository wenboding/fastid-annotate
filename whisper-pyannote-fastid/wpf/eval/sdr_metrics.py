"""Speaker-attributed transcription metrics (docs/FORMATS.md §4): CER, cpCER, saCER, Δcp, Δsa.

All functions work on **token sequences** produced by :func:`wpf.eval.textnorm.tokenize` (one token per CJK
character, one per Latin/digit run).  Every result is a *counts* dict::

    {"err": 12, "sub": 5, "ins": 3, "del": 4, "ref_len": 100, "hyp_len": 99}

so that pooling over files is ``Σ err / Σ ref_len`` (:func:`pool`); :func:`rate` turns counts into a
percentage.

* :func:`edit_distance` -- token Levenshtein distance (``kaldialign`` C++ implementation, unit costs; a
  numpy dynamic-programme fallback :func:`edit_distance_np` is used when kaldialign is missing and by the
  tests as a cross-check).
* :func:`cer` -- all reference tokens vs all hypothesis tokens, speakers ignored.
* :func:`cpcer` -- concatenated-minimum-permutation CER: one token sequence per speaker on each side; total
  cost = Σ over matched (ref, hyp) speaker pairs of the edit distance + full length of every unmatched
  reference speaker (deletions) + full length of every unmatched hypothesis speaker (insertions), minimised
  over one-to-one matchings.  The cost is additive over pairs, so the exact minimum is the linear
  assignment on the padded max(K, N) x max(K, N) cost matrix (``scipy.optimize.linear_sum_assignment``),
  the same construction meeteval's ``cpwer`` uses.
* :func:`sacer` -- speaker-attributed CER aligned **by name** (registration modes): hypothesis speakers
  absent from the reference (unknown ``SPEAKER_XX`` / ``UNKNOWN`` / wrong names) contribute all their tokens
  as insertions; reference speakers without hypothesis text contribute all tokens as deletions.
* :func:`delta_cp` / :func:`delta_sa` -- cpCER − CER and saCER − CER in percentage points.

Helpers :func:`tokens_in_order` and :func:`tokens_by_speaker` build the sequences from FORMATS §1/§2 items
(sorted by ``start``, then ``end``); :func:`score_items` computes every metric for one file.
"""
from __future__ import annotations

import itertools
from typing import Iterable, Mapping, Sequence

import numpy as np

from wpf.eval.textnorm import tokenize

try:  # fast C++ edit distance
    import kaldialign as _kaldialign
except ImportError:  # pragma: no cover - the pinned venv has it
    _kaldialign = None

__all__ = ["edit_distance", "edit_distance_np", "cer", "cpcer", "sacer", "delta_cp", "delta_sa", "rate", "pool",
           "tokens_in_order", "tokens_by_speaker", "score_items", "empty_counts", "HAVE_KALDIALIGN"]

HAVE_KALDIALIGN = _kaldialign is not None


# ----------------------------------------------------------------------------------------- counts
def empty_counts() -> dict:
    return {"err": 0, "sub": 0, "ins": 0, "del": 0, "ref_len": 0, "hyp_len": 0}


def _counts(sub: int, ins: int, dele: int, ref_len: int, hyp_len: int) -> dict:
    return {"err": int(sub + ins + dele), "sub": int(sub), "ins": int(ins), "del": int(dele),
            "ref_len": int(ref_len), "hyp_len": int(hyp_len)}


def add_counts(*items: Mapping[str, int]) -> dict:
    out = empty_counts()
    for c in items:
        for k in out:
            out[k] += int(c.get(k, 0))
    return out


def rate(counts: Mapping[str, int]) -> float | None:
    """``100 * err / ref_len`` (percent); ``None`` when there are no reference tokens."""
    n = int(counts.get("ref_len", 0))
    if n == 0:
        return None
    return 100.0 * float(counts["err"]) / n


def pool(items: Iterable[Mapping[str, int]]) -> dict:
    """Σ edits / Σ reference tokens over files (the pooled metric of FORMATS §4)."""
    return add_counts(*items)


# ----------------------------------------------------------------------------------------- edit distance
def edit_distance_np(ref: Sequence[str], hyp: Sequence[str]) -> dict:
    """Levenshtein distance with a numpy dynamic programme and back-trace (reference implementation).

    Memory is O(len(ref) * len(hyp)) int32; meant for tests and as the fallback when kaldialign is missing.
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return _counts(0, m, 0, 0, m)
    if m == 0:
        return _counts(0, 0, n, n, 0)
    vocab = {t: i for i, t in enumerate(dict.fromkeys(itertools.chain(ref, hyp)))}
    a = np.fromiter((vocab[t] for t in ref), dtype=np.int64, count=n)
    b = np.fromiter((vocab[t] for t in hyp), dtype=np.int64, count=m)
    D = np.empty((n + 1, m + 1), dtype=np.int32)
    D[0, :] = np.arange(m + 1)
    cols = np.arange(1, m + 1)
    for i in range(1, n + 1):
        prev = D[i - 1]
        cand = np.minimum(prev[:-1] + (a[i - 1] != b), prev[1:] + 1)  # substitution / deletion
        # insertion: cur[j] = min(cand[j], cur[j-1] + 1) == j + min_{k<=j}(c[k] - k) with c[0] = i
        c = np.concatenate(([i], cand))
        D[i] = np.minimum.accumulate(c - np.arange(m + 1)) + np.arange(m + 1)
    # back-trace (prefers match/substitution, then deletion, then insertion; totals are unique)
    i, j = n, m
    sub = ins = dele = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if a[i - 1] == b[j - 1] else 1
            if D[i, j] == D[i - 1, j - 1] + cost:
                sub += cost
                i -= 1
                j -= 1
                continue
        if i > 0 and D[i, j] == D[i - 1, j] + 1:
            dele += 1
            i -= 1
            continue
        ins += 1
        j -= 1
    return _counts(sub, ins, dele, n, m)


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> dict:
    """Token Levenshtein distance (unit costs) as a counts dict; kaldialign when available."""
    ref = list(ref)
    hyp = list(hyp)
    if _kaldialign is None:
        return edit_distance_np(ref, hyp)
    if not ref:
        return _counts(0, len(hyp), 0, 0, len(hyp))
    if not hyp:
        return _counts(0, 0, len(ref), len(ref), 0)
    r = _kaldialign.edit_distance(ref, hyp)
    return _counts(r["sub"], r["ins"], r["del"], len(ref), len(hyp))


# ----------------------------------------------------------------------------------------- CER
def cer(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> dict:
    """Character error rate counts: all reference tokens vs all hypothesis tokens, speakers ignored."""
    return edit_distance(ref_tokens, hyp_tokens)


# ----------------------------------------------------------------------------------------- cpCER
def cpcer(ref_by_spk: Mapping[str, Sequence[str]], hyp_by_spk: Mapping[str, Sequence[str]]) -> dict:
    """Concatenated-minimum-permutation CER (see the module docstring).

    Returns the counts dict plus ``assignment`` ({ref speaker: hyp speaker or None}), ``unmatched_hyp``
    (hypothesis speakers counted as pure insertions), ``n_ref_spk``, ``n_hyp_spk``.
    """
    from scipy.optimize import linear_sum_assignment

    refs = [(k, list(v)) for k, v in ref_by_spk.items()]
    hyps = [(k, list(v)) for k, v in hyp_by_spk.items()]
    K, N = len(refs), len(hyps)
    ref_len = sum(len(v) for _, v in refs)
    hyp_len = sum(len(v) for _, v in hyps)
    size = max(K, N)
    pair: dict[tuple[int, int], dict] = {}
    cost = np.zeros((size, size), dtype=np.int64)
    for i, (_, r) in enumerate(refs):
        for j, (_, h) in enumerate(hyps):
            d = edit_distance(r, h)
            pair[(i, j)] = d
            cost[i, j] = d["err"]
        for j in range(N, size):  # dummy hypothesis speaker -> reference fully deleted
            cost[i, j] = len(r)
    for i in range(K, size):  # dummy reference speaker -> hypothesis fully inserted
        for j, (_, h) in enumerate(hyps):
            cost[i, j] = len(h)
    assignment: dict[str, str | None] = {k: None for k, _ in refs}
    unmatched_hyp: list[str] = [k for k, _ in hyps]
    total = empty_counts()
    if size:
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows.tolist(), cols.tolist()):
            if i < K and j < N:
                d = pair[(i, j)]
                assignment[refs[i][0]] = hyps[j][0]
                unmatched_hyp.remove(hyps[j][0])
            elif i < K:
                d = _counts(0, 0, len(refs[i][1]), len(refs[i][1]), 0)
            elif j < N:
                d = _counts(0, len(hyps[j][1]), 0, 0, len(hyps[j][1]))
            else:
                continue
            total = add_counts(total, d)
    assert total["ref_len"] == ref_len and total["hyp_len"] == hyp_len
    total.update({"assignment": assignment, "unmatched_hyp": unmatched_hyp, "n_ref_spk": K, "n_hyp_spk": N})
    return total


# ----------------------------------------------------------------------------------------- saCER
def sacer(ref_by_spk: Mapping[str, Sequence[str]], hyp_by_spk: Mapping[str, Sequence[str]]) -> dict:
    """Speaker-attributed CER aligned by speaker **name** (no permutation; registration modes).

    Adds ``unmatched_hyp`` (hypothesis speakers absent from the reference, all tokens inserted),
    ``missed_ref`` (reference speakers without hypothesis text, all tokens deleted).
    """
    total = empty_counts()
    for spk, r in ref_by_spk.items():
        total = add_counts(total, edit_distance(r, hyp_by_spk.get(spk, [])))
    unmatched = [spk for spk in hyp_by_spk if spk not in ref_by_spk]
    for spk in unmatched:
        h = list(hyp_by_spk[spk])
        total = add_counts(total, _counts(0, len(h), 0, 0, len(h)))
    total.update({"unmatched_hyp": unmatched,
                  "missed_ref": [s for s, r in ref_by_spk.items() if len(r) and not hyp_by_spk.get(s)],
                  "n_ref_spk": len(ref_by_spk), "n_hyp_spk": len(hyp_by_spk)})
    return total


# ----------------------------------------------------------------------------------------- deltas
def _delta(a: Mapping[str, int], b: Mapping[str, int]) -> float | None:
    ra, rb = rate(a), rate(b)
    if ra is None or rb is None:
        return None
    return ra - rb


def delta_cp(cp_counts: Mapping[str, int], cer_counts: Mapping[str, int]) -> float | None:
    """Δcp = cpCER − CER (percentage points)."""
    return _delta(cp_counts, cer_counts)


def delta_sa(sa_counts: Mapping[str, int], cer_counts: Mapping[str, int]) -> float | None:
    """Δsa = saCER − CER (percentage points)."""
    return _delta(sa_counts, cer_counts)


# ----------------------------------------------------------------------------------------- items -> tokens
def _sorted_items(items: Iterable[Mapping]) -> list[Mapping]:
    return sorted(items, key=lambda it: (float(it["start"]), float(it.get("end", it["start"]))))


def tokens_in_order(items: Iterable[Mapping], text_key: str = "text") -> list[str]:
    """Tokens of every item in ``start`` order (speakers ignored)."""
    out: list[str] = []
    for it in _sorted_items(items):
        out.extend(tokenize(it.get(text_key) or ""))
    return out


def tokens_by_speaker(items: Iterable[Mapping], text_key: str = "text") -> dict[str, list[str]]:
    """``{speaker: tokens in start order}``; speakers whose items carry no tokens are dropped."""
    out: dict[str, list[str]] = {}
    for it in _sorted_items(items):
        toks = tokenize(it.get(text_key) or "")
        if toks:
            out.setdefault(str(it["speaker"]), []).extend(toks)
    return out


def score_items(ref_items: Iterable[Mapping], hyp_items: Iterable[Mapping], hyp_text_key: str = "text",
                with_sa: bool = False) -> dict:
    """CER / cpCER (/ saCER) counts + rates + deltas for one file from FORMATS §1 reference rows and §2
    hypothesis items (``segments`` with ``text`` or ``words`` with ``word``)."""
    ref_items = list(ref_items)
    hyp_items = list(hyp_items)
    ref_seq = tokens_in_order(ref_items, "text")
    hyp_seq = tokens_in_order(hyp_items, hyp_text_key)
    ref_spk = tokens_by_speaker(ref_items, "text")
    hyp_spk = tokens_by_speaker(hyp_items, hyp_text_key)
    c = cer(ref_seq, hyp_seq)
    cp = cpcer(ref_spk, hyp_spk)
    out = {"cer": rate(c), "cpcer": rate(cp), "delta_cp": delta_cp(cp, c),
           "counts": {"cer": c, "cpcer": {k: v for k, v in cp.items() if k not in ("assignment", "unmatched_hyp")}},
           "n_ref_tokens": len(ref_seq), "n_hyp_tokens": len(hyp_seq),
           "ref_speakers": sorted(ref_spk), "hyp_speakers": sorted(hyp_spk),
           "cp_assignment": cp["assignment"], "cp_unmatched_hyp": cp["unmatched_hyp"]}
    if with_sa:
        sa = sacer(ref_spk, hyp_spk)
        out["sacer"] = rate(sa)
        out["delta_sa"] = delta_sa(sa, c)
        out["counts"]["sacer"] = {k: v for k, v in sa.items() if k not in ("unmatched_hyp", "missed_ref")}
        out["sa_unmatched_hyp"] = sa["unmatched_hyp"]
        out["sa_missed_ref"] = sa["missed_ref"]
    else:
        out["sacer"] = None
        out["delta_sa"] = None
    return out
