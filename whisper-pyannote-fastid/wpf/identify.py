"""Registration-mode post-filter (FORMATS.md §5 "Registration-mode thresholding"); pure python.

The fork's ``Identify`` pipeline (run in ``wpf.diarize``) does closed-set Hungarian matching
(``matching_threshold=0``). This module then

* rejects every assigned (speaker, voiceprint) pair whose **raw cosine** is below the frozen
  operating point ``thresholds_v1.json -> cells["e20:t5"]["threshold_raw"]`` (= 0.6228, far1 primary
  cell; the key used is recorded as ``threshold_key``);
* reports ``confidence = round(100 * sigmoid(a * cos + b))`` with ``calib_v1.json -> global_coef``;
* builds ``identification = {SPEAKER_XX: name | None}`` and relabels segments / words.

The frozen numbers are also embedded (``EMBEDDED``) so the release runs without the harness; when the
JSON files are given they are read and cross-checked against the embedded values.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from wpf.env import sha256_file

DEFAULT_CELL = "e20:t5"
THRESHOLDS_FILE = "thresholds_v1.json"
CALIB_FILE = "calib_v1.json"

#: Frozen operating point (pyannote_work/eval/calib/{thresholds_v1,calib_v1}.json, 2026-09-01).
EMBEDDED: dict[str, Any] = {
    "threshold_raw": 0.6227890253067018,
    "threshold_key": "cells.e20:t5.threshold_raw",
    "operating_point": "far1_watchlist (watchlist_far 0.01, method watchlist_empirical_max)",
    "a": 18.01958258137531,
    "b": -6.151699939815057,
    "model_tag": "6f10ff60898a",  # sha256(embedding/pytorch_model.bin)[:12]
}

IDENTIFY_POLICY: dict[str, Any] = {
    "matching": "fork Identify: closed-set Hungarian on raw cosine (exclusive_matching=True, matching_threshold=0)",
    "reject": "assigned pair rejected when raw cosine < threshold_raw (far1 primary cell e20:t5)",
    "confidence": "round(100 * sigmoid(a * cos + b)) with calib_v1 global_coef (half-up rounding, clipped to [0, 100])",
    "unmatched": "rejected / unassigned diarized speakers keep SPEAKER_XX (never collapsed)",
}


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def confidence_from_cosine(cos: float, a: float, b: float) -> int:
    """``round(100 * sigmoid(a * cos + b))`` (half-up), clipped to ``[0, 100]``."""
    value = 100.0 * sigmoid(a * float(cos) + b)
    return int(min(100, max(0, math.floor(value + 0.5))))


@dataclass
class OperatingPoint:
    threshold_raw: float
    a: float
    b: float
    threshold_key: str = EMBEDDED["threshold_key"]
    model_tag: Optional[str] = EMBEDDED["model_tag"]
    source: dict[str, Any] = field(default_factory=dict)

    def accept(self, raw_score: float) -> bool:
        return float(raw_score) >= self.threshold_raw

    def confidence(self, raw_score: float) -> int:
        return confidence_from_cosine(raw_score, self.a, self.b)

    def describe(self) -> dict[str, Any]:
        return {"threshold_raw": self.threshold_raw, "threshold_key": self.threshold_key,
                "calibration": {"a": self.a, "b": self.b, "form": "llr = a * cos + b; confidence = round(100 * sigmoid(llr))"},
                "model_tag": self.model_tag, "source": dict(self.source), "policy": IDENTIFY_POLICY}


def _read_json(path: Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def load_operating_point(
    thresholds_path: str | Path | None = None,
    calib_path: str | Path | None = None,
    cell: str = DEFAULT_CELL,
    strict: bool = True,
) -> OperatingPoint:
    """Read the frozen operating point from the calibration JSON files (embedded fallback when both are None).

    ``thresholds_path`` -> ``cells[cell]["threshold_raw"]`` (key recorded); ``calib_path`` ->
    ``global_coef.a/b``. With ``strict`` the values read must equal the embedded constants (guards against
    a silently regenerated calibration); the files' sha256 go into ``source``.
    """
    source: dict[str, Any] = {"thresholds_file": None, "calib_file": None, "cell": cell}
    thr, key = EMBEDDED["threshold_raw"], EMBEDDED["threshold_key"]
    a, b = EMBEDDED["a"], EMBEDDED["b"]
    tag = EMBEDDED["model_tag"]
    if thresholds_path is not None:
        tp = Path(thresholds_path)
        t = _read_json(tp)
        cells = t.get("cells") or {}
        if cell not in cells or "threshold_raw" not in cells[cell]:
            raise KeyError(f"{tp}: no cells[{cell!r}].threshold_raw")
        thr = float(cells[cell]["threshold_raw"])
        key = f"cells.{cell}.threshold_raw"
        tag = t.get("model_tag", tag)
        source["thresholds_file"] = {"path": str(tp), "sha256": sha256_file(tp), "version": t.get("version"),
                                     "operating_point": (t.get("operating_point") or {}).get("name"),
                                     "method": cells[cell].get("method"),
                                     "achieved_watchlist_far": cells[cell].get("achieved_watchlist_far"),
                                     "frr_at_threshold": cells[cell].get("frr_at_threshold")}
        if strict and abs(thr - EMBEDDED["threshold_raw"]) > 1e-9:
            raise ValueError(f"{tp}: {key} = {thr} differs from the frozen value {EMBEDDED['threshold_raw']}")
    if calib_path is not None:
        cp = Path(calib_path)
        c = _read_json(cp)
        coef = c.get("global_coef") or {}
        if "a" not in coef or "b" not in coef:
            raise KeyError(f"{cp}: no global_coef.a/b")
        a, b = float(coef["a"]), float(coef["b"])
        source["calib_file"] = {"path": str(cp), "sha256": sha256_file(cp), "version": c.get("version"),
                                "variant": c.get("variant"), "provenance": c.get("provenance")}
        if strict and (abs(a - EMBEDDED["a"]) > 1e-9 or abs(b - EMBEDDED["b"]) > 1e-9):
            raise ValueError(f"{cp}: global_coef ({a}, {b}) differs from the frozen values")
        if tag and c.get("model_tag") and c.get("model_tag") != tag:
            raise ValueError(f"model_tag mismatch between thresholds ({tag}) and calibration ({c.get('model_tag')})")
    source["embedded_only"] = thresholds_path is None and calib_path is None
    return OperatingPoint(threshold_raw=thr, a=a, b=b, threshold_key=key, model_tag=tag, source=source)


#: ``--assign`` rules. ``post-filter`` (default) is the FORMATS §5 rule: the fork's closed-set Hungarian over every
#: (speaker, voiceprint) pair, then assigned pairs below the operating point are rejected. ``eligible-first``
#: removes the sub-threshold pairs BEFORE the one-to-one assignment (an extra can no longer act as an assignment
#: sink that re-routes a genuine >= threshold pair; D3 prep report §9).
ASSIGN_RULES = ("post-filter", "eligible-first")
DEFAULT_ASSIGN_RULE = "post-filter"
ASSIGN_RULE_DETAIL: dict[str, str] = {
    "post-filter": "closed-set Hungarian over all (speaker, voiceprint) pairs (fork Identify, matching_threshold=0), "
                   "then assigned pairs with raw cosine < threshold_raw are rejected",
    "eligible-first": "pairs with raw cosine < threshold_raw are excluded BEFORE the one-to-one assignment; "
                      "maximum-cardinality, maximum-weight (raw cosine) assignment over the eligible pairs; "
                      "unmatched speakers keep SPEAKER_XX (reason not_assigned / below_threshold / no_embedding)",
}


def identification_config(op: OperatingPoint, assign_rule: str = DEFAULT_ASSIGN_RULE) -> dict[str, Any]:
    """The identification part of the config that is hashed into ``meta.config_hash`` (direct and reuse runs).

    The default rule adds no key, so default runs keep their config hash (the D1/D3 grids run cells as fresh
    subprocesses); a non-default ``assign_rule`` is recorded and therefore hashed.
    """
    if assign_rule not in ASSIGN_RULES:
        raise ValueError(f"assign_rule must be one of {ASSIGN_RULES}, got {assign_rule!r}")
    cfg = {"threshold_raw": op.threshold_raw, "threshold_key": op.threshold_key, "a": op.a, "b": op.b,
           "matching": "exclusive_matching=True matching_threshold=0.0"}
    if assign_rule != DEFAULT_ASSIGN_RULE:
        cfg["assign_rule"] = assign_rule
    return cfg


def policy_meta(op: OperatingPoint, assign_rule: str = DEFAULT_ASSIGN_RULE) -> dict[str, Any]:
    """``meta.identification_policy``: ``op.describe()`` plus the rule when it is not the default (bytes unchanged otherwise)."""
    meta = op.describe()
    if assign_rule != DEFAULT_ASSIGN_RULE:
        meta["assign_rule"] = assign_rule
        meta["assign_rule_detail"] = ASSIGN_RULE_DETAIL[assign_rule]
    return meta


def eligible_first_matches(raw_scores: Any, eligible: Any, threshold: float) -> dict[int, int]:
    """One-to-one assignment restricted to pairs with ``raw >= threshold`` on eligible rows -> ``{row: col}``.

    Forbidden pairs get a penalty of -1e6 (scores are cosines in [-1, 1], at most 50 voiceprints), so the
    assignment maximises the number of eligible pairs first and their summed cosine second; a forbidden pair
    can only appear in the solver output when nothing else is left and is dropped.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    R = np.asarray(raw_scores, dtype=np.float64)
    if R.ndim != 2:
        raise ValueError(f"raw_scores must be (K, N), got shape {R.shape}")
    K, N = R.shape
    if K == 0 or N == 0:
        return {}
    elig = np.asarray(eligible, dtype=bool).reshape(K)
    allowed = np.isfinite(R) & (R >= float(threshold)) & elig[:, None]
    if not allowed.any():
        return {}
    rows = np.flatnonzero(allowed.any(axis=1))
    cols = np.flatnonzero(allowed.any(axis=0))
    sub = np.where(allowed[np.ix_(rows, cols)], R[np.ix_(rows, cols)], -1e6)
    r, c = linear_sum_assignment(sub, maximize=True)
    return {int(rows[i]): int(cols[j]) for i, j in zip(r, c) if allowed[rows[i], cols[j]]}


def rematch_eligible_first(entries: Iterable[dict[str, Any]], raw_scores: Any, roster_labels: Sequence[str],
                           threshold: float) -> list[dict[str, Any]]:
    """Rebuild the fork-style per-speaker entries under the ``eligible-first`` rule.

    ``entries`` are the fork's ``IdentifyOutput.voiceprints`` entries (closed-set result; only their
    ``diarization_speaker`` order and ``reason == "no_embedding"`` eligibility are used), ``raw_scores`` the (K, N)
    cosine matrix in the same row order, columns in ``roster_labels`` order. Unmatched speakers carry
    ``best_candidate`` / ``best_raw_score`` so the rejected alternative stays auditable.
    """
    import numpy as np

    entries = list(entries)
    labels = [str(x) for x in roster_labels]
    K, N = len(entries), len(labels)
    speaker_labels = [str(e["diarization_speaker"]) for e in entries]
    eligible = np.array([e.get("reason") != "no_embedding" for e in entries], dtype=bool)
    R = np.asarray(raw_scores, dtype=np.float64).reshape(K, N) if K and N else np.zeros((K, N))
    matches = eligible_first_matches(R, eligible, threshold) if K and N else {}
    out: list[dict[str, Any]] = []
    for k, spk in enumerate(speaker_labels):
        n = matches.get(k)
        if n is not None:
            raw = float(R[k, n])
            out.append({"diarization_speaker": spk, "speaker": labels[n], "match": labels[n],
                        "confidence": int(round(100.0 * (raw + 1.0) / 2.0)), "raw_score": raw, "reason": None})
            continue
        entry: dict[str, Any] = {"diarization_speaker": spk, "speaker": spk, "match": None, "confidence": None, "raw_score": None}
        if not eligible[k]:
            entry["reason"] = "no_embedding"
        elif N == 0:
            entry["reason"] = "not_assigned"
        else:
            row = R[k]
            finite = np.isfinite(row)
            if finite.any():
                best = int(np.flatnonzero(finite)[np.argmax(row[finite])])
                entry["best_candidate"] = labels[best]
                entry["best_raw_score"] = float(row[best])
                entry["reason"] = "below_threshold" if row[best] < threshold else "not_assigned"
            else:
                entry["reason"] = "below_threshold"
        out.append(entry)
    return out


def apply_operating_point(
    entries: Iterable[dict[str, Any]],
    op: OperatingPoint,
) -> tuple[dict[str, Optional[str]], list[dict[str, Any]]]:
    """Post-filter the fork's ``IdentifyOutput.voiceprints`` entries.

    Each entry: ``{"diarization_speaker", "match", "raw_score", "reason", ...}``. Returns
    ``(identification, details)`` where ``identification`` maps every diarized speaker to the accepted
    registered name or ``None`` and ``details`` keeps the candidate, raw score, calibrated confidence and the
    decision reason (``accepted`` / ``below_threshold`` / the fork's reason when nothing was assigned).
    """
    identification: dict[str, Optional[str]] = {}
    details: list[dict[str, Any]] = []
    for e in entries:
        spk = str(e["diarization_speaker"])
        cand = e.get("match")
        raw = e.get("raw_score")
        raw_f = None if raw is None else float(raw)
        if cand is not None and raw_f is not None and op.accept(raw_f):
            name, reason = str(cand), "accepted"
        elif cand is not None and raw_f is not None:
            name, reason = None, "below_threshold"
        else:
            name, reason = None, str(e.get("reason") or "not_assigned")
        identification[spk] = name
        detail: dict[str, Any] = {
            "speaker": spk, "name": name, "candidate": cand, "raw_score": raw_f,
            "confidence": None if raw_f is None else op.confidence(raw_f),
            "accepted": name is not None, "reason": reason,
        }
        if cand is None and e.get("best_candidate") is not None:  # eligible-first: the rejected alternative
            best_raw = float(e["best_raw_score"])
            detail.update({"best_candidate": str(e["best_candidate"]), "best_raw_score": best_raw,
                           "best_confidence": op.confidence(best_raw)})
        details.append(detail)
    return identification, details


def relabel(items: Iterable[dict[str, Any]], identification: dict[str, Optional[str]], key: str = "speaker") -> list[dict[str, Any]]:
    """Copy ``items`` replacing ``item[key]`` by the registered name when ``identification`` maps it."""
    out = []
    for it in items:
        n = dict(it)
        name = identification.get(n.get(key))
        if name is not None:
            n[key] = name
        out.append(n)
    return out
