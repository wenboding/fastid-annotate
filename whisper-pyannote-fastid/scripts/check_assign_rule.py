"""C1d check: `--assign post-filter|eligible-first` through `wpf.cli run --reuse` (CPU; voiceprints must be cached).

    PYTHONPATH=release/whisper-pyannote-fastid PYTHONIOENCODING=utf-8 \\
        pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/check_assign_rule.py [--skip-run] [--no-d3-case]

1. `outputs/smoke_ours/no-regist` (R8001_M8004) -> match-regist n0 and over-regist n10 with both rules into
   `outputs/smoke_ours/c1d/<mode>-<rule>/`; `post-filter` must reproduce the C1c reuse outputs
   (`outputs/smoke_ours/<mode>-regist-reuse/`) exactly apart from the volatile fields (timing, enrollment wall
   time, meta.json); `eligible-first` must give identical results for this file (every genuine pair is far
   above the operating point) and differ only in the recorded rule / config_hash.
2. (optional) the real D3 §9 case: R8008_M8013, alimeeting_eval headset, over-regist n_over 5, from the newest
   D1 `*_p10_ours-wordassign_alimeeting-eval_no-regist/sdr` folder that has its centroids -> both rules into
   `outputs/smoke_ours/c1d/R8008_M8013-<rule>/`; eligible-first must keep SPEAKER_03 -> SPK8049 (0.642).
Writes `outputs/smoke_ours/c1d/summary.json`; exit 1 if a check fails.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wpf.env import config_hash, find_work_dir  # noqa: E402
from wpf.eval.schema import validate_sdr_file  # noqa: E402

OUT = REPO / "outputs" / "smoke_ours"
C1D = OUT / "c1d"
FULL_URI = "R8001_M8004"
D3_URI = "R8008_M8013"
RULES = ("post-filter", "eligible-first")
RUNS = (("match-regist", 0), ("over-regist", 10))
VOLATILE = ("timing", ("meta", "enrollment"), ("meta", "reused"))


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def stable(d: dict) -> dict:
    """sdr dict without the fields that legitimately differ between two runs of the same cell."""
    d = copy.deepcopy(d)
    d.pop("timing", None)
    d.get("meta", {}).pop("enrollment", None)
    d.get("meta", {}).pop("reused", None)
    return d


def run_cli(args: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, "-m", "wpf.cli", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-run", action="store_true")
    ap.add_argument("--no-d3-case", action="store_true")
    a = ap.parse_args()
    work = find_work_dir()
    if work is None:
        print("pyannote_work not found", file=sys.stderr)
        return 2
    reg = work / "data" / "_p10" / "registration" / "alimeeting_eval_headset.jsonl"
    wav_dir = work / "data" / "alimeeting" / "wav" / "eval"
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    common = ["--data-root", str(work / "data"), "--registration", str(reg), "--device", "cpu"]
    C1D.mkdir(parents=True, exist_ok=True)
    full_lst = OUT / "full.lst"
    full_lst.write_text(f"{FULL_URI}\t{wav_dir / (FULL_URI + '.wav')}\n", encoding="utf-8")

    # the D3 §9 source: newest D1 alimeeting-eval no-regist folder with the npz for R8008_M8013
    d3_src = None
    for exp in sorted((work / "experiments").glob("*_p10_ours-wordassign_alimeeting-eval_no-regist"), reverse=True):
        if (exp / "sdr" / f"{D3_URI}.centroids.npz").is_file() and (exp / "sdr" / f"{D3_URI}.sdr.json").is_file():
            d3_src = exp / "sdr"
            break
    d3_lst = C1D / "R8008.lst"
    d3_lst.write_text(f"{D3_URI}\t{wav_dir / (D3_URI + '.wav')}\n", encoding="utf-8")

    if not a.skip_run:
        for mode, n_over in RUNS:
            for rule in RULES:
                run_cli(["run", "--list", str(full_lst), "--out", str(C1D / f"{mode}-{rule}"), "--mode", mode, "--n-over", str(n_over),
                         "--reuse", str(OUT / "no-regist"), "--assign", rule, *common], env)
        if d3_src is not None and not a.no_d3_case:
            for rule in RULES:
                run_cli(["run", "--list", str(d3_lst), "--out", str(C1D / f"{D3_URI}-{rule}"), "--mode", "over-regist", "--n-over", "5",
                         "--reuse", str(d3_src), "--assign", rule, *common], env)

    summary: dict = {"checks": {}, "c1c_equivalence": {}, "rule_difference": {}, "d3_case": None}
    ok = True
    for mode, _ in RUNS:
        ref = load(OUT / f"{mode}-reuse" / f"{FULL_URI}.sdr.json")           # C1c reuse smoke (<mode>-reuse/)
        pf = load(C1D / f"{mode}-post-filter" / f"{FULL_URI}.sdr.json")
        ef = load(C1D / f"{mode}-eligible-first" / f"{FULL_URI}.sdr.json")
        for rule in RULES:
            errs = validate_sdr_file(C1D / f"{mode}-{rule}" / f"{FULL_URI}.sdr.json")
            summary["checks"][f"schema:{mode}-{rule}"] = errs or "OK"
            ok &= not errs
        eq = {
            "stable_fields_identical": stable(pf) == stable(ref),
            "config_hash": (pf["meta"]["config_hash"], ref["meta"]["config_hash"]),
            "rttm_md5_equal": md5(C1D / f"{mode}-post-filter" / f"{FULL_URI}.rttm") == md5(OUT / f"{mode}-reuse" / f"{FULL_URI}.rttm"),
            "npz_equal": md5(C1D / f"{mode}-post-filter" / f"{FULL_URI}.centroids.npz") == md5(OUT / f"{mode}-reuse" / f"{FULL_URI}.centroids.npz"),
            "identification_equal": pf["identification"] == ref["identification"],
            "details_equal": pf["meta"]["identification_details"] == ref["meta"]["identification_details"],
            "raw_scores_equal": pf["meta"]["raw_scores"] == ref["meta"]["raw_scores"],
            "segments_words_equal": pf["segments"] == ref["segments"] and pf["words"] == ref["words"],
        }
        eq["ok"] = all(v for k, v in eq.items() if k != "config_hash") and eq["config_hash"][0] == eq["config_hash"][1]
        summary["c1c_equivalence"][mode] = eq
        ok &= eq["ok"]
        # eligible-first on R8001_M8004: same results, rule recorded + hashed
        ef_cfg = copy.deepcopy(ef["meta"]["config"])
        ef_cfg["identification"].pop("assign_rule", None)
        diff = {
            "identification_equal": ef["identification"] == pf["identification"],
            "details_equal": ef["meta"]["identification_details"] == pf["meta"]["identification_details"],
            "raw_scores_equal": ef["meta"]["raw_scores"] == pf["meta"]["raw_scores"],
            "segments_words_equal": ef["segments"] == pf["segments"] and ef["words"] == pf["words"],
            "rttm_md5_equal": md5(C1D / f"{mode}-eligible-first" / f"{FULL_URI}.rttm") == md5(C1D / f"{mode}-post-filter" / f"{FULL_URI}.rttm"),
            "rule_recorded": ef["meta"]["config"]["identification"].get("assign_rule") == "eligible-first"
                             and ef["meta"]["identification_policy"].get("assign_rule") == "eligible-first",
            "default_not_recorded_in_sdr": "assign_rule" not in pf["meta"]["config"]["identification"]
                                           and "assign_rule" not in pf["meta"]["identification_policy"],
            "config_hash": (pf["meta"]["config_hash"], ef["meta"]["config_hash"]),
            "hash_differs_only_by_rule": ef["meta"]["config_hash"] != pf["meta"]["config_hash"] and config_hash(ef_cfg) == pf["meta"]["config_hash"],
        }
        diff["ok"] = all(v for k, v in diff.items() if k != "config_hash")
        summary["rule_difference"][mode] = diff
        ok &= diff["ok"]

    if d3_src is not None and not a.no_d3_case and (C1D / f"{D3_URI}-post-filter" / f"{D3_URI}.sdr.json").is_file():
        pf = load(C1D / f"{D3_URI}-post-filter" / f"{D3_URI}.sdr.json")
        ef = load(C1D / f"{D3_URI}-eligible-first" / f"{D3_URI}.sdr.json")
        det = lambda d: {x["speaker"]: {k: x.get(k) for k in ("name", "candidate", "raw_score", "reason", "best_candidate", "best_raw_score")}  # noqa: E731
                         for x in d["meta"]["identification_details"]}
        case = {"source": str(d3_src), "post_filter": det(pf), "eligible_first": det(ef),
                "identification_post_filter": pf["identification"], "identification_eligible_first": ef["identification"],
                "config_hash": (pf["meta"]["config_hash"], ef["meta"]["config_hash"]),
                "rttm_md5_equal": md5(C1D / f"{D3_URI}-post-filter" / f"{D3_URI}.rttm") == md5(C1D / f"{D3_URI}-eligible-first" / f"{D3_URI}.rttm")}
        pf03, ef03 = det(pf).get("SPEAKER_03", {}), det(ef).get("SPEAKER_03", {})
        case["expected_rerouting_in_post_filter"] = pf["identification"].get("SPEAKER_02") == "SPK8049" and pf03.get("name") is None
        case["eligible_first_keeps_0642"] = ef["identification"].get("SPEAKER_03") == "SPK8049" and abs((ef03.get("raw_score") or 0) - 0.642) < 5e-3
        case["ok"] = case["expected_rerouting_in_post_filter"] and case["eligible_first_keeps_0642"] and case["rttm_md5_equal"]
        for rule in RULES:
            errs = validate_sdr_file(C1D / f"{D3_URI}-{rule}" / f"{D3_URI}.sdr.json")
            summary["checks"][f"schema:{D3_URI}-{rule}"] = errs or "OK"
            ok &= not errs
        summary["d3_case"] = case
        ok &= case["ok"]
    elif d3_src is None:
        summary["d3_case"] = "no D1 alimeeting-eval no-regist folder with R8008_M8013 centroids found"

    summary["all_ok"] = ok
    (C1D / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print("ALL OK" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
