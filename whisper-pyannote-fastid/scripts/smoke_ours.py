"""Smoke + cross-checks for ``ours-wordassign`` (tasks C1 / C1c). GPU; run from ``Sound_Process/``::

    PYTHONPATH=release/whisper-pyannote-fastid PYTHONIOENCODING=utf-8 \\
        pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/smoke_ours.py \\
        [--skip-run] [--skip-regist] [--reuse]

Runs (sequentially, each in its own process):
  1. no-regist on R8001_M8004_crop3min (180 s) and the full R8001_M8004 (1574 s)  -> outputs/smoke_ours/no-regist/
  2. match-regist (n_over 0) on the full R8001_M8004                               -> outputs/smoke_ours/match-regist/
  3. over-regist (n_over 10) on the full R8001_M8004                               -> outputs/smoke_ours/over-regist/
  4. (--reuse) the same two registration runs via ``--reuse outputs/smoke_ours/no-regist`` (CPU only when the
     voiceprints are cached)                                                      -> outputs/smoke_ours/{match,over}-regist-reuse/
then checks: every sdr.json validates; the no-regist full RTTM is byte-identical to the stock harness RTTM
(``experiments/20260830-1706_p1_baseline_alimeeting``); the crop RTTM equals the harness fast/postmerge smoke
RTTMs; the RTTM is identical across modes; identification results (raw scores) are summarised; with ``--reuse``
the reused outputs must equal the direct registration runs (identification, per-speaker names + raw scores,
raw-score matrix, segments, words, RTTM md5, config_hash). Writes ``outputs/smoke_ours/smoke_summary.json``.
``--skip-run`` skips every GPU run, ``--skip-regist`` only the direct registration runs (2 and 3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from wpf.env import find_work_dir  # noqa: E402
from wpf.eval.schema import validate_sdr_file  # noqa: E402

OUT = REPO / "outputs" / "smoke_ours"
FULL_URI, CROP_URI = "R8001_M8004", "R8001_M8004_crop3min"
REAL_SPEAKERS = {"SPK8013", "SPK8014", "SPK8015", "SPK8016"}
REGIST_RUNS = (("match-regist", 0), ("over-regist", 10))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def run_cli(args: list[str], env: dict[str, str]) -> None:
    cmd = [sys.executable, "-m", "wpf.cli", *args]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_reuse(direct: Path, reused: Path, source: Path) -> dict:
    """Equivalence of a reused registration run with the direct one (same roster)."""
    d, r = load(direct), load(reused)
    s = load(source)
    dd = {x["speaker"]: x for x in d["meta"]["identification_details"]}
    rd = {x["speaker"]: x for x in r["meta"]["identification_details"]}
    raw_diff = max((abs((dd[k]["raw_score"] or 0) - (rd[k]["raw_score"] or 0)) for k in dd), default=0.0)
    names_equal = {k: (v["name"], v["candidate"], v["confidence"], v["reason"]) for k, v in dd.items()} == \
                  {k: (v["name"], v["candidate"], v["confidence"], v["reason"]) for k, v in rd.items()}
    checks = {
        "identification_equal": d["identification"] == r["identification"],
        "voiceprints_names_equal": names_equal,
        "raw_scores_exact": all(dd[k]["raw_score"] == rd[k]["raw_score"] for k in dd),
        "raw_scores_max_abs_diff": raw_diff,
        "raw_score_matrix_equal": d["meta"]["raw_scores"] == r["meta"]["raw_scores"],
        "segments_equal": d["segments"] == r["segments"],
        "words_equal": d["words"] == r["words"],
        "rttm_md5_equal": md5(direct.parent / d["diarization_rttm"]) == md5(reused.parent / r["diarization_rttm"]),
        "config_hash_equal": d["meta"]["config_hash"] == r["meta"]["config_hash"],
        "system_mode_equal": (d["system"], d["mode"]) == (r["system"], r["mode"]),
        "timing_copied_from_source": all(r["timing"][k] == s["timing"][k] for k in ("load_s", "asr_s", "diar_s", "assign_s", "peak_vram_mb", "warm")),
        "reused_flag": bool(r["meta"].get("reused", {}).get("reused")),
        "ident_s_reused": r["timing"]["ident_s"],
        "ident_s_direct": d["timing"]["ident_s"],
    }
    checks["ok"] = all(v for k, v in checks.items() if k not in ("raw_scores_max_abs_diff", "ident_s_reused", "ident_s_direct"))
    return checks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-run", action="store_true", help="only run the cross-checks on existing outputs")
    ap.add_argument("--skip-regist", action="store_true", help="skip the direct registration runs (keep existing outputs)")
    ap.add_argument("--reuse", action="store_true", help="also run the registration modes via --reuse and check equivalence")
    a = ap.parse_args()
    work = find_work_dir()
    if work is None:
        print("pyannote_work not found", file=sys.stderr)
        return 2
    wav_dir = work / "data" / "alimeeting" / "wav" / "eval"
    reg = work / "data" / "_p10" / "registration" / "alimeeting_eval_headset.jsonl"
    OUT.mkdir(parents=True, exist_ok=True)
    both = OUT / "both.lst"
    both.write_text(f"{CROP_URI}\t{wav_dir / (CROP_URI + '.wav')}\n{FULL_URI}\t{wav_dir / (FULL_URI + '.wav')}\n", encoding="utf-8")
    full = OUT / "full.lst"
    full.write_text(f"{FULL_URI}\t{wav_dir / (FULL_URI + '.wav')}\n", encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["PYTHONIOENCODING"] = "utf-8"
    common = ["--data-root", str(work / "data"), "--model-config",
              str(work / "models" / "speaker-diarization-community-1" / "config.yaml")]
    if not a.skip_run:
        run_cli(["run", "--list", str(both), "--out", str(OUT / "no-regist"), *common], env)
        if not a.skip_regist:
            for mode, n_over in REGIST_RUNS:
                run_cli(["run", "--list", str(full), "--out", str(OUT / mode), "--mode", mode,
                         "--registration", str(reg), "--n-over", str(n_over), *common], env)
    if a.reuse:
        for mode, n_over in REGIST_RUNS:
            run_cli(["run", "--list", str(full), "--out", str(OUT / f"{mode}-reuse"), "--mode", mode, "--registration", str(reg),
                     "--n-over", str(n_over), "--reuse", str(OUT / "no-regist"), *common], env)

    summary: dict = {"checks": {}, "files": {}, "identification": {}, "reuse": {}}
    ok = True

    # --- schema + per-file summary ------------------------------------------------------
    for sdr in sorted(OUT.rglob("*.sdr.json")):
        errs = validate_sdr_file(sdr)
        summary["checks"][f"schema:{sdr.parent.name}/{sdr.name}"] = errs or "OK"
        ok &= not errs
        d = load(sdr)
        st = d["meta"]["stats"]
        npz = sdr.parent / f"{d['uri']}.centroids.npz"
        # runs made before C1c (no `centroids` key in their meta.json file entries) have no npz: informational only
        run_meta = sdr.parent / "meta.json"
        writes_npz = False
        if run_meta.is_file():
            writes_npz = any("centroids" in f for f in load(run_meta).get("files", []))
        summary["files"][f"{sdr.parent.name}/{d['uri']}"] = {
            "system": d["system"], "audio_s": d["audio_s"], "n_speakers": st["n_diar_speakers"], "n_turns": st["n_segments"],
            "n_words": st["n_words"], "n_diar_turns": st.get("n_diar_turns"), "assign_counts": st.get("assign_counts"),
            "centroids_npz": npz.is_file(),
            "timing": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d["timing"].items()},
            "first_turns": [(s["speaker"], round(s["start"], 2), round(s["end"], 2), s["text"][:24]) for s in d["segments"][:3]],
            "identification": d["identification"], "reused": bool(d["meta"].get("reused", {}).get("reused")),
        }
        if writes_npz:
            summary["checks"][f"centroids_npz:{sdr.parent.name}/{d['uri']}"] = npz.is_file()
            ok &= npz.is_file()
        else:
            summary["checks"][f"centroids_npz:{sdr.parent.name}/{d['uri']}"] = "n/a (pre-C1c run)" if not npz.is_file() else True
        if d["identification"] is not None:
            summary["identification"][sdr.parent.name] = {
                "details": d["meta"]["identification_details"], "roster": d["meta"]["roster"],
                "raw_scores": d["meta"].get("raw_scores"),
                "enrollment": {k: v for k, v in (d["meta"].get("enrollment") or {}).items() if k != "speakers"},
            }

    # --- RTTM cross-checks ----------------------------------------------------------
    ours_full = OUT / "no-regist" / f"{FULL_URI}.rttm"
    stock = work / "experiments" / "20260830-1706_p1_baseline_alimeeting" / "rttm" / "alimeeting" / f"{FULL_URI}.rttm"
    if ours_full.is_file() and stock.is_file():
        same = md5(ours_full) == md5(stock)
        summary["checks"]["rttm_full_vs_stock_harness"] = {"ours": md5(ours_full), "stock": md5(stock), "path": str(stock), "identical": same}
        ok &= same
    ours_crop = OUT / "no-regist" / f"{CROP_URI}.rttm"
    refs = {}
    for pat in ("*fast*", "*postmerge*"):
        for exp in sorted((work / "experiments").glob(pat)):
            p = exp / "rttm" / "alimeeting" / f"{CROP_URI}.rttm"
            if p.is_file():
                refs[exp.name] = md5(p)
    if ours_crop.is_file():
        m = md5(ours_crop)
        summary["checks"]["rttm_crop_vs_harness_smokes"] = {"ours": m, "harness": refs, "identical": all(v == m for v in refs.values()) and bool(refs)}
        ok &= bool(refs) and all(v == m for v in refs.values())
    modes = {}
    for mode in ("no-regist", "match-regist", "over-regist", "match-regist-reuse", "over-regist-reuse"):
        p = OUT / mode / f"{FULL_URI}.rttm"
        if p.is_file():
            modes[mode] = md5(p)
    if len(modes) >= 3:
        same = len(set(modes.values())) == 1
        summary["checks"]["rttm_identical_across_modes"] = {**modes, "identical": same}
        ok &= same

    # --- identification expectations ------------------------------------------------
    for mode in ("match-regist", "over-regist", "match-regist-reuse", "over-regist-reuse"):
        ident = summary["files"].get(f"{mode}/{FULL_URI}", {}).get("identification")
        if ident is None:
            continue
        names = {v for v in ident.values() if v is not None}
        good = names == REAL_SPEAKERS
        summary["checks"][f"{mode}_identifies_4_real_speakers"] = {"identified": sorted(names), "expected": sorted(REAL_SPEAKERS), "ok": good}
        ok &= good
        if mode.startswith("over-regist"):
            extras_used = names - REAL_SPEAKERS
            summary["checks"][f"{mode}_no_extra_steals"] = {"extras_assigned": sorted(extras_used), "ok": not extras_used}
            ok &= not extras_used

    # --- reuse equivalence ------------------------------------------------------------
    for mode, _ in REGIST_RUNS:
        direct, reused = OUT / mode / f"{FULL_URI}.sdr.json", OUT / f"{mode}-reuse" / f"{FULL_URI}.sdr.json"
        if direct.is_file() and reused.is_file():
            res = compare_reuse(direct, reused, OUT / "no-regist" / f"{FULL_URI}.sdr.json")
            summary["reuse"][mode] = res
            summary["checks"][f"reuse_equivalent:{mode}"] = res["ok"]
            ok &= res["ok"]

    summary["all_ok"] = ok
    (OUT / "smoke_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "identification"}, ensure_ascii=False, indent=1))
    print("ALL OK" if ok else "CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
