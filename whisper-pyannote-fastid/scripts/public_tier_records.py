"""Derive PUBLIC-ONLY versions of the speed records (E9, 2026-10-28): the private recording is dropped from the tier.

The speed tier of C7 / R1 / R3 / R4 had 7 files: 3 AMI test meetings, 3 VoxConverse dev files and one private Mandarin
recording (``private_rec_r1``, 25.8 min of 2.95 h). The paper reports the 6 public files only. Every record stores per-file,
per-pass measurements (seconds per file, torch peak per file, nvidia-smi samples at 1 Hz with timestamps), and each
file is processed independently, so the public-tier statistics are re-derived from the SAME raw measurements:

* ``files`` / every pass's ``files`` / ``file_path_pass`` / ``instrumented_pass`` / ``smoke_pass`` keep the public
  files only (the smoke lists lose their private files as well);
* pooled s/h, medians, bootstrap CI95 (same scheme and seed), stage breakdowns, per-file medians, torch peaks and the
  RTTM identity / DER analyses are recomputed by the drivers' own ``summarize`` / ``analyze`` functions
  (``speed_protocol``, ``compare_upstream_prs``, ``whisperx_with_prs``, ``last_5090_timings``) -- nothing is re-implemented;
* the nvidia-smi device-memory peak is re-read from the 1 Hz samples restricted to the public part of every pass: the
  private file was the LAST file of every pass, so each pass window is cut at the private file's start, estimated
  proportionally from the per-file seconds (``gpu.derivation``); the padding of ``analyze_gpu`` (1.5 s) is kept at the
  pass start only;
* the long file (R4 block 3) cannot be derived (it was one concatenated 2.95 h wav): it is taken from a separate
  public-only run (``last_5090_timings.py run --exclude-corpus private --only longfile-...``) given with
  ``--longfile-run``; until then the derived R4 record marks the long-file blocks as pending.

What is NOT changed: the warm-up records (the zh warm-up decoded the first 60 s of the excluded file -- procedure, not a
measurement; a full public-only re-run removes it), the cold-start blocks' per-file list (their tier-wide number is
re-derived by subtracting the excluded file's seconds), the raw samples (kept in full), and the original folders.

Output: ``<experiments>/<original folder>_public/`` with ``speed.json`` or ``results.json`` (same schema plus
``derived_from`` / ``excluded_uris`` / ``derivation``), ``files.json``, ``summary.md`` (re-rendered) and ``DERIVATION.md``.

    PYTHONPATH=release/whisper-pyannote-fastid pyannote_work/venv/Scripts/python.exe \
        release/whisper-pyannote-fastid/scripts/public_tier_records.py [--longfile-run DIR] [--exclude-corpus private]
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Callable, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import speed_protocol as sp  # noqa: E402
import compare_upstream_prs as cu  # noqa: E402
import whisperx_with_prs as wx  # noqa: E402
import last_5090_timings as l5  # noqa: E402

WORK = sp.SOUND_PROCESS / "pyannote_work"
EXP = WORK / "experiments"
C7 = "20261001-0949_p10_speed_protocol"
R1 = "20261021-0033_p10_upstream_pr_comparison"
R3 = "20261023-1249_p10_whisperx_with_prs"
R4 = "20261027-0054_p10_last_5090_timings"
SUFFIX = "_public"
PAD_S = 1.5   # analyze_gpu's window padding


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=str), encoding="utf-8", newline="\n")


# ============================================================================================ raw filtering
def _keep_entries(entries: list[dict[str, Any]], keep: set[str]) -> list[dict[str, Any]]:
    return [e for e in entries if e["uri"] in keep]


def filter_pass(p: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    q = dict(p)
    q["files"] = _keep_entries(p["files"], keep)
    return q


def identity(rec: dict[str, Any]) -> None:
    """Recompute identical_across_passes / mismatches (speed_protocol._identity without the timestamp)."""
    by_uri: dict[str, list[dict[str, Any]]] = {}
    for p in rec.get("passes", []):
        for e in p["files"]:
            by_uri.setdefault(e["uri"], []).append({k: e.get(k) for k in sp.IDENTITY_KEYS if k in e})
    mismatches = []
    for u, lst in by_uri.items():
        variants = {json.dumps(x, sort_keys=True) for x in lst}
        if len(variants) > 1:
            mismatches.append({"uri": u, "variants": sorted(variants)})
    rec["identical_across_passes"] = not mismatches
    rec["mismatches"] = mismatches


def filter_raw(raw: dict[str, Any], keep: set[str], keep_smoke: Optional[set[str]] = None) -> dict[str, Any]:
    raw = copy.deepcopy(raw)
    raw["files"] = [f for f in raw["files"] if f["uri"] in keep]
    if raw.get("passes"):
        raw["passes"] = [filter_pass(p, keep) for p in raw["passes"]]
    for key in ("file_path_pass", "instrumented_pass"):
        if raw.get(key) and raw[key].get("files"):
            raw[key] = dict(raw[key], files=_keep_entries(raw[key]["files"], keep))
    if raw.get("smoke_pass") and raw["smoke_pass"].get("files") and keep_smoke is not None:
        raw["smoke_pass"] = dict(raw["smoke_pass"], files=_keep_entries(raw["smoke_pass"]["files"], keep_smoke))
    if raw.get("smoke_files") is not None and keep_smoke is not None:
        raw["smoke_files"] = [f for f in raw["smoke_files"] if f["uri"] in keep_smoke]
    if raw.get("passes"):
        identity(raw)
    return raw


# ============================================================================================ GPU windows
def _window(samples: list[dict[str, Any]], t0: float, t1: float, idle: Optional[float], own: set[int]) -> dict[str, Any]:
    inside = [s for s in samples if t0 <= s["t"] <= t1]
    mems = [s["mem_mb"] for s in inside if s.get("mem_mb") is not None]
    utils = [s["util"] for s in inside if s.get("util") is not None]
    pids: set[int] = set()
    for s in inside:
        pids |= set(s.get("python_pids") or [])
    foreign = sorted(pids - own)
    peak = max(mems) if mems else None
    return {"n_samples": len(inside), "mem_peak_mb": peak,
            "mem_peak_delta_mb": (peak - idle) if (peak is not None and idle is not None) else None,
            "util_mean": round(sum(utils) / len(utils), 1) if utils else None, "util_max": max(utils) if utils else None,
            "python_pids_seen": sorted(pids), "foreign_python_pids": foreign, "quiet": not foreign}


def public_end(p: dict[str, Any], keep: set[str], total_key: str = "total_s") -> tuple[float, bool]:
    """End of the public part of a pass: proportional split of (t_end - t_start) by per-file seconds.
    -> (t_end_public, excluded_files_were_last)."""
    files = p["files"]
    tot_all = sum(float(e.get(total_key) or 0.0) for e in files)
    tot_pub = sum(float(e.get(total_key) or 0.0) for e in files if e["uri"] in keep)
    flags = [e["uri"] in keep for e in files]
    last_ok = flags == sorted(flags, reverse=True)      # every kept file precedes every excluded one
    frac = (tot_pub / tot_all) if tot_all > 0 else 1.0
    return p["t_start"] + (p["t_end"] - p["t_start"]) * frac, last_ok


def public_gpu(res: dict[str, Any], raw_full: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    """Rebuild the gpu dict of a block from the samples restricted to the public part of every pass."""
    g = res.get("gpu") or {}
    samples = g.get("samples") or []
    idle = g.get("idle_mem_mb")
    own = set(g.get("own_pids") or [])
    out: dict[str, Any] = {"idle_mem_mb": idle, "own_pids": sorted(own), "n_samples": len(samples), "block": None, "per_pass": [],
                           "file_path_pass": None, "samples": samples}
    windows: list[tuple[float, float]] = []
    orders_ok = True
    orig_pp = {pp["index"]: pp for pp in g.get("per_pass", [])}
    for p in raw_full.get("passes", []):
        t1, ok = public_end(p, keep)
        orders_ok &= ok
        w = _window(samples, p["t_start"] - PAD_S, t1, idle, own)
        w["quiet"] = orig_pp.get(p["index"], {}).get("quiet", w["quiet"])
        out["per_pass"].append({"index": p["index"], "t_start": p["t_start"], "t_end_public": t1, **w})
        windows.append((p["t_start"] - PAD_S, t1))
    fp = raw_full.get("file_path_pass")
    if fp and fp.get("files") and g.get("file_path_pass"):
        t1, ok = public_end(fp, keep)
        orders_ok &= ok
        w = _window(samples, fp["t_start"] - PAD_S, t1, idle, own)
        w["quiet"] = g["file_path_pass"].get("quiet", w["quiet"])
        out["file_path_pass"] = {"t_start": fp["t_start"], "t_end_public": t1, **w}
        windows.append((fp["t_start"] - PAD_S, t1))
    if windows:
        inside = [s for s in samples if any(t0 <= s["t"] <= t1 for t0, t1 in windows)]
        mems = [s["mem_mb"] for s in inside if s.get("mem_mb") is not None]
        utils = [s["util"] for s in inside if s.get("util") is not None]
        peak = max(mems) if mems else None
        out["block"] = {"n_samples": len(inside), "mem_peak_mb": peak,
                        "mem_peak_delta_mb": (peak - idle) if (peak is not None and idle is not None) else None,
                        "util_mean": round(sum(utils) / len(utils), 1) if utils else None, "util_max": max(utils) if utils else None,
                        "python_pids_seen": sorted({p for s in inside for p in (s.get("python_pids") or [])}),
                        "foreign_python_pids": sorted({p for s in inside for p in (s.get("python_pids") or [])} - own),
                        "quiet": (g.get("block") or {}).get("quiet"),
                        "window": "union of the public parts of the measured passes (+ file-path pass); model load / warm-up excluded"}
    else:
        out["block"] = g.get("block")
    out["all_measured_passes_quiet"] = all(pp["quiet"] for pp in out["per_pass"]) if out["per_pass"] else (out["block"] or {}).get("quiet")
    out["derivation"] = {"method": "samples restricted to [t_start - 1.5 s, t_start + (t_end - t_start) * public_seconds / all_seconds] per pass",
                         "excluded_files_last_in_every_pass": orders_ok,
                         "original_block_peak_mb": (g.get("block") or {}).get("mem_peak_mb"),
                         "original_block_peak_delta_mb": (g.get("block") or {}).get("mem_peak_delta_mb")}
    return out


def derive_block(res: dict[str, Any], keep: set[str], keep_smoke: Optional[set[str]] = None) -> dict[str, Any]:
    """One block / variant: filtered raw + public gpu windows (+ cold-start adjustment)."""
    res = dict(res)
    raw_full = res.get("raw")
    if not raw_full or not isinstance(raw_full.get("files"), list):   # e.g. the static fp16 check: nothing per file
        return res
    raw = filter_raw(raw_full, keep, keep_smoke)
    if raw_full.get("t_all_done") is not None and raw_full.get("files") and not raw_full.get("passes"):
        # cold-start block: per-file list only; the tier-wide wall time loses the excluded files' seconds
        excl_s = sum(float(f.get("total_s") or 0.0) for f in raw_full["files"] if f["uri"] not in keep)
        raw["t_all_done"] = raw_full["t_all_done"] - excl_s
        raw["derivation"] = {"t_all_done": f"original minus the excluded files' total_s ({excl_s:.1f} s)"}
    res["raw"] = raw
    if res.get("gpu"):
        res["gpu"] = public_gpu(res, raw_full, keep)
    return res


# ============================================================================================ records
def provenance(src: Path, excluded: list[dict[str, Any]], note: str) -> dict[str, Any]:
    return {"derived_from": str(src).replace("\\", "/"), "derived_at": now_iso(), "excluded_uris": [f["uri"] for f in excluded],
            "excluded_files": excluded, "derivation": note, "derivation_script": str(Path(__file__).resolve()).replace("\\", "/")}


NOTE = ("public-only tier: the private recording is excluded; every statistic is recomputed by the driver's own analysis "
        "from the per-file, per-pass measurements of the original run (independent per file); nvidia-smi peaks are re-read "
        "from the 1 Hz samples restricted to the public part of every pass; see public_tier_records.py")


def derive_c7(exclude_corpora: set[str], log: Callable[[str], None]) -> Path:
    src, dst = EXP / C7, EXP / (C7 + SUFFIX)
    d = read_json(src / "speed.json")
    excluded = [f for f in d["files"] if f["corpus"] in exclude_corpora]
    keep = {f["uri"] for f in d["files"] if f["corpus"] not in exclude_corpora}
    d["files"] = [f for f in d["files"] if f["uri"] in keep]
    d["environment"]["lists"] = [lst for lst in d["environment"].get("lists", []) if lst.get("corpus") not in exclude_corpora]
    d["protocol"]["tier_note"] = f"{len(d['files'])} public files, {sum(f['audio_s'] for f in d['files']) / 3600:.3f} h (derived; see derivation)"
    d["blocks"] = {bid: derive_block(res, keep) for bid, res in d["blocks"].items()}
    if isinstance(d.get("spans"), dict):
        for bid, sp_rec in d["spans"].items():
            if isinstance(sp_rec, dict) and "per_file" in sp_rec and isinstance(sp_rec["per_file"], dict):
                sp_rec["per_file"] = {u: v for u, v in sp_rec["per_file"].items() if u in keep}
    d["summary"] = sp.summarize(d)
    d.update(provenance(src / "speed.json", excluded, NOTE))
    d["exp_id"] = dst.name
    dst.mkdir(parents=True, exist_ok=True)
    write_json(dst / "speed.json", d)
    write_json(dst / "files.json", d["files"])
    (dst / "summary.md").write_text(sp.render_summary(d), encoding="utf-8", newline="\n")
    log(f"C7 -> {dst} ({len(d['files'])} files, {sum(f['audio_s'] for f in d['files']) / 3600:.3f} h)")
    return dst


def derive_r1(exclude_corpora: set[str], log: Callable[[str], None], folder: str = R1) -> Path:
    src, dst = EXP / folder, EXP / (folder + SUFFIX)
    d = read_json(src / "results.json")
    excluded = [f for f in d["files"] if f["corpus"] in exclude_corpora] + [f for f in d.get("smoke_files", []) if f["corpus"] in exclude_corpora]
    keep = {f["uri"] for f in d["files"] if f["corpus"] not in exclude_corpora}
    keep_smoke = {f["uri"] for f in d.get("smoke_files", []) if f["corpus"] not in exclude_corpora}
    d["files"] = [f for f in d["files"] if f["uri"] in keep]
    d["smoke_files"] = [f for f in d.get("smoke_files", []) if f["uri"] in keep_smoke]
    d["environment"]["lists"] = [lst for lst in d["environment"].get("lists", []) if lst.get("corpus") not in exclude_corpora]
    d["variants"] = {vid: derive_block(res, keep, keep_smoke) for vid, res in d["variants"].items()}
    d["analysis"] = cu.analyze(d, src, log)        # RTTMs are read from the ORIGINAL folder (public files unchanged)
    d["analysis"]["notes"].append("public-only derivation: " + NOTE)
    d.update(provenance(src / "results.json", excluded, NOTE))
    d["exp_id"] = dst.name
    dst.mkdir(parents=True, exist_ok=True)
    write_json(dst / "results.json", d)
    write_json(dst / "files.json", d["files"])
    (dst / "summary.md").write_text(cu.render_summary(d), encoding="utf-8", newline="\n")
    log(f"R1 -> {dst} ({len(d['files'])} tier files, {len(d['smoke_files'])} smoke files)")
    return dst


def derive_r3(exclude_corpora: set[str], c7_public: Path, log: Callable[[str], None]) -> Path:
    src, dst = EXP / R3, EXP / (R3 + SUFFIX)
    d = read_json(src / "results.json")
    excluded = [f for f in d["files"] if f["corpus"] in exclude_corpora]
    keep = {f["uri"] for f in d["files"] if f["corpus"] not in exclude_corpora}
    d["files"] = [f for f in d["files"] if f["uri"] in keep]
    d["environment"]["lists"] = [lst for lst in d["environment"].get("lists", []) if lst.get("corpus") not in exclude_corpora]
    d["blocks"] = {bid: derive_block(res, keep) for bid, res in d["blocks"].items()}
    wx.C7_DIR = c7_public                              # compare with the public C7 record; R1 stock RTTMs stay the original files
    d["analysis"] = wx.analyze(d, src, log)
    d["analysis"]["notes"].append("public-only derivation: " + NOTE)
    d.update(provenance(src / "results.json", excluded, NOTE))
    d["exp_id"] = dst.name
    dst.mkdir(parents=True, exist_ok=True)
    write_json(dst / "results.json", d)
    write_json(dst / "files.json", d["files"])
    (dst / "summary.md").write_text(wx.render_summary(d), encoding="utf-8", newline="\n")
    log(f"R3 -> {dst} ({len(d['files'])} files)")
    return dst


LONG_BLOCKS = ("longfile-build", "longfile-stock-4.0.7", "longfile-pr2048", "longfile-pr1996-fp32", "longfile-fork-fast-seg128")


def derive_r4(exclude_corpora: set[str], c7_public: Path, r1_public: Path, r3_public: Path, longfile_run: Optional[Path],
              log: Callable[[str], None]) -> Path:
    src, dst = EXP / R4, EXP / (R4 + SUFFIX)
    d = read_json(src / "results.json")
    excluded = [f for f in d["files"] if f["corpus"] in exclude_corpora]
    keep = {f["uri"] for f in d["files"] if f["corpus"] not in exclude_corpora}
    d["files"] = [f for f in d["files"] if f["uri"] in keep]
    d["environment"]["lists"] = [lst for lst in d["environment"].get("lists", []) if lst.get("corpus") not in exclude_corpora]
    blocks: dict[str, Any] = {}
    for bid, res in d["blocks"].items():
        if bid in LONG_BLOCKS:
            continue
        blocks[bid] = derive_block(res, keep)
    if isinstance(d.get("spans"), dict):
        for sid, rec in d["spans"].items():
            if isinstance(rec, dict) and isinstance(rec.get("per_file"), dict):
                rec["per_file"] = {u: v for u, v in rec["per_file"].items() if u in keep}
                for k in ("n_spans", "n_merged"):
                    if k in rec and all(isinstance(v, dict) and k in v for v in rec["per_file"].values()):
                        rec[k] = sum(v[k] for v in rec["per_file"].values())
    d["longfile"] = None
    d["longfile_source"] = None
    if longfile_run is not None and (longfile_run / "results.json").is_file():
        lf = read_json(longfile_run / "results.json")
        for bid in LONG_BLOCKS:
            if bid in lf.get("blocks", {}):
                blocks[bid] = lf["blocks"][bid]
        d["longfile"] = lf.get("longfile")
        d["longfile_source"] = {"exp_dir": str(longfile_run).replace("\\", "/"), "exp_id": lf.get("exp_id"), "files": lf.get("files"),
                                "excluded_uris": (lf.get("protocol") or {}).get("excluded_uris"), "driver_version": (lf.get("environment") or {}).get("driver_version"),
                                "finished": lf.get("finished")}
    else:
        for bid in LONG_BLOCKS:
            blocks[bid] = {"block": bid, "status": "pending_public_run", "kind": l5.BLOCK_BY_ID[bid]["kind"],
                           "note": "the 2.95 h long file of the original run contains the excluded recording; re-run with --exclude-corpus private"}
    d["blocks"] = blocks
    l5.C7_DIR, l5.R1_DIR, l5.R3_DIR = c7_public, r1_public, r3_public
    d["analysis"] = l5.analyze(d, log)
    d["analysis"]["flags"].append("public-only derivation: " + NOTE + ("; long-file blocks from " + str(longfile_run) if longfile_run else
                                                                      "; long-file blocks PENDING a public-only run"))
    d.update(provenance(src / "results.json", excluded, NOTE))
    d["exp_id"] = dst.name
    dst.mkdir(parents=True, exist_ok=True)
    write_json(dst / "results.json", d)
    write_json(dst / "files.json", d["files"])
    (dst / "summary.md").write_text(l5.render_summary(d, None), encoding="utf-8", newline="\n")
    log(f"R4 -> {dst} ({len(d['files'])} files; long file: {'from ' + str(longfile_run) if d['longfile'] else 'pending'})")
    return dst


def headline(c7: Path, r1: Path, r3: Path, r4: Path) -> str:
    L = ["| record | quantity | public tier | original 7-file tier |", "|---|---|---|---|"]
    o7 = read_json(EXP / C7 / "speed.json")["summary"]
    p7 = read_json(c7 / "speed.json")["summary"]
    for bid in ("ours-wordassign", "whisperx-pyannote31", "whisperx-community1", "ours-wordassign-vadfilter"):
        a, b = p7["e2e"].get(bid, {}), o7["e2e"].get(bid, {})
        L.append(f"| C7 | {bid} s/h | {a.get('total_s_per_h_median', float('nan')):.2f} [{a.get('total_s_per_h_ci95', [0, 0])[0]:.1f}, "
                 f"{a.get('total_s_per_h_ci95', [0, 0])[1]:.1f}] | {b.get('total_s_per_h_median', float('nan')):.2f} |")
    for bid in ("diar-fork-fast", "diar-community1-stock", "diar-pyannote31", "diar-diarizen-v2"):
        a, b = p7["diarization_only"].get(bid, {}), o7["diarization_only"].get(bid, {})
        L.append(f"| C7 | {bid} s/h | {a.get('total_s_per_h_median', float('nan')):.2f} | {b.get('total_s_per_h_median', float('nan')):.2f} |")
    for cid in ("ours-segasr-para", "diarizen-large-para"):
        a, b = p7["cascades"].get(cid, {}), o7["cascades"].get(cid, {})
        L.append(f"| C7 | {cid} s/h | {a.get('total_s_per_h_median', float('nan')):.2f} | {b.get('total_s_per_h_median', float('nan')):.2f} |")
    o1 = read_json(EXP / R1 / "results.json")["analysis"]["variants"]
    p1 = read_json(r1 / "results.json")["analysis"]["variants"]
    for vid in ("stock-4.0.7", "pr2048", "pr1996-fp32", "pr1996-fp16", "fork-fast-seg128"):
        a, b = p1.get(vid, {}), o1.get(vid, {})
        L.append(f"| R1 | {vid} s/h (file path) | {a.get('total_s_per_h_median', float('nan')):.2f} ({(a.get('file_path_pass') or {}).get('total_s_per_h', float('nan')):.1f}) "
                 f"| {b.get('total_s_per_h_median', float('nan')):.2f} ({(b.get('file_path_pass') or {}).get('total_s_per_h', float('nan')):.1f}) |")
    o3 = read_json(EXP / R3 / "results.json")["analysis"]
    p3 = read_json(r3 / "results.json")["analysis"]
    for bid in ("whisperx-pyannote31-base407", "whisperx-pyannote31-pr2048", "whisperx-pyannote31-pr1996", "whisperx-community1-pr1996", "ours-wordassign"):
        a, b = p3["blocks"].get(bid, {}), o3["blocks"].get(bid, {})
        L.append(f"| R3 | {bid} s/h | {a.get('total_s_per_h_median', float('nan')):.2f} | {b.get('total_s_per_h_median', float('nan')):.2f} |")
    L.append(f"| R3 | best patched / ours | {p3['comparison'].get('ratio_best_patched_over_ours', float('nan')):.3f} | {o3['comparison'].get('ratio_best_patched_over_ours', float('nan')):.3f} |")
    o4 = read_json(EXP / R4 / "results.json")["analysis"]
    p4 = read_json(r4 / "results.json")["analysis"]
    for key in ("sanity-ours-wordassign", "sanity-diar-fork-fast"):
        a, b = p4["sanity"].get(key, {}), o4["sanity"].get(key, {})
        L.append(f"| R4 | {key} s/h | {a.get('total_s_per_h_median', float('nan')):.2f} | {b.get('total_s_per_h_median', float('nan')):.2f} |")
    a, b = p4.get("seqasr") or {}, o4.get("seqasr") or {}
    L.append(f"| R4 | seqasr-faster-whisper s/h | {a.get('total_s_per_h_median', float('nan')):.1f} | {b.get('total_s_per_h_median', float('nan')):.1f} |")
    for cid in ("ours-segasr-whisper", "diarizen-large-whisper"):
        a, b = (p4.get("cascades") or {}).get(cid) or {}, (o4.get("cascades") or {}).get(cid) or {}
        L.append(f"| R4 | {cid} s/h | {a.get('total_s_per_h_median', float('nan')):.1f} | {b.get('total_s_per_h_median', float('nan')):.1f} |")
    for bid in ("longfile-stock-4.0.7", "longfile-pr2048", "longfile-pr1996-fp32", "longfile-fork-fast-seg128"):
        a, b = (p4.get("longfile") or {}).get(bid) or {}, (o4.get("longfile") or {}).get(bid) or {}
        sa = a.get("s_per_h_median")
        L.append(f"| R4 | {bid} s/h ({(p4.get('longfile_manifest') or {}).get('duration_h', 0):.2f} h) | {sa if sa is None else f'{sa:.1f}'} "
                 f"(= stock: {a.get('rttm_identical_to_stock')}) | {b.get('s_per_h_median', float('nan')):.1f} (2.95 h) |")
    return "\n".join(L)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude-corpus", default="private", help="comma-separated corpora to drop (default: private)")
    ap.add_argument("--longfile-run", default=None, help="experiment folder of the public-only long-file run (last_5090_timings.py --exclude-corpus private)")
    ap.add_argument("--only", default=None, help="comma-separated subset of c7,r1,r3,r4 (default: all; r3 needs c7, r4 needs c7+r1+r3)")
    ap.add_argument("--r1-folder", action="append", default=None,
                    help=f"R1-type folder(s) to derive (default {R1}; the R1 repetition runs can be given here, repeatable)")
    a = ap.parse_args(argv)
    excl = {c.strip() for c in a.exclude_corpus.split(",") if c.strip()}
    only = set(a.only.split(",")) if a.only else {"c7", "r1", "r3", "r4"}
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        lines.append(msg)

    c7 = derive_c7(excl, log) if "c7" in only else EXP / (C7 + SUFFIX)
    r1 = EXP / (R1 + SUFFIX)
    if "r1" in only:
        for folder in (a.r1_folder or [R1]):
            out = derive_r1(excl, log, folder)
            if folder == R1:
                r1 = out
            else:   # a repetition run: its own DERIVATION.md, no headline table
                (out / "DERIVATION.md").write_text(f"# Public-only derivation ({now_iso()})\n\n{NOTE}\n\nExcluded corpora: {sorted(excl)}.\n",
                                                   encoding="utf-8", newline="\n")
    r3 = derive_r3(excl, c7, log) if "r3" in only else EXP / (R3 + SUFFIX)
    r4 = derive_r4(excl, c7, r1, r3, Path(a.longfile_run).resolve() if a.longfile_run else None, log) if "r4" in only else EXP / (R4 + SUFFIX)
    table = headline(c7, r1, r3, r4)
    print(table)
    for dst in (c7, r1, r3, r4):
        (dst / "DERIVATION.md").write_text(
            f"# Public-only derivation ({now_iso()})\n\n{NOTE}\n\nExcluded corpora: {sorted(excl)}. Script: "
            f"`release/whisper-pyannote-fastid/scripts/public_tier_records.py`.\n\n## Headline comparison\n\n{table}\n\n## Log\n\n" + "\n".join(lines) + "\n",
            encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
