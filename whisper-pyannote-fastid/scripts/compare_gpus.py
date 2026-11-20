"""Cross-GPU comparison of the paper's speed protocol (E10, 2026-11-05): RTX 5090 (Windows) vs RTX PRO 6000 (Linux).

Both sides are the PUBLIC 6-file speed tier (AMI test x3, VoxConverse dev x3, 2.52 h):
* RTX 5090: the ``<folder>_public`` records derived by ``public_tier_records.py`` from the original runs (C7 / R1 / R3 / R4,
  the R4 long file from the public-only re-run);
* RTX PRO 6000: the runs of ``_bench6000/queue.sh`` (same drivers with ``--exclude-corpus private``; R3 / R4 compared with
  that machine's own C7 / R1 / R3).

Writes ``<out>/gpu_comparison.json`` and ``<out>/gpu_comparison.md``: seconds per audio hour (median, CI95), the ratio
6000 / 5090, the within-GPU speed-ups the paper quotes (fork vs stock, ours vs whisperX + pyannote 3.1, best patched
whisperX vs ours, ...), peak memory, and whether the outputs are byte-identical across the two GPUs (RTTM / words md5 of
the first measured pass, per file). Nothing is re-measured here.

    python scripts/compare_gpus.py --a-label "RTX 5090" --b-label "RTX PRO 6000" \
        --a-c7 <dir> --a-r1 <dir> --a-r3 <dir> --a-r4 <dir> --b-c7 <dir> --b-r1 <dir> --b-r3 <dir> --b-r4 <dir> --out <dir>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

EXP = Path(__file__).resolve().parents[3] / "pyannote_work" / "experiments"
DEFAULT_A = {"c7": "20261001-0949_p10_speed_protocol_public", "r1": "20261021-0033_p10_upstream_pr_comparison_public",
             "r3": "20261023-1249_p10_whisperx_with_prs_public", "r4": "20261027-0054_p10_last_5090_timings_public"}
DEFAULT_B = {"c7": "20261113-pro6000_p10_speed_protocol", "r1": "20261113-pro6000_p10_upstream_pr_comparison",
             "r3": "20261113-pro6000_p10_whisperx_with_prs", "r4": "20261113-pro6000_p10_last_timings"}


def load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


class Side:
    def __init__(self, label: str, dirs: dict[str, Path]):
        self.label = label
        self.dirs = dirs
        self.c7 = load(dirs["c7"] / "speed.json")
        self.r1 = load(dirs["r1"] / "results.json")
        self.r3 = load(dirs["r3"] / "results.json")
        self.r4 = load(dirs["r4"] / "results.json")
        env = self.c7.get("environment") or {}
        self.gpu = (env.get("gpu") or {}).get("nvidia_smi")
        self.platform = (env.get("host") or {}).get("platform")
        self.files = [f["uri"] for f in self.c7["files"]]
        self.hours = sum(f["audio_s"] for f in self.c7["files"]) / 3600.0

    # ---- speed rows: (median, [lo, hi], torch peak MB, nvidia-smi delta MB)
    def c7_row(self, section: str, key: str) -> Optional[dict[str, Any]]:
        v = (self.c7["summary"].get(section) or {}).get(key) or {}
        if v.get("total_s_per_h_median") is None:
            return None
        return {"sph": v["total_s_per_h_median"], "ci": v.get("total_s_per_h_ci95"),
                "torch_mb": v.get("torch_peak_vram_mb") or v.get("torch_peak_vram_mb_diar"),
                "smi_mb": v.get("nvidia_smi_peak_delta_mb") or v.get("nvidia_smi_peak_delta_mb_diar"),
                "stages": v.get("stages_s_per_h_median")}

    def r1_row(self, vid: str) -> Optional[dict[str, Any]]:
        v = (self.r1["analysis"]["variants"].get(vid) or {})
        if v.get("total_s_per_h_median") is None:
            return None
        return {"sph": v["total_s_per_h_median"], "ci": v.get("total_s_per_h_ci95"), "torch_mb": v.get("torch_peak_vram_mb"),
                "smi_mb": v.get("nvidia_smi_peak_delta_mb"), "file_path": (v.get("file_path_pass") or {}).get("total_s_per_h"),
                "emb": ((v.get("instrumented_pass") or {}).get("stages_s_per_h") or {}).get("emb_s")}

    def r3_row(self, bid: str) -> Optional[dict[str, Any]]:
        v = (self.r3["analysis"]["blocks"].get(bid) or {})
        if v.get("total_s_per_h_median") is None:
            return None
        return {"sph": v["total_s_per_h_median"], "ci": v.get("total_s_per_h_ci95"), "torch_mb": v.get("torch_peak_vram_mb"),
                "smi_mb": v.get("nvidia_smi_peak_delta_mb"), "stages": v.get("stages_s_per_h_median"), "extras": v.get("extras")}

    def r4_row(self, kind: str, key: Optional[str] = None) -> Optional[dict[str, Any]]:
        a = self.r4.get("analysis") or {}
        if kind == "seqasr":
            v = a.get("seqasr") or {}
        elif kind == "cascade":
            v = (a.get("cascades") or {}).get(key) or {}
        elif kind == "sanity":
            v = (a.get("sanity") or {}).get(key) or {}
        elif kind == "longfile":
            v = (a.get("longfile") or {}).get(key) or {}
            if v.get("s_per_h_median") is None:
                return None
            return {"sph": v["s_per_h_median"], "ci": v.get("s_per_h_min_max"), "torch_mb": v.get("torch_peak_vram_mb"),
                    "smi_mb": v.get("nvidia_smi_peak_delta_mb"), "file_path": (v.get("file_path") or {}).get("s_per_h"),
                    "identical_to_stock": v.get("rttm_identical_to_stock"), "rttm_md5": v.get("rttm_md5")}
        else:
            raise ValueError(kind)
        if v.get("total_s_per_h_median") is None:
            return None
        return {"sph": v["total_s_per_h_median"], "ci": v.get("total_s_per_h_ci95"),
                "torch_mb": v.get("torch_peak_vram_mb") or v.get("torch_peak_vram_mb_diar"),
                "smi_mb": v.get("nvidia_smi_peak_delta_mb") or v.get("nvidia_smi_peak_delta_mb_diar")}

    # ---- first-pass output fingerprints per file
    def md5s(self, rec: str, key: str, fields: tuple[str, ...]) -> dict[str, dict[str, Any]]:
        try:
            if rec == "c7":
                raw = self.c7["blocks"][key]["raw"]
            elif rec == "r1":
                raw = self.r1["variants"][key]["raw"]
            elif rec == "r3":
                raw = self.r3["blocks"][key]["raw"]
            else:
                raw = self.r4["blocks"][key]["raw"]
            return {e["uri"]: {f: e.get(f) for f in fields} for e in raw["passes"][0]["files"]}
        except (KeyError, IndexError, TypeError):
            return {}


def ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return (a / b) if (a and b) else None


def fmt(x: Optional[float], nd: int = 2) -> str:
    return "--" if x is None else f"{x:.{nd}f}"


def ci(c: Optional[list]) -> str:
    return "--" if not c else f"[{c[0]:.2f}, {c[1]:.2f}]"


def gb(mb: Optional[float]) -> str:
    return "--" if mb is None else f"{mb / 1000:.1f}"


ROWS = [  # (group, label, getter(side) -> row)
    ("End to end (C7)", "ours: faster-whisper batched + fork + word assignment", lambda s: s.c7_row("e2e", "ours-wordassign")),
    ("End to end (C7)", "ours, built-in VAD filter (ablation)", lambda s: s.c7_row("e2e", "ours-wordassign-vadfilter")),
    ("End to end (C7)", "whisperX 3.8.6 + pyannote 3.1 (production)", lambda s: s.c7_row("e2e", "whisperx-pyannote31")),
    ("End to end (C7)", "whisperX 3.8.6 + community-1", lambda s: s.c7_row("e2e", "whisperx-community1")),
    ("End to end (C7)", "fork + Paraformer cascade", lambda s: s.c7_row("cascades", "ours-segasr-para")),
    ("End to end (C7)", "DiariZen + Paraformer cascade", lambda s: s.c7_row("cascades", "diarizen-large-para")),
    ("Diarization only (C7)", "community-1 fork, fast path", lambda s: s.c7_row("diarization_only", "diar-fork-fast")),
    ("Diarization only (C7)", "community-1 stock 4.0.7", lambda s: s.c7_row("diarization_only", "diar-community1-stock")),
    ("Diarization only (C7)", "pyannote 3.1", lambda s: s.c7_row("diarization_only", "diar-pyannote31")),
    ("Diarization only (C7)", "DiariZen-large v2", lambda s: s.c7_row("diarization_only", "diar-diarizen-v2")),
    ("Upstream PRs (R1)", "stock 4.0.7", lambda s: s.r1_row("stock-4.0.7")),
    ("Upstream PRs (R1)", "+ PR #2048", lambda s: s.r1_row("pr2048")),
    ("Upstream PRs (R1)", "+ PR #1996, fp32", lambda s: s.r1_row("pr1996-fp32")),
    ("Upstream PRs (R1)", "+ PR #1996, fp16 (NaN output, not a result)", lambda s: s.r1_row("pr1996-fp16")),
    ("Upstream PRs (R1)", "fork, seg batch 128 (released)", lambda s: s.r1_row("fork-fast-seg128")),
    ("Upstream PRs (R1)", "fork, seg batch 32", lambda s: s.r1_row("fork-fast-seg32")),
    ("whisperX + PRs (R3)", "whisperX + pyannote 3.1, stock", lambda s: s.r3_row("whisperx-pyannote31-base407")),
    ("whisperX + PRs (R3)", "whisperX + pyannote 3.1 + PR #2048", lambda s: s.r3_row("whisperx-pyannote31-pr2048")),
    ("whisperX + PRs (R3)", "whisperX + pyannote 3.1 + PR #1996", lambda s: s.r3_row("whisperx-pyannote31-pr1996")),
    ("whisperX + PRs (R3)", "whisperX + community-1 + PR #1996", lambda s: s.r3_row("whisperx-community1-pr1996")),
    ("whisperX + PRs (R3)", "ours (same run)", lambda s: s.r3_row("ours-wordassign")),
    ("R4", "faster-whisper sequential (beam 5)", lambda s: s.r4_row("seqasr")),
    ("R4", "fork + per-span Whisper cascade", lambda s: s.r4_row("cascade", "ours-segasr-whisper")),
    ("R4", "DiariZen + per-span Whisper cascade", lambda s: s.r4_row("cascade", "diarizen-large-whisper")),
    ("R4 long file (2.52 h)", "stock 4.0.7", lambda s: s.r4_row("longfile", "longfile-stock-4.0.7")),
    ("R4 long file (2.52 h)", "+ PR #2048", lambda s: s.r4_row("longfile", "longfile-pr2048")),
    ("R4 long file (2.52 h)", "+ PR #1996, fp32", lambda s: s.r4_row("longfile", "longfile-pr1996-fp32")),
    ("R4 long file (2.52 h)", "fork (released fast path)", lambda s: s.r4_row("longfile", "longfile-fork-fast-seg128")),
]


def speedups(s: Side) -> dict[str, Optional[float]]:
    g = lambda f: (f(s) or {}).get("sph")  # noqa: E731
    r1 = lambda v: (s.r1_row(v) or {})  # noqa: E731
    r3c = (s.r3.get("analysis") or {}).get("comparison") or {}
    return {
        "fork vs stock, in memory (R1)": ratio(r1("stock-4.0.7").get("sph"), r1("fork-fast-seg128").get("sph")),
        "fork vs stock, file path (R1)": ratio(r1("stock-4.0.7").get("file_path"), r1("fork-fast-seg128").get("file_path")),
        "PR #2048 vs stock (R1)": ratio(r1("stock-4.0.7").get("sph"), r1("pr2048").get("sph")),
        "PR #1996 fp32 vs stock (R1)": ratio(r1("stock-4.0.7").get("sph"), r1("pr1996-fp32").get("sph")),
        "ours vs whisperX + pyannote 3.1 (C7)": ratio(g(ROWS[2][2]), g(ROWS[0][2])),
        "best patched whisperX vs ours (R3)": r3c.get("ratio_best_patched_over_ours"),
        "fork + Paraformer vs production (C7)": ratio(g(ROWS[2][2]), g(ROWS[4][2])),
        "fork vs stock on the long file (R4)": ratio((s.r4_row("longfile", "longfile-stock-4.0.7") or {}).get("sph"),
                                                     (s.r4_row("longfile", "longfile-fork-fast-seg128") or {}).get("sph")),
    }


IDENTITY = [  # (label, record, block/variant, fields)
    ("fork diarization RTTM (C7 diar-fork-fast)", "c7", "diar-fork-fast", ("rttm_md5",)),
    ("stock community-1 RTTM (C7)", "c7", "diar-community1-stock", ("rttm_md5",)),
    ("pyannote 3.1 RTTM (C7)", "c7", "diar-pyannote31", ("rttm_md5",)),
    ("DiariZen RTTM (C7)", "c7", "diar-diarizen-v2", ("rttm_md5",)),
    ("ours words + segments (C7)", "c7", "ours-wordassign", ("rttm_md5", "words_md5", "segments_md5")),
    ("whisperX + pyannote 3.1 words (C7)", "c7", "whisperx-pyannote31", ("rttm_md5", "words_md5", "segments_md5")),
    ("R1 stock RTTM", "r1", "stock-4.0.7", ("rttm_md5",)),
    ("R1 PR #2048 RTTM", "r1", "pr2048", ("rttm_md5",)),
    ("R1 PR #1996 fp32 RTTM", "r1", "pr1996-fp32", ("rttm_md5",)),
    ("R1 fork RTTM", "r1", "fork-fast-seg128", ("rttm_md5",)),
]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a-label", default="RTX 5090")
    ap.add_argument("--b-label", default="RTX PRO 6000")
    for side, d in (("a", DEFAULT_A), ("b", DEFAULT_B)):
        for k, v in d.items():
            ap.add_argument(f"--{side}-{k}", default=str(EXP / v))
    ap.add_argument("--out", default=str(EXP / "20261113-pro6000_gpu_comparison"))
    a = ap.parse_args(argv)
    A = Side(a.a_label, {k: Path(getattr(a, f"a_{k}")) for k in DEFAULT_A})
    B = Side(a.b_label, {k: Path(getattr(a, f"b_{k}")) for k in DEFAULT_B})
    if A.files != B.files:
        raise SystemExit(f"tier files differ: {A.files} vs {B.files}")
    rows = []
    for group, label, get in ROWS:
        ra, rb = get(A), get(B)
        rows.append({"group": group, "label": label, "a": ra, "b": rb,
                     "ratio_b_over_a": ratio((rb or {}).get("sph"), (ra or {}).get("sph"))})
    sa, sb = speedups(A), speedups(B)
    ident = []
    for label, rec, key, fields in IDENTITY:
        ma, mb = A.md5s(rec, key, fields), B.md5s(rec, key, fields)
        common = sorted(set(ma) & set(mb))
        same = [u for u in common if ma[u] == mb[u]]
        ident.append({"label": label, "n": len(common), "identical": len(same), "differ": [u for u in common if u not in same]})
    lf_a = (A.r4_row("longfile", "longfile-fork-fast-seg128") or {}).get("rttm_md5")
    lf_b = (B.r4_row("longfile", "longfile-fork-fast-seg128") or {}).get("rttm_md5")
    out = {"a": {"label": A.label, "gpu": A.gpu, "platform": A.platform, "dirs": {k: str(v) for k, v in A.dirs.items()}},
           "b": {"label": B.label, "gpu": B.gpu, "platform": B.platform, "dirs": {k: str(v) for k, v in B.dirs.items()}},
           "tier": {"files": A.files, "hours": A.hours}, "rows": rows, "speedups": {"a": sa, "b": sb}, "identity": ident,
           "longfile_fork_rttm_identical_across_gpus": (lf_a == lf_b) if (lf_a and lf_b) else None}
    od = Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "gpu_comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L = [f"# Speed protocol on two GPUs: {A.label} vs {B.label}", "",
         f"Public speed tier: {len(A.files)} files, {A.hours:.2f} h ({', '.join(A.files)}). Warm, in memory, CUDA-synchronised, "
         "median of 5 passes (long file: 3), bootstrap CI95; seconds of compute per audio hour.", "",
         f"* {A.label}: {A.gpu} on {A.platform}", f"* {B.label}: {B.gpu} on {B.platform}", "",
         f"| group | system | {A.label} s/h | CI95 | {B.label} s/h | CI95 | {B.label} / {A.label} | torch GB A / B |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ra, rb = r["a"] or {}, r["b"] or {}
        L.append(f"| {r['group']} | {r['label']} | {fmt(ra.get('sph'))} | {ci(ra.get('ci'))} | {fmt(rb.get('sph'))} | {ci(rb.get('ci'))} | "
                 f"{fmt(r['ratio_b_over_a'])} | {gb(ra.get('torch_mb'))} / {gb(rb.get('torch_mb'))} |")
    L += ["", "File-path input (one pass): " + "; ".join(
        f"{lab} {fmt((A.r1_row(v) or {}).get('file_path'), 1)} / {fmt((B.r1_row(v) or {}).get('file_path'), 1)}"
        for lab, v in (("stock", "stock-4.0.7"), ("#2048", "pr2048"), ("#1996", "pr1996-fp32"), ("fork", "fork-fast-seg128")))
          + f" s/h ({A.label} / {B.label}).", "",
          f"| speed-up (higher = better) | {A.label} | {B.label} |", "|---|---|---|"]
    for k in sa:
        L.append(f"| {k} | {fmt(sa[k])}x | {fmt(sb[k])}x |")
    # stage breakdowns: the two machines differ in GPU, CPU, OS and driver, so GPU-bound and CPU-bound stages are shown apart
    stage_rows = []
    for lab, sec, key in (("ours (C7)", "e2e", "ours-wordassign"), ("whisperX + pyannote 3.1 (C7)", "e2e", "whisperx-pyannote31")):
        ra, rb = A.c7_row(sec, key) or {}, B.c7_row(sec, key) or {}
        ea = (A.c7["summary"][sec].get(key) or {}).get("extras") or {}
        eb = (B.c7["summary"][sec].get(key) or {}).get("extras") or {}
        for st in sorted(set((ra.get("stages") or {}) | (rb.get("stages") or {}))):
            va, vb = (ra.get("stages") or {}).get(st), (rb.get("stages") or {}).get(st)
            if (va or 0) > 0.01 or (vb or 0) > 0.01:
                stage_rows.append((lab, st, va, vb))
        for ex in ("chunking_s_per_h_median", "align_s_per_h_median"):
            if ea.get(ex) is not None or eb.get(ex) is not None:
                stage_rows.append((lab, ex.replace("_per_h_median", " (part of the above)"), ea.get(ex), eb.get(ex)))
    for lab, vid in (("stock 4.0.7 (R1, instrumented pass)", "stock-4.0.7"), ("fork (R1, instrumented pass)", "fork-fast-seg128")):
        sa_ = ((A.r1["analysis"]["variants"].get(vid) or {}).get("instrumented_pass") or {}).get("stages_s_per_h") or {}
        sb_ = ((B.r1["analysis"]["variants"].get(vid) or {}).get("instrumented_pass") or {}).get("stages_s_per_h") or {}
        for st in ("seg_s", "count_s", "emb_s", "clu_s", "tail_s"):
            if sa_.get(st) is not None or sb_.get(st) is not None:
                stage_rows.append((lab, st, sa_.get(st), sb_.get(st)))
    out["stages"] = [{"system": s, "stage": st, "a": va, "b": vb} for s, st, va, vb in stage_rows]
    (od / "gpu_comparison.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    L += ["", f"| stage (s per audio hour) | system | {A.label} | {B.label} | {B.label} / {A.label} |", "|---|---|---|---|---|"]
    for s_, st, va, vb in stage_rows:
        L.append(f"| {st} | {s_} | {fmt(va)} | {fmt(vb)} | {fmt(ratio(vb, va))} |")
    L += ["", "| output identity across the two GPUs (first measured pass) | files identical |", "|---|---|"]
    for i in ident:
        L.append(f"| {i['label']} | {i['identical']} / {i['n']}" + (f" (differ: {', '.join(i['differ'])})" if i["differ"] else "") + " |")
    L.append(f"| fork RTTM on the long file | {out['longfile_fork_rttm_identical_across_gpus']} |")
    (od / "gpu_comparison.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
