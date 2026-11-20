"""Generate the LaTeX tables of paper/main.tex from the experiment records (never typed by hand).

Run (from anywhere; pinned venv, numpy + stdlib only):

    PYTHONIOENCODING=utf-8 pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/paper/make_tables.py

Inputs (all under ``pyannote_work/experiments/`` unless ``--experiments`` is given):

* ``_grid_d1_status.json`` (+ ``_grid_d1_summary.md``)    whole-meeting no-registration grid (D1)
* ``_grid_d2_status.json``                               only its whole-meeting addenda (keys without ``|clips``);
                                                         its v1 clip cells are superseded and never read
* ``_grid_d3_clips2_status.json``                        registration grid (D3), whole meetings + clip protocol v2,
                                                         both assignment rules (whole-meeting cells are identical to
                                                         those of the older ``_grid_d3_status.json``)
* ``20261001-0949_p10_speed_protocol/speed.json``         end-to-end speed protocol (C7)
* ``paired_speed_benchmark.json``                        diarization-only paired benchmark (P8)
* ``20260930-100x_p10_fork_*/metrics.json``              fork (= community-1 stock, RTTM-identical) DER
* ``20260930-09xx/10xx_p10_diarizen-v2_*_diar/metrics.json``  DiariZen-large v2 DER
* ``<whisperx-pyannote31 D1 folder>/der.json``           pyannote 3.1 DER
* ``_grid_d2v2_status.json`` / ``_grid_d2v2_summary.md``  clip grid, protocol v2 (utterance-aligned) -- optional:
                                                         rows read "pending" until present
* ``../data/_p10/clips_v2/<tag>.clips.meta.json``        clip counts / extended clips (caption only; optional)
* ``20261021-0033_p10_upstream_pr_comparison/results.json`` equal-footing comparison with upstream PRs #1996 / #2048 (R1)

Outputs: ``paper/tables/*.tex`` (booktabs) and ``paper/tables/numbers.tex`` (macros for numbers quoted in the text).
Every generic caption names the folders / summary files its numbers come from; the AAAI captions (E8, 2026-10-28) are
short and omit the source lists, since long captions made the floats too tall for their [t] slots (the companion
report docs/REPORT_FULL.md maps every table to its record). Numbers reported by other papers
(SpeakerLM, model cards, DiariZen README) are hard-coded below with their source and are typeset as "reported".

``--style aaai`` (or ``AAAI=1`` in the environment) writes the short paper's tables for the AAAI-27 author kit into
``paper/tables_aaai/`` instead (E6, 2026-10-27): ``bench_pyannote``, ``bench_asr``, ``bench_combined`` (speed) +
``bench_combined_err`` (errors), ``longfile`` and ``numbers.tex`` -- the same numbers from the same records, but 9 pt
(``\small``), no ``\fittable`` / ``\resizebox``, the caption below the tabular, every column kept, and a table that
would be wider than ``\textwidth`` at 9 pt split in two instead of scaled. E7 (2026-10-28, 7-page budget) adds the
AAAI versions of the clip grid (``clips_err``: cpCER / Delta_cp + clip DER), the SpeakerLM like-for-like table
(``speakerlm``, corpora stacked as row groups so that it fits one column) and the whole-meeting registration table
(``registration``, primary rule, 9 columns), and the three R3 patched-whisperX rows in ``bench_combined``. The generic
``tables/`` used by ``main_generic.tex`` and ``main_long.tex`` are unchanged. Every generated file is checked to be
pure ASCII (the AAAI build runs pdflatex without inputenc).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_EXP = HERE.parents[2] / "pyannote_work" / "experiments"

STYLE = "generic"   # set by main(): "generic" (tables/ for main_generic.tex, main_long.tex) or "aaai" (tables_aaai/ for main.tex)
# E9 (2026-10-28): the paper's speed tier is PUBLIC ONLY (the private recording of the original 7-file tier is excluded).
# The speed records are read from the "<folder>_public" derivations written by scripts/public_tier_records.py (same
# schema, statistics recomputed by the drivers' own analysis from the per-file measurements; the long file from a
# public-only re-run). WPF_FULL_TIER=1 reads the original 7-file records instead (companion-report provenance only).
TIER_SUFFIX = "" if os.environ.get("WPF_FULL_TIER") == "1" else "_public"
_TIER_DESC: dict[str, str] = {}


def tier_desc(exp: Path) -> str:
    """'6 files, 2.52\\,h' from the speed record's file list (the paper never hard-codes the tier size)."""
    key = str(exp)
    if key not in _TIER_DESC:
        files = load(exp / C7_FOLDER / "speed.json")["files"]
        _TIER_DESC[key] = f"{len(files)} files, {sum(f['audio_s'] for f in files) / 3600:.2f}" + r"\,h"
    return _TIER_DESC[key]
AAAI_FILES = {"bench_pyannote.tex", "bench_asr.tex", "bench_combined.tex", "bench_combined_err.tex", "longfile.tex", "numbers.tex",
              "clips_err.tex", "speakerlm.tex", "registration.tex", "second_gpu.tex", "bench_combined_short.tex", "short_diar.tex", "short_e2e.tex", "short_asr.tex"}   # the last three: E7 (same names as tables/, AAAI layout)

CORPORA = [("alimeeting-eval", "AliMeeting Eval"), ("alimeeting-test", "AliMeeting Test"), ("aishell4-test", "AISHELL-4 test")]

# ----------------------------------------------------------------------------------------------- reported numbers
# SpeakerLM (Yin et al., arXiv:2508.06372 v3, AAAI 2026), Table 2 (No-Regist, 40-50 s clips, first far-field
# channel, Paraformer-large ASR for every SD+ASR cascade) and Table 3 (registration). Copied verbatim from
# pyannote_work/research/speakerlm_2508.06372v3.txt; never re-measured here (code/weights not released).
SPEAKERLM_T2 = [  # system, (CER, cpCER, dcp) AliMeeting-Eval, (CER, cpCER, dcp) AISHELL4-Eval
    ("3D-Speaker + Paraformer", (21.30, 24.94, 3.64), (23.02, 26.01, 2.99)),
    ("Pyannote 3.1 + Paraformer", (21.30, 24.45, 3.15), (23.02, 28.22, 5.20)),
    ("DiariZen-base + Paraformer", (21.30, 23.97, 2.67), (23.02, 27.27, 4.25)),
    ("DiariZen-large + Paraformer", (21.30, 23.20, 1.90), (23.02, 25.78, 2.76)),
    ("SpeakerLM 7B (7,638.95 h SDR data)", (13.97, 16.05, 2.08), (17.17, 18.37, 1.20)),
]
SPEAKERLM_T3 = {  # Table 3: (CER, saCER, dsa) Match-Regist / Over-Regist (N_ov ~ U[1, 50])
    "alimeeting-eval": {"MR": (13.98, 15.57, 1.59), "OR": (13.96, 15.71, 1.75)},
    "aishell4-test": {"MR": (17.13, 19.73, 2.60), "OR": (17.15, 20.16, 3.01)},
}
# Published diarization numbers (model cards / README), DER collar 0, overlap scored.
CARD_COMMUNITY1 = {"alimeeting-eval": "20.3", "aishell4-test": "11.7"}       # pyannote community-1 model card
DIARIZEN_README = {"alimeeting-test": "10.8"}                                 # DiariZen README, v2 large-s80-md, same split/channel/collar
# (DiariZen README AISHELL-4 10.1 is an 8-channel mixdown, not channel 0 -> not shown as comparable.)


# ----------------------------------------------------------------------------------------------- helpers
def load(p: Path) -> Any:
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def tt(s: str) -> str:
    """Folder / file name in typewriter font with LaTeX escaping and break opportunities."""
    s = s.replace("\\", "/")
    out = s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    out = out.replace("/", r"/\allowbreak{}").replace("-", r"-\allowbreak{}")
    return r"\texttt{" + out + "}"


def f2(x: Optional[float], signed: bool = False, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s


def pending(task: str) -> str:
    return r"\todo{pending: " + task + "}"


def write(out_dir: Path, name: str, body: str) -> None:
    if STYLE == "aaai" and name not in AAAI_FILES:
        return   # the long / generic drafts' tables are not part of the AAAI build
    bad = sorted({c for c in body if ord(c) > 127})
    if bad:   # the AAAI build is pdflatex without inputenc: every generated file must be ASCII LaTeX (macros, not glyphs)
        raise ValueError(f"{name}: non-ASCII characters {['U+%04X' % ord(c) for c in bad]} -- emit LaTeX macros instead")
    header = f"% generated by paper/make_tables.py{' --style aaai' if STYLE == 'aaai' else ''} -- do not edit by hand\n"
    (out_dir / name).write_text(header + body + "\n", encoding="utf-8", newline="\n")
    print(f"  wrote {out_dir.name}/{name}")


def table(caption: str, label: str, colspec: str, head: list[str], rows: list[str], note: str = "",
          size: str = r"\small", star: bool = False, colsep: Optional[str] = None) -> str:
    # \fittable (preamble.tex) shrinks the tabular to \linewidth only when it is wider than the text block;
    # star=True gives a full-width table* for the two-column short paper (paper/main.tex, E5)
    env = "table*" if star else "table"
    if STYLE == "aaai":
        # AAAI-27 kit (E6): tables at most 9 pt (\small in aaai2027.sty), no \resizebox, the caption BELOW the table.
        # The size command is scoped to the tabular so the caption keeps its 10 pt; \setlength{\tabcolsep} is the one
        # \setlength the kit permits; `size` is ignored (never \footnotesize / \scriptsize in a table).
        L = [rf"\begin{{{env}}}[t]", r"\centering",
             r"{\small" + (rf"\setlength{{\tabcolsep}}{{{colsep}}}" if colsep else ""),
             rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
        L += head
        L += [r"\midrule"]
        L += rows
        L += [r"\bottomrule", r"\end{tabular}}"]
        if note:
            L += [rf"\tabnote{{{note}}}"]
        L += [rf"\caption{{{caption}}}", rf"\label{{{label}}}", rf"\end{{{env}}}"]
        return "\n".join(L)
    L = [rf"\begin{{{env}}}[t]", r"\centering", size, rf"\caption{{{caption}}}", rf"\label{{{label}}}",
         r"\fittable{%", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule"]
    L += head
    L += [r"\midrule"]
    L += rows
    L += [r"\bottomrule", r"\end{tabular}}"]
    if note:
        L += [rf"\tabnote{{{note}}}"]
    L += [rf"\end{{{env}}}"]
    return "\n".join(L)


def ds_pooled(metrics: dict) -> dict:
    """pooled block of a harness metrics.json / der.json (single dataset)."""
    pd = metrics["per_dataset"]
    return pd[next(iter(pd))]["pooled"]


def newest(exp: Path, pattern: str) -> Optional[Path]:
    hits = sorted(glob.glob(str(exp / pattern)))
    return Path(hits[-1]) if hits else None


# ----------------------------------------------------------------------------------------------- D1
def d1_records(exp: Path) -> dict[tuple[str, str], dict]:
    """D1 whole-meeting records; whole-meeting addenda queued in the D2 grid (keys without ``|clips``) fill gaps."""
    recs = {}
    for name in ("_grid_d1_status.json", "_grid_d2_status.json"):
        p = exp / name
        if not p.is_file():
            continue
        for key, c in load(p).get("cells", {}).items():
            parts = key.split("|")
            if c.get("state") != "done" or "metrics" not in c or len(parts) != 3 or parts[2] != "no-regist":
                continue
            recs.setdefault((parts[0], parts[1]), {"exp": c.get("exp", ""), **c["metrics"]})
    return recs


D1_ROWS = [  # system id, label, engine, group
    ("ours-wordassign", r"\textbf{ours-wordassign}", "Whisper", "word"),
    ("whisperx-pyannote31", "whisperx-pyannote31 (production replica)", "Whisper", "word"),
    ("whisperx-community1", "whisperx-community1", "Whisper", "word"),
    ("ours-wordassign-vadfilter", "ours-wordassign-vadfilter (ablation)", "Whisper", "word"),
    ("ours-segasr-whisper", r"\textbf{ours-segasr-whisper} (cascade)", "Whisper", "cascade"),
    ("diarizen-large-whisper", "diarizen-large-whisper (cascade)", "Whisper", "cascade"),
    ("ours-segasr-para", r"\textbf{ours-segasr-para} (cascade)", "Paraformer", "cascade"),
    ("diarizen-large-para", "diarizen-large-para (cascade)", "Paraformer", "cascade"),
]


def tab_whole(exp: Path, out: Path, recs: dict) -> dict:
    rows, folders = [], []
    prev_group = None
    for sid, label, engine, group in D1_ROWS:
        if prev_group is not None and engine != prev_group:
            rows.append(r"\midrule")
        prev_group = engine
        cells = []
        for tag, _ in CORPORA:
            r = recs.get((sid, tag))
            if r is None:
                cells.append(r"\multicolumn{3}{c}{" + ("not run" if sid.startswith("diarizen-large-whisper") else pending("D2 addendum")) + "}")
                continue
            folders.append(r["exp"])
            cells.append(f"{f2(r['cer'])} & {f2(r['cpcer'])} & {f2(r['delta_cp'], signed=True)}")
        rows.append(f"{label} & {engine} & " + " & ".join(cells) + r" \\")
    stamps = sorted({f.split("_p10_")[0].split("-")[1] for f in folders})
    cap = (r"Whole meetings, no registration (D1; 20 cells, 0 failures). Pooled CER / \cpcer{} / \Dcp{} in percent; "
           r"words view for word-level systems, segments view for cascades (merge gap 1.0\,s). Source: "
           + tt("pyannote_work/experiments/_grid_d1_status.json") + " (per-file tables in "
           + tt("_grid_d1_summary.md") + r"); folders \texttt{20261001-\{" + ",".join(stamps)
           + r"\}\_p10\_<system>\_<corpus>-<subset>\_no-regist}.")
    head = [r"& & \multicolumn{3}{c}{AliMeeting Eval} & \multicolumn{3}{c}{AliMeeting Test} & \multicolumn{3}{c}{AISHELL-4 test} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
            r"system & ASR & CER & cpCER & \Dcp & CER & cpCER & \Dcp & CER & cpCER & \Dcp \\"]
    note = (r"Rows with the same ASR engine are comparable; across engines only \Dcp{} is. A negative \Dcp{} is "
            r"legitimate: CER concatenates tokens in start order, which interleaves overlapping speakers. "
            r"Reference tokens: 81{,}005 / 209{,}075 / 180{,}659.")
    write(out, "whole_meeting.tex", table(cap, "tab:whole", "l l rrr rrr rrr", head, rows, note, size=r"\footnotesize"))
    return recs


# ----------------------------------------------------------------------------------------------- diarization
FORK_FOLDERS = {"alimeeting-eval": "20260930-1002_p10_fork_alimeeting_eval", "alimeeting-test": "20260930-1004_p10_fork_alimeeting_test",
                "aishell4-test": "20260930-1008_p10_fork_aishell4_test"}  # fork fast path = community-1 stock 4.0.7, RTTM-identical


def tab_diar(exp: Path, out: Path, recs: dict) -> dict:
    fork = FORK_FOLDERS
    dz = {"alimeeting-eval": "20260930-0945_p10_diarizen-v2_alimeeting-eval_diar",
          "alimeeting-test": "20260930-0951_p10_diarizen-v2_alimeeting-test_diar",
          "aishell4-test": "20260930-1002_p10_diarizen-v2_aishell4-test_diar"}
    rows, nums = [], {}
    for tag, name in CORPORA:
        fp = ds_pooled(load(exp / fork[tag] / "metrics.json"))
        dp = ds_pooled(load(exp / dz[tag] / "metrics.json"))
        p31_exp = recs[("whisperx-pyannote31", tag)]["exp"]
        pp = ds_pooled(load(exp / p31_exp / "der.json"))
        pub = []
        if tag in CARD_COMMUNITY1:
            pub.append(f"card {CARD_COMMUNITY1[tag]}")
        if tag in DIARIZEN_README:
            pub.append(f"DiariZen README {DIARIZEN_README[tag]}")
        nums[tag] = (fp["der_c0"], pp["der_c0"], dp["der_c0"])
        rows.append(f"{name} & {f2(fp['der_c0'])} ({f2(fp['fa'])} / {f2(fp['miss'])} / {f2(fp['conf'])}) & "
                    f"{fp['count']['exact_rate']:.0f} & {f2(pp['der_c0'])} & {pp['count']['exact_rate']:.0f} & "
                    f"{f2(dp['der_c0'])} ({f2(dp['fa'])} / {f2(dp['miss'])} / {f2(dp['conf'])}) & {dp['count']['exact_rate']:.0f} & "
                    + (r"\reported{" + "; ".join(pub) + "}" if pub else "--") + r" \\")
    cap = (r"Diarization alone: DER (\%, collar 0, overlap scored, channel 0, full-file UEM) with false alarm / miss / "
           r"confusion, and exact speaker-count rate (\%). community-1 stock 4.0.7 and the fork's fast path give "
           r"identical RTTMs. Sources: " + ", ".join(tt(v + "/metrics.json") for v in fork.values()) + "; "
           + ", ".join(tt(v + "/metrics.json") for v in dz.values())
           + r"; pyannote 3.1 from the \sys{whisperx-pyannote31} D1 folders (\texttt{der.json}).")
    head = [r"corpus & community-1 = fork & exact & pyannote 3.1 & exact & DiariZen-large v2 & exact & published \\"]
    note = (r"$^{\dagger}$Reported, not measured here. The DiariZen README value for AISHELL-4 (10.1) was measured on "
            r"an 8-channel mixdown and is not comparable to channel 0.")
    write(out, "diarization.tex", table(cap, "tab:diar", "l l r r r l r l", head, rows, note, size=r"\footnotesize"))
    return nums


# ----------------------------------------------------------------------------------------------- D3 registration
# Registration status: clip protocol v2 run of the D3 queue. Its whole-meeting cells are the same folders (and
# byte-identical records) as in the older _grid_d3_status.json, whose clip cells are the superseded v1 clips.
D3_STATUS = "_grid_d3_clips2_status.json"
# An eligibility-first pair counts as "improved" / "worse" only if the pooled saCER moves by at least 0.005 points,
# i.e. visibly at the two decimals the tables print (sub-0.005 differences are rounding-level re-routings).
ABL_TOL = 0.005

REG_GROUPS = [  # (corpus tag, source, extras_source key prefix, label)
    ("alimeeting-eval", "headset", "same_corpus", "headset"),
    ("alimeeting-eval", "farfield", "same_corpus", "far-field"),
    ("alimeeting-test", "headset", "same_corpus", "headset"),
    ("alimeeting-test", "farfield", "same_corpus", "far-field"),
    ("aishell4-test", "farfield_xcorpus", "alimeeting_test_farfield", "far-field, extras AliMeeting Test"),
    ("aishell4-test", "farfield", "same_corpus", "far-field, same-corpus extras (artefact)"),
]


def tab_reg(exp: Path, out: Path) -> dict:
    st = load(exp / D3_STATUS)
    # whole-meeting summary rows
    by = {}
    for r in st["summary_table"]:
        by[(r["corpus_subset"], r["source"], r["n_over"], r["assign"])] = r["whole"]
    # max extra cosine per cell (post-filter, whole meetings) from the cell records
    maxcos, cellexp, cpcer = {}, {}, {}
    for c in st["cells"]:
        if c["status"] != "done" or c["clips"]:
            continue
        key = (f"{c['corpus']}-{c['subset']}", c["source"], c["n_over"], c["assign"])
        maxcos[key] = (c.get("ident") or {}).get("max_extra_cosine")
        cellexp[key] = Path(c["exp_dir"]).name
        cpcer[key] = (c.get("scores") or {}).get("cpcer")   # the cell's own cpCER (far-field rows exclude the enrollment spans)
    blocked = sorted({(cs, src) for (cs, src, n, a), w in by.items() if w.get("status") == "blocked" and a == "post-filter"})
    rows, nums, ablation = [], {}, []
    for tag, src, _, label in REG_GROUPS:
        name = dict(CORPORA)[tag]
        ns = sorted({n for (cs, s, n, a) in by if cs == tag and s == src and a == "post-filter"
                     and by[(cs, s, n, a)].get("status") == "done"})
        groups: list[list[int]] = []
        sig_prev = None
        for n in ns:
            w = by[(tag, src, n, "post-filter")]
            e = by[(tag, src, n, "eligible-first")]
            sig = (round(w["sacer"], 2), w["identified"], w["false_accepts"], round(e["sacer"], 2))
            if sig == sig_prev:
                groups[-1].append(n)
            else:
                groups.append([n])
            sig_prev = sig
        for g in groups:
            w = by[(tag, src, g[-1], "post-filter")]
            e = by[(tag, src, g[-1], "eligible-first")]
            cps = [maxcos.get((tag, src, n, "post-filter")) for n in g]
            cps = [x for x in cps if x is not None]
            nlab = ", ".join(str(n) for n in g) if len(g) <= 3 else f"{g[0]}--{g[-1]}"
            if tag == "alimeeting-eval" and g[-1] >= 25:
                nlab += "$^{*}$"
            delta = w["sacer"] - e["sacer"]
            rows.append(f"{name} & {label} & {nlab} & {f2(w['cer'])} & {f2(w['sacer'])} & {f2(w['delta_sa'], signed=True)} & "
                        f"{w['identified'].replace('/', ' / ')} & {w['false_accepts']} & "
                        f"{w['extra_pairs_above_threshold']} / " + f"{w['extra_pairs']:,}".replace(",", "{,}")
                        + f" & {f2(max(cps)) if cps else '--'} & {f2(e['sacer'])} & {f2(delta, signed=True)}" + r" \\")
            for n in g:
                ablation.append((tag, src, n, w["sacer"], by[(tag, src, n, "eligible-first")]["sacer"],
                                 w["identified"], by[(tag, src, n, "eligible-first")]["identified"]))
        rows.append(r"\addlinespace")
    if rows and rows[-1] == r"\addlinespace":
        rows.pop()
    # numbers for the text
    d = np.array([a[3] - a[4] for a in ablation])
    nums["abl_pairs"] = len(ablation)
    nums["abl_improve"] = int(np.sum(d >= ABL_TOL))
    nums["abl_worse"] = int(np.sum(d <= -ABL_TOL))
    nums["abl_max"] = float(d.max()) if len(d) else 0.0
    nums["abl_same_counts"] = all(a[5] == a[6] for a in ablation)
    nums["n_done"] = st["counts"].get("done", 0)
    nums["n_waiting"] = st["counts"].get("waiting", 0)
    nums["n_blocked"] = st["counts"].get("blocked", 0)
    nums["n_done_whole"] = sum(1 for c in st["cells"] if c["status"] == "done" and not c["clips"])
    nums["n_done_clips"] = sum(1 for c in st["cells"] if c["status"] == "done" and c["clips"])
    nums["blocked"] = blocked
    if STYLE == "aaai":
        write(out, "registration.tex", _reg_aaai(by, cpcer))
        return nums
    cap = (r"Registration on whole meetings (\sys{ours-wordassign} + identification overlay; 20\,s enrollment per speaker). "
           r"Primary rule = pre-registered post-filter (Hungarian, then reject pairs with raw cosine $<0.6228$); last two columns = "
           r"post-hoc eligibility-first ablation and its \sacer{} difference (post-filter minus eligibility-first). "
           r"Consecutive \Nov{} with identical results are merged. Impostor pairs = (cluster, extra voiceprint) pairs at or above the "
           r"operating point, at the largest \Nov{} of the row (extras are nested). Source: "
           + tt("pyannote_work/experiments/" + D3_STATUS)
           + r" (" + str(nums["n_done_whole"]) + r" whole-meeting cells done, both rules; the same records as in "
           + tt("_grid_d3_status.json") + r"); folders "
           r"\texttt{20261001-*\_p10\_ours-wordassign\_<corpus>-<subset>\_<mode>-n<N>-<source>[-eligfirst]}.")
    head = [r"corpus & enrollment & \Nov & CER & \sacer & \Dsa & identified & FA & impostor pairs $\ge$ thr. & max imp.\ cos & elig.-first \sacer & $\Delta$ \\"]
    note = (r"$^{*}$AliMeeting Eval has only 21--23 other speakers, so \Nov{} = 25 and 50 enrol all of them. "
            r"\Nov{} = 50 on AliMeeting Test and AISHELL-4 (rosters of 51--57) is " + pending("roster-cap merge (C1b), N\\_ov = 50")
            + r". The same-corpus AISHELL-4 rows are a label artefact (per-meeting speaker ids re-enrol the same people), not a false-accept rate. "
            r"Far-field enrollment spans are excluded from scoring, hence the slightly different CER.")
    write(out, "registration.tex", table(cap, "tab:reg", "l L{2.6cm} l r r r c r r r r r", head, rows, note, size=r"\scriptsize"))
    return nums


REG_AAAI_GROUPS = [  # E7: (corpus tag, group label, [(source, row label, smallest N_ov shown)])
    ("alimeeting-eval", "AliMeeting Eval", [("headset", "headset", None), ("farfield", "far-field", None)]),
    ("alimeeting-test", "AliMeeting Test", [("headset", "headset", None), ("farfield", "far-field", None)]),
    ("aishell4-test", "AISHELL-4 test, far-field enrollment",
     [("farfield_xcorpus", "extras from AliMeeting Test", None), ("farfield", "same-corpus extras (artefact)", 5)]),
]


def _reg_aaai(by: dict, cpcer: dict) -> str:
    """E7: whole-meeting registration for the AAAI paper (REPORT_FULL section 5.3, first table): primary post-filter rule
    only, 9 columns (the eligibility-first ablation and the largest impostor cosine are quoted in the text), rows grouped
    by corpus; N_ov values with identical saCER / identified / false accepts share a row (by signature, as in the report),
    impostor pairs counted at the row's largest N_ov (extras are nested). The same-corpus AISHELL-4 artefact is shown at
    N_ov 5 / 10 / 25 only (its N_ov 0 and 1 coincide with the row above)."""
    rows: list[str] = []
    for tag, gname, conds in REG_AAAI_GROUPS:
        rows.append(rf"\multicolumn{{9}}{{l}}{{\emph{{{gname}}}}} \\")
        for src, label, nmin in conds:
            ns = sorted({n for (cs, s, n, a) in by if cs == tag and s == src and a == "post-filter"
                         and by[(cs, s, n, a)].get("status") == "done" and (nmin is None or n >= nmin)})
            sigs: dict[tuple, list[int]] = {}
            for n in ns:
                w = by[(tag, src, n, "post-filter")]
                sigs.setdefault((round(w["sacer"], 2), w["identified"], w["false_accepts"]), []).append(n)
            for g in sorted(sigs.values(), key=lambda g: g[0]):
                w = by[(tag, src, g[-1], "post-filter")]
                consecutive = ns[ns.index(g[0]):ns.index(g[-1]) + 1] == g
                nlab = f"{g[0]}--{g[-1]}" if len(g) > 3 and consecutive else ", ".join(str(n) for n in g)
                if tag == "alimeeting-eval" and g[-1] >= 25:
                    nlab += "$^{*}$"
                rows.append(f"{label} & {nlab} & {f2(w['cer'])} & {f2(cpcer.get((tag, src, g[-1], 'post-filter')))} & {f2(w['sacer'])} & "
                            f"{f2(w['delta_sa'], signed=True)} & {w['identified'].replace('/', ' / ')} & {w['false_accepts']} & "
                            f"{w['extra_pairs_above_threshold']} / {thou(w['extra_pairs'])}" + r" \\")
    cap = (r"Registration on whole meetings (word assignment + identification overlay, 20\,s enrollment per speaker; Hungarian "
           r"assignment, then rejection below raw cosine 0.6228): pooled CER, \cpcer, \sacer{} and \Dsa{} = \sacer{} $-$ CER "
           r"(\%), speakers identified, false accepts (FA) and impostor pairs at or above the operating point at the row's largest "
           r"\Nov{} (extras are nested); \Nov{} values with identical results share a row. Far-field rows exclude the enrollment "
           r"spans from scoring, hence their CER.")
    head = [r"condition & \Nov & CER & \cpcer & \sacer & \Dsa & identified & FA & impostor pairs \\"]
    note = (r"$^{*}$AliMeeting Eval has only 21--23 other speakers, so \Nov{} = 25 and 50 enrol all of them; \Nov{} = 50 was not "
            r"run on the other corpora (roster cap). Same-corpus AISHELL-4 extras re-enrol the same people under another meeting's "
            r"label: an artefact, not a false-accept rate.")
    return table(cap, "tab:registration", "l l r r r r r r r", head, rows, note, star=True, colsep="4pt")


# Clip registration rows (REPORT_FULL section 5.3, clip table): one row per (corpus, enrollment, extras) over all done
# N_ov, ranges where the N_ov values differ; the same-corpus AISHELL-4 artefact row only at its largest N_ov.
REG_CLIP_GROUPS = [  # (corpus tag, cell-id source, label, primary (counted in the safety totals), only largest N_ov)
    ("alimeeting-eval", "headset", "headset", True, False),
    ("alimeeting-eval", "farfield", "far-field", True, False),
    ("alimeeting-test", "headset", "headset", True, False),
    ("alimeeting-test", "farfield", "far-field", True, False),
    ("aishell4-test", "farfield_xcorpus", "far-field, extras AliMeeting Test", True, False),
    ("aishell4-test", "farfield", "far-field, same-corpus extras (artefact)", False, True),
]


def thou(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def rng(vals: list, fmt) -> str:
    """'a' if every value formats the same, else 'min--max' (formatted)."""
    lo, hi = fmt(min(vals)), fmt(max(vals))
    return lo if lo == hi else f"{lo}--{hi}"


def tab_reg_clips(exp: Path, out: Path) -> dict:
    st = load(exp / D3_STATUS)
    cells = {c["id"]: c for c in st["cells"] if c.get("clips")}
    rows, nums = [], {}
    tot_above = tot_pairs = tot_fa = 0
    below_all, scored, no_emb = [], {}, {}
    for tag, src, label, primary, only_last in REG_CLIP_GROUPS:
        name = dict(CORPORA)[tag]
        cid = tag.replace("-", "_") + "_" + src
        ns = sorted(c["n_over"] for c in cells.values()
                    if c["id"].startswith(cid + ":n") and c["assign"] == "post-filter" and c["status"] == "done")
        if not ns:
            continue
        if only_last:
            ns = ns[-1:]
        post = [cells[f"{cid}:n{n}:clips2"] for n in ns]
        elig = [cells[f"{cid}:n{n}:clips2:eligfirst"] for n in ns]
        S = [c["scores"] for c in post]
        I = [c["ident"] for c in post]
        last = I[-1]  # extras are nested: the largest N_ov holds every impostor pair of the smaller ones
        cos = [i["max_extra_cosine"] for i in I if i.get("max_extra_cosine") is not None]
        ident = [i["n_identified_correct"] for i in I]
        truth = I[0]["n_truth"]
        pct = rng([100.0 * x / truth for x in ident], lambda v: f"{v:.0f}")
        nlab = (str(ns[0]) if len(ns) == 1 else f"{ns[0]}--{ns[-1]}") + ("$^{*}$" if tag == "alimeeting-eval" and ns[-1] >= 25 else "")
        rows.append(
            f"{name} & {label} & {nlab} & {rng([s['cer'] for s in S], f2)} & {rng([s['cpcer'] for s in S], f2)} & "
            f"{rng([s['sacer'] for s in S], f2)} & {rng([s['delta_sa'] for s in S], lambda v: f2(v, signed=True))} & "
            f"{rng(ident, thou)} / {thou(truth)} ({pct}\\,\\%) & {max(i['n_false_accepts'] for i in I)} & "
            + (f"{thou(last['n_extra_pairs_above_threshold'])} / {thou(last['n_extra_pairs'])} ({f2(max(cos))})" if cos else "--")
            + f" & {rng([i['unknown_no_embedding'] for i in I], str)} / {rng([i['unknown_below_threshold'] for i in I], str)} & "
            f"{rng([c['scores']['sacer'] for c in elig], f2)}" + r" \\")
        if primary:
            tot_above += last["n_extra_pairs_above_threshold"]
            tot_pairs += last["n_extra_pairs"]
            tot_fa += max(i["n_false_accepts"] for i in I)
            below_all += [i["unknown_below_threshold"] for i in I]
            no_emb[(tag, src)] = rng([i["unknown_no_embedding"] for i in I], str)
            if src.startswith("farfield"):
                ex = S[0]["excluded_counts"]
                scored[tag] = (S[0]["n_scored"], ex.get("enroll_overlap", 0), ex.get("no_ref_tokens", 0))
    # ablation over every done clip pair (all groups and N_ov, artefact rows included, as for whole meetings)
    abl_all = []
    for cid_, c in cells.items():
        if c["assign"] != "post-filter" or c["status"] != "done":
            continue
        e = cells.get(cid_ + ":eligfirst")
        if e and e["status"] == "done":
            abl_all.append(c["scores"]["sacer"] - e["scores"]["sacer"])
    d = np.array(abl_all)
    nums.update(clip_abl_pairs=len(d), clip_abl_improve=int(np.sum(d >= ABL_TOL)), clip_abl_worse=int(np.sum(d <= -ABL_TOL)),
                clip_abl_max=float(d.max()) if len(d) else 0.0, clip_imp_above=tot_above, clip_imp_total=tot_pairs,
                clip_fa=tot_fa, clip_below_min=min(below_all), clip_below_max=max(below_all),
                clip_noemb_eval=no_emb.get(("alimeeting-eval", "headset"), "--"),
                clip_noemb_test=no_emb.get(("alimeeting-test", "headset"), "--"),
                clip_noemb_aish=no_emb.get(("aishell4-test", "farfield_xcorpus"), "--"))
    sc = "; ".join(f"{dict(CORPORA)[t]} {v[0]} clips scored, {v[1]} dropped" + (f" and {v[2]} without reference speech" if v[2] else "")
                   for t, v in scored.items())
    cap = (r"Registration on clips (protocol v2; \sys{ours-wordassign} + identification overlay, primary post-filter rule). Every "
           r"clip is identified independently against the same 20\,s voiceprints; the roster of a clip is the speakers present in "
           r"it plus \Nov{} extras. ``Identified'' counts speaker-in-clip instances, so every short backchannel speaker is a target. "
           r"Where a row spans several \Nov, cells give the range over \Nov; impostor pairs = (cluster, extra voiceprint) pairs at "
           r"or above the operating point, counted at the largest \Nov{} (nested extras), with the largest impostor cosine over the "
           r"row in brackets; unknown = diarized speakers left anonymous because no centroid could be computed (too little clean "
           r"speech) / because the best match scored below the operating point. Source: " + tt("pyannote_work/experiments/" + D3_STATUS)
           + r" (" + str(sum(1 for c in cells.values() if c["status"] == "done")) + r" clip cells done, both rules); folders "
           r"\texttt{20261004-*\_p10\_ours-wordassign\_<corpus>-<subset>\_<mode>-n<N>-<source>[-eligfirst]\_clips2}.")
    head = [r"corpus & enrollment & \Nov & CER & \cpcer & \sacer & \Dsa & identified & FA & "
            r"\shortstack{impostor pairs\\$\ge$ thr.\ (max cos)} & \shortstack{unknown: no emb.\\/ below thr.} & "
            r"\shortstack{elig.-first\\\sacer} \\"]
    note = (r"$^{*}$AliMeeting Eval has only 21--23 other speakers, so \Nov{} = 25 and 50 enrol all of them. Far-field rows drop "
            r"clips that overlap an enrollment span (" + sc + r"). \Nov{} = 50 on AliMeeting Test and AISHELL-4 is "
            + pending("roster-cap merge (C1b), N\\_ov = 50")
            + r". The same-corpus AISHELL-4 row is a label artefact (per-meeting speaker ids re-enrol the same people), not a "
            r"false-accept rate.")
    write(out, "registration_clips.tex", table(cap, "tab:regclips", "l L{2.2cm} l r r r r l r l c r", head, rows, note,
                                               size=r"\scriptsize\setlength{\tabcolsep}{3pt}"))
    return nums


# ----------------------------------------------------------------------------------------------- speed
def tab_speed(exp: Path, out: Path) -> dict:
    folder = C7_FOLDER
    rec = load(exp / folder / "speed.json")
    s, tier_files = rec["summary"], rec["files"]
    e2e, cas, dia = s["e2e"], s["cascades"], s["diarization_only"]
    gb = lambda mb: f"{mb / 1000:.1f}"  # noqa: E731  (MB -> GB, decimal, as REPORT_FULL section 5.4 reports them)
    rows = []
    for sid, label in [("ours-wordassign", r"\textbf{ours-wordassign}"), ("ours-wordassign-vadfilter", "ours-wordassign-vadfilter"),
                       ("whisperx-pyannote31", "whisperx-pyannote31 (production)"), ("whisperx-community1", "whisperx-community1")]:
        r = e2e[sid]
        st = r["stages_s_per_h_median"]
        attrib = st.get("assign_s", 0.0)
        rows.append(f"{label} & {st['asr_s']:.1f} & {st['diar_s']:.1f} & {attrib:.2f} & \\textbf{{{r['total_s_per_h_median']:.1f}}} & "
                    f"[{r['total_s_per_h_ci95'][0]:.1f}, {r['total_s_per_h_ci95'][1]:.1f}] & {gb(r['torch_peak_vram_mb'])} & "
                    f"+{gb(r['nvidia_smi_peak_delta_mb'])}" + r" \\")
    rows.append(r"\midrule")
    for sid, label in [("ours-segasr-para", r"\textbf{ours-segasr-para} (sum of two runs)"), ("diarizen-large-para", "diarizen-large-para (sum of two runs)")]:
        r = cas[sid]
        st = r["stages_s_per_h_median"]
        rows.append(f"{label} & {st['asr_s']:.1f} & {st['diar_s']:.1f} & -- & \\textbf{{{r['total_s_per_h_median']:.1f}}} & "
                    f"[{r['total_s_per_h_ci95'][0]:.1f}, {r['total_s_per_h_ci95'][1]:.1f}] & {gb(r['torch_peak_vram_mb_diar'])} / {gb(r['torch_peak_vram_mb_asr'])} & "
                    f"+{gb(r['nvidia_smi_peak_delta_mb_diar'])} / +{gb(r['nvidia_smi_peak_delta_mb_asr'])}" + r" \\")
    rows.append(r"\midrule")
    stock = dia["diar-community1-stock"]["total_s_per_h_median"]
    for sid, label in [("diar-fork-fast", "diarization only: fork fast path (ours)"), ("diar-community1-stock", "diarization only: community-1 stock"),
                       ("diar-pyannote31", "diarization only: pyannote 3.1"), ("diar-diarizen-v2", "diarization only: DiariZen-large v2")]:
        r = dia[sid]
        rows.append(f"{label} & -- & {r['total_s_per_h_median']:.2f} & -- & {r['total_s_per_h_median']:.2f} & "
                    f"[{r['total_s_per_h_ci95'][0]:.2f}, {r['total_s_per_h_ci95'][1]:.2f}] & {gb(r['torch_peak_vram_mb'])} & +{gb(r['nvidia_smi_peak_delta_mb'])}" + r" \\")
    cap = (r"Speed (C7): seconds of compute per hour of audio, warm, in-memory, CUDA-synchronised, 1 warm-up + 5 measured passes over "
           r"the speed tier (" + tier_desc(exp) + r", English: AMI test and VoxConverse dev); median over passes, bootstrap CI95 over "
           r"files $\times$ passes; GPU verified idle before every block, outputs identical across passes. VRAM in GB: PyTorch peak "
           r"and \texttt{nvidia-smi} device memory over the idle baseline (includes CTranslate2). One RTX~5090. Source: "
           + tt(f"pyannote_work/experiments/{folder}/speed.json") + " (" + tt("summary.md") + ").")
    head = [r"system & ASR & diar. & attrib. & total & CI95 & torch & nvidia-smi \\"]
    note = (r"whisperX attribution includes wav2vec2 alignment (" + f"{e2e['whisperx-pyannote31']['stages_s_per_h_median']['assign_s']:.1f}"
            r"\,\sph). Our ASR stage includes " + f"{e2e['ours-wordassign']['extras']['chunking_s_per_h_median']:.1f}"
            r"\,\sph{} of silero chunk planning on CPU. Paraformer is Mandarin-only: cascade rows on this tier are timing-only.")
    write(out, "speed.tex", table(cap, "tab:speed", "l r r r r l r r", head, rows, note, size=r"\footnotesize"))
    o, w = e2e["ours-wordassign"], e2e["whisperx-pyannote31"]
    fast = dia["diar-fork-fast"]["total_s_per_h_median"]
    fp, cold = s["file_path"], s["cold"]
    return {"ours_e2e": o["total_s_per_h_median"], "wx_e2e": w["total_s_per_h_median"],
            "ours_smi": o["nvidia_smi_peak_delta_mb"], "wx_smi": w["nvidia_smi_peak_delta_mb"],
            "e2e_speedup": w["total_s_per_h_median"] / o["total_s_per_h_median"],
            "tier_files": len(tier_files), "tier_hours": sum(f["audio_s"] for f in tier_files) / 3600.0,
            "diar_fast": fast, "diar_stock": stock, "diar_speedup": stock / fast,
            "diar_p31": dia["diar-pyannote31"]["total_s_per_h_median"], "diar_dz": dia["diar-diarizen-v2"]["total_s_per_h_median"],
            "para_cascade": cas["ours-segasr-para"]["total_s_per_h_median"], "dz_cascade": cas["diarizen-large-para"]["total_s_per_h_median"],
            "cold_ours": cold["cold-ours-wordassign"]["first_result_s_from_launch"],
            "cold_wx": cold["cold-whisperx-pyannote31"]["first_result_s_from_launch"],
            "fp_ours": fp["ours-wordassign"]["s_per_h"], "fp_wx": fp["whisperx-pyannote31"]["s_per_h"],
            "wx_align": w["stages_s_per_h_median"]["assign_s"]}


def paired(exp: Path) -> dict:
    s = load(exp / "paired_speed_benchmark.json")["summary"]
    return {"p8_base": s["baseline_s_per_hour_median"], "p8_fast": s["fast_s_per_hour_median"],
            "p8_speedup": s["speedup_median"], "p8_lo": s["speedup_ci95"][0], "p8_hi": s["speedup_ci95"][1]}


# ----------------------------------------------------------------------------------------------- R1 upstream PRs
# Equal-footing comparison of the fork's fast path with the open upstream pull requests that implement the same
# shared-trunk idea (REPORT_FULL section 3.1, "Equal-footing measurement"). Every variant was applied to the 4.0.7
# tag and run under the C7 speed protocol by scripts/compare_upstream_prs.py; nothing here is typed by hand.
UPSTREAM_FOLDER = "20261021-0033_p10_upstream_pr_comparison" + TIER_SUFFIX
UPSTREAM_ROWS = [  # variant id in results.json, row label, output-preserving ("exact") variant?
    ("stock-4.0.7", "stock 4.0.7", True),
    ("pr2048", r"PR \#2048 \citep{pyannote_pr2048}", True),
    ("pr1996-fp32", r"PR \#1996, fp32 \citep{pyannote_pr1996}", True),
    ("pr1996-fp16", r"PR \#1996, fp16 autocast (\code{embedding\_precision})", False),
    ("fork-fast-seg32", "fork fast path, segmentation batch 32 (ours)", True),
    ("fork-fast-seg128", r"\textbf{fork fast path, segmentation batch 128 (ours, as released)}", True),
]
UPSTREAM_SHORT = {"stock-4.0.7": "Stock", "pr2048": "PRtwo", "pr1996-fp32": "PRone", "pr1996-fp16": "PRoneHalf",
                  "fork-fast-seg32": "ForkThirtyTwo", "fork-fast-seg128": "Fork"}  # macro suffixes (no digits in TeX names)


def sci(x: float) -> str:
    """7.36e-06 -> $7.4\\times10^{-6}$ (one decimal in the mantissa)."""
    m, e = f"{x:.1e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def tab_upstream(exp: Path, out: Path) -> Optional[dict]:
    p = exp / UPSTREAM_FOLDER / "results.json"
    if not p.is_file():
        print(f"  WARNING: {p} missing; tables/upstream_prs.tex not written", file=sys.stderr)
        return None
    res = load(p)
    an = res["analysis"]
    V, ident, der = an["variants"], an["identity_vs_stock"], an["der"]
    stock = V["stock-4.0.7"]["total_s_per_h_median"]
    gb = lambda mb: f"{mb / 1000:.1f}"  # noqa: E731  (MB -> GB, decimal, as in tab_speed)
    stage = lambda vid, key: V[vid]["instrumented_pass"]["stages_s_per_h"][key]  # noqa: E731
    rows = []
    n_all = None
    for vid, label, exact in UPSTREAM_ROWS:
        v = V[vid]
        med, (lo, hi) = v["total_s_per_h_median"], v["total_s_per_h_ci95"]
        idv = ident[vid]
        n_id = idv["tier"]["identical"] + idv["smoke"]["identical"]
        n_all = idv["tier"]["n"] + idv["smoke"]["n"]
        if vid == "stock-4.0.7":
            speedup, identical, dder = r"1.00$\times$", "reference", "--"
        else:
            speedup = rf"{stock / med:.2f}$\times$" if exact else "--"
            identical = f"{n_id} / {n_all}"
            dder = f2(der[vid]["delta_pooled"], signed=True)
        if vid == "fork-fast-seg32":
            rows.append(r"\midrule")
        med_s = rf"\textbf{{{f2(med)}}}" if vid == "fork-fast-seg128" else f2(med)
        rows.append(f"{label} & {med_s} & [{f2(lo)}, {f2(hi)}] & {speedup} & {f2(stage(vid, 'emb_s'))} & "
                    f"{f2(v['file_path_pass']['total_s_per_h'], nd=1)} & {gb(v['torch_peak_vram_mb'])} & "
                    f"+{gb(v['nvidia_smi_peak_delta_mb'])} & {identical} & {dder}" + r" \\")
    der_stock, n_der = der["stock-4.0.7"]["pooled_with_ref"], der["stock-4.0.7"]["n_files_with_ref"]
    cap = (r"Equal-footing comparison with the upstream pull requests (R1): each patch applied to the 4.0.7 tag without "
           r"adaptation, diarization only, under the speed protocol of Table~\ref{tab:speed} (speed tier, " + tier_desc(exp) + ", "
           r"warm in-memory input, 1 warm-up + 5 measured passes, CUDA-synchronised; median over passes and bootstrap CI95 over "
           r"files $\times$ passes; GPU verified idle before every block; outputs identical across passes). Seconds of compute "
           r"per audio hour on one RTX~5090. Source: " + tt(f"pyannote_work/experiments/{UPSTREAM_FOLDER}/results.json")
           + " (" + tt("summary.md") + ").")
    head = [r"variant & in-memory & CI95 & speed-up & emb.\ stage & file path & torch & nvidia-smi & RTTM = stock & $\Delta$DER \\"]
    note = (r"Embedding stage: one instrumented in-memory pass per variant (CUDA-synchronising hook; the hook-free passes give the "
            r"in-memory column). File path: one instrumented pass on undecoded input, the default API. VRAM in GB: PyTorch peak and "
            r"\texttt{nvidia-smi} device memory over the idle baseline. RTTM = stock: files whose RTTM is byte-identical to stock "
            r"4.0.7 over the " + str(n_all) + r" tier + smoke files; $\Delta$DER: pooled DER difference to stock in points (collar 0, overlap "
            r"scored) on the " + str(n_der) + r" files with references (stock " + f2(der_stock) + r"). No speed-up is given for "
            r"the fp16 row: its autocast covers the filterbank, every embedding is NaN and the output is degenerate "
            r"(\sect{sec:res-upstream}).")
    write(out, "upstream_prs.tex", table(cap, "tab:upstream", "l r l r r r r r c r", head, rows, note, size=r"\footnotesize"))
    # numbers for the running text
    exact_ids = [vid for vid, _, ex in UPSTREAM_ROWS if ex and vid != "stock-4.0.7"]
    files = {f["uri"]: f["audio_s"] for f in res["files"]}
    shortest, longest = min(files, key=files.get), max(files, key=files.get)
    pf_1996 = {f["uri"]: f for f in V["pr1996-fp32"]["instrumented_pass"]["per_file"]}
    c_fork, c_1996 = V["fork-fast-seg128"]["instrumented_pass"]["counters"], V["pr1996-fp32"]["instrumented_pass"]["counters"]
    n_chunks = V["stock-4.0.7"]["instrumented_pass"]["counters"]["audio_crop"]["items"]
    n_active = c_fork["resnet_forward_frames"]["items"]
    diag = V["pr1996-fp16"].get("autocast_diagnosis") or {}
    fork_boundary = next((d for k, d in diag.items() if isinstance(d, dict) and "fork boundary" in k), None)
    return {
        "sph": {vid: V[vid]["total_s_per_h_median"] for vid in UPSTREAM_SHORT},
        "x": {vid: stock / V[vid]["total_s_per_h_median"] for vid in UPSTREAM_SHORT},
        "emb": {vid: stage(vid, "emb_s") for vid in UPSTREAM_SHORT},
        "seg": {vid: stage(vid, "seg_s") for vid in UPSTREAM_SHORT},
        "fp": {vid: V[vid]["file_path_pass"]["total_s_per_h"] for vid in UPSTREAM_SHORT},
        "mem": {vid: V[vid]["torch_peak_vram_mb"] for vid in UPSTREAM_SHORT},
        "smi": {vid: V[vid]["nvidia_smi_peak_delta_mb"] for vid in UPSTREAM_SHORT},
        "fp_gain": V["stock-4.0.7"]["file_path_pass"]["total_s_per_h"] / V["fork-fast-seg128"]["file_path_pass"]["total_s_per_h"],
        "drift": max(V[v]["instrumented_pass"]["emb_vs_stock"]["max_abs_diff"] for v in exact_ids),
        "cos": max(V[v]["instrumented_pass"]["emb_vs_stock"]["max_one_minus_cos"] for v in exact_ids),
        "n_files": n_all, "n_der_files": n_der, "der_stock": der_stock,
        "der_fp16": der["pr1996-fp16"]["pooled_with_ref"], "der_fp16_delta": der["pr1996-fp16"]["delta_pooled"],
        "fork_trunk_calls": c_fork["resnet_forward_frames"]["calls"], "fork_active": n_active,
        "skipped": n_chunks - n_active, "n_chunks": n_chunks,
        "pr1996_pool_calls": c_1996["resnet_forward_embedding"]["calls"],
        "pr2048_forwards": V["pr2048"]["instrumented_pass"]["counters"]["model_forward"]["calls"],
        "mem_1996_short": pf_1996[shortest]["peak_vram_mb"],
        "short_min": round(files[shortest] / 60), "long_min": round(files[longest] / 60),
        "fork_fp16_cos": fork_boundary["one_minus_cos_vs_fp32_frames"] if fork_boundary else None,
    }


# ----------------------------------------------------------------------------------------------- D2 clips
D2_STATUS = "_grid_d2v2_status.json"  # clip protocol v2 (utterance-aligned); v1 is superseded
D2_SYSTEMS = [  # system id, label, engine (bold rows as in REPORT_FULL section 5.2)
    ("ours-wordassign", r"\textbf{ours-wordassign}", "Whisper"),
    ("whisperx-pyannote31", "whisperx-pyannote31 (production replica)", "Whisper"),
    ("whisperx-community1", "whisperx-community1", "Whisper"),
    ("ours-segasr-whisper", "ours-segasr-whisper (cascade)", "Whisper"),
    ("ours-segasr-para", "ours-segasr-para (cascade)", "Paraformer"),
    ("diarizen-large-para", r"\textbf{diarizen-large-para} (cascade)", "Paraformer"),
]
D2_NOT_RUN = {("ours-segasr-whisper", "alimeeting-test"), ("ours-segasr-whisper", "aishell4-test")}  # decision: Eval only
D2_DIARIZERS = [  # label, system whose clip record carries that diarizer's DER / exact count
    ("community-1 fork", "ours-wordassign"), ("pyannote 3.1", "whisperx-pyannote31"), ("DiariZen-large v2", "diarizen-large-para")]
CLIPS_V2_META = HERE.parents[2] / "pyannote_work" / "data" / "_p10" / "clips_v2"
CLIP_TAGS = {"alimeeting-eval": "alimeeting_eval", "alimeeting-test": "alimeeting_test", "aishell4-test": "aishell4_test"}


def clips_meta() -> Optional[dict]:
    """Clip counts from the v2 manifests' meta files (caption only); None if any is missing."""
    res = {}
    for tag, stem in CLIP_TAGS.items():
        p = CLIPS_V2_META / f"{stem}.clips.meta.json"
        if not p.is_file():
            return None
        res[tag] = load(p)["summary"]
    return res


def d2_records(exp: Path) -> tuple[Optional[dict], str]:
    """Clip-grid records keyed (system, corpus) from the **utterance-aligned clip protocol v2** (``_grid_d2v2_status.json``,
    same layout as D1), else None. The v1 clip grid (``_grid_d2_status.json``) is superseded: its fixed-length cuts split
    12.8-15.6 % of reference tokens across clip boundaries (lead decision 2026-10-04), so it is never used for results."""
    p = exp / D2_STATUS
    if not p.is_file():
        return None, "absent"
    try:
        st = load(p)
        recs = {}
        n_cells = 0
        for key, c in st.get("cells", {}).items():
            parts = key.split("|")
            if len(parts) != 4 or parts[2] != "no-regist" or parts[3] not in ("clips", "clips2"):
                continue  # diarization / command / whole-meeting addendum cells
            n_cells += 1
            if c.get("state") != "done" or "metrics" not in c:
                continue
            recs[(parts[0], parts[1])] = {"exp": c.get("exp", ""), **c["metrics"]}
        if not recs:
            return None, f"launched, 0 of {n_cells} clip cells done"
        return recs, f"{len(recs)} of {n_cells} clip cells done"
    except Exception as exc:  # noqa: BLE001 - unknown future layout: fall back to pending and say why
        print(f"  WARNING: could not parse {p.name}: {exc}; clip rows stay pending", file=sys.stderr)
        return None, f"unparsed ({exc.__class__.__name__})"


CLIPS_AAAI_ROWS = [  # E7: (system id, row label) in the order of bench_combined_err; None = rule / group label
    ("whisperx-pyannote31", "whisperX + pyannote 3.1"), ("whisperx-community1", "whisperX + community-1"), None,
    ("ours-segasr-whisper", "fork + Whisper (ours)"), ("diarizen-large-para", "DiariZen + Paraformer"),
    ("ours-segasr-para", "fork + Paraformer (ours)"), None, ("ours-wordassign", r"\textbf{ours (word assignment)}")]


def _clips_aaai(recs: Optional[dict]) -> str:
    """E7: clip grid for the AAAI paper (REPORT_FULL section 5.2): cpCER and Delta_cp only (CER = cpCER - Delta_cp), the
    systems and row labels of bench_combined_err, plus the clip DER / exact-count group of the three diarizers. 7 columns
    at 9 pt do not fit one column, so it is a table*; nothing is scaled."""
    rows: list[str] = []
    first_rule = True
    for item in CLIPS_AAAI_ROWS:
        if item is None:
            rows.append(r"\midrule")
            if first_rule:
                rows.append(r"\multicolumn{7}{l}{\emph{cascades: ASR per merged diarized turn}} \\")
                first_rule = False
            continue
        sid, label = item
        cells = []
        for tag, _ in CORPORA:
            r = (recs or {}).get((sid, tag))
            if r:
                cells.append(f"{f2(r['cpcer'])} & {f2(r['delta_cp'], signed=True)}")
            else:
                cells.append("-- & --" if (sid, tag) in D2_NOT_RUN else r"\multicolumn{2}{c}{" + pending("D2") + "}")
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    rows += [r"\midrule", r"\multicolumn{7}{l}{\emph{clip diarization: DER (\%) / exact speaker-count rate (\%)}} \\"]
    for label, sid in D2_DIARIZERS:
        cells = []
        for tag, _ in CORPORA:
            r = (recs or {}).get((sid, tag))
            cells.append(r"\multicolumn{2}{c}{" + (f"{f2(r['der_c0'])} / {r['exact_count_rate']:.0f}"
                                                    if r and r.get("der_c0") is not None else "--") + "}")
        rows.append(f"{label} & " + " & ".join(cells) + r" \\")
    cap = (r"Clips (protocol v2, \sect{sec:setup}), no registration, every clip processed independently: pooled \cpcer{} and "
           r"\Dcp{} (\%) for the systems of Table~\ref{tab:bench-combined-err} (fork + Whisper on AliMeeting Eval only), and "
           r"clip DER (\%) / exact speaker-count rate (\%) of the three diarizers; across ASR engines only \Dcp{} is comparable"
           + (r" (\textbf{not yet produced}: every cell is a placeholder)." if recs is None else "."))
    head = [r"& \multicolumn{2}{c}{AliMeeting Eval} & \multicolumn{2}{c}{AliMeeting Test} & \multicolumn{2}{c}{AISHELL-4} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r"system & cpCER & \Dcp & cpCER & \Dcp & cpCER & \Dcp \\"]
    return table(cap, "tab:clips-err", "l rr rr rr", head, rows, "", star=True)


def tab_clips(exp: Path, out: Path) -> tuple[Optional[dict], str]:
    recs, state = d2_records(exp)
    if STYLE == "aaai":
        write(out, "clips_err.tex", _clips_aaai(recs))
        return recs, state
    rows = []
    prev_engine = None
    for sid, label, engine in D2_SYSTEMS:
        if prev_engine is not None and engine != prev_engine:
            rows.append(r"\midrule")
        prev_engine = engine
        cells = []
        for tag, _ in CORPORA:
            r = (recs or {}).get((sid, tag))
            if r:
                cells.append(f"{f2(r['cer'])} & {f2(r['cpcer'])} & {f2(r['delta_cp'], signed=True)}")
            else:
                cells.append(r"\multicolumn{3}{c}{" + ("not run" if (sid, tag) in D2_NOT_RUN else pending("D2")) + "}")
        rows.append(f"{label} & {engine} & " + " & ".join(cells) + r" \\")
    if recs:
        rows += [r"\midrule", r"\multicolumn{11}{l}{\emph{Clip diarization: DER (\%, collar 0, overlap scored) / exact "
                              r"speaker-count rate (\%)}} \\"]
        for label, sid in D2_DIARIZERS:
            cells = []
            for tag, _ in CORPORA:
                r = recs.get((sid, tag))
                cells.append(r"\multicolumn{3}{c}{" + (f"{f2(r['der_c0'])} / {r['exact_count_rate']:.0f}"
                                                        if r and r.get("der_c0") is not None else "--") + "}")
            rows.append(f"{label} & -- & " + " & ".join(cells) + r" \\")
    src = tt("pyannote_work/experiments/" + D2_STATUS) + " / " + tt("_grid_d2v2_summary.md")
    meta = clips_meta()
    counts = ""
    if meta:
        sl = lambda k, fmt=str: " / ".join(fmt(meta[t][k]) for t, _ in CORPORA)  # noqa: E731
        counts = (r" " + sl("n_clips") + r" clips; where no silence falls in the window a clip runs to the first silence "
                  r"after 55\,s (" + sl("n_extended") + r" clips, longest " + sl("extended_len_max", lambda v: f"{v:.0f}")
                  + r"\,s).")
    cap = (r"Clips, protocol v2 (target 40--50\,s as in SpeakerLM; boundaries moved to the nearest point with no reference "
           r"speech within 35--55\,s, so no utterance is split), no registration: pooled CER / \cpcer{} / \Dcp{}." + counts
           + r" Each clip is processed independently. Clip counts: "
           + tt("pyannote_work/data/_p10/clips_v2/*.clips.meta.json") + r". Source: " + src
           + (r" (\textbf{not yet produced}: every cell is a placeholder)." if recs is None else
              r"; folders \texttt{20261004-*\_p10\_<system>\_<corpus>-<subset>\_no-regist\_clips2}."))
    head = [r"& & \multicolumn{3}{c}{AliMeeting Eval} & \multicolumn{3}{c}{AliMeeting Test} & \multicolumn{3}{c}{AISHELL-4 test} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}",
            r"system & ASR & CER & cpCER & \Dcp & CER & cpCER & \Dcp & CER & cpCER & \Dcp \\"]
    note = (r"Rows with the same ASR engine are comparable; across engines only \Dcp{} is. The reference counts every speaker "
            r"with at least one token in the clip, so short backchannels make exact counts harder. "
            r"\sys{ours-segasr-whisper} was run on AliMeeting Eval only (sequential per-span Whisper is slow).")
    write(out, "clips.tex", table(cap, "tab:clips", "l l rrr rrr rrr", head, rows, note, size=r"\footnotesize"))
    return recs, state


# ----------------------------------------------------------------------------------------------- SpeakerLM comparison
SPEAKERLM_AAAI = [  # E7: (index into SPEAKERLM_T2, short row label) -- the rows of REPORT_FULL section 5.5, like-for-like table
    (1, "Pyannote 3.1 + Paraformer"), (3, "DiariZen-large + Paraformer")]
# E9 (2026-10-28, user decision): the SpeakerLM 7B end-to-end rows are no longer shown in the paper (its code and
# weights are not available to anyone, so the comparison cannot be reproduced); only the cascade baselines it reports are.


def _speakerlm_aaai(d2: Optional[dict]) -> str:
    """E7: SpeakerLM like-for-like table for the AAAI paper (REPORT_FULL section 5.5, second table): the two corpora are
    stacked as row groups so that the 4 columns fit one column at 9 pt; reported rows carry the dagger, our rows are the
    Paraformer clip cascades (DiariZen = DiariZen-large v2, fork = community-1 fork). Only Delta_cp is compared."""
    rows: list[str] = []
    for ci, (tag, gname) in enumerate([("alimeeting-eval", r"AliMeeting Eval (40--50\,s clips)"),
                                       ("aishell4-test", r"AISHELL-4 test (``AISHELL4-Eval'')")]):
        if ci:
            rows.append(r"\midrule")
        rows.append(rf"\multicolumn{{4}}{{l}}{{\emph{{{gname}}}}} \\")
        for idx, label in SPEAKERLM_AAAI:
            cer, cp, dcp = SPEAKERLM_T2[idx][1 + ci]
            rows.append(rf"\reported{{{label}}} & {f2(cer)} & {f2(cp)} & {f2(dcp, signed=True)} \\")
        for sid, label in (("diarizen-large-para", "DiariZen + Paraformer (our run)"), ("ours-segasr-para", "fork + Paraformer (ours)")):
            r = (d2 or {}).get((sid, tag))
            rows.append(f"{label} & " + (f"{f2(r['cer'])} & {f2(r['cpcer'])} & {f2(r['delta_cp'], signed=True)}" if r
                                          else r"\multicolumn{3}{c}{" + pending("D2") + "}") + r" \\")
    cap = (r"Like-for-like comparison with the cascade baselines reported by SpeakerLM \citep{yin2025speakerlm} "
           r"(their Table~2, No-Regist: first far-field channel, 40--50\,s clips, Paraformer-large in every cascade): CER, \cpcer{} "
           r"and \Dcp{} (\%). $^{\dagger}$Reported, not re-run. Our rows are the Paraformer cascades of Table~\ref{tab:clips-err}; "
           r"only \Dcp{} is compared across the two papers.")
    head = [r"system & CER & \cpcer & \Dcp \\"]
    return table(cap, "tab:speakerlm", "l r r r", head, rows, "", colsep="4pt")


def tab_speakerlm(out: Path, d1: dict, d2: Optional[dict]) -> None:
    if STYLE == "aaai":
        write(out, "speakerlm.tex", _speakerlm_aaai(d2))
        return
    rows = []
    for name, ali, a4 in SPEAKERLM_T2:
        if name.startswith("SpeakerLM"):   # E9: the end-to-end model's rows are not shown (see SPEAKERLM_AAAI)
            continue
        rows.append(f"\\reported{{{name}}} & clips & {f2(ali[0])} & {f2(ali[1])} & {f2(ali[2])} & {f2(a4[0])} & {f2(a4[1])} & {f2(a4[2])}" + r" \\")
    rows.append(r"\midrule")
    for sid, label in [("ours-segasr-para", r"\textbf{ours-segasr-para}"), ("diarizen-large-para", "diarizen-large-para (our run)")]:
        cells = []
        for tag in ("alimeeting-eval", "aishell4-test"):
            r = (d2 or {}).get((sid, tag))
            cells.append(f"{f2(r['cer'])} & {f2(r['cpcer'])} & {f2(r['delta_cp'])}" if r else r"\multicolumn{3}{c}{" + pending("D2") + "}")
        rows.append(f"{label} & clips & " + " & ".join(cells) + r" \\")
    rows.append(r"\midrule")
    for sid, label in [("ours-segasr-para", r"ours-segasr-para"), ("diarizen-large-para", "diarizen-large-para (our run)")]:
        a, b = d1[(sid, "alimeeting-eval")], d1[(sid, "aishell4-test")]
        rows.append(f"{label} & whole meeting & {f2(a['cer'])} & {f2(a['cpcer'])} & {f2(a['delta_cp'])} & "
                    f"{f2(b['cer'])} & {f2(b['cpcer'])} & {f2(b['delta_cp'])}" + r" \\")
    cap = (r"Comparison with the cascade baselines reported by SpeakerLM \citep{yin2025speakerlm} (Table~2, No-Regist; first far-field channel, "
           r"40--50\,s clips, Paraformer-large ASR in every cascade). $^{\dagger}$Reported, not re-run (SpeakerLM's code and weights are not "
           r"publicly available; its own model is not compared). "
           r"Our clip rows (same ASR model, clip protocol v2 of Table~\ref{tab:clips}) are the like-for-like comparison and come from "
           + tt(D2_STATUS) + r"; our whole-meeting rows (" + tt("_grid_d1_status.json")
           + r") are a different protocol and are shown for context only. Only \Dcp{} is compared across the two papers.")
    head = [r"& & \multicolumn{3}{c}{AliMeeting Eval} & \multicolumn{3}{c}{AISHELL-4 test (``AISHELL4-Eval'')} \\",
            r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
            r"system & protocol & CER & cpCER & \Dcp & CER & cpCER & \Dcp \\"]
    cer_gap = ""
    dz_a, dz_b = (d2 or {}).get(("diarizen-large-para", "alimeeting-eval")), (d2 or {}).get(("diarizen-large-para", "aishell4-test"))
    if dz_a and dz_b:
        ga = dz_a["cer"] - SPEAKERLM_T2[3][1][0]
        gb = dz_b["cer"] - SPEAKERLM_T2[3][2][0]
        cer_gap = (r" With the same Paraformer-large model our clip CER (DiariZen run) is "
                   + f"{abs(ga):.1f} points {'higher' if ga > 0 else 'lower'} than the reported "
                   + f"{SPEAKERLM_T2[3][1][0]:.2f} on AliMeeting Eval and {abs(gb):.1f} points {'higher' if gb > 0 else 'lower'} than "
                   + f"{SPEAKERLM_T2[3][2][0]:.2f} on AISHELL-4: the CER does not reproduce, so absolute CER and "
                   r"\cpcer{} are not compared across the two papers.")
    note = cer_gap.strip()
    write(out, "speakerlm.tex", table(cap, "tab:speakerlm", "l l rrr rrr", head, rows, note, size=r"\footnotesize"))


# ----------------------------------------------------------------------------------------------- E5 short-paper benchmarks
# Component benchmarks of the 4-page paper (paper/main.tex, Tables 1-3): diarization alone, the ASR stage alone and the
# combined pipeline, each with performance (s per audio hour, GPU memory) and error columns in separate groups. Every
# cell is read from the experiment record named in the caption; the only literal is FORK_IDENTITY (REPORT_FULL 3.1).
C7_FOLDER = "20261001-0949_p10_speed_protocol" + TIER_SUFFIX      # end-to-end speed protocol (C7)
R3_FOLDER = "20261023-1249_p10_whisperx_with_prs" + TIER_SUFFIX   # whisperX stacks with the upstream PRs applied, C7 protocol (R3)
R4_FOLDER = "20261027-0054_p10_last_5090_timings" + TIER_SUFFIX   # last RTX 5090 timings (R4): sequential faster-whisper, Whisper cascades, long file, sanity


def load_r4(exp: Path) -> Optional[dict]:
    """R4 results.json (analysis + environment) or None; the C7 numbers stay primary, R4 only adds rows that did not exist before."""
    p = exp / R4_FOLDER / "results.json"
    return load(p) if p.is_file() else None
FORK_IDENTITY = "510/510"                              # REPORT_FULL 3.1: fork RTTMs identical to stock on 510 files of six corpora (P8)
GB = lambda mb: f"{mb / 1000:.1f}"  # noqa: E731  (MB -> GB, decimal, as in tab_speed)


def _speed_cells(v: dict, nd: int = 2) -> str:
    lo, hi = v["total_s_per_h_ci95"]
    return f"{f2(v['total_s_per_h_median'], nd=nd)} & [{f2(lo, nd=nd)}, {f2(hi, nd=nd)}]"


def tab_bench_pyannote(exp: Path, out: Path, recs: dict) -> None:
    """Table 1 of the short paper: diarizers alone (R1 speeds + C7 pyannote 3.1 speed; D1 / fork DER)."""
    r1 = load(exp / UPSTREAM_FOLDER / "results.json")["analysis"]
    V, ident, der1 = r1["variants"], r1["identity_vs_stock"], r1["der"]
    p31 = load(exp / C7_FOLDER / "speed.json")["summary"]["diarization_only"]["diar-pyannote31"]
    der = {}
    for tag, _ in CORPORA:
        der[tag] = {"c1": ds_pooled(load(exp / FORK_FOLDERS[tag] / "metrics.json")),
                    "p31": ds_pooled(load(exp / recs[("whisperx-pyannote31", tag)]["exp"] / "der.json"))}

    def err(which: str) -> str:
        return (" & ".join(f2(der[t][which]["der_c0"]) for t, _ in CORPORA) + " & "
                + " / ".join(f"{der[t][which]['count']['exact_rate']:.0f}" for t, _ in CORPORA))

    def same(n_id: str) -> str:
        return r"\multicolumn{4}{c}{= stock (RTTM byte-identical on " + n_id + " files)}"

    def n_id(vid: str) -> str:
        i = ident[vid]
        return f"{i['tier']['identical'] + i['smoke']['identical']}/{i['tier']['n'] + i['smoke']['n']}"

    def perf(v: dict, fp: Optional[float], bold: bool = False) -> str:
        med = f2(v["total_s_per_h_median"])
        lo, hi = v["total_s_per_h_ci95"]
        med = rf"\textbf{{{med}}}" if bold else med
        return f"{med} & [{f2(lo)}, {f2(hi)}] & {f2(fp, nd=1)} & {GB(v['torch_peak_vram_mb'])}"

    fpath = lambda vid: V[vid]["file_path_pass"]["total_s_per_h"]  # noqa: E731
    fp16 = V["pr1996-fp16"]
    note = (r"pyannote 3.1 and community-1 share tensor-identical segmentation and embedding weights and differ in clustering only. "
            r"File-path input was not timed for pyannote 3.1. PR \#1996's optional fp16 autocast (" + f2(fp16["total_s_per_h_median"])
            + r"\,\sph{} in the same run) is omitted: it covers the filterbank and produced NaN embeddings on this hardware "
            r"(pooled tier DER " + f2(der1["pr1996-fp16"]["pooled_with_ref"]) + " vs " + f2(der1["stock-4.0.7"]["pooled_with_ref"]) + ").")
    sources = (tt(f"{UPSTREAM_FOLDER}/results.json") + r" (community-1 rows), " + tt(f"{C7_FOLDER}/speed.json")
               + r" (pyannote 3.1), DER from the fork " + tt("metrics.json") + r" and the \sys{whisperx-pyannote31} "
               + tt("der.json") + r" folders of " + tt("_grid_d1_status.json") + ".")
    if STYLE == "aaai":
        # AAAI-27 (E6): all nine columns kept; at 9 pt with \tabcolsep 4pt the tabular is about 450 of the 504 pt of
        # \textwidth (Times metrics). The citations move from the row labels to the caption; "= stock" cells are shortened.
        def same_a(n: str) -> str:
            return r"\multicolumn{4}{c}{= stock (RTTM identical, " + n + " files)}"

        rows = [
            r"pyannote 3.1 & " + perf(p31, None) + " & " + err("p31") + r" \\",
            r"\midrule",
            r"community-1 stock 4.0.7 & " + perf(V["stock-4.0.7"], fpath("stock-4.0.7")) + " & " + err("c1") + r" \\",
            r"\quad + PR \#2048 & " + perf(V["pr2048"], fpath("pr2048")) + " & " + same_a(n_id("pr2048")) + r" \\",
            r"\quad + PR \#1996, fp32 & " + perf(V["pr1996-fp32"], fpath("pr1996-fp32")) + " & " + same_a(n_id("pr1996-fp32")) + r" \\",
            r"\textbf{community-1 fork (ours)} & " + perf(V["fork-fast-seg128"], fpath("fork-fast-seg128"), bold=True)
            + " & " + same_a(FORK_IDENTITY) + r" \\",
        ]
        # E8 (2026-10-28): short captions and notes, no source-file lists (the companion report maps every table to its
        # experiment record; main.tex says so once in the setup section). Long captions made the floats too tall for
        # their [t] slots and LaTeX deferred all of them behind the text.
        # 2026-11-14 (user): shorter caption for the 4-page workshop paper; the protocol details are in the setup section
        cap = (r"Diarization alone. Speed tier (" + tier_desc(exp) + r", RTX~5090): seconds of compute per audio hour in memory "
               r"(median of 5 passes, CI95) and on file-path input, and PyTorch peak memory (GB). Whole meetings: DER and exact "
               r"speaker-count rate (\%) on AliMeeting Eval / Test and AISHELL-4.")
        note_a = (r"pyannote 3.1 was not timed on file-path input. PR \#1996's optional fp16 autocast ("
                  + f2(fp16["total_s_per_h_median"]) + r"\,\sph) is omitted: it produced NaN embeddings on this "
                  r"hardware (pooled tier DER " + f2(der1["pr1996-fp16"]["pooled_with_ref"]) + " vs "
                  + f2(der1["stock-4.0.7"]["pooled_with_ref"]) + ").")
        head = [r"& \multicolumn{4}{c}{speed tier: s per audio hour; GB} & \multicolumn{4}{c}{whole meetings: DER (\%); exact count (\%)} \\",
                r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
                r"diarizer & in-mem. & CI95 & file path & torch & Eval & Test & AISHELL-4 & exact E / T / A4 \\"]
        write(out, "bench_pyannote.tex", table(cap, "tab:bench-pyannote", "l r l r r r r r l", head, rows, note_a, star=True, colsep="4pt"))
        return
    rows = [
        r"pyannote 3.1 \citep{pyannote31} & " + perf(p31, None) + " & " + err("p31") + r" \\",
        r"\midrule",
        r"community-1 stock 4.0.7 \citep{pyannote_community1} & " + perf(V["stock-4.0.7"], fpath("stock-4.0.7")) + " & " + err("c1") + r" \\",
        r"\quad + PR \#2048 \citep{pyannote_pr2048} & " + perf(V["pr2048"], fpath("pr2048")) + " & " + same(n_id("pr2048")) + r" \\",
        r"\quad + PR \#1996, fp32 \citep{pyannote_pr1996} & " + perf(V["pr1996-fp32"], fpath("pr1996-fp32")) + " & " + same(n_id("pr1996-fp32")) + r" \\",
        r"\textbf{community-1 fork, fast path (ours)} & " + perf(V["fork-fast-seg128"], fpath("fork-fast-seg128"), bold=True)
        + " & " + same(FORK_IDENTITY) + r" \\",
    ]
    cap = (r"Diarization alone. Performance on the speed tier (" + tier_desc(exp) + r", one RTX~5090): seconds of compute per audio "
           r"hour warm and in memory (median of 5 passes, bootstrap CI95 over files $\times$ passes), on file-path input (one "
           r"pass) and PyTorch peak memory in GB. Errors on whole meetings: DER (\%, collar 0, overlap scored) on AliMeeting "
           r"Eval / Test and AISHELL-4 test, and exact speaker-count rate (\%, Eval / Test / AISHELL-4). Sources: " + sources)
    head = [r"& \multicolumn{4}{c}{speed tier: s per audio hour, GB} & \multicolumn{4}{c}{whole meetings: DER (\%), exact count (\%)} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
            r"diarizer & in-memory & CI95 & file path & torch & AliMeeting Eval & AliMeeting Test & AISHELL-4 & exact E / T / A4 \\"]
    write(out, "bench_pyannote.tex", table(cap, "tab:bench-pyannote", "l r l r r r r r l", head, rows, note,
                                           size=r"\footnotesize", star=True))


def tab_bench_asr(exp: Path, out: Path, recs: dict, r4: Optional[dict] = None) -> None:
    """Table 2 of the short paper: the ASR stage alone (C7 stage timings; D1 CER; the R4 protocol-grade sequential row, else the
    single-run indicative one)."""
    e2e = load(exp / C7_FOLDER / "speed.json")["summary"]["e2e"]

    def asr(sid: str, bold: bool = False) -> str:
        e = e2e[sid]
        pp = e["per_pass_stages_s_per_h"]["asr_s"]
        med = f"{e['stages_s_per_h_median']['asr_s']:.1f}"
        med = rf"\textbf{{{med}}}" if bold else med
        return f"{med} & {min(pp):.1f}--{max(pp):.1f} & +{GB(e['nvidia_smi_peak_delta_mb'])}"

    def cer(sid: str) -> str:
        return " & ".join(f2(recs[(sid, t)]["cer"]) for t, _ in CORPORA)

    nm = r"\multicolumn{3}{c}{\todo{not measured}}"
    seq_src = ""
    seqr = ((r4 or {}).get("analysis") or {}).get("seqasr") or {}
    if seqr.get("status") == "ok":   # R4: protocol-grade sequential run on the speed tier replaces the single-run indicative row
        lo, hi = seqr["total_s_per_h_ci95"]
        mn, mx = seqr["total_s_per_h_min_max"]
        fb = seqr["n_fallback_segments_per_pass"]
        n_files, n_diff = seqr["n_files"], len(seqr.get("mismatches") or [])
        seq_cells = f"{seqr['total_s_per_h_median']:.1f} & {mn:.1f}--{mx:.1f} & +{GB(seqr['nvidia_smi_peak_delta_mb'])}"
        seq_note = (r"$^{a}$Sequential \texttt{WhisperModel.transcribe} (beam 5, word timestamps, every other default) on the speed tier under the "
                    r"same protocol (5 passes; median " + f"{seqr['total_s_per_h_median']:.1f}" + r"\,\sph, CI95 [" + f"{lo:.1f}, {hi:.1f}"
                    + r"]); its memory is CTranslate2's device memory over idle (torch not loaded). Its output is not identical across passes: "
                    r"the default temperature fallback re-decodes " + f"{min(fb)}--{max(fb)}" + r" segments per pass by sampling, so "
                    + f"{n_diff} of {n_files}" + r" files differ word for word while the " + f"{n_files - n_diff}"
                    + r" files without fallback are byte-identical. ")
        seq_src = ", " + tt(f"{R4_FOLDER}/results.json") + " (sequential row)"
    else:   # E9: the former single-run fallback on two private recordings was removed with the private data
        seq_cells, seq_note = nm, ""
    chunk = e2e["ours-wordassign"]["extras"]["chunking_s_per_h_median"]
    note = (seq_note + r"$^{b}$Includes " + f"{chunk:.1f}" + r"\,\sph{} of silero chunk planning on CPU. The sequential row has no CER "
            r"(not run on the corpora).")
    sources = tt(f"{C7_FOLDER}/speed.json") + r" (stages), " + tt("_grid_d1_status.json") + " (CER)" + seq_src + "."
    if STYLE == "aaai":
        # AAAI-27 (E6): all seven columns kept (about 430 of 504 pt at 9 pt, \tabcolsep 4pt); the citations and the long
        # configuration descriptions move from the row labels to the caption.
        rows = [
            r"faster-whisper 1.2.1, sequential (no batching)$^{a}$ & " + seq_cells + r" & -- & -- & -- \\",
            r"whisperX 3.8.6, batched (pyannote-segmentation VAD) & " + asr("whisperx-pyannote31") + " & " + cer("whisperx-pyannote31") + r" \\",
            r"faster-whisper batched, built-in VAD filter (ablation) & " + asr("ours-wordassign-vadfilter")
            + " & " + cer("ours-wordassign-vadfilter") + r" \\",
            r"\textbf{ours: faster-whisper batched, full coverage}$^{b}$ & " + asr("ours-wordassign", bold=True)
            + " & " + cer("ours-wordassign") + r" \\",
        ]
        cap = (r"ASR stage alone, Whisper large-v3 fp16 (batch 16 in every batched row): seconds of compute per audio hour of the "
               r"ASR stage on the speed tier (warm, in memory; median and min--max over 5 passes), \texttt{nvidia-smi} device memory "
               r"over idle (GB, peak of the whole run; CTranslate2 is invisible to the PyTorch counter) and whole-meeting CER (\%, "
               r"speakers ignored) on AliMeeting Eval / Test and AISHELL-4.")
        note_a = (r"$^{a}$Beam 5 with word timestamps; not run on the corpora, and not deterministic across passes (temperature "
                  r"fallback). $^{b}$Includes " + f"{chunk:.1f}" + r"\,\sph{} of silero chunk planning on CPU.")
        head = [r"& \multicolumn{3}{c}{ASR stage, speed tier} & \multicolumn{3}{c}{CER (\%), whole meetings} \\",
                r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
                r"ASR configuration & s/h & passes & mem. & Eval & Test & AISHELL-4 \\"]
        write(out, "bench_asr.tex", table(cap, "tab:bench-asr", "l r l r r r r", head, rows, note_a, star=True, colsep="4pt"))
        return
    rows = [  # user decision 2026-10-26: no placeholder row for an older whisperX production version
        r"faster-whisper 1.2.1 \citep{fasterwhisper}, sequential (no batching, word timestamps)$^{a}$ & " + seq_cells + r" & -- & -- & -- \\",
        r"whisperX 3.8.6 \citep{bain2023whisperx}, batched ASR stage (pyannote-segmentation VAD) & " + asr("whisperx-pyannote31")
        + " & " + cer("whisperx-pyannote31") + r" \\",
        r"faster-whisper batched, built-in silero VAD filter (\sys{-vadfilter} ablation) & " + asr("ours-wordassign-vadfilter")
        + " & " + cer("ours-wordassign-vadfilter") + r" \\",
        r"\textbf{ours: faster-whisper batched, full-coverage chunking}$^{b}$ & " + asr("ours-wordassign", bold=True)
        + " & " + cer("ours-wordassign") + r" \\",
    ]
    cap = (r"ASR stage alone, Whisper large-v3 fp16 (batch 16 in every batched row). Performance: seconds of compute per audio hour of "
           r"the ASR stage inside the end-to-end speed-protocol run (speed tier, warm, in memory; median and min--max over 5 passes) "
           r"and \texttt{nvidia-smi} device memory over idle in GB (peak of the whole pipeline run, an upper bound for the ASR stage; "
           r"CTranslate2 is invisible to the PyTorch counter). Errors: whole-meeting CER (\%, speakers ignored) on AliMeeting Eval / "
           r"Test and AISHELL-4 test. Sources: " + sources)
    head = [r"& \multicolumn{3}{c}{ASR stage, speed tier} & \multicolumn{3}{c}{CER (\%), whole meetings} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
            r"ASR configuration & s/h & passes & device mem. & AliMeeting Eval & AliMeeting Test & AISHELL-4 \\"]
    write(out, "bench_asr.tex", table(cap, "tab:bench-asr", "l r l r r r r", head, rows, note, size=r"\footnotesize", star=True))


def tab_bench_combined(exp: Path, out: Path, recs: dict, r4: Optional[dict] = None) -> dict:
    """Table 3 of the short paper: combined pipelines (C7 + R3 speeds, R4 Whisper cascades; D1 errors). Returns R3 numbers for the text."""
    s = load(exp / C7_FOLDER / "speed.json")["summary"]
    r3 = load(exp / R3_FOLDER / "results.json")["analysis"]
    e2e, cas, b = s["e2e"], s["cascades"], r3["blocks"]
    a4 = (r4 or {}).get("analysis") or {}
    r4c = a4.get("cascades") or {}

    def perf(v: dict, torch_key: str = "torch_peak_vram_mb", bold: bool = False) -> str:
        lo, hi = v["total_s_per_h_ci95"]
        med = f"{v['total_s_per_h_median']:.1f}"
        med = rf"\textbf{{{med}}}" if bold else med
        return f"{med} & [{lo:.1f}, {hi:.1f}] & {GB(v[torch_key])}"

    def err(sid: str) -> str:
        cells = [f"{f2(recs[(sid, t)]['cpcer'])} & {f2(recs[(sid, t)]['delta_cp'], signed=True)}" for t, _ in CORPORA]
        cells.append(" & ".join(f2(recs[(sid, t)]["der_c0"]) for t, _ in CORPORA))
        return " & ".join(cells)

    def err_opt(sid: str) -> str:   # like err(), but "--" where a cell was not run (D1 ran diarizen-large-whisper on AliMeeting Eval only)
        cells = [(f"{f2(recs[(sid, t)]['cpcer'])} & {f2(recs[(sid, t)]['delta_cp'], signed=True)}" if (sid, t) in recs else "-- & --")
                 for t, _ in CORPORA]
        cells.append(" & ".join(f2(recs[(sid, t)]["der_c0"]) if (sid, t) in recs else "--" for t, _ in CORPORA))
        return " & ".join(cells)

    idn = r3["identity"]["whisperx-pyannote31-pr1996"]
    ctl = idn.get("vs_control") or idn.get("vs_c7")  # counts vs the unpatched control block (RTTM / words / segments)
    same = (r"\multicolumn{9}{c}{identical to the production row (RTTM, words and segments byte-identical on "
            + f"{ctl['rttm_identical']}/{ctl['n']}" + " tier files)}")
    whisper_casc: list[str] = []   # R4: per-span Whisper cascades (the rows that did not exist before)
    c_note = ""
    if r4c.get("ours-segasr-whisper", {}).get("total_s_per_h_median") is not None:
        oc, dc = r4c["ours-segasr-whisper"], r4c["diarizen-large-whisper"]
        whisper_casc = [
            r"DiariZen-large + per-span Whisper (cascade)$^{c}$ & " + perf(dc, "torch_peak_vram_mb_diar") + " & " + err_opt("diarizen-large-whisper") + r" \\",
            r"community-1 fork + per-span Whisper (ours, cascade)$^{c}$ & " + perf(oc, "torch_peak_vram_mb_diar") + " & " + err_opt("ours-segasr-whisper") + r" \\",
            r"\midrule",
        ]
        c_note = (r" $^{c}$Per-span Whisper cascades (" + tt(f"{R4_FOLDER}/results.json") + r"): sequential \texttt{WhisperModel.transcribe} (beam 5) on "
                  r"the same merged turns; diarization + ASR = " + f"{dc['diar_total_s_per_h_median']:.1f} + {dc['asr_total_s_per_h_median']:.1f}"
                  r" and " + f"{oc['diar_total_s_per_h_median']:.2f} + {oc['asr_total_s_per_h_median']:.1f}" + r"\,\sph. Sequential Whisper is not "
                  r"deterministic across passes (temperature fallback), so these rows carry the CI but no identity claim; DiariZen + Whisper was "
                  r"run on AliMeeting Eval only.")
    rep_note = ""
    san = a4.get("sanity") or {}
    if san.get("sanity-ours-wordassign", {}).get("status") == "ok" and san.get("sanity-diar-fork-fast", {}).get("status") == "ok":
        so, sf = san["sanity-ours-wordassign"], san["sanity-diar-fork-fast"]
        rep_note = (r" A final run after an NVIDIA driver update (" + f"{so['c7']['driver']} $\\rightarrow$ {a4.get('driver_version')}" + r") reproduced the "
                    r"ours row at " + f"{so['total_s_per_h_median']:.1f}" + r"\,\sph{} (" + f"{so['delta_vs_c7_pct']:+.1f}" + r"\,\%) and the fork's "
                    r"diarization at " + f"{sf['total_s_per_h_median']:.2f}" + r" (" + f"{sf['delta_vs_c7_pct']:+.1f}" + r"\,\%).")
    cmp = r3["comparison"]
    base = b["whisperx-pyannote31-base407"]
    result = {"best": cmp["best_patched"]["total_s_per_h"], "ratio": cmp["ratio_best_patched_over_ours"],
              "nondiar": cmp["best_patched_non_diarization_s_per_h"], "ours": cmp["ours_s_per_h"], "ctrl": cmp["control_s_per_h"],
              "ctrl_ratio": cmp["ratio_control_over_ours"], "zero_ratio": cmp["best_patched_non_diarization_s_per_h"] / cmp["ours_s_per_h"],
              "diar_pr1996": cmp["best_patched_diar_s_per_h"], "mem_pr1996": b["whisperx-pyannote31-pr1996"]["torch_peak_vram_mb"],
              "smi_pr1996": b["whisperx-pyannote31-pr1996"]["nvidia_smi_peak_delta_mb"],
              "saved": b["whisperx-pyannote31-pr1996"]["saved_s_per_h_vs_control"],
              "pr2048": b["whisperx-pyannote31-pr2048"]["total_s_per_h_median"],
              "asr_wx": base["stages_s_per_h_median"]["asr_s"], "align_wx": base["extras"]["align_s_per_h_median"],
              "diar_wx": base["stages_s_per_h_median"]["diar_s"], "diar_ours": cmp["ours_diar_s_per_h"]}
    if STYLE == "aaai":
        # AAAI-27 (E6): the 13 generic columns do not fit \textwidth at 9 pt, so the table is split, not trimmed: speed
        # and memory in a single-column table (about 205 of 238 pt at \tabcolsep 3pt), the error columns in a table*
        # (about 430 of 504 pt). Same rows in the same order, same cells, same sources.
        has_casc = bool(whisper_casc)
        spd_rows: list[str] = []
        err_rows: list[str] = []

        def both(label: str, perf_cells: str, err_cells: str) -> None:
            spd_rows.append(f"{label} & {perf_cells}" + r" \\")
            err_rows.append(f"{label} & {err_cells}" + r" \\")

        def same_a(block: str, key: str) -> str:   # E7: every R3 patched block is byte-identical to its unpatched stack
            c = r3["identity"][block][key]
            return r"\multicolumn{9}{c}{= unpatched row (outputs byte-identical, " + f"{c['rttm_identical']}/{c['n']}" + " tier files)}"

        both("whisperX + pyannote 3.1", perf(e2e["whisperx-pyannote31"]), err("whisperx-pyannote31"))
        both(r"\quad + PR \#2048", perf(b["whisperx-pyannote31-pr2048"]), same_a("whisperx-pyannote31-pr2048", "vs_control"))
        both(r"\quad + PR \#1996, fp32", perf(b["whisperx-pyannote31-pr1996"]), same_a("whisperx-pyannote31-pr1996", "vs_control"))
        both("whisperX + community-1", perf(e2e["whisperx-community1"]), err("whisperx-community1"))
        both(r"\quad + PR \#1996, fp32", perf(b["whisperx-community1-pr1996"]), same_a("whisperx-community1-pr1996", "vs_c7"))
        for lst, n in ((spd_rows, 4), (err_rows, 10)):
            lst += [r"\midrule", rf"\multicolumn{{{n}}}{{l}}{{\emph{{cascades: ASR per merged diarized turn}}}} \\"]
        if has_casc:
            both(r"DiariZen + Whisper$^{c}$", perf(dc, "torch_peak_vram_mb_diar"), err_opt("diarizen-large-whisper"))
            both(r"fork + Whisper (ours)$^{c}$", perf(oc, "torch_peak_vram_mb_diar"), err_opt("ours-segasr-whisper"))
        both("DiariZen + Paraformer", perf(cas["diarizen-large-para"], "torch_peak_vram_mb_diar"), err("diarizen-large-para"))
        both("fork + Paraformer (ours)", perf(cas["ours-segasr-para"], "torch_peak_vram_mb_diar"), err("ours-segasr-para"))
        for lst in (spd_rows, err_rows):
            lst.append(r"\midrule")
        both(r"\textbf{ours (word assignment)}", perf(e2e["ours-wordassign"], bold=True), err("ours-wordassign"))
        cap_s = (r"Combined pipelines on the speed tier (warm, in memory): seconds of compute per audio hour (median of 5 passes, "
                 r"bootstrap CI95) and PyTorch peak memory (GB). Row 1 is the production stack (whisperX 3.8.6 + pyannote 3.1); the "
                 r"indented rows apply the pull request to pyannote. A cascade runs the ASR engine named on the merged turns of the "
                 r"diarizer named; its time is the sum of the two runs and its GB the diarization peak. ours = batched faster-whisper "
                 r"+ community-1 fork + word assignment.")
        note_s = (r"$^{c}$Sequential Whisper (beam 5) per merged turn, not deterministic across passes; DiariZen + Whisper was run "
                  r"on AliMeeting Eval only." if has_casc else "")
        head_s = [r"& \multicolumn{3}{c}{speed tier} \\", r"\cmidrule(lr){2-4}", r"system & s/h & CI95 & GB \\"]
        write(out, "bench_combined.tex", table(cap_s, "tab:bench-combined", "l r l r", head_s, spd_rows, note_s, colsep="3pt"))
        cap_e = (r"Combined pipelines, whole meetings without registration (rows as in Table~\ref{tab:bench-combined}): pooled "
                 r"\cpcer{} and attribution cost \Dcp{} = \cpcer{} $-$ CER (\%) on AliMeeting Eval / Test and AISHELL-4, and DER "
                 r"(\%) of each system's own RTTM. Whisper rows share the large-v3 weights, Paraformer rows Paraformer-large; "
                 r"across engines only \Dcp{} is comparable.")
        note_e = (r"A negative \Dcp{} is legitimate under overlap (CER concatenates in start order)."
                  + (r" $^{c}$Per-span Whisper cascades (Table~\ref{tab:bench-combined}); DiariZen + Whisper on AliMeeting "
                     r"Eval only." if has_casc else ""))
        head_e = [r"& \multicolumn{2}{c}{AliMeeting Eval} & \multicolumn{2}{c}{AliMeeting Test} & \multicolumn{2}{c}{AISHELL-4} & "
                  r"\multicolumn{3}{c}{DER (\%)} \\",
                  r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}",
                  r"system & cpCER & \Dcp & cpCER & \Dcp & cpCER & \Dcp & Eval & Test & A4 \\"]
        write(out, "bench_combined_err.tex", table(cap_e, "tab:bench-combined-err", "l rr rr rr rrr", head_e, err_rows, note_e, star=True))
        return result
    rows = [
        r"whisperX 3.8.6 + pyannote 3.1 (production) & " + perf(e2e["whisperx-pyannote31"]) + " & " + err("whisperx-pyannote31") + r" \\",
        r"\quad + PR \#1996, fp32 \citep{pyannote_pr1996} & " + perf(b["whisperx-pyannote31-pr1996"]) + " & " + same + r" \\",
        r"whisperX 3.8.6 + community-1 stock & " + perf(e2e["whisperx-community1"]) + " & " + err("whisperx-community1") + r" \\",
        r"\midrule",
        *whisper_casc,
        r"DiariZen-large + Paraformer (cascade) & " + perf(cas["diarizen-large-para"], "torch_peak_vram_mb_diar") + " & " + err("diarizen-large-para") + r" \\",
        r"community-1 fork + Paraformer (ours, cascade) & " + perf(cas["ours-segasr-para"], "torch_peak_vram_mb_diar") + " & " + err("ours-segasr-para") + r" \\",
        r"\midrule",
        r"\textbf{ours: faster-whisper + fork + word assignment} & " + perf(e2e["ours-wordassign"], bold=True) + " & " + err("ours-wordassign") + r" \\",
    ]
    cap = (r"Combined pipelines. Performance on the speed tier (warm, in memory, median of 5 passes with bootstrap CI95, PyTorch "
           r"peak memory in GB). Errors on whole meetings without registration: pooled \cpcer{} and attribution cost \Dcp{} = "
           r"\cpcer{} $-$ CER (\%) on AliMeeting Eval / Test and AISHELL-4 test, and DER (\%) of each system's own RTTM. Whisper "
           r"rows share the large-v3 weights, Paraformer rows share Paraformer-large; across engines only \Dcp{} is comparable. "
           r"Sources: " + tt(f"{C7_FOLDER}/speed.json") + ", " + tt(f"{R3_FOLDER}/results.json") + r" (patched row), "
           + (tt(f"{R4_FOLDER}/results.json") + r" (Whisper cascades), " if whisper_casc else "") + tt("_grid_d1_status.json") + " (errors).")
    head = [r"& \multicolumn{3}{c}{speed tier} & \multicolumn{2}{c}{AliMeeting Eval} & \multicolumn{2}{c}{AliMeeting Test} & "
            r"\multicolumn{2}{c}{AISHELL-4} & \multicolumn{3}{c}{DER (\%)} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}\cmidrule(lr){11-13}",
            r"system & total s/h & CI95 & torch & cpCER & \Dcp & cpCER & \Dcp & cpCER & \Dcp & Eval & Test & A4 \\"]
    note = (r"Cascade timings are the sum of separate diarization and ASR runs (adjacent same-speaker turns merged at gaps "
            r"$\le 1$\,s; Paraformer is Mandarin-only, so its tier timing is timing-only) and their torch column is the diarization "
            r"run's peak. A negative \Dcp{} is legitimate under overlap (CER concatenates in start order). The patched row's outputs "
            r"are byte-identical to the production row, so its error columns are those of the production row." + c_note + rep_note)
    write(out, "bench_combined.tex", table(cap, "tab:bench-combined", "l r l r rr rr rr rrr", head, rows, note,
                                           size=r"\footnotesize", star=True))
    return result


LONGFILE_ROWS = [  # R4 block 3 ids in results.json["analysis"]["longfile"], row labels
    ("longfile-stock-4.0.7", "stock 4.0.7"),
    ("longfile-pr2048", r"\quad + PR \#2048 \citep{pyannote_pr2048}"),
    ("longfile-pr1996-fp32", r"\quad + PR \#1996, fp32 \citep{pyannote_pr1996}"),
    ("longfile-fork-fast-seg128", r"\textbf{community-1 fork (fast, seg.\ batch 128)}"),
]
LONGFILE_AAAI_LABELS = {  # short row labels of the AAAI single-column version (fp32 / fast path stated in the caption)
    "longfile-stock-4.0.7": "stock 4.0.7", "longfile-pr2048": r"\quad + PR \#2048", "longfile-pr1996-fp32": r"\quad + PR \#1996",
    "longfile-fork-fast-seg128": r"\textbf{fork (ours)}"}


def longfile_diff(run_dir: Optional[Path]) -> dict:
    """RTTM lines of the fork vs stock on the long file (E9: read from the run folder, never hard-coded) and the lead
    diagnosis ``rttm/lead_diag/diag.json`` (fast path at segmentation batch 32 / legacy path) when it exists."""
    res: dict = {"n_lines": None, "n_differ": None, "one_frame": False, "shift_ms": None, "diag": None}
    if run_dir is None:
        return res

    def lines(p: Path) -> list[tuple[float, float, str]]:
        out = []
        for ln in p.read_text(encoding="utf-8").splitlines():
            f = ln.split()
            if len(f) >= 8 and f[0] == "SPEAKER":
                out.append((round(float(f[3]), 3), round(float(f[4]), 3), f[7]))
        return out

    stock = run_dir / "rttm" / "longfile-stock-4.0.7" / "speedtier_concat.rttm"
    fork = run_dir / "rttm" / "longfile-fork-fast-seg128" / "speedtier_concat.rttm"
    if stock.is_file() and fork.is_file():
        s, k = lines(stock), lines(fork)
        d1, d2 = sorted(set(s) - set(k)), sorted(set(k) - set(s))
        res.update(n_lines=len(s), n_differ=max(len(d1), len(d2)))
        if len(d1) == 1 and len(d2) == 1 and d1[0][2] == d2[0][2]:
            a, b = d1[0], d2[0]
            ds, de = abs(b[0] - a[0]), abs((b[0] + b[1]) - (a[0] + a[1]))
            res["one_frame"] = (ds <= 0.02 and de <= 0.001) or (de <= 0.02 and ds <= 0.001)   # one 16.875 ms segmentation frame
            res["shift_ms"] = round(max(ds, de) * 1000)
    diag = run_dir / "rttm" / "lead_diag" / "diag.json"
    if diag.is_file():
        res["diag"] = load(diag)
    return res


def tab_longfile(exp: Path, out: Path, r4: Optional[dict]) -> Optional[dict]:
    """Small table of the short paper: long-file scaling (R4 block 3; one ~2.5 h file, diarization only, 3 passes + file-path pass)."""
    A = (r4 or {}).get("analysis") or {}
    lf = A.get("longfile") or {}
    if any((lf.get(b) or {}).get("status") not in ("ok", "oom", "oom_crash") for b, _ in LONGFILE_ROWS):
        write(out, "longfile.tex", pending("R4 long-file block"))
        return None
    man = A.get("longfile_manifest") or {}
    run_dir = Path(((r4 or {}).get("longfile_source") or {}).get("exp_dir") or (exp / R4_FOLDER))   # E9: the public-only long-file run
    if not run_dir.is_dir():   # the record holds the path of the machine that ran it: fall back to the same folder under --experiments
        run_dir = exp / re.split(r"[\\/]", str(run_dir))[-1]
    dd = longfile_diff(run_dir if run_dir.is_dir() else None)
    a_ok = ((dd.get("diag") or {}).get("A_fast_seg32") or {}).get("identical_to_stock")
    if dd["n_differ"]:
        core = (f"One of {thou(dd['n_lines'])} lines: a boundary moved by one segmentation frame ({dd['shift_ms']}" + r"\,ms)" if dd["one_frame"]
                else f"{dd['n_differ']} of {thou(dd['n_lines'])} lines differ")
        diff_note = (r"$^{a}$" + core + (r" --- lever E (segmentation batch 128); the fast embedding path at batch 32 is byte-identical "
                                          r"to stock on this file" if a_ok else "") + ". ")
        diff_note_a = (r"$^{a}$" + core + (r" under segmentation batch 128 (lever E); the fast embedding path alone is byte-identical" if a_ok else "") + ". ")
        ident_cell = f"{dd['n_differ']} line" + ("s" if dd["n_differ"] != 1 else "") + r"$^{a}$"
    else:
        diff_note = diff_note_a = ""
        ident_cell = "differs"
    try:
        total_mb = int(str(r4["environment"]["gpu"]["nvidia_smi"][2]).split()[0])
    except (KeyError, IndexError, ValueError, TypeError):
        total_mb = 32607
    pr = lf["longfile-pr1996-fp32"]
    fork = lf["longfile-fork-fast-seg128"]
    rows, rows_a = [], []
    for bid, label in LONGFILE_ROWS:
        v = lf[bid]
        fp = v.get("file_path") or {}
        fp_cell = "--" if not fp else ("OOM" if fp.get("oom") else f"{fp['s_per_h']:.1f}")
        med = "OOM" if v.get("s_per_h_median") is None else f"{v['s_per_h_median']:.1f}"
        if bid == "longfile-fork-fast-seg128":
            med = rf"\textbf{{{med}}}"
        if bid == "longfile-stock-4.0.7":
            ident = "(reference)"
        else:
            ident = "yes" if v.get("rttm_identical_to_stock") else ident_cell
        tier = f"{v['r1_tier']['in_memory_s_per_h_median']:.1f}"
        rows.append(f"{label} & {med} & {tier} & {GB(v['torch_peak_vram_mb'])} & {fp_cell} & {ident} " + r"\\")
        rows_a.append(f"{LONGFILE_AAAI_LABELS[bid]} & {med} & {tier} & {fp_cell} & {GB(v['torch_peak_vram_mb'])} & "
                      f"{'(ref.)' if bid == 'longfile-stock-4.0.7' else ident} " + r"\\")
    note = (diff_note +
            r"PR~\#1996 did not run out of memory but reached " + f"{GB(pr['torch_peak_vram_mb'])}" + r"\,GB (" + f"{GB(pr['torch_max_reserved_mb'])}"
            + r"\,GB reserved, " + f"{GB(pr['nvidia_smi_peak_mb'])} of {GB(total_mb)}" + r"\,GB on the device), within "
            + f"{(total_mb - pr['nvidia_smi_peak_mb']) / 1000:.1f}" + r"\,GB of the card; its peak grows linearly with file length.")
    if STYLE == "aaai":
        # AAAI-27 (E6): all six columns kept in a single-column table (about 205 of 238 pt at 9 pt, \tabcolsep 3pt): the
        # columns are reordered (s/h first), the labels shortened (fp32 and "fast path, segmentation batch 128" in the caption).
        cap = (r"Long-file scaling, diarization only, on one " + f"{man.get('duration_h', 2.95):.2f}" + r"-h recording (the speed tier "
               r"concatenated, " + f"{fork.get('n_speakers', 18)}" + r" speakers): seconds of compute per audio hour in memory (median "
               r"of 3 passes) next to the speed-tier medians of Table~\ref{tab:bench-pyannote}, one file-path pass, PyTorch peak "
               r"memory (GB) and RTTM identity with stock 4.0.7 on this file (PR \#1996 in fp32; fork = released fast path).")
        note_a = (diff_note_a + r"PR~\#1996 reached " + f"{GB(pr['nvidia_smi_peak_mb'])} of {GB(total_mb)}"
                  + r"\,GB on the device; its peak grows with file length.")
        head = [r"& \multicolumn{3}{c}{s per audio hour} & & \\", r"\cmidrule(lr){2-4}",
                r"variant & 3-h file & tier & file path & GB & = stock \\"]
        write(out, "longfile.tex", table(cap, "tab:longfile", "l r r r r l", head, rows_a, note_a, colsep="3pt"))
        return {"total_mb": total_mb}
    cap = (r"Long-file scaling: diarization only on one " + f"{man.get('duration_h', 2.95):.2f}" + r"-h recording (the speed tier concatenated, "
           f"{fork.get('n_speakers', 18)}" + r" speakers), warm, in memory, median of 3 passes (\sph); the speed-tier medians of "
           r"Table~\ref{tab:bench-pyannote} for comparison; PyTorch peak memory (GB); one file-path (undecoded) pass (\sph); RTTM identity with "
           r"stock on this file. Source: " + tt(f"{R4_FOLDER}/results.json") + ".")
    head = [r"pyannote variant & " + f"{man.get('duration_h', 0):.2f}" + r"-h file & speed tier & torch & file path & = stock \\"]
    write(out, "longfile.tex", table(cap, "tab:longfile", "l r r r r l", head, rows, note, size=r"\footnotesize"))
    return {"total_mb": total_mb}


# ----------------------------------------------------------------------------------------------- second GPU (E10)
GPU2_FOLDER = "20261113-pro6000_gpu_comparison"   # written by scripts/compare_gpus.py (+ asr_cross_gpu_diff.txt)


def tab_second_gpu(exp: Path, out: Path) -> list[str]:
    """E10 (2026-11-13): the speed protocol repeated on a second machine (RTX PRO 6000). Small table for the short generic
    paper (tables/second_gpu.tex) and the macros quoted in its text (returned, appended to numbers.tex)."""
    p = exp / GPU2_FOLDER / "gpu_comparison.json"
    if not p.is_file():
        write(out, "second_gpu.tex", pending("second-GPU comparison (scripts/compare_gpus.py)"))
        return []
    d = load(p)
    R = {(r["group"], r["label"]): r for r in d["rows"]}
    r1 = lambda lab: R[("Upstream PRs (R1)", lab)]  # noqa: E731
    c7 = lambda lab: R[("End to end (C7)", lab)]  # noqa: E731
    r3 = lambda lab: R[("whisperX + PRs (R3)", lab)]  # noqa: E731
    lf = lambda lab: next(r for (g, l), r in R.items() if g.startswith("R4 long file") and l == lab)  # noqa: E731
    stock, fork = r1("stock 4.0.7"), r1("fork, seg batch 128 (released)")
    wx, ours = c7("whisperX 3.8.6 + pyannote 3.1 (production)"), c7("ours: faster-whisper batched + fork + word assignment")
    wx3, pr3, ours3 = r3("whisperX + pyannote 3.1, stock"), r3("whisperX + pyannote 3.1 + PR #1996"), r3("ours (same run)")
    lstock, lfork = lf("stock 4.0.7"), lf("fork (released fast path)")

    def row(label: str, r: dict, ref: Optional[dict], key: str = "sph", nd: int = 2, bold: bool = False) -> str:
        a, b = r["a"][key], r["b"][key]
        cells = [f"{a:.{nd}f}", f"{b:.{nd}f}"]
        cells += ["(ref.)", "(ref.)"] if ref is None else [f"{ref['a'][key] / a:.2f}" + r"$\times$", f"{ref['b'][key] / b:.2f}" + r"$\times$"]
        if bold:
            label, cells = rf"\textbf{{{label}}}", [rf"\textbf{{{c}}}" for c in cells]
        return f"{label} & " + " & ".join(cells) + r" \\"

    block = lambda t: r"\multicolumn{5}{l}{\emph{" + t + r"}} \\"  # noqa: E731
    fork_lab = "fork (ours)" if STYLE == "aaai" else "community-1 fork (ours)"
    fp_head = "Diarization, file-path input" if STYLE == "aaai" else "Diarization, file-path input (one pass)"
    rows = [block("Diarization, in memory"),
            row("stock 4.0.7", stock, None),
            row(r"\quad + PR \#2048", r1("+ PR #2048"), stock),
            row(r"\quad + PR \#1996, fp32", r1("+ PR #1996, fp32"), stock),
            row(fork_lab, fork, stock, bold=True),
            r"\midrule", block(fp_head),
            row("stock 4.0.7", stock, None, key="file_path", nd=1),
            row(fork_lab, fork, stock, key="file_path", nd=1, bold=True),
            r"\midrule", block(f"Diarization, one {d['tier']['hours']:.2f}-h file"),
            row("stock 4.0.7", lstock, None, nd=1),
            row(fork_lab, lfork, lstock, nd=1, bold=True),
            r"\midrule", block("End to end"),
            row("whisperX + pyannote 3.1", wx, None, nd=1),
            row(r"\quad + PR \#1996, fp32$^{a}$", pr3, wx3, nd=1),
            row("ours", ours, wx, nd=1, bold=True)]
    ident = {i["label"]: i for i in d["identity"]}
    diar_ok = all(v["identical"] == v["n"] for k, v in ident.items() if "RTTM" in k and "DiariZen" not in k)
    n_tier = ident["R1 fork RTTM"]["n"]
    note = (r"$^{a}$From the run that patches whisperX (its unpatched control: " + f"{wx3['a']['sph']:.1f} / {wx3['b']['sph']:.1f}" + r"\,\sph). "
            + (r"The RTTMs of stock, both pull requests, the fork and pyannote~3.1 are byte-identical across the two GPUs on "
               + f"{n_tier}/{n_tier} tier files"
               + (", the fork's also on the long file" if d.get("longfile_fork_rttm_identical_across_gpus") else "") + "."
               if diar_ok else pending("cross-GPU RTTM identity differs: see gpu_comparison.md")))
    cap = (r"The speed protocol repeated on a second machine: RTX~5090 (Windows, driver " + str(d["a"]["gpu"][1]) + r") against "
           r"RTX~PRO~6000 Blackwell (Linux, driver " + str(d["b"]["gpu"][1]) + r"), same code, weights, torch and CTranslate2 builds. "
           r"Seconds of compute per audio hour and speed-up over the reference row of each block. Source: "
           + tt(f"{GPU2_FOLDER}/gpu_comparison.json") + ".")
    head = [r"& \multicolumn{2}{c}{s per audio hour} & \multicolumn{2}{c}{speed-up} \\", r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
            r"system & 5090 & PRO 6000 & 5090 & PRO 6000 \\"]
    if STYLE == "aaai":   # AAAI-27 kit: 9 pt, caption below, no source list (the sources are in the companion report)
        cap = (r"The speed protocol on two machines, RTX~5090 (Windows) and RTX~PRO~6000 Blackwell (Linux), with the same code, "
               r"weights, torch and CTranslate2 builds: seconds of compute per audio hour (warm, in memory unless stated; median "
               r"of 5 passes, 3 on the long file) and speed-up over the first row of each block.")
        write(out, "second_gpu.tex", table(cap, "tab:second-gpu", "l r r r r", head, rows, note, colsep="2pt"))
    else:
        write(out, "second_gpu.tex", table(cap, "tab:second-gpu", "l r r r r", head, rows, note, size=r"\footnotesize"))

    st = {(s["system"], s["stage"]): s for s in d["stages"]}
    al = st[("whisperX + pyannote 3.1 (C7)", "align_s (part of the above)")]
    ratios = [r["ratio_b_over_a"] for r in d["rows"] if r.get("ratio_b_over_a") is not None]
    L = ["% E10 second GPU, RTX PRO 6000 (" + GPU2_FOLDER + "/gpu_comparison.json; word differences from asr_cross_gpu_diff.txt)",
         macro("gtwoSphStock", f"{stock['b']['sph']:.2f}"), macro("gtwoSphFork", f"{fork['b']['sph']:.2f}"),
         macro("gtwoXFork", f"{stock['b']['sph'] / fork['b']['sph']:.2f}"),
         macro("gtwoFpStock", f"{stock['b']['file_path']:.1f}"), macro("gtwoFpFork", f"{fork['b']['file_path']:.1f}"),
         macro("gtwoFpGain", f"{stock['b']['file_path'] / fork['b']['file_path']:.1f}"),
         macro("gtwoSpeedOurs", f"{ours['b']['sph']:.1f}"), macro("gtwoSpeedWx", f"{wx['b']['sph']:.1f}"),
         macro("gtwoSpeedupEtoE", f"{wx['b']['sph'] / ours['b']['sph']:.2f}"),
         macro("gtwoRthreeBest", f"{pr3['b']['sph']:.1f}"), macro("gtwoRthreeOurs", f"{ours3['b']['sph']:.1f}"),
         macro("gtwoRthreeRatio", f"{pr3['b']['sph'] / ours3['b']['sph']:.2f}"),
         macro("gtwoRthreeDisjoint", "yes" if ours3["b"]["ci"][1] < pr3["b"]["ci"][0] else "no"),
         macro("gtwoLongX", f"{lstock['b']['sph'] / lfork['b']['sph']:.2f}"),
         macro("gtwoAlignA", f"{al['a']:.1f}"), macro("gtwoAlignB", f"{al['b']:.1f}"),
         macro("gtwoRatioMin", f"{min(ratios):.2f}"), macro("gtwoRatioMax", f"{max(ratios):.2f}")]
    # stage time on the second machine as a fraction of the RTX 5090 time (stock and fork instrumented passes; whisperX alignment)
    emb = [s["b"] / s["a"] for s in d["stages"] if s["stage"] == "emb_s"]
    clu = [s["b"] / s["a"] for s in d["stages"] if s["stage"] == "clu_s"]
    L += [macro("gtwoEmbLo", f"{min(emb):.2f}"), macro("gtwoEmbHi", f"{max(emb):.2f}"),
          macro("gtwoCluLo", f"{min(clu):.2f}"), macro("gtwoCluHi", f"{max(clu):.2f}"),
          macro("gtwoAlignRatio", f"{al['b'] / al['a']:.2f}"),
          macro("gtwoFpStockRatio", f"{stock['b']['file_path'] / stock['a']['file_path']:.2f}")]
    diff = exp / GPU2_FOLDER / "asr_cross_gpu_diff.txt"
    if diff.is_file():
        import re
        txt = diff.read_text(encoding="utf-8")
        m = re.search(r"whisperx-pyannote31-base407\n(?:  .*\n)*?  TOTAL\s+words\s+(\d+)\s+edit dist (\d+) \(([\d.]+) %\)\s+speaker same ([\d.]+) %", txt)
        if m:
            L += [macro("gtwoWordsTotal", thou(int(m.group(1)))), macro("gtwoWordsDiff", m.group(2)),
                  macro("gtwoWordsPct", m.group(3)), macro("gtwoWordsSpk", m.group(4))]
    return L


def tab_bench_combined_short(out: Path) -> None:
    """4-page AAAI short paper: ONE full-width combined table = the speed columns (s/h, CI95) of bench_combined.tex next to the
    error columns of bench_combined_err.tex (same rows, read back from the two generated files so the numbers cannot diverge).
    The PyTorch-memory column and two patched rows (PR #2048; community-1 + PR #1996) are left to the two full tables."""
    if STYLE != "aaai":
        return

    def body(name: str) -> list[str]:
        lines = (out / name).read_text(encoding="utf-8").splitlines()
        i, j = lines.index(r"\midrule"), lines.index(r"\bottomrule")
        return lines[i + 1:j]

    spd, err = body("bench_combined.tex"), body("bench_combined_err.tex")
    if len(spd) != len(err):
        raise ValueError("bench_combined.tex and bench_combined_err.tex have different rows")
    rows, n1996 = [], 0
    for a, b in zip(spd, err):
        if a == r"\midrule":
            rows.append(a)
            continue
        if a.startswith(r"\multicolumn{4}{l}"):
            rows.append(a.replace(r"\multicolumn{4}{l}", r"\multicolumn{12}{l}"))
            continue
        lab, sph, ci, _gb = [c.strip() for c in a.rstrip("\\ ").split(" & ")]
        lab_b, rest = b.split(" & ", 1)
        if lab != lab_b.strip():
            raise ValueError(f"row mismatch: {lab!r} vs {lab_b!r}")
        if "PR" in lab and "2048" in lab:
            continue
        if "PR" in lab and "1996" in lab:
            n1996 += 1
            if n1996 > 1:
                continue
        rows.append(f"{lab} & {sph} & {ci} & {rest}")
    head = [r"& \multicolumn{2}{c}{speed tier} & \multicolumn{2}{c}{AliMeeting Eval} & \multicolumn{2}{c}{AliMeeting Test} & "
            r"\multicolumn{2}{c}{AISHELL-4} & \multicolumn{3}{c}{DER (\%)} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-12}",
            r"system & s/h & CI95 & cpCER & \Dcp & cpCER & \Dcp & cpCER & \Dcp & Eval & Test & A4 \\"]
    cap = (r"Combined pipelines. Speed tier (warm, in memory): seconds of compute per audio hour, median of 5 passes with bootstrap "
           r"CI95. Whole meetings without registration: pooled \cpcer{} and attribution cost \Dcp{} = \cpcer{} $-$ CER (\%) and the "
           r"DER (\%) of each system's own RTTM. Row 1 is the production stack (whisperX 3.8.6); the indented row applies the pull "
           r"request to pyannote. A cascade runs the ASR engine named on the merged turns of the diarizer named (time = sum of the "
           r"two runs). Whisper rows share the large-v3 weights; across engines only \Dcp{} is comparable.")
    note = (r"A negative \Dcp{} is legitimate under overlap (CER concatenates in start order). $^{c}$Sequential Whisper (beam 5) per "
            r"merged turn, not deterministic across passes; DiariZen + Whisper was run on AliMeeting Eval only.")
    write(out, "bench_combined_short.tex", table(cap, "tab:bench-combined", "l r l rr rr rr rrr", head, rows, note, star=True, colsep="4pt"))


# ----------------------------------------------------------------------------------------------- short paper (2026-11-20)
def tab_short_paper(exp: Path, out: Path, recs: dict) -> list[str]:
    """The two tables and the text macros of the 4-page AAAI workshop paper (paper/main.tex), 2026-11-20 (user).
    Names: whisperX = whisperX 3.8.6 + pyannote community-1 (pyannote.audio 4.0.7), the reference of every speed-up; our
    diarizer; our pipeline. pyannote 3.1 keeps one row in each table (second request of 2026-11-20: the comparison with
    pyannote is a key contribution), and both machines sit side by side, so no separate second-GPU table is needed.
      tables_aaai/short_diar.tex : pyannote 3.1, pyannote community-1, + PR #2048, + PR #1996, our diarizer
                                   (in memory, file path, long file, GB on both GPUs; DER on the three corpora)
      tables_aaai/short_e2e.tex  : whisperX + pyannote 3.1, whisperX + pyannote community-1, + PR #1996, our pipeline; the
                                   two Paraformer cascades (speed on both GPUs, cpCER, Dcp)
    Speeds come from gpu_comparison.json (scripts/compare_gpus.py: a = RTX 5090, b = RTX PRO 6000), stage splits from the two C7
    speed.json files, errors from the D1 records and the fork / pyannote 3.1 DER folders. Returns the macros for numbers.tex."""
    import re
    p = exp / GPU2_FOLDER / "gpu_comparison.json"
    if STYLE != "aaai" or not p.is_file():
        return []
    d = load(p)
    R = {(r["group"], r["label"]): r for r in d["rows"]}
    r1 = lambda lab: R[("Upstream PRs (R1)", lab)]  # noqa: E731
    c7 = lambda lab: R[("End to end (C7)", lab)]  # noqa: E731
    r3 = lambda lab: R[("whisperX + PRs (R3)", lab)]  # noqa: E731
    lf = lambda lab: next(r for (g, l), r in R.items() if g.startswith("R4 long file") and l == lab)  # noqa: E731
    X = lambda v: f"{v:.2f}" + r"$\times$"  # noqa: E731
    bold = lambda cells: [rf"\textbf{{{c}}}" for c in cells]  # noqa: E731
    hours = f"{d['tier']['hours']:.2f}"

    # ---- Table 1: diarization (speed on both machines, DER on whole meetings)
    der = {t: {"c1": ds_pooled(load(exp / FORK_FOLDERS[t] / "metrics.json")),
               "p31": ds_pooled(load(exp / recs[("whisperx-pyannote31", t)]["exp"] / "der.json"))} for t, _ in CORPORA}
    der_cells = lambda which: [f2(der[t][which]["der_c0"]) for t, _ in CORPORA]  # noqa: E731
    count = lambda which: " / ".join(f"{der[t][which]['count']['exact_rate']:.0f}" for t, _ in CORPORA)  # noqa: E731
    ident = load(exp / UPSTREAM_FOLDER / "results.json")["analysis"]["identity_vs_stock"]
    n_same = {}
    for vid in ("pr2048", "pr1996-fp32"):
        i = ident[vid]
        same, n = i["tier"]["identical"] + i["smoke"]["identical"], i["tier"]["n"] + i["smoke"]["n"]
        if same != n:
            raise ValueError(f"{vid}: RTTM identical to stock on {same}/{n} files only: Table 1 must not print '= community-1'")
        n_same[vid] = f"{same}/{n}"
    if len(set(n_same.values())) != 1:
        raise ValueError(f"the two pull requests were checked on different file counts: {n_same}")
    same_der = r"\multicolumn{3}{c}{= community-1}"

    p31 = R[("Diarization only (C7)", "pyannote 3.1")]

    def peak(v: dict) -> str:
        # PyTorch peak memory (GB). The allocator is deterministic: the peak must be the same on the two machines, so the
        # table shows it once (user, 2026-11-20: memory for both GPUs and for pyannote 3.1, which has a speed-tier run only).
        if abs(v["a"]["torch_mb"] - v["b"]["torch_mb"]) > 1.0:
            raise ValueError("PyTorch peak differs between the two machines: Table 1 shows one value for both")
        return GB(v["a"]["torch_mb"])

    rows = [f"pyannote 3.1 & {p31['a']['sph']:.2f} & -- & -- & -- & {p31['b']['sph']:.2f} & -- & -- & -- & {peak(p31)} & -- & "
            + " & ".join(der_cells("p31")) + r" \\"]
    DIAR = [("pyannote community-1", "stock 4.0.7", "stock 4.0.7"), (r"\quad + PR \#2048", "+ PR #2048", "+ PR #2048"),
            (r"\quad + PR \#1996", "+ PR #1996, fp32", "+ PR #1996, fp32"),
            ("our diarizer", "fork, seg batch 128 (released)", "fork (released fast path)")]
    stock, lstock = r1("stock 4.0.7"), lf("stock 4.0.7")
    for i, (label, k1, kl) in enumerate(DIAR):
        v, l = r1(k1), lf(kl)
        cells = []
        for g in ("a", "b"):
            cells += [f"{v[g]['sph']:.2f}", "(ref.)" if i == 0 else X(stock[g]["sph"] / v[g]["sph"]), f"{v[g]['file_path']:.1f}", f"{l[g]['sph']:.1f}"]
        cells += [peak(v), peak(l)]
        if i == len(DIAR) - 1:
            label, cells = rf"\textbf{{{label}}}", bold(cells)
        rows.append(f"{label} & " + " & ".join(cells) + " & " + (" & ".join(der_cells("c1")) if i == 0 else same_der) + r" \\")
    head = [r"& \multicolumn{4}{c}{RTX 5090} & \multicolumn{4}{c}{RTX PRO 6000} & \multicolumn{2}{c}{VRAM (GB)} & \multicolumn{3}{c}{DER (\%)} \\",
            r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-11}\cmidrule(lr){12-14}",
            r"diarizer & in mem. & speed-up & file & long & in mem. & speed-up & file & long & \hphantom{00}tier & long & Eval & Test & A4 \\"]   # \hphantom: evens out the two columns under the wider "VRAM (GB)"
    cap = (r"Diarization. Speed in seconds of compute per audio hour (lower is faster): audio in memory (median of 5 passes), "
           r"file-path input, and one " + hours + r"-h file. Speed-up is over pyannote community-1 (pyannote.audio 4.0.7 as "
           r"released), in memory; the pull requests are applied to it. VRAM: PyTorch peak memory on the speed tier and on the long "
           r"file, identical on the two GPUs. DER on AliMeeting Eval / Test and AISHELL-4 (A4); ``= community-1'': identical RTTMs.")
    # user, 2026-11-20: no table notes (they push the caption away from the table); what a note said is in the text
    write(out, "short_diar.tex", table(cap, "tab:diar", "l rrrr rrrr rr rrr", head, rows, star=True, colsep="4pt"))

    # ---- Table 2: pipelines
    wxp, wx = c7("whisperX 3.8.6 + pyannote 3.1 (production)"), c7("whisperX 3.8.6 + community-1")
    ours = c7("ours: faster-whisper batched + fork + word assignment")
    pr, ours3 = r3("whisperX + community-1 + PR #1996"), r3("ours (same run)")
    para, dz = c7("fork + Paraformer cascade"), c7("DiariZen + Paraformer cascade")
    idn = load(exp / R3_FOLDER / "results.json")["analysis"]["identity"]["whisperx-community1-pr1996"]["vs_c7"]
    if not idn["all_identical"]:
        raise ValueError("whisperx-community1-pr1996 is not output-identical to whisperx-community1: the Table 2 row must change")
    for g in ("a", "b"):   # the text says "confidence intervals disjoint" on both machines
        if not ours3[g]["ci"][1] < pr[g]["ci"][0]:
            raise ValueError(f"patched whisperX and our pipeline: CI95 not disjoint on machine {g}")

    wcas, dzw = R[("R4", "fork + per-span Whisper cascade")], R[("R4", "DiariZen + per-span Whisper cascade")]

    def spd(v: dict, ref: Optional[dict], gb: bool = True) -> list[str]:
        # per machine: s/h, speed-up and peak device memory over idle (nvidia-smi).
        # gb=False for the cascades: diarizer and ASR run as two processes and the record holds the diarizer's peak only.
        cells = []
        for g in ("a", "b"):
            cells += [f"{v[g]['sph']:.1f}", "(ref.)" if ref is None else X(ref[g]["sph"] / v[g]["sph"]), GB(v[g]["smi_mb"]) if gb else "--"]
        return cells

    def err(sid: str) -> list[str]:
        cells = []
        for t, _ in CORPORA:
            r = recs.get((sid, t))
            cells += ["--", "--"] if r is None else [f2(r["cpcer"]), f2(r["delta_cp"], signed=True)]
        return cells

    rows = ["whisperX + pyannote 3.1 & " + " & ".join(spd(wxp, wx) + err("whisperx-pyannote31")) + r" \\",
            "whisperX + pyannote community-1 & " + " & ".join(spd(wx, None) + err("whisperx-community1")) + r" \\",
            r"\quad + PR \#1996 & " + " & ".join(spd(pr, wx)) + r" & \multicolumn{6}{c}{= row above (outputs byte-identical)} \\",
            r"\textbf{our pipeline} & " + " & ".join(bold(spd(ours, wx)) + err("ours-wordassign")) + r" \\",
            r"\midrule", r"\multicolumn{13}{l}{\emph{Cascades: the ASR runs once per speaker turn of the diarizer}} \\",
            "our diarizer + Whisper & " + " & ".join(spd(wcas, wx, gb=False) + err("ours-segasr-whisper")) + r" \\",
            "DiariZen + Whisper & " + " & ".join(spd(dzw, wx, gb=False) + err("diarizen-large-whisper")) + r" \\",
            "our diarizer + Paraformer & " + " & ".join(spd(para, wx, gb=False) + err("ours-segasr-para")) + r" \\",
            "DiariZen + Paraformer & " + " & ".join(spd(dz, wx, gb=False) + err("diarizen-large-para")) + r" \\"]
    head = [r"& \multicolumn{3}{c}{RTX 5090} & \multicolumn{3}{c}{RTX PRO 6000} & \multicolumn{2}{c}{AliMeeting Eval} & "
            r"\multicolumn{2}{c}{AliMeeting Test} & \multicolumn{2}{c}{AISHELL-4} \\",
            r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
            r"system & s/h & speed-up & VRAM & s/h & speed-up & VRAM & cpCER & \Dcp & cpCER & \Dcp & cpCER & \Dcp \\"]
    cap = (r"Speaker-attributed transcription. Speed: seconds of compute per audio hour (s/h, audio in memory, median of 5 passes) "
           r"and speed-up over whisperX with pyannote community-1 (pyannote.audio 4.0.7). VRAM: peak GPU memory of the whole pipeline (GB). Accuracy on whole "
           r"meetings: \cpcer{} and attribution cost \Dcp{} = \cpcer{} $-$ CER (\%). The first four rows share the Whisper "
           r"large-v3 weights.")
    write(out, "short_e2e.tex", table(cap, "tab:e2e", "l rrr rrr rr rr rr", head, rows, star=True, colsep="2.4pt"))   # 13 columns: the widest table

    # ---- Table 3: the ASR stage alone (Whisper large-v3 with word timestamps)
    base = lambda s: re.split(r"[\\/]", s)[-1]  # noqa: E731
    sa = load(exp / base(d["a"]["dirs"]["c7"]) / "speed.json")["summary"]["e2e"]
    sb = load(exp / base(d["b"]["dirs"]["c7"]) / "speed.json")["summary"]["e2e"]
    wa, oa, va = sa["whisperx-community1"], sa["ours-wordassign"], sa["ours-wordassign-vadfilter"]
    ws, os_ = wa["stages_s_per_h_median"], oa["stages_s_per_h_median"]
    seq, vadf = R[("R4", "faster-whisper sequential (beam 5)")], c7("ours, built-in VAD filter (ablation)")
    al = {"a": wa["extras"]["align_s_per_h_median"], "b": sb["whisperx-community1"]["extras"]["align_s_per_h_median"]}
    wx_words = {g: wx[g]["stages"]["asr_s"] + al[g] for g in ("a", "b")}   # whisperX needs the alignment pass for word times
    cer_cells = lambda sid: [f2(recs[(sid, t)]["cer"]) for t, _ in CORPORA]  # noqa: E731
    f1 = lambda v: f"{v:.1f}"  # noqa: E731
    asr = lambda v, g: v[g]["stages"]["asr_s"]  # noqa: E731
    rows = ["faster-whisper, sequential & " + " & ".join([f1(seq["a"]["sph"]), "--", f1(seq["a"]["sph"]), f1(seq["b"]["sph"]), "--", "--", "--"]) + r" \\",
            "whisperX: batched, then wav2vec2 alignment & " + " & ".join([f1(asr(wx, "a")), f1(al["a"]), f1(wx_words["a"]), f1(wx_words["b"])]
                                                                         + cer_cells("whisperx-community1")) + r" \\",
            "faster-whisper batched, default VAD filter & " + " & ".join([f1(asr(vadf, "a")), "--", f1(asr(vadf, "a")), f1(asr(vadf, "b"))]
                                                                         + cer_cells("ours-wordassign-vadfilter")) + r" \\",
            r"\textbf{our pipeline: faster-whisper batched, whole file} & "
            + " & ".join(bold([f1(asr(ours, "a")), "--", f1(asr(ours, "a")), f1(asr(ours, "b"))]) + cer_cells("ours-wordassign")) + r" \\"]
    head = [r"& \multicolumn{3}{c}{RTX 5090} & RTX PRO 6000 & \multicolumn{3}{c}{CER (\%)} \\", r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-8}",
            r"ASR with word timestamps & ASR & alignment & total & total & Eval & Test & A4 \\"]
    cap = (r"The ASR stage alone (Whisper large-v3, fp16; batch 16 in the batched rows): seconds of compute per audio hour for a "
           r"transcript with word timestamps, and CER on AliMeeting Eval / Test and AISHELL-4 (A4).")
    write(out, "short_asr.tex", table(cap, "tab:asr", "l rrr r rrr", head, rows, star=True, colsep="6pt"))

    # ---- macros for the text and Fig. 1
    dcp = lambda sid, t: recs[(sid, t)]["delta_cp"]  # noqa: E731
    cut = [100 * (1 - dcp("ours-wordassign", t) / dcp("whisperx-community1", t)) for t, _ in CORPORA]
    cut_p = [100 * (1 - dcp("ours-wordassign", t) / dcp("whisperx-pyannote31", t)) for t, _ in CORPORA[:2]]   # AliMeeting only
    cer = lambda sid, t: recs[(sid, t)]["cer"]  # noqa: E731
    vad_loss = [cer("ours-wordassign-vadfilter", t) - cer("ours-wordassign", t) for t, _ in CORPORA]
    if abs(vad_loss[2]) > 0.1:
        raise ValueError("the text says the VAD filter loses nothing on AISHELL-4")
    para_gain = [cer("ours-wordassign", t) - cer("ours-segasr-para", t) for t, _ in CORPORA]
    ci = lambda v: f"[{v['a']['ci'][0]:.2f}, {v['a']['ci'][1]:.2f}]"  # noqa: E731
    fork = r1("fork, seg batch 128 (released)")
    der_gain = [der[t]["p31"]["der_c0"] - der[t]["c1"]["der_c0"] for t, _ in CORPORA]
    if not (der_gain[0] > 0 and der_gain[1] > 0 and abs(der_gain[2]) < 0.5):
        raise ValueError("the text says community-1 has a lower DER than pyannote 3.1 on AliMeeting and about the same on AISHELL-4")
    if abs(p31["a"]["sph"] / stock["a"]["sph"] - 1) > 0.03 or abs(wxp["a"]["sph"] / wx["a"]["sph"] - 1) > 0.03:
        raise ValueError("the text says pyannote 3.1 and community-1 run at the same speed")
    L = ["% short paper, 2026-11-20: whisperX = whisperX 3.8.6 + stock community-1 (" + GPU2_FOLDER + "/gpu_comparison.json, C7 speed.json, D1)",
         macro("wxcSpeed", f"{wx['a']['sph']:.1f}"), macro("wxcSpeedup", f"{wx['a']['sph'] / ours['a']['sph']:.2f}"),
         macro("wxcThroughput", f"{3600 / wx['a']['sph']:.0f}"), macro("wxcSmi", GB(wx["a"]["smi_mb"])),
         macro("wxcPatched", f"{pr['a']['sph']:.1f}"), macro("wxcPatchedRatio", f"{pr['a']['sph'] / ours3['a']['sph']:.2f}"),
         macro("wxcNonDiar", f"{pr['a']['stages']['asr_s'] + pr['a']['stages']['assign_s']:.1f}"),
         macro("wxcParaRatio", f"{wx['a']['sph'] / para['a']['sph']:.1f}"),
         macro("gtwoWxcSpeedup", f"{wx['b']['sph'] / ours['b']['sph']:.2f}"),
         macro("gtwoWxcPatchedRatio", f"{pr['b']['sph'] / ours3['b']['sph']:.2f}"),
         macro("wxcAlign", f"{wa['extras']['align_s_per_h_median']:.1f}"),
         macro("gtwoWxcAlign", f"{sb['whisperx-community1']['extras']['align_s_per_h_median']:.1f}"),
         macro("figWxAsr", f"{ws['asr_s']:.1f}"), macro("figWxDiar", f"{ws['diar_s']:.1f}"),
         macro("figWxAssign", f"{wa['extras']['assign_only_s_per_h_median']:.2f}"),
         macro("figOursAsr", f"{os_['asr_s']:.1f}"), macro("figOursChunk", f"{oa['extras']['chunking_s_per_h_median']:.1f}"),
         macro("figOursDiar", f"{os_['diar_s']:.1f}"), macro("figOursAssign", f"{os_['assign_s']:.2f}"),
         macro("saveDiar", f"{ws['diar_s'] - os_['diar_s']:.0f}"), macro("saveAlign", f"{wa['extras']['align_s_per_h_median']:.0f}"),
         macro("costAsr", f"{os_['asr_s'] - ws['asr_s']:.0f}"),
         macro("vadSave", f"{os_['asr_s'] - va['stages_s_per_h_median']['asr_s']:.0f}"),
         macro("vadLossEval", f"{vad_loss[0]:.1f}"), macro("vadLossTest", f"{vad_loss[1]:.1f}"),
         macro("dcpCutLo", f"{min(cut):.0f}"), macro("dcpCutHi", f"{max(cut):.0f}"),
         macro("paraCerLo", f"{min(para_gain):.0f}"), macro("paraCerHi", f"{max(para_gain):.0f}"),
         macro("dCiStock", ci(stock)), macro("dCiFork", ci(fork)),
         "% pyannote 3.1 against community-1 (same acoustic models, different clustering)",
         macro("pthreeXFork", f"{p31['a']['sph'] / fork['a']['sph']:.2f}"),
         macro("derGainEval", f"{der_gain[0]:.1f}"), macro("derGainTest", f"{der_gain[1]:.1f}"),
         macro("cntCone", count("c1")), macro("cntPthree", count("p31")),
         macro("dcpCutPLo", f"{min(cut_p):.0f}"), macro("dcpCutPHi", f"{max(cut_p):.0f}"),
         "% ASR stage (Table 3), cascades, GPU memory, confidence intervals quoted in the text",
         macro("asrSeq", f"{seq['a']['sph']:.0f}"), macro("asrSeqX", f"{seq['a']['sph'] / asr(ours, 'a'):.0f}"),
         macro("asrVadf", f1(asr(vadf, "a"))), macro("asrWxWords", f1(wx_words["a"])),
         macro("cascWhisper", f"{wcas['a']['sph']:.0f}"), macro("cascDzWhisper", f"{dzw['a']['sph']:.0f}"),
         macro("cascXLo", f"{wcas['a']['sph'] / ours['a']['sph']:.0f}"), macro("cascXHi", f"{dzw['a']['sph'] / ours['a']['sph']:.0f}"),
         macro("wxcPatchedSmi", GB(pr["a"]["smi_mb"])), macro("wxpSmi", GB(wxp["a"]["smi_mb"])),
         macro("ciWxc", f"[{wx['a']['ci'][0]:.1f}, {wx['a']['ci'][1]:.1f}]"),
         macro("ciOurs", f"[{ours['a']['ci'][0]:.1f}, {ours['a']['ci'][1]:.1f}]"),
         "% memory on the second machine; throughput at half the RTX 5090 speed (the RTX 5080 was not measured)",
         macro("gtwoSmiOurs", GB(ours["b"]["smi_mb"])), macro("gtwoWxcSmi", GB(wx["b"]["smi_mb"])),
         macro("gtwoSmiDiff", f"{max(abs(v['a']['smi_mb'] - v['b']['smi_mb']) for v in (wxp, wx, pr, ours)) / 1000:.1f}"),
         macro("throughputHalf", f"{3600 / ours['a']['sph'] / 2:.0f}")]
    if not ours["a"]["ci"][1] < wx["a"]["ci"][0]:
        raise ValueError("our pipeline and whisperX: CI95 not disjoint on the RTX 5090 (the text quotes both intervals)")
    return L


# ----------------------------------------------------------------------------------------------- numbers.tex
def macro(name: str, val: str) -> str:
    return rf"\newcommand{{\{name}}}{{{val}}}"


def write_numbers(out: Path, d1: dict, diar: dict, reg: dict, spd: dict, p8: dict, d2_state: str,
                  d2: Optional[dict] = None, regc: Optional[dict] = None, up: Optional[dict] = None,
                  r3: Optional[dict] = None, r4: Optional[dict] = None, extra: Optional[list[str]] = None) -> None:
    g = lambda s, c, k: d1[(s, c)][k]  # noqa: E731
    L = ["% headline numbers for the running text (all derived from the same records as the tables)"]
    for tag, short in [("alimeeting-eval", "Eval"), ("alimeeting-test", "Test"), ("aishell4-test", "Aish")]:
        for sid, s in [("ours-wordassign", "Ours"), ("whisperx-pyannote31", "WxP"), ("whisperx-community1", "WxC"),
                       ("ours-segasr-para", "OursPara"), ("diarizen-large-para", "DzPara")]:
            L.append(macro(f"cp{s}{short}", f2(g(sid, tag, "cpcer"))))
            L.append(macro(f"dcp{s}{short}", f2(g(sid, tag, "delta_cp"), signed=True)))
            L.append(macro(f"cer{s}{short}", f2(g(sid, tag, "cer"))))
        L.append(macro(f"derFork{short}", f2(diar[tag][0])))
        L.append(macro(f"derPthree{short}", f2(diar[tag][1])))
        L.append(macro(f"derDz{short}", f2(diar[tag][2])))
    L.append(macro("cpOursWhisperCascEval", f2(g("ours-segasr-whisper", "alimeeting-eval", "cpcer"))))
    L.append(macro("dcpOursWhisperCascEval", f2(g("ours-segasr-whisper", "alimeeting-eval", "delta_cp"), signed=True)))
    if ("diarizen-large-whisper", "alimeeting-eval") in d1:
        L.append(macro("cpDzWhisperCascEval", f2(g("diarizen-large-whisper", "alimeeting-eval", "cpcer"))))
        L.append(macro("dcpDzWhisperCascEval", f2(g("diarizen-large-whisper", "alimeeting-eval", "delta_cp"), signed=True)))
    L.append(macro("speedOurs", f"{spd['ours_e2e']:.1f}"))
    L.append(macro("speedWx", f"{spd['wx_e2e']:.1f}"))
    L.append(macro("speedupEtoE", f"{spd['e2e_speedup']:.2f}"))
    # introduction: audio hours processed per wall-clock hour on one GPU (3600 / s per audio hour) and device memory over idle (GB)
    L.append(macro("throughputOurs", f"{3600 / spd['ours_e2e']:.0f}"))
    L.append(macro("throughputWx", f"{3600 / spd['wx_e2e']:.0f}"))
    L.append(macro("smiOurs", f"{spd['ours_smi'] / 1000:.1f}"))
    L.append(macro("smiWx", f"{spd['wx_smi'] / 1000:.1f}"))
    L.append(macro("tierFiles", str(spd["tier_files"])))       # E9: the paper's speed tier (public files only)
    L.append(macro("tierHours", f"{spd['tier_hours']:.2f}"))
    L.append(macro("speedDiarFast", f"{spd['diar_fast']:.2f}"))
    L.append(macro("speedDiarStock", f"{spd['diar_stock']:.2f}"))
    L.append(macro("speedupDiar", f"{spd['diar_speedup']:.2f}"))
    L.append(macro("speedDiarPthree", f"{spd['diar_p31']:.2f}"))
    L.append(macro("speedDiarDz", f"{spd['diar_dz']:.2f}"))
    L.append(macro("speedParaCasc", f"{spd['para_cascade']:.1f}"))
    L.append(macro("speedDzCasc", f"{spd['dz_cascade']:.1f}"))
    L.append(macro("speedWxAlign", f"{spd['wx_align']:.1f}"))
    L.append(macro("coldOurs", f"{spd['cold_ours']:.1f}"))
    L.append(macro("coldWx", f"{spd['cold_wx']:.1f}"))
    L.append(macro("fpOurs", f"{spd['fp_ours']:.1f}"))
    L.append(macro("fpWx", f"{spd['fp_wx']:.1f}"))
    L.append(macro("ratioParaVsProd", f"{spd['wx_e2e'] / spd['para_cascade']:.1f}"))
    L.append(macro("ratioParaVsDz", f"{spd['dz_cascade'] / spd['para_cascade']:.1f}"))
    L.append(macro("pEightBase", f"{p8['p8_base']:.2f}"))
    L.append(macro("pEightFast", f"{p8['p8_fast']:.2f}"))
    L.append(macro("pEightSpeedup", f"{p8['p8_speedup']:.2f}"))
    L.append(macro("pEightLo", f"{p8['p8_lo']:.2f}"))
    L.append(macro("pEightHi", f"{p8['p8_hi']:.2f}"))
    L.append(macro("ablPairs", str(reg["abl_pairs"])))
    L.append(macro("ablImprove", str(reg["abl_improve"])))
    L.append(macro("ablWorse", str(reg["abl_worse"])))
    L.append(macro("ablMax", f"{reg['abl_max']:.2f}"))
    L.append(macro("regDone", str(reg["n_done"])))
    L.append(macro("regDoneWhole", str(reg["n_done_whole"])))
    L.append(macro("regDoneClips", str(reg["n_done_clips"])))
    L.append(macro("regBlocked", str(reg["n_blocked"])))
    L.append(macro("clipGridState", {"absent": "not yet produced"}.get(d2_state, d2_state)))
    # clip grid (protocol v2): same naming as the whole-meeting macros with a "clip" prefix
    if d2:
        L.append("% clip protocol v2 (" + D2_STATUS + ")")
        for tag, short in [("alimeeting-eval", "Eval"), ("alimeeting-test", "Test"), ("aishell4-test", "Aish")]:
            for sid, s in [("ours-wordassign", "Ours"), ("whisperx-pyannote31", "WxP"), ("whisperx-community1", "WxC"),
                           ("ours-segasr-para", "OursPara"), ("diarizen-large-para", "DzPara"), ("ours-segasr-whisper", "OursWhisperCasc")]:
                r = d2.get((sid, tag))
                if r is None:
                    continue
                L.append(macro(f"clipCp{s}{short}", f2(r["cpcer"])))
                L.append(macro(f"clipDcp{s}{short}", f2(r["delta_cp"], signed=True)))
                L.append(macro(f"clipCer{s}{short}", f2(r["cer"])))
            for label, sid, s in [("fork", "ours-wordassign", "Fork"), ("p31", "whisperx-pyannote31", "Pthree"),
                                  ("dz", "diarizen-large-para", "Dz")]:
                r = d2.get((sid, tag))
                if r is not None and r.get("der_c0") is not None:
                    L.append(macro(f"clipDer{s}{short}", f2(r["der_c0"])))
                    L.append(macro(f"clipExact{s}{short}", f"{r['exact_count_rate']:.0f}"))
    if regc:
        L.append("% clip registration (" + D3_STATUS + "), primary post-filter rule unless stated")
        L.append(macro("clipImpAbove", str(regc["clip_imp_above"])))
        L.append(macro("clipImpTotal", f"{regc['clip_imp_total']:,}".replace(",", "{,}")))
        L.append(macro("clipFA", str(regc["clip_fa"])))
        L.append(macro("clipBelowMin", str(regc["clip_below_min"])))
        L.append(macro("clipBelowMax", str(regc["clip_below_max"])))
        L.append(macro("clipNoEmbEval", regc["clip_noemb_eval"]))
        L.append(macro("clipNoEmbTest", regc["clip_noemb_test"]))
        L.append(macro("clipNoEmbAish", regc["clip_noemb_aish"]))
        L.append(macro("clipAblPairs", str(regc["clip_abl_pairs"])))
        L.append(macro("clipAblImprove", str(regc["clip_abl_improve"])))
        L.append(macro("clipAblWorse", str(regc["clip_abl_worse"])))
        L.append(macro("clipAblMax", f"{regc['clip_abl_max']:.2f}"))
    if up:
        L.append("% R1 upstream-PR comparison (" + UPSTREAM_FOLDER + "/results.json); suffixes " + ", ".join(
            f"{s} = {v}" for v, s in UPSTREAM_SHORT.items()))
        for vid, s in UPSTREAM_SHORT.items():
            L.append(macro(f"upSph{s}", f2(up["sph"][vid])))
            L.append(macro(f"upEmb{s}", f2(up["emb"][vid])))
            L.append(macro(f"upSeg{s}", f2(up["seg"][vid])))
            L.append(macro(f"upFp{s}", f2(up["fp"][vid], nd=1)))
            L.append(macro(f"upMem{s}", f"{up['mem'][vid] / 1000:.1f}"))
            L.append(macro(f"upSmi{s}", f"{up['smi'][vid] / 1000:.1f}"))
            if vid not in ("stock-4.0.7", "pr1996-fp16"):  # fp16 output is degenerate: no speed-up is quoted
                L.append(macro(f"upX{s}", f"{up['x'][vid]:.2f}"))
        L.append(macro("upFpGain", f"{up['fp_gain']:.1f}"))
        L.append(macro("upDrift", sci(up["drift"])))
        L.append(macro("upCosDrift", sci(up["cos"])))
        L.append(macro("upNfiles", str(up["n_files"])))
        L.append(macro("upNderFiles", str(up["n_der_files"])))
        L.append(macro("upDerStock", f2(up["der_stock"])))
        L.append(macro("upDerFpSixteen", f2(up["der_fp16"])))
        L.append(macro("upDerFpSixteenDelta", f2(up["der_fp16_delta"], signed=True)))
        L.append(macro("upForkTrunkCalls", str(up["fork_trunk_calls"])))
        L.append(macro("upForkActiveChunks", thou(up["fork_active"])))
        L.append(macro("upForkSkipped", str(up["skipped"])))
        L.append(macro("upNchunks", thou(up["n_chunks"])))
        L.append(macro("upPRonePoolCalls", str(up["pr1996_pool_calls"])))
        L.append(macro("upPRtwoForwards", thou(up["pr2048_forwards"])))
        L.append(macro("upMemPRoneShort", f"{up['mem_1996_short'] / 1000:.1f}"))
        L.append(macro("upShortMin", str(up["short_min"])))
        L.append(macro("upLongMin", str(up["long_min"])))
        L.append(macro("upSegLeverE", f2(up["seg"]["fork-fast-seg32"] - up["seg"]["fork-fast-seg128"])))
        if up.get("fork_fp16_cos") is not None:
            L.append(macro("upForkFpSixteenCos", sci(up["fork_fp16_cos"])))
    if r3:
        L.append("% R3 whisperX with the upstream PRs (" + R3_FOLDER + "/results.json), end to end on the speed tier")
        L.append(macro("rthreeCtrl", f"{r3['ctrl']:.1f}"))
        L.append(macro("rthreePRtwo", f"{r3['pr2048']:.1f}"))
        L.append(macro("rthreeBest", f"{r3['best']:.1f}"))
        L.append(macro("rthreeOurs", f"{r3['ours']:.1f}"))
        L.append(macro("rthreeRatio", f"{r3['ratio']:.2f}"))
        L.append(macro("rthreeCtrlRatio", f"{r3['ctrl_ratio']:.2f}"))
        L.append(macro("rthreeSaved", f"{r3['saved']:.1f}"))
        L.append(macro("rthreeNonDiar", f"{r3['nondiar']:.1f}"))
        L.append(macro("rthreeZeroDiarRatio", f"{r3['zero_ratio']:.2f}"))
        L.append(macro("rthreeAsrWx", f"{r3['asr_wx']:.1f}"))
        L.append(macro("rthreeAlignWx", f"{r3['align_wx']:.1f}"))
        L.append(macro("rthreeDiarWx", f"{r3['diar_wx']:.1f}"))
        L.append(macro("rthreeDiarPRone", f"{r3['diar_pr1996']:.1f}"))
        L.append(macro("rthreeDiarOurs", f"{r3['diar_ours']:.1f}"))
        L.append(macro("rthreeMemPRone", f"{r3['mem_pr1996'] / 1000:.1f}"))
        L.append(macro("rthreeSmiPRone", f"{r3['smi_pr1996'] / 1000:.1f}"))
    a4 = (r4 or {}).get("analysis") or {}
    if (a4.get("seqasr") or {}).get("status") == "ok" and (a4.get("cascades") or {}).get("ours-segasr-whisper", {}).get("total_s_per_h_median") is not None:
        seq, cas, lf, san = a4["seqasr"], a4["cascades"], a4.get("longfile") or {}, a4.get("sanity") or {}
        L.append("% R4 last RTX 5090 timings (" + R4_FOLDER + "/results.json): sequential faster-whisper, Whisper cascades, long file, sanity re-run")
        L.append(macro("rfourSeq", f"{seq['total_s_per_h_median']:.0f}"))
        L.append(macro("rfourSeqLo", f"{seq['total_s_per_h_ci95'][0]:.0f}"))
        L.append(macro("rfourSeqHi", f"{seq['total_s_per_h_ci95'][1]:.0f}"))
        oc, dc = cas["ours-segasr-whisper"], cas["diarizen-large-whisper"]
        L.append(macro("rfourWhisperCasc", f"{oc['total_s_per_h_median']:.0f}"))
        L.append(macro("rfourDzWhisperCasc", f"{dc['total_s_per_h_median']:.0f}"))
        L.append(macro("rfourCascVsOurs", f"{oc['total_s_per_h_median'] / spd['ours_e2e']:.1f}"))
        L.append(macro("rfourCascVsProd", f"{oc['total_s_per_h_median'] / spd['wx_e2e']:.1f}"))
        # long file (R4 block 3): every macro gets a \todo placeholder while the public-only long-file run is pending (E9)
        for bid, s in (("longfile-stock-4.0.7", "Stock"), ("longfile-pr2048", "PRtwo"), ("longfile-pr1996-fp32", "PRone"), ("longfile-fork-fast-seg128", "Fork")):
            v = lf.get(bid) or {}
            if v.get("s_per_h_median") is not None:
                L.append(macro(f"rfourLong{s}", f"{v['s_per_h_median']:.1f}"))
                L.append(macro(f"rfourLongMem{s}", f"{v['torch_peak_vram_mb'] / 1000:.1f}"))
            else:
                L.append(macro(f"rfourLong{s}", pending("long file")))
                L.append(macro(f"rfourLongMem{s}", pending("long file")))
        pr = lf.get("longfile-pr1996-fp32") or {}
        if pr.get("nvidia_smi_peak_mb"):
            try:
                total_mb = int(str(r4["environment"]["gpu"]["nvidia_smi"][2]).split()[0])
            except (KeyError, IndexError, ValueError, TypeError):
                total_mb = 32607
            L.append(macro("rfourLongHeadroom", f"{(total_mb - pr['nvidia_smi_peak_mb']) / 1000:.1f}"))
        else:
            L.append(macro("rfourLongHeadroom", pending("long file")))
        man = a4.get("longfile_manifest") or {}
        fork_lf = lf.get("longfile-fork-fast-seg128") or {}
        L.append(macro("longfileHours", f"{man['duration_h']:.2f}" if man.get("duration_h") else pending("long file")))
        L.append(macro("longfileSpeakers", str(fork_lf["n_speakers"]) if fork_lf.get("n_speakers") else pending("long file")))
        L.append(macro("longfileIdentical", ("yes" if fork_lf.get("rttm_identical_to_stock") else "no") if fork_lf.get("s_per_h_median") is not None
                       else pending("long file")))
        so, sf = san.get("sanity-ours-wordassign") or {}, san.get("sanity-diar-fork-fast") or {}
        if so.get("status") == "ok" and sf.get("status") == "ok":
            L.append(macro("rfourSanityOurs", f"{so['total_s_per_h_median']:.1f}"))
            L.append(macro("rfourSanityOursDelta", f"{so['delta_vs_c7_pct']:+.1f}"))
            L.append(macro("rfourSanityFork", f"{sf['total_s_per_h_median']:.2f}"))
            L.append(macro("rfourDriver", str(a4.get("driver_version"))))
    L += extra or []
    write(out, "numbers.tex", "\n".join(L))


# ----------------------------------------------------------------------------------------------- main
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--experiments", type=Path, default=DEFAULT_EXP)
    ap.add_argument("--style", choices=("generic", "aaai"), default="aaai" if os.environ.get("AAAI") == "1" else "generic",
                    help="generic: paper/tables for main_generic.tex / main_long.tex (default); "
                         "aaai: paper/tables_aaai for the AAAI-27 main.tex (also AAAI=1 in the environment)")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default: tables or tables_aaai by --style)")
    a = ap.parse_args(argv)
    global STYLE
    STYLE = a.style
    exp, out = a.experiments, a.out or HERE / ("tables_aaai" if STYLE == "aaai" else "tables")
    out.mkdir(parents=True, exist_ok=True)
    print(f"experiments: {exp}\noutput:      {out} (style {STYLE})")
    d1 = d1_records(exp)
    tab_whole(exp, out, d1)
    diar = tab_diar(exp, out, d1)
    reg = tab_reg(exp, out)
    regc = tab_reg_clips(exp, out)
    spd = tab_speed(exp, out)
    p8 = paired(exp)
    d2, d2_state = tab_clips(exp, out)
    tab_speakerlm(out, d1, d2)
    up = tab_upstream(exp, out)
    # E5 short-paper component benchmarks (tables/bench_*.tex); the long draft's tables above are unchanged
    r4 = load_r4(exp)   # R4 last-5090 timings: adds the sequential faster-whisper row, the Whisper cascades and the long-file table
    tab_bench_pyannote(exp, out, d1)
    tab_bench_asr(exp, out, d1, r4)
    r3 = tab_bench_combined(exp, out, d1, r4)
    tab_bench_combined_short(out)   # 4-page AAAI short paper: speed + errors in one table (read back from the two above)
    tab_longfile(exp, out, r4)
    g2 = tab_second_gpu(exp, out)   # E10: the protocol repeated on an RTX PRO 6000
    g2 += tab_short_paper(exp, out, d1)   # 2026-11-20: the two tables + macros that paper/main.tex uses
    write_numbers(out, d1, diar, reg, spd, p8, d2_state, d2, regc, up, r3, r4, g2)
    print(f"R4 ({R4_FOLDER}): {'found' if r4 else 'absent -> indicative sequential row, no Whisper cascades, longfile.tex pending'}")
    print(f"clip grid (D2v2): {d2_state}; registration cells done/waiting/blocked = "
          f"{reg['n_done']}/{reg['n_waiting']}/{reg['n_blocked']} (done: {reg['n_done_whole']} whole, {reg['n_done_clips']} clips); "
          f"eligibility-first ablation: whole {reg['abl_improve']} of {reg['abl_pairs']} pairs improve, {reg['abl_worse']} worsen, "
          f"max {reg['abl_max']:.2f}; clips {regc['clip_abl_improve']} of {regc['clip_abl_pairs']} improve, "
          f"{regc['clip_abl_worse']} worsen, max {regc['clip_abl_max']:.2f}; clip impostor pairs >= thr "
          f"{regc['clip_imp_above']} / {regc['clip_imp_total']}, false accepts {regc['clip_fa']}")
    if up:
        print("upstream PRs (R1): in-memory s/h " + ", ".join(f"{v} {up['sph'][v]:.2f} ({up['x'][v]:.2f}x)" for v in UPSTREAM_SHORT)
              + f"; file-path gain {up['fp_gain']:.1f}x; drift {up['drift']:.2e}; fp16 DER {up['der_fp16']:.2f} vs {up['der_stock']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
