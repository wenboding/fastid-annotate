"""End-to-end speed of the whisperX + pyannote stacks WITH upstream PRs #1996 / #2048 merged in (task R3).

Question for the paper: would the existing fast Whisper + pyannote stack (whisperX 3.8.6 + ``pyannote/speaker-diarization-3.1``
or community-1) catch up with ``ours-wordassign`` if the open upstream pyannote PRs landed? Measured end to end with the C7
protocol (``speed_protocol.py``; REPORT_FULL section 4.5) in the pinned venv, where ``pyannote.audio`` is imported from a
throwaway worktree put FIRST on PYTHONPATH (``pyannote.audio.__file__`` asserted in every worker, exactly as R1 did).

Driver (pinned venv; run from ``Sound_Process/``)::

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/whisperx_with_prs.py run \\
        [--passes 5] [--only BLOCK,...] [--subset URI,...] [--out-root DIR] [--stamp S] [--resume DIR] [--redo]
        [--no-quiet-gate] [--allow-few-passes]

It writes ``<out-root>/<YYYYMMDD-HHMM>_p10_whisperx_with_prs/`` with ``results.json`` (every raw timing, stage split, path
counters, GPU snapshots and 1 Hz samples, environment, identity and DER analysis), ``summary.md``, ``raw/<block>.json``,
``logs/<block>.log``, ``rttm/<block>/<uri>.rttm``, ``out/<block>/<uri>.json`` (words + segments), ``blocks/<block>.json``, ``env/``.

Blocks (one process each; ``<src>`` first on PYTHONPATH for the whisperX blocks):

1. ``whisperx-pyannote31-base407``  whisperX + pyannote 3.1, pyannote.audio from ``wt/base407`` (pristine 4.0.7) - control;
                                    must reproduce C7 ``whisperx-pyannote31`` (62.0 s/h) within ~2 %
2. ``whisperx-pyannote31-pr2048``   same with ``wt/pr2048`` (4.0.7 + PR #2048 "one model call per chunk")
3. ``whisperx-pyannote31-pr1996``   same with ``wt/pr1996`` (4.0.7 + PR #1996 "perf(pipeline): optimize embedding extraction"),
                                    fp32 only (fp16 is NOT enabled: R1 showed it produces NaN embeddings on this box)
4. ``whisperx-community1-pr1996``   whisperX + community-1 (shipped config.yaml) with ``wt/pr1996`` - the stronger diarizer
                                    with the stronger PR
5. ``ours-wordassign``              reference (``speed_protocol.worker_ours``; pyannote.audio from the fork ``work/main``, which is
                                    the pinned venv's editable install); must reproduce C7 34.5 s/h within ~5 %

Protocol = C7: speed tier 7 files / 2.95 h (``data/{ami,voxconverse,private}/lists/speed.lst``), warm, PRE-DECODED IN-MEMORY
(``whisperx.load_audio`` / ``wpf.pipeline.load_audio`` replaced by a lookup of the pre-decoded array, so each system's own
``run()`` executes unchanged and the stage boundaries are the pipelines' own), 1 warm-up (``hycgx`` + the first 60 s of VC Coach
R1 so both language paths are warm) + ``--passes`` (default 5) hook-free measured passes, CUDA-synchronised, languages en / zh
(VC Coach) per file, pooled seconds per audio hour per pass, median over passes, bootstrap CI95 over files x passes (files
resampled with replacement, one random pass per drawn file, 9999 resamples), stage split ASR / diarization / wav2vec2 alignment /
assignment, torch ``max_memory_allocated`` (per file, max over the block) and the nvidia-smi device ``memory.used`` peak sampled
at 1 Hz minus the idle baseline sampled before launch, outputs (RTTM / words / segments / text md5, counts) identical across passes.
Then, still in the same process, ONE instrumented in-memory pass over the tier for the whisperX blocks: R1's instance-level
forward-call counters on the embedding model (``model.forward`` with the mask rank, ``model.forward_frames``,
``resnet.forward_frames``, ``resnet.forward_embedding``, ``Audio.crop`` with an in-memory flag) prove which embedding path ran
inside whisperX, and a CUDA-synchronising hook handed to the pyannote pipeline splits the diarization stage into segmentation /
counting / embeddings / clustering+reconstruction / tail (same definitions as R1).

whisperX hands pyannote in-memory audio: ``whisperx.diarize.DiarizationPipeline.__call__`` builds
``{"waveform": torch.from_numpy(audio[None, :]), "sample_rate": 16000}`` from the float32 array it already holds (checked by source
inspection in the worker and recorded), which is exactly the precondition of PR #1996's fast path (``"waveform" in file`` and the
split ``forward_frames`` / ``forward_embedding`` API); the counters show whether it engaged (``Audio.crop`` = 0).

GPU hygiene (the GPU must be quiet): before every block (and before every retry) the driver waits for a full 5-minute window with
utilisation <= 3 % (30 samples x 10 s = the ``experiments/_r1_rerun_when_quiet.sh`` rule; retry every 60 s); then the C7 gate runs (``speed_protocol.wait_for_quiet_gpu``: util <= 5 % and no python compute process, else wait 60 s, max 15 min); a block
skipped by the gate is retried after the next quiet window instead of being reported partial; a measured pass with a foreign python
process on the GPU -> the block is re-run (max 3 attempts). Everything gives up at a 12 h deadline from the driver start.

Identity / accuracy: for every whisperX block the RTTM bytes are compared with the control (block 1 for the 3.1 blocks; R1's
stock-4.0.7 tier RTTMs for the community-1 block, which C7 showed byte-identical to whisperx-community1), the words / segments /
text md5s with the control block of this run, and RTTM / words / segments md5s with the C7 run ``20261001-0949_p10_speed_protocol``.
DER (collar 0, overlap scored, harness references + UEM, ``pyeval.score.Scorer``) on the tier files with references (AMI,
VoxConverse; VC Coach has none), pooled, delta vs the control, plus DER against the control RTTM as reference on all 7 files.

Workers are started by the driver as ``python whisperx_with_prs.py worker --kind whisperx|ours --block-json blocks/<id>.json ...``.
Helpers (tier, GPU gate / sampler, bootstrap CI, block statistics, pass runner, identity check, worker_ours) come from
``speed_protocol.py`` (C7); the counters, hook and git/GPU-window helpers from ``compare_upstream_prs.py`` (R1).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import speed_protocol as sp  # noqa: E402  (C7 helpers; also puts the release repo root on sys.path for ``wpf``)
import compare_upstream_prs as cu  # noqa: E402  (R1 instrumentation + provenance helpers)

SOUND_PROCESS = sp.SOUND_PROCESS
WORK = SOUND_PROCESS / "pyannote_work"
VENV_PY = sp.venv_python(WORK / "venv", "WPF_PYTHON_PINNED")   # Scripts/python.exe on Windows, bin/python on Linux
FFMPEG_DLL = WORK / "ffmpeg71" / "bin"
UPSTREAM = WORK / "upstream" / "pyannote-audio"
WT = WORK / "wt"
EVAL_DIR = WORK / "eval"
# Reference runs (same GPU expected): WPF_REF_C7_DIR / WPF_REF_R1_DIR override the RTX 5090 folders (E10, 2026-11-05).
C7_DIR = Path(os.environ.get("WPF_REF_C7_DIR") or WORK / "experiments" / "20261001-0949_p10_speed_protocol")
R1_STOCK_RTTM_DIR = Path(os.environ.get("WPF_REF_R1_DIR") or WORK / "experiments" / "20261021-0033_p10_upstream_pr_comparison") / "rttm" / "stock-4.0.7" / "tier"
PROTOCOL_VERSION = "R3 whisperX-with-upstream-PRs v1 (2026-10-23) on top of " + sp.PROTOCOL_VERSION

QUIET_WINDOW_S = 300.0      # _r1_rerun_when_quiet.sh: 30 samples x 10 s, all <= 3 %
QUIET_SAMPLE_S = 10.0
QUIET_WINDOW_UTIL = 3.0
QUIET_RETRY_S = 60.0        # the shell script retried every 10 min; the criterion is the same, only the retry interval is shorter
DEADLINE_S = 12 * 3600.0
MAX_ATTEMPTS = 3
SR = sp.SR
CONTROL_ID = "whisperx-pyannote31-base407"
OURS_ID = "ours-wordassign"
R1_STOCK = "r1-stock-4.0.7"

BLOCKS: list[dict[str, Any]] = [
    {"id": CONTROL_ID, "kind": "whisperx", "diarization": "pyannote31", "src": WT / "base407" / "src", "repo": WT / "base407",
     "ref": "work/base-4.0.7 (detached worktree) = pristine pyannote.audio 4.0.7", "patch": None,
     "label": "whisperX 3.8.6 + pyannote/speaker-diarization-3.1, pyannote.audio = stock 4.0.7 (control = C7 whisperx-pyannote31)",
     "c7_block": "whisperx-pyannote31", "control": None, "c7_tolerance": 0.02,
     "expect": "legacy embedding path: one forward per (chunk, speaker) pair in batches of 32, Audio.crop per chunk on the in-memory dict; "
               "should reproduce C7 62.0 s/h within ~2 %"},
    {"id": "whisperx-pyannote31-pr2048", "kind": "whisperx", "diarization": "pyannote31", "src": WT / "pr2048" / "src", "repo": WT / "pr2048",
     "ref": "cmp/pr2048 = work/base-4.0.7 + PR #2048", "patch": "pr2048",
     "label": "whisperX 3.8.6 + pyannote 3.1 on 4.0.7 + PR #2048 (YUNGC0DE, one model call per chunk: stacked masks + capability probe)",
     "c7_block": "whisperx-pyannote31", "control": CONTROL_ID, "c7_tolerance": None,
     "expect": "engages automatically (supports_multi_speaker_masks): one forward per chunk with 3-D masks, 10 chunks per batch, still Audio.crop per chunk"},
    {"id": "whisperx-pyannote31-pr1996", "kind": "whisperx", "diarization": "pyannote31", "src": WT / "pr1996" / "src", "repo": WT / "pr1996",
     "ref": "cmp/pr1996 = work/base-4.0.7 + PR #1996", "patch": "pr1996",
     "label": "whisperX 3.8.6 + pyannote 3.1 on 4.0.7 + PR #1996 (leochiodi, optimize embedding extraction), fp32 (fp16 NOT enabled)",
     "c7_block": "whisperx-pyannote31", "control": CONTROL_ID, "c7_tolerance": None,
     "expect": "fast path engages because whisperX hands pyannote an in-memory {'waveform', 'sample_rate'} dict: pre-sliced chunk tensor, "
               "forward_frames per 32 chunks, forward_embedding per 32 active pairs (2-D masks), 0 Audio.crop"},
    {"id": "whisperx-community1-pr1996", "kind": "whisperx", "diarization": "community1", "src": WT / "pr1996" / "src", "repo": WT / "pr1996",
     "ref": "cmp/pr1996 = work/base-4.0.7 + PR #1996", "patch": "pr1996",
     "label": "whisperX 3.8.6 + community-1 (shipped config.yaml) on 4.0.7 + PR #1996, fp32 (the stronger diarizer with the stronger PR)",
     "c7_block": "whisperx-community1", "control": R1_STOCK, "c7_tolerance": None,
     "expect": "same fast path on the community-1 pipeline; RTTM must equal C7 whisperx-community1 = R1 stock-4.0.7 tier RTTMs"},
    {"id": OURS_ID, "kind": "ours", "diarization": None, "src": UPSTREAM / "src", "repo": UPSTREAM,
     "ref": "work/main (fork; the pinned venv's editable install, no PYTHONPATH override)", "patch": None,
     "label": "ours-wordassign (reference; speed_protocol.worker_ours, vad chunk, fork fast path, seg batch 128)",
     "c7_block": "ours-wordassign", "control": None, "c7_tolerance": 0.05,
     "expect": "should reproduce C7 34.5 s/h within ~5 %; RTTM md5 = C7 ours-wordassign = R1 stock-4.0.7 (fork is output-preserving)"},
]
BLOCK_BY_ID = {b["id"]: b for b in BLOCKS}
PATCHED_IDS = [b["id"] for b in BLOCKS if b["patch"]]
WHISPERX_IDS = [b["id"] for b in BLOCKS if b["kind"] == "whisperx"]

now_iso, md5_text, json_md5, sha256_file, write_json, read_json, fmt = (sp.now_iso, sp.md5_text, sp.json_md5, sp.sha256_file,
                                                                        sp.write_json, sp.read_json, sp.fmt)
jsonable = cu.jsonable


# ============================================================================================ worker helpers
def _assert_pyannote_from(expect_src: Path) -> dict[str, Any]:
    import pyannote.audio

    pa_file = Path(pyannote.audio.__file__).resolve()
    if expect_src.resolve() not in pa_file.parents:
        raise RuntimeError(f"pyannote.audio imported from {pa_file}, expected under {expect_src}")
    return {"pyannote_audio_file": str(pa_file).replace("\\", "/"), "pyannote_audio_version": getattr(pyannote.audio, "__version__", None),
            "pyannote_src_expected": str(expect_src).replace("\\", "/"), "sys_path_head": sys.path[:5],
            "pythonpath": os.environ.get("PYTHONPATH")}


class HookedPipeline:
    """Stand-in for ``DiarizationPipeline.model`` during the instrumented pass: forwards the call with a CUDA-synchronising hook."""

    def __init__(self, pipe: Any, torch: Any):
        self.pipe = pipe
        self.torch = torch
        self.last_stages: Optional[dict[str, Any]] = None

    def __call__(self, file: Any, **kwargs: Any) -> Any:
        hook = cu.SyncHook(self.torch)
        sp._sync(self.torch)
        t0 = time.perf_counter()
        out = self.pipe(file, hook=hook, **kwargs)
        sp._sync(self.torch)
        t1 = time.perf_counter()
        stages = hook.stages(t0, t1)
        stages["diar_call_s"] = t1 - t0
        stages["input_is_waveform_dict"] = isinstance(file, dict) and "waveform" in file
        self.last_stages = stages
        return out


# ============================================================================================ worker: whisperX (+ worktree pyannote)
def worker_whisperx(a: argparse.Namespace) -> int:
    import inspect

    block = read_json(Path(a.block_json))
    expect_src = Path(block["src"])
    from wpf.baselines.whisperx_runner import TIMING_NOTES, WhisperXBaseline, prepare_environment

    prepare_environment()          # DLL dir + hygiene BEFORE pyannote.audio / whisperx are imported
    import torch

    prov = _assert_pyannote_from(expect_src)
    import whisperx
    import whisperx.diarize as wxd

    files = sp._load_files(a)
    rec = sp._new_record(a, files, "pinned")
    rec.update(prov)
    rec["block_spec"] = jsonable(block)
    rec["git"] = cu.git_info(Path(block["repo"]))
    src_call = inspect.getsource(wxd.DiarizationPipeline.__call__)
    rec["whisperx_diarization_input"] = {
        "passes_waveform_dict": ("'waveform'" in src_call or '"waveform"' in src_call) and "torch.from_numpy" in src_call,
        "note": "whisperx.diarize.DiarizationPipeline.__call__ builds {'waveform': torch.from_numpy(audio[None, :]), 'sample_rate': 16000} "
                "from the in-memory float32 array -> pyannote receives in-memory input (PR #1996 fast-path precondition)",
        "whisperx_diarize_file": str(Path(wxd.__file__).resolve()).replace("\\", "/")}

    t = time.perf_counter()
    cache = {f["wav"]: whisperx.load_audio(f["wav"]) for f in files}
    rec["predecode_s"] = time.perf_counter() - t
    rec["predecode"] = {f["uri"]: {"n_samples": int(len(cache[f["wav"]])), "duration_s": len(cache[f["wav"]]) / SR} for f in files}
    rec["decoder"] = "whisperx.load_audio (ffmpeg CLI subprocess -> float32 16 kHz)"

    sp._sync(torch)
    baseline = WhisperXBaseline(block["diarization"], device="cuda", batch_size=16, language=files[0]["language"], align=True)
    sp._sync(torch)
    pipe = baseline.diar.model
    sm = baseline._static_meta
    rec.update({"system": baseline.system, "load_s": baseline.load_s, "load_breakdown": baseline.load_breakdown,
                "describe": {"asr": sm["asr"], "diarization": sm["diarization"]}, "config_hash": sm["config_hash"],
                "versions": sm["versions"], "device": sm["device"], "pyannote_fork": sm["pyannote_fork"], "models": sm["models"],
                "torch_info": sp._torch_info(torch), "timing_semantics": TIMING_NOTES,
                "in_memory_mechanism": "whisperx.load_audio replaced by a lookup of the pre-decoded float32 array (same object every pass); "
                                       "run() otherwise unchanged (decode_s measures the lookup)",
                "language_note": "per-file language passed to transcribe() via baseline.language (en for the English files, zh for VC Coach)"})
    rec["pipeline_class"] = type(pipe).__name__
    rec["pipeline_state"] = {k: jsonable(getattr(pipe, k, "<absent>")) for k in
                             ("legacy", "segmentation_batch_size", "embedding_batch_size", "embedding_exclude_overlap", "fast_embeddings",
                              "embedding_chunk_batch_size", "embedding_precision")}
    emb = pipe._embedding
    caps: dict[str, Any] = {"wrapper_class": type(emb).__name__, "model_class": type(getattr(emb, "model_", None)).__name__}
    for attr in ("supports_multi_speaker_masks", "supports_split_forward"):
        try:
            caps[attr] = jsonable(getattr(emb, attr)) if hasattr(type(emb), attr) else "<absent>"
        except Exception as exc:  # noqa: BLE001
            caps[attr] = f"error: {exc!r}"[:200]
    caps["pr1996_has_split_embedding_api"] = jsonable(pipe._has_split_embedding_api()) if hasattr(pipe, "_has_split_embedding_api") else "<absent>"
    caps["pipeline_methods"] = sorted(m for m in ("_get_embeddings_fast", "_get_embeddings_legacy", "_get_embeddings_per_chunk",
                                                   "_get_embeddings_per_pair", "_ensure_waveform", "_preslice_waveforms") if hasattr(pipe, m))
    rec["capabilities"] = caps
    print(f"[{a.block}] pyannote.audio {rec['pyannote_audio_version']} from {rec['pyannote_audio_file']}; pipeline {rec['pipeline_class']} "
          f"state {rec['pipeline_state']}; caps {caps}; whisperX passes waveform dict: {rec['whisperx_diarization_input']['passes_waveform_dict']}", flush=True)

    rttm_dir = Path(a.rttm_out) if a.rttm_out else None
    out_dir = Path(a.words_out) if a.words_out else None
    written: set[str] = set()
    real_load = whisperx.load_audio

    def cached_load(path: Any) -> Any:
        return cache[str(path)]

    def run_one(f: dict[str, Any], key: Optional[str] = None, uri: Optional[str] = None, store: bool = False) -> dict[str, Any]:
        baseline.language = f["language"]
        res = baseline.run(key or f["wav"], uri or f["uri"])
        tm, meta = res["timing"], res["meta"]
        tb, st = meta["timing_breakdown"], meta["stats"]
        entry = {"uri": res["uri"], "language": f["language"], "audio_s": res["audio_s"], "asr_s": tm["asr_s"], "diar_s": tm["diar_s"],
                 "assign_s": tm["assign_s"], "align_s": tb["align_s"], "assign_only_s": tb["assign_only_s"], "ident_s": tm["ident_s"],
                 "total_s": tm["total_s"], "decode_s": tb["decode_s"], "peak_vram_mb": tm["peak_vram_mb"], "warm": tm["warm"],
                 "n_words": len(res["words"]), "n_segments": len(res["segments"]), "n_speakers": st["n_diar_speakers"],
                 "n_diar_turns": st["n_diar_turns"], "n_asr_segments": st["n_asr_segments"],
                 "words_unknown_speaker": st.get("words_unknown_speaker"), "align_per_file": meta["alignment"]["per_file"],
                 "rttm_md5": md5_text(baseline.last_rttm), "words_md5": json_md5(res["words"]), "segments_md5": json_md5(res["segments"]),
                 "text_md5": json_md5([s["text"] for s in res["segments"]])}
        if store and key is None and f["uri"] not in written:
            if rttm_dir is not None:
                rttm_dir.mkdir(parents=True, exist_ok=True)
                (rttm_dir / f"{f['uri']}.rttm").write_text(baseline.last_rttm, encoding="utf-8", newline="\n")
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                with open(out_dir / f"{f['uri']}.json", "w", encoding="utf-8", newline="\n") as fp:
                    json.dump({"uri": res["uri"], "system": res["system"], "audio_s": res["audio_s"], "segments": res["segments"],
                               "words": res["words"], "words_md5": entry["words_md5"], "segments_md5": entry["segments_md5"],
                               "rttm_md5": entry["rttm_md5"]}, fp, ensure_ascii=False, indent=1)
            written.add(f["uri"])
        return entry

    whisperx.load_audio = cached_load
    counters = cu.Counters()
    # warm-up with the counters installed (capability probes / fast-path dispatch happen here)
    restore = cu.install_counters(pipe, counters)
    t = time.perf_counter()
    warm: list[dict[str, Any]] = []
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    warm.append(run_one(wu))
    zh = next((f for f in files if f["uri"] == a.warmup_zh_uri), None)
    if zh is not None:
        cache["warmup-zh"] = cache[zh["wav"]][: int(a.warmup_zh_s * SR)]
        warm.append(run_one(zh, key="warmup-zh", uri=f"{zh['uri']}_warmup{int(a.warmup_zh_s)}s"))
    restore()
    rec["warmup"] = {"files": warm, "wall_s": time.perf_counter() - t, "counters": counters.summary()}
    print(f"[{a.block}] loaded in {baseline.load_s:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s; warm-up counters {rec['warmup']['counters']}", flush=True)

    # hook-free measured passes (C7 protocol)
    sp._run_passes(rec, files, lambda f: run_one(f, store=True), a.passes, torch)
    write_json(Path(a.out), rec)

    # one instrumented in-memory pass: counters + CUDA-synchronising hook inside the pyannote pipeline
    restore = cu.install_counters(pipe, counters)
    hooked = HookedPipeline(pipe, torch)
    baseline.diar.model = hooked
    try:
        sp._sync(torch)
        t_start = time.time()
        p0 = time.perf_counter()
        entries = []
        for f in files:
            counters.reset()
            hooked.last_stages = None
            e = run_one(f)
            e["counters"] = counters.summary()
            e["diar_stages"] = hooked.last_stages
            entries.append(e)
        sp._sync(torch)
        ref = {e["uri"]: e for e in rec["passes"][0]["files"]}
        for e in entries:
            r = ref[e["uri"]]
            e["identical_to_pass1"] = all(e[k] == r[k] for k in ("rttm_md5", "words_md5", "segments_md5", "text_md5"))
        hours = sum(f["audio_s"] for f in files) / 3600.0
        tot = sum(e["total_s"] for e in entries)
        rec["instrumented_pass"] = {"t_start": t_start, "t_end": time.time(), "wall_s": time.perf_counter() - p0, "files": entries,
                                    "note": "counters on the embedding model + Audio.crop; hook handed to the pyannote pipeline (synchronises CUDA "
                                            "at every step it emits) -> diarization-internal split; NOT part of the measured passes"}
        print(f"[{a.block}] instrumented pass: {tot:.2f} s for {hours:.3f} h = {tot / hours:.2f} s/h; "
              f"identical to pass 1: {all(e['identical_to_pass1'] for e in entries)}", flush=True)
    finally:
        baseline.diar.model = pipe
        restore()
        whisperx.load_audio = real_load
    sp._finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: ours (fork, venv default)
def worker_ours(a: argparse.Namespace) -> int:
    block = read_json(Path(a.block_json))
    from wpf.env import prepare_environment

    prepare_environment()
    prov = _assert_pyannote_from(Path(block["src"]))
    print(f"[{a.block}] pyannote.audio {prov['pyannote_audio_version']} from {prov['pyannote_audio_file']}", flush=True)
    ns = argparse.Namespace(kind="ours", block=a.block, files=a.files, out=a.out, passes=a.passes, warmup_uri=a.warmup_uri,
                            warmup_zh_uri=a.warmup_zh_uri, warmup_zh_s=a.warmup_zh_s, vad_mode="chunk", file_path_pass=False)
    rc = sp.worker_ours(ns)
    rec = read_json(Path(a.out))
    rec.update(prov)
    rec["block_spec"] = jsonable(block)
    rec["git"] = cu.git_info(Path(block["repo"]))
    write_json(Path(a.out), rec)
    return rc


WORKERS = {"whisperx": worker_whisperx, "ours": worker_ours}


# ============================================================================================ driver
class Driver:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        if not VENV_PY.is_file():
            raise FileNotFoundError(f"pinned interpreter not found: {VENV_PY}")
        self.data_root = Path(a.data_root).resolve() if a.data_root else WORK / "data"
        subset = set(a.subset.split(",")) if a.subset else None
        self.excluded = sp.parse_excluded(getattr(a, "exclude_corpus", None))
        self.files, self.lists = sp.resolve_tier(self.data_root, subset, self.excluded)
        if a.resume:
            self.exp_dir = Path(a.resume).resolve()
            self.results = read_json(self.exp_dir / "results.json")
        else:
            root = Path(a.out_root).resolve() if a.out_root else WORK / "experiments"
            stamp = a.stamp or _dt.datetime.now().strftime("%Y%m%d-%H%M")
            self.exp_dir = root / f"{stamp}_p10_whisperx_with_prs"
            if self.exp_dir.exists():
                raise FileExistsError(f"experiment folder exists: {self.exp_dir}")
            self.exp_dir.mkdir(parents=True)
            self.results = None
        for sub in ("raw", "logs", "rttm", "out", "blocks", "env"):
            (self.exp_dir / sub).mkdir(exist_ok=True)
        self.log_path = self.exp_dir / "log.txt"
        self.files_json = self.exp_dir / "files.json"
        write_json(self.files_json, self.files)
        self.t_driver_start = time.time()
        self.deadline = self.t_driver_start + DEADLINE_S

    def log(self, msg: str) -> None:
        line = f"{now_iso()} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fp:
            fp.write(line + "\n")

    def save(self) -> None:
        write_json(self.exp_dir / "results.json", self.results)

    def selected_blocks(self) -> list[dict[str, Any]]:
        only = set(self.a.only.split(",")) if self.a.only else None
        unknown = (only or set()) - set(BLOCK_BY_ID)
        if unknown:
            raise ValueError(f"unknown block ids: {sorted(unknown)}")
        return [b for b in BLOCKS if only is None or b["id"] in only]

    # ------------------------------------------------------------------------------ environment / commands
    def worker_env(self, block: dict[str, Any]) -> dict[str, str]:
        env = dict(os.environ)
        paths = [str(block["src"])] if block["kind"] == "whisperx" else []     # worktree src FIRST; ours = venv default (fork)
        paths.append(str(sp.REPO_ROOT))
        env["PYTHONPATH"] = os.pathsep.join(paths)
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["PYANNOTE_METRICS_ENABLED"] = "false"
        env["USE_TF"] = "0"
        env.setdefault("PYANNOTE_FFMPEG_DLL_DIR", str(FFMPEG_DLL))
        return env

    def worker_cmd(self, block: dict[str, Any], bjson: Path, raw: Path) -> list[str]:
        cmd = [str(VENV_PY), str(Path(__file__).resolve()), "worker", "--kind", block["kind"], "--block", block["id"],
               "--block-json", str(bjson), "--files", str(self.files_json), "--out", str(raw), "--passes", str(self.a.passes),
               "--warmup-uri", sp.WARMUP_URI, "--warmup-zh-uri", sp.WARMUP_ZH_URI, "--warmup-zh-s", str(sp.WARMUP_ZH_S)]
        if block["kind"] == "whisperx":
            cmd += ["--rttm-out", str(self.exp_dir / "rttm" / block["id"]), "--words-out", str(self.exp_dir / "out" / block["id"])]
        return cmd

    # ------------------------------------------------------------------------------ GPU quiet logic
    def wait_quiet_window(self) -> dict[str, Any]:
        """Full 5-min window with util <= 3 % (30 samples x 10 s); retry every 60 s until the deadline. Returns a record."""
        info: dict[str, Any] = {"rule": f"{int(QUIET_WINDOW_S / QUIET_SAMPLE_S)} samples x {QUIET_SAMPLE_S:.0f} s all <= {QUIET_WINDOW_UTIL:.0f} % utilisation",
                                "t_start": time.time(), "attempts": [], "ok": False, "skipped": bool(self.a.no_quiet_gate)}
        if self.a.no_quiet_gate:
            info["ok"] = True
            info["t_end"] = time.time()
            return info
        n = int(QUIET_WINDOW_S / QUIET_SAMPLE_S)
        while time.time() < self.deadline:
            maxu = 0.0
            samples = []
            for i in range(n):
                q = sp.gpu_query()
                u = q["util"] if q["util"] is not None else 100.0
                samples.append({"t": q["t"], "util": u, "mem_mb": q["mem_mb"]})
                maxu = max(maxu, u)
                if maxu > QUIET_WINDOW_UTIL:
                    break
                if i < n - 1:
                    time.sleep(QUIET_SAMPLE_S)
            att = {"t": time.time(), "n_samples": len(samples), "max_util": maxu, "mem_mb_last": samples[-1]["mem_mb"] if samples else None}
            info["attempts"].append(att)
            if maxu <= QUIET_WINDOW_UTIL and len(samples) == n:
                info["ok"] = True
                info["t_end"] = time.time()
                self.log(f"quiet window found: {n} samples over {QUIET_WINDOW_S:.0f} s, max util {maxu:.0f} %, mem {att['mem_mb_last']} MB")
                return info
            self.log(f"GPU busy (max util {maxu:.0f} % after {len(samples)} samples of the {QUIET_WINDOW_S:.0f} s window); retry in {QUIET_RETRY_S:.0f} s "
                     f"({(self.deadline - time.time()) / 3600:.1f} h to the deadline)")
            time.sleep(QUIET_RETRY_S)
        info["t_end"] = time.time()
        return info

    # ------------------------------------------------------------------------------ blocks
    def run_block_once(self, block: dict[str, Any], attempt: int) -> dict[str, Any]:
        bid = block["id"]
        if self.a.no_quiet_gate:
            quiet, snaps = True, [sp.gpu_snapshot()]
        else:
            quiet, snaps = sp.wait_for_quiet_gpu(self.log)
        idle_mem = snaps[-1].get("mem_mb") if snaps else None
        result: dict[str, Any] = {"block": bid, "kind": block["kind"], "attempt": attempt, "gpu_quiet_before": quiet,
                                  "gpu_snapshots_before": snaps, "quiet_gate_disabled": bool(self.a.no_quiet_gate), "status": None}
        if not quiet:
            result["status"] = "skipped_gpu_busy"
            self.log(f"[{bid}] gate: GPU not quiet after {sp.GPU_MAX_WAIT_S:.0f} s -> will retry after the next quiet window")
            return result
        bjson = self.exp_dir / "blocks" / f"{bid}.json"
        write_json(bjson, jsonable(block))
        raw_path = self.exp_dir / "raw" / f"{bid}.json"
        if raw_path.exists():
            raw_path.unlink()
        for d in (self.exp_dir / "rttm" / bid, self.exp_dir / "out" / bid):
            if d.is_dir():
                for p in list(d.glob("*.rttm")) + list(d.glob("*.json")):
                    p.unlink()
        cmd = self.worker_cmd(block, bjson, raw_path)
        env = self.worker_env(block)
        log_path = self.exp_dir / "logs" / f"{bid}{'' if attempt == 1 else f'.attempt{attempt}'}.log"
        self.log(f"[{bid}] start attempt {attempt} ({self.a.passes} passes); PYTHONPATH={env['PYTHONPATH']}; idle GPU mem {idle_mem} MB; log {log_path.name}")
        sampler = sp.GpuSampler()
        sampler.start()
        t_launch = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"# {now_iso()} PYTHONPATH={env['PYTHONPATH']}\n# $ {' '.join(cmd)}\n")
            lf.flush()
            proc = subprocess.Popen(cmd, cwd=str(SOUND_PROCESS), env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
        t_exit = time.time()
        time.sleep(2.0)
        samples = sampler.stop()
        raw = read_json(raw_path) if raw_path.is_file() else None
        own = {proc.pid}
        if raw and raw.get("pid"):
            own.add(int(raw["pid"]))
        gpu = sp.analyze_gpu(samples, raw, idle_mem, own, t_launch, t_exit)
        if raw and raw.get("instrumented_pass"):
            w = raw["instrumented_pass"]
            gpu["instrumented_pass"] = cu.gpu_window(samples, w["t_start"], w["t_end"], idle_mem, own)
        result.update({"cmd": cmd, "pythonpath": env["PYTHONPATH"], "log": str(log_path.relative_to(self.exp_dir)).replace("\\", "/"), "rc": rc,
                       "t_launch": t_launch, "t_exit": t_exit, "wall_s": t_exit - t_launch,
                       "raw_path": str(raw_path.relative_to(self.exp_dir)).replace("\\", "/") if raw else None, "gpu": gpu, "raw": raw})
        if rc != 0 or raw is None or not raw.get("passes"):
            result["status"] = "failed"
            self.log(f"[{bid}] FAILED rc={rc}, raw={'present' if raw else 'missing'}; see {log_path}")
            return result
        result["status"] = "ok"
        st = sp.block_stats(raw, sp.E2E_STAGES)
        self.log(f"[{bid}] done in {t_exit - t_launch:.0f} s; load {fmt(raw.get('load_s'))} s; passes {len(raw['passes'])}; "
                 f"total {fmt(st['total_s_per_h_median'], 2)} s/h [{fmt(st['total_s_per_h_ci95'][0], 2)}, {fmt(st['total_s_per_h_ci95'][1], 2)}]; "
                 f"stages {json.dumps({k: round(v, 2) for k, v in st['stages_s_per_h_median'].items()})}; identical across passes: "
                 f"{raw.get('identical_across_passes')}; GPU quiet during passes: {gpu['all_measured_passes_quiet']}; "
                 f"nvidia-smi peak +{fmt(gpu['block']['mem_peak_delta_mb'], 0)} MB over idle; pyannote from {raw.get('pyannote_audio_file')}")
        if raw.get("identical_across_passes") is False:
            self.log(f"[{bid}] WARNING outputs differ across passes: {json.dumps(raw.get('mismatches'))[:600]}")
        return result

    def run_block(self, block: dict[str, Any]) -> dict[str, Any]:
        attempts: list[dict[str, Any]] = []
        windows: list[dict[str, Any]] = []
        attempt = 0
        while True:
            if time.time() > self.deadline:
                self.log(f"[{block['id']}] 12 h deadline reached before a quiet run could be completed")
                final: dict[str, Any] = {"block": block["id"], "kind": block["kind"], "status": "deadline_gpu_never_quiet"}
                break
            win = self.wait_quiet_window()
            windows.append({k: v for k, v in win.items() if k != "attempts"} | {"n_retries": len(win.get("attempts", []))})
            if not win["ok"]:
                final = {"block": block["id"], "kind": block["kind"], "status": "deadline_gpu_never_quiet"}
                break
            attempt += 1
            res = self.run_block_once(block, attempt)
            attempts.append(res)
            if res["status"] == "skipped_gpu_busy":
                continue                                    # retry later (next quiet window), never report partial
            if res["status"] != "ok":
                final = res
                break
            if res["gpu"]["all_measured_passes_quiet"]:
                final = res
                break
            if attempt >= MAX_ATTEMPTS:
                self.log(f"[{block['id']}] foreign python process on the GPU in every attempt ({MAX_ATTEMPTS}); keeping the last run, flagged")
                final = res
                break
            self.log(f"[{block['id']}] a foreign python process held the GPU during a measured pass -> re-running the block after the next quiet window")
        final["quiet_windows"] = windows
        if len(attempts) > 1 or (attempts and attempts[-1] is not final):
            final["previous_attempts"] = [{k: v for k, v in r.items() if k != "raw"} for r in attempts if r is not final]
        return final

    # ------------------------------------------------------------------------------ environment record
    def environment(self) -> dict[str, Any]:
        env = sp.collect_environment({"pinned": VENV_PY}, self.exp_dir, self.lists)
        env["protocol"] = PROTOCOL_VERSION
        env["worktrees"] = {b["id"]: {"src": jsonable(b["src"]), "ref": b["ref"], **cu.git_info(Path(b["repo"]))} for b in BLOCKS}
        patches: dict[str, Any] = {}
        for pid, p in cu.PATCHES.items():
            saved = p["saved"]
            patches[pid] = {"title": p["title"], "author": p["author"], "targets_branch": p["target"], "url": p["url"],
                            "saved_path": jsonable(saved), "sha256": sha256_file(saved), "adaptation": cu.ADAPTATION_NOTES[pid]}
        env["patches"] = patches
        env["community1_config_sha256"] = sha256_file(cu.MODEL_CFG)
        env["c7_reference"] = {"dir": jsonable(C7_DIR), "speed_json_sha256": sha256_file(C7_DIR / "speed.json")}
        env["r1_stock_rttm_dir"] = {"dir": jsonable(R1_STOCK_RTTM_DIR), "exists": R1_STOCK_RTTM_DIR.is_dir()}
        env["quiet_logic"] = {"window": f"{QUIET_WINDOW_S:.0f} s with every 10 s sample <= {QUIET_WINDOW_UTIL:.0f} % before every block and before every retry "
                                        f"(retry every {QUIET_RETRY_S:.0f} s)",
                              "gate": f"C7 gate before every block: util <= {sp.GPU_QUIET_UTIL:.0f} % and no python compute process (wait {sp.GPU_WAIT_S:.0f} s, max {sp.GPU_MAX_WAIT_S:.0f} s); "
                                      "skipped block -> retried after the next quiet window",
                              "foreign_process_rule": f"a measured pass with a foreign python process -> block re-run (max {MAX_ATTEMPTS} attempts)",
                              "deadline_h": DEADLINE_S / 3600.0, "disabled": bool(self.a.no_quiet_gate)}
        return env

    # ------------------------------------------------------------------------------ main
    def run(self) -> int:
        a = self.a
        if self.results is None:
            self.log(f"experiment {self.exp_dir}")
            self.log(f"tier: {len(self.files)} files, {sum(f['audio_s'] for f in self.files) / 3600:.3f} h; passes {a.passes}; quiet gate {'DISABLED (smoke)' if a.no_quiet_gate else 'on'}")
            self.results = {"exp_id": self.exp_dir.name, "created": now_iso(), "protocol": {
                "version": PROTOCOL_VERSION, "passes": a.passes, "excluded_corpora": sorted(self.excluded),
                "reference_dirs": {"c7": str(C7_DIR).replace("\\", "/"), "r1_stock_rttm": str(R1_STOCK_RTTM_DIR).replace("\\", "/")},
                "warmup": {"uri": sp.WARMUP_URI, "zh_uri": sp.WARMUP_ZH_URI, "zh_s": sp.WARMUP_ZH_S},
                "bootstrap": {"n": sp.BOOT_N, "seed": sp.BOOT_SEED, "scheme": "files resampled with replacement, one random pass per drawn file; pooled s/h"},
                "in_memory": "system run() with the audio decode replaced by a lookup of the pre-decoded waveform (see module docstring)",
                "stages": "asr_s = whisperX transcribe (VAD + batched faster-whisper); diar_s = DiarizationPipeline call; align_s = wav2vec2 alignment; "
                          "assign_only_s = assign_word_speakers + output; ours: asr_s (incl. silero chunk planning) / diar_s / assign_s",
                "description": __doc__},
                "files": self.files, "environment": self.environment(), "blocks": {}, "analysis": None}
            self.save()
        else:
            self.log(f"resuming {self.exp_dir}")
        for block in self.selected_blocks():
            prev = self.results["blocks"].get(block["id"])
            if prev and prev.get("status") == "ok" and not a.redo:
                self.log(f"[{block['id']}] already done (resume) - skipped")
                continue
            self.results["blocks"][block["id"]] = self.run_block(block)
            self.save()
        self.results["analysis"] = analyze(self.results, self.exp_dir, self.log)
        self.results["finished"] = now_iso()
        self.save()
        (self.exp_dir / "summary.md").write_text(render_summary(self.results), encoding="utf-8", newline="\n")
        self.log(f"summary written: {self.exp_dir / 'summary.md'}")
        return 0


# ============================================================================================ analysis
def _load_c7() -> dict[str, Any]:
    """C7 reference: median / CI95 and the pass-1 md5s per block (speed.json of 20261001-0949_p10_speed_protocol)."""
    out: dict[str, Any] = {"available": False, "dir": jsonable(C7_DIR)}
    p = C7_DIR / "speed.json"
    if not p.is_file():
        return out
    d = read_json(p)
    out["available"] = True
    out["blocks"] = {}
    for bid in ("whisperx-pyannote31", "whisperx-community1", "ours-wordassign"):
        res = d.get("blocks", {}).get(bid)
        if not res or res.get("status") != "ok":
            continue
        e2e = d.get("summary", {}).get("e2e", {}).get(bid, {})
        md5 = {e["uri"]: {k: e.get(k) for k in ("rttm_md5", "words_md5", "segments_md5", "n_words", "n_speakers")} for e in res["raw"]["passes"][0]["files"]}
        st = e2e.get("stages_s_per_h_median", {})
        out["blocks"][bid] = {"total_s_per_h_median": e2e.get("total_s_per_h_median"), "ci95": e2e.get("total_s_per_h_ci95"),
                              "stages_s_per_h_median": st, "extras": e2e.get("extras"), "md5": md5,
                              "torch_peak_vram_mb": e2e.get("torch_peak_vram_mb"), "nvidia_smi_peak_delta_mb": e2e.get("nvidia_smi_peak_delta_mb")}
    return out


def _pooled_instrumented(pass_rec: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not pass_rec:
        return {}
    entries = pass_rec["files"]
    hours = sum(e["audio_s"] for e in entries) / 3600.0
    out: dict[str, Any] = {"n_files": len(entries), "audio_h": hours, "total_s_per_h": sum(e["total_s"] for e in entries) / hours,
                           "stages_s_per_h": {k: sum(e[k] for e in entries) / hours for k in ("asr_s", "diar_s", "align_s", "assign_only_s")},
                           "diar_stages_s_per_h": {}, "counters": {}, "nan_rows": 0, "nan_chunks": 0, "embeddings_shape": None,
                           "identical_to_pass1": all(e.get("identical_to_pass1") for e in entries),
                           "input_is_waveform_dict": all((e.get("diar_stages") or {}).get("input_is_waveform_dict") for e in entries)}
    for k in cu.STAGES:
        vals = [(e.get("diar_stages") or {}).get(k) for e in entries]
        out["diar_stages_s_per_h"][k] = sum(v for v in vals if v is not None) / hours if any(v is not None for v in vals) else None
    for e in entries:
        for k, c in (e.get("counters") or {}).items():
            acc = out["counters"].setdefault(k, {"calls": 0, "items": 0, "max_batch": 0})
            acc["calls"] += c.get("calls", 0)
            acc["items"] += c.get("items", 0)
            acc["max_batch"] = max(acc["max_batch"], c.get("max_batch", 0))
            for kk, vv in c.items():
                if isinstance(vv, list):
                    acc[kk] = sorted(set(acc.get(kk, [])) | set(vv), key=str)
        info = (e.get("diar_stages") or {}).get("embeddings_artifact") or {}
        out["nan_rows"] += info.get("n_nan_rows") or 0
        out["nan_chunks"] += info.get("n_nan_chunks_all_speakers") or 0
        out["embeddings_shape"] = out["embeddings_shape"] or info.get("shape")
    out["per_file"] = [{"uri": e["uri"], "total_s": e["total_s"], "diar_s": e["diar_s"], "diar_stages": e.get("diar_stages"), "counters": e.get("counters"),
                        "identical_to_pass1": e.get("identical_to_pass1"), "peak_vram_mb": e.get("peak_vram_mb")} for e in entries]
    return out


def _path_verdict(counters: dict[str, Any]) -> str:
    """Human-readable embedding path from the pooled counters (R1 semantics)."""
    if not counters:
        return "n/a"
    crop = counters.get("audio_crop", {}).get("calls", 0)
    fwd = counters.get("model_forward", {})
    trunk = counters.get("resnet_forward_frames", {}).get("calls", 0)
    pool = counters.get("resnet_forward_embedding", {})
    ndim = fwd.get("weights_ndim") or []
    if crop == 0 and trunk and pool.get("calls"):
        return (f"PR #1996 fast path ENGAGED: 0 Audio.crop, {trunk} trunk forwards (forward_frames) over {counters.get('resnet_forward_frames', {}).get('items')} chunks, "
                f"{pool.get('calls')} pooling calls over {pool.get('items')} active pairs (mask ndim {pool.get('weights_ndim')})")
    if crop and fwd.get("calls") and 3 in ndim:
        return f"PR #2048 path ENGAGED: {fwd.get('calls')} forwards over {fwd.get('items')} chunks with 3-D masks (max batch {fwd.get('max_batch')}), {crop} Audio.crop"
    if crop and fwd.get("calls"):
        return f"legacy per-pair path: {fwd.get('calls')} forwards over {fwd.get('items')} (chunk, speaker) waveforms (mask ndim {ndim}), {crop} Audio.crop"
    return f"unclassified: {json.dumps(counters)[:300]}"


def _load_scoring(log: Callable[[str], None]) -> Optional[dict[str, Any]]:
    try:
        if str(EVAL_DIR) not in sys.path:
            sys.path.insert(0, str(EVAL_DIR))
        from pyannote.core import Segment, Timeline
        from pyannote.metrics.diarization import DiarizationErrorRate
        from pyeval import data as pdata
        from pyeval.score import Scorer, load_rttm

        return {"Segment": Segment, "Timeline": Timeline, "DER": DiarizationErrorRate, "pdata": pdata, "scorer": Scorer(), "load_rttm": load_rttm}
    except Exception as exc:  # noqa: BLE001
        log(f"scoring unavailable: {exc!r}")
        return None


def analyze(results: dict[str, Any], exp_dir: Path, log: Callable[[str], None]) -> dict[str, Any]:
    from collections import Counter

    an: dict[str, Any] = {"blocks": {}, "identity": {}, "der": {}, "comparison": {}, "c7": None, "notes": []}
    c7 = _load_c7()
    an["c7"] = {"available": c7["available"], "dir": c7["dir"], "blocks": {k: {kk: vv for kk, vv in v.items() if kk != "md5"} for k, v in c7.get("blocks", {}).items()}}
    files = results["files"]
    uris = [f["uri"] for f in files]
    hours = sum(f["audio_s"] for f in files) / 3600.0

    # ---- per-block statistics
    for b in BLOCKS:
        bid = b["id"]
        res = results["blocks"].get(bid)
        if not res or res.get("status") != "ok":
            an["blocks"][bid] = {"status": (res or {}).get("status", "not run"), "label": b["label"]}
            continue
        raw = res["raw"]
        st = sp.block_stats(raw, sp.E2E_STAGES)
        extras: dict[str, Any] = {}
        for k in ("align_s", "assign_only_s", "decode_s", "chunking_s"):
            vals = [sum(float(e.get(k) or 0.0) for e in p["files"]) / st["audio_h"] for p in raw["passes"] if any(k in e for e in p["files"])]
            if vals:
                extras[k + "_per_h_median"] = statistics.median(vals)
        g = res["gpu"]
        inst = _pooled_instrumented(raw.get("instrumented_pass"))
        c7b = c7.get("blocks", {}).get(b["c7_block"]) if c7["available"] else None
        c7_cmp = None
        if c7b and c7b.get("total_s_per_h_median") and set(uris) == set(c7b.get("md5") or {}):   # same tier files as the C7 record
            dev = st["total_s_per_h_median"] / c7b["total_s_per_h_median"] - 1.0
            c7_cmp = {"c7_block": b["c7_block"], "c7_median": c7b["total_s_per_h_median"], "c7_ci95": c7b.get("ci95"), "deviation": dev,
                      "tolerance": b["c7_tolerance"], "within_tolerance": (abs(dev) <= b["c7_tolerance"]) if b["c7_tolerance"] is not None else None}
        an["blocks"][bid] = {"status": "ok", "label": b["label"], "kind": b["kind"], "diarization": b.get("diarization"), "ref": b["ref"], "patch": b["patch"],
                             "pyannote_audio_file": raw.get("pyannote_audio_file"), "pyannote_audio_version": raw.get("pyannote_audio_version"),
                             "git": raw.get("git"), "pipeline_state": raw.get("pipeline_state"), "capabilities": raw.get("capabilities"),
                             "whisperx_diarization_input": raw.get("whisperx_diarization_input"), "describe": raw.get("describe"),
                             "load_s": raw.get("load_s"), "load_breakdown": raw.get("load_breakdown"), **st, "extras": extras,
                             "nvidia_smi_peak_mb": g["block"]["mem_peak_mb"], "nvidia_smi_peak_delta_mb": g["block"]["mem_peak_delta_mb"],
                             "nvidia_smi_idle_mb": g["idle_mem_mb"], "gpu_util_mean_block": g["block"]["util_mean"], "gpu_util_max_block": g["block"]["util_max"],
                             "gpu_quiet_before": res.get("gpu_quiet_before"), "all_measured_passes_quiet": g["all_measured_passes_quiet"],
                             "foreign_python_pids": sorted({p for pp in g.get("per_pass", []) for p in pp.get("foreign_python_pids", [])}),
                             "identical_across_passes": raw.get("identical_across_passes"), "mismatches": raw.get("mismatches"),
                             "instrumented_pass": inst, "path_verdict": _path_verdict(inst.get("counters", {})) if inst else None,
                             "warmup_counters": (raw.get("warmup") or {}).get("counters"), "warmup_path_verdict": _path_verdict((raw.get("warmup") or {}).get("counters") or {}),
                             "c7": c7_cmp, "wall_s": res.get("wall_s"), "attempts": 1 + len(res.get("previous_attempts") or []),
                             "quiet_windows": res.get("quiet_windows")}
    ok = {bid: v for bid, v in an["blocks"].items() if v.get("status") == "ok"}

    # ---- speed-ups vs the control (block 1) and the diarization-stage view
    ctrl = ok.get(CONTROL_ID)
    for bid, v in ok.items():
        if ctrl:
            v["speedup_vs_control_total"] = ctrl["total_s_per_h_median"] / v["total_s_per_h_median"]
            v["speedup_vs_control_diar"] = ctrl["stages_s_per_h_median"]["diar_s"] / v["stages_s_per_h_median"]["diar_s"] if v["stages_s_per_h_median"].get("diar_s") else None
            v["saved_s_per_h_vs_control"] = ctrl["total_s_per_h_median"] - v["total_s_per_h_median"]
        else:
            v["speedup_vs_control_total"] = v["speedup_vs_control_diar"] = v["saved_s_per_h_vs_control"] = None

    # ---- identity: across passes (worker), vs control of this run, vs C7 md5s, vs R1 stock RTTMs
    r1_stock: dict[str, bytes] = {}
    if R1_STOCK_RTTM_DIR.is_dir():
        for u in uris:
            p = R1_STOCK_RTTM_DIR / f"{u}.rttm"
            if p.is_file():
                r1_stock[u] = p.read_bytes()
    for b in BLOCKS:
        bid = b["id"]
        if bid not in ok:
            continue
        raw = results["blocks"][bid]["raw"]
        pass1 = {e["uri"]: e for e in raw["passes"][0]["files"]}
        ident: dict[str, Any] = {"across_passes": raw.get("identical_across_passes"), "control": b["control"]}
        # vs control
        if b["control"] == CONTROL_ID and CONTROL_ID in ok and bid != CONTROL_ID:
            cpass1 = {e["uri"]: e for e in results["blocks"][CONTROL_ID]["raw"]["passes"][0]["files"]}
            cmp_rows = []
            for u in uris:
                hp, cp = exp_dir / "rttm" / bid / f"{u}.rttm", exp_dir / "rttm" / CONTROL_ID / f"{u}.rttm"
                row = {"uri": u, "rttm_bytes_identical": (hp.read_bytes() == cp.read_bytes()) if hp.is_file() and cp.is_file() else None,
                       "words_md5_identical": pass1[u]["words_md5"] == cpass1[u]["words_md5"],
                       "segments_md5_identical": pass1[u]["segments_md5"] == cpass1[u]["segments_md5"],
                       "text_md5_identical": pass1[u].get("text_md5") == cpass1[u].get("text_md5") if "text_md5" in cpass1[u] else None,
                       "n_words": pass1[u]["n_words"], "n_words_control": cpass1[u]["n_words"], "n_speakers": pass1[u]["n_speakers"], "n_speakers_control": cpass1[u]["n_speakers"]}
                if row["rttm_bytes_identical"] is False:
                    lh, ls = Counter(cu._rttm_lines(hp)), Counter(cu._rttm_lines(cp))
                    row["n_rttm_lines_differ"] = sum(((lh - ls) + (ls - lh)).values())
                cmp_rows.append(row)
            ident["vs_control"] = {"per_file": cmp_rows,
                                   "rttm_identical": sum(1 for r in cmp_rows if r["rttm_bytes_identical"]), "words_identical": sum(1 for r in cmp_rows if r["words_md5_identical"]),
                                   "segments_identical": sum(1 for r in cmp_rows if r["segments_md5_identical"]), "text_identical": sum(1 for r in cmp_rows if r["text_md5_identical"]),
                                   "n": len(cmp_rows), "all_identical": all(r["rttm_bytes_identical"] and r["words_md5_identical"] and r["segments_md5_identical"] for r in cmp_rows)}
        elif b["control"] == R1_STOCK and r1_stock:
            cmp_rows = []
            for u in uris:
                hp = exp_dir / "rttm" / bid / f"{u}.rttm"
                same = (hp.read_bytes() == r1_stock[u]) if hp.is_file() and u in r1_stock else None
                row = {"uri": u, "rttm_bytes_identical": same, "n_speakers": pass1[u]["n_speakers"]}
                if same is False:
                    lh, ls = Counter(cu._rttm_lines(hp)), Counter(cu._rttm_lines(R1_STOCK_RTTM_DIR / f"{u}.rttm"))
                    row["n_rttm_lines_differ"] = sum(((lh - ls) + (ls - lh)).values())
                cmp_rows.append(row)
            ident["vs_control"] = {"per_file": cmp_rows, "rttm_identical": sum(1 for r in cmp_rows if r["rttm_bytes_identical"]), "n": len(cmp_rows),
                                   "all_identical": all(r["rttm_bytes_identical"] for r in cmp_rows),
                                   "note": "control = R1 stock-4.0.7 tier RTTMs (byte-identical to C7 whisperx-community1 by md5)"}
        # vs C7 md5s
        c7b = c7.get("blocks", {}).get(b["c7_block"]) if c7["available"] else None
        if c7b:
            rows = []
            for u in uris:
                m = c7b["md5"].get(u)
                if not m:
                    continue
                rows.append({"uri": u, "rttm_md5_identical": pass1[u]["rttm_md5"] == m["rttm_md5"], "words_md5_identical": pass1[u]["words_md5"] == m["words_md5"],
                             "segments_md5_identical": pass1[u]["segments_md5"] == m["segments_md5"], "n_words": pass1[u]["n_words"], "n_words_c7": m["n_words"],
                             "n_speakers": pass1[u]["n_speakers"], "n_speakers_c7": m["n_speakers"]})
            ident["vs_c7"] = {"c7_block": b["c7_block"], "per_file": rows, "n": len(rows),
                              "rttm_identical": sum(1 for r in rows if r["rttm_md5_identical"]), "words_identical": sum(1 for r in rows if r["words_md5_identical"]),
                              "segments_identical": sum(1 for r in rows if r["segments_md5_identical"]),
                              "all_identical": bool(rows) and all(r["rttm_md5_identical"] and r["words_md5_identical"] and r["segments_md5_identical"] for r in rows)}
        # ours / community1 vs R1 stock md5 (RTTM only)
        if r1_stock and bid in (OURS_ID, "whisperx-community1-pr1996"):
            ident["rttm_md5_vs_r1_stock"] = {u: pass1[u]["rttm_md5"] == md5_text(r1_stock[u]) for u in uris if u in r1_stock}
        an["identity"][bid] = ident

    # ---- DER on the tier files with references (whisperX blocks have RTTM files; control dirs: block 1 / R1 stock)
    sc = _load_scoring(log)
    if sc is None:
        an["notes"].append("scoring unavailable: DER skipped")
    else:
        pdata, scorer, load_rttm, DER, Segment, Timeline = sc["pdata"], sc["scorer"], sc["load_rttm"], sc["DER"], sc["Segment"], sc["Timeline"]
        refs: dict[str, Any] = {}
        for f in files:
            try:
                if pdata.has_reference(f["corpus"], f["subset"], f["uri"]):
                    ann, uem = pdata.load_reference(f["corpus"], f["subset"], f["uri"])
                    refs[f["uri"]] = {"ref": ann, "uem": uem, "has_ref": True}
                else:
                    refs[f["uri"]] = {"ref": None, "uem": Timeline([Segment(0.0, f["audio_s"])], uri=f["uri"]), "has_ref": False}
            except Exception as exc:  # noqa: BLE001
                refs[f["uri"]] = {"ref": None, "uem": Timeline([Segment(0.0, f["audio_s"])], uri=f["uri"]), "has_ref": False, "error": repr(exc)[:200]}
        an["references"] = {u: {"has_ref": r["has_ref"], "uem_s": float(r["uem"].duration())} for u, r in refs.items()}
        der0 = DER(collar=0.0, skip_overlap=False)

        def score_dir(rttm_dir: Path, control_dir: Optional[Path]) -> dict[str, Any]:
            der: dict[str, Any] = {"per_file": [], "pooled_with_ref": None, "n_files_with_ref": 0, "pooled_vs_control_all": None}
            comps = {"fa": 0.0, "miss": 0.0, "conf": 0.0, "total": 0.0}
            vs = {"err": 0.0, "total": 0.0}
            for f in files:
                u = f["uri"]
                hp = rttm_dir / f"{u}.rttm"
                if not hp.is_file():
                    der["per_file"].append({"uri": u, "missing": True})
                    continue
                hyp = load_rttm(hp, uri=u)
                row: dict[str, Any] = {"uri": u, "corpus": f["corpus"], "has_ref": refs[u]["has_ref"], "n_speakers": len(hyp.labels())}
                if refs[u]["has_ref"]:
                    r = scorer.score_file(u, refs[u]["ref"], refs[u]["uem"], hyp, dataset=f["corpus"])
                    row.update({"der_c0": r["der_c0"], "jer": r["jer"], "n_ref_speakers": r["n_ref"], "components": r["components"]})
                    for k in comps:
                        comps[k] += r["components"][k]
                    der["n_files_with_ref"] += 1
                if control_dir is not None and (control_dir / f"{u}.rttm").is_file():
                    sto = load_rttm(control_dir / f"{u}.rttm", uri=u)
                    d = der0(sto, hyp, uem=refs[u]["uem"], detailed=True)
                    row["der_vs_control_as_ref"] = 100.0 * float(d["diarization error rate"])
                    vs["err"] += float(d["false alarm"]) + float(d["missed detection"]) + float(d["confusion"])
                    vs["total"] += float(d["total"])
                der["per_file"].append(row)
            if comps["total"] > 0:
                der["pooled_with_ref"] = 100.0 * (comps["fa"] + comps["miss"] + comps["conf"]) / comps["total"]
                der["components"] = comps
            if vs["total"] > 0:
                der["pooled_vs_control_all"] = 100.0 * vs["err"] / vs["total"]
            return der

        control_dirs = {CONTROL_ID: exp_dir / "rttm" / CONTROL_ID, R1_STOCK: R1_STOCK_RTTM_DIR}
        if R1_STOCK_RTTM_DIR.is_dir():
            an["der"][R1_STOCK] = {"label": "R1 stock-4.0.7 tier RTTMs (= C7 whisperx-community1 / ours-wordassign RTTMs by md5)", **score_dir(R1_STOCK_RTTM_DIR, None)}
        for b in BLOCKS:
            bid = b["id"]
            if bid not in ok or b["kind"] != "whisperx":
                continue
            cdir = control_dirs.get(b["control"]) if b["control"] else None
            d = score_dir(exp_dir / "rttm" / bid, cdir if (cdir and cdir.is_dir()) else None)
            cref = an["der"].get(b["control"]) if b["control"] else None
            if cref is None and b["control"] == CONTROL_ID and CONTROL_ID in ok:
                cref = an["der"].get(CONTROL_ID) or score_dir(exp_dir / "rttm" / CONTROL_ID, None)
            d["control"] = b["control"]
            d["pooled_with_ref_control"] = cref.get("pooled_with_ref") if cref else None
            d["delta_pooled_vs_control"] = (d["pooled_with_ref"] - cref["pooled_with_ref"]) if (cref and d["pooled_with_ref"] is not None and cref.get("pooled_with_ref") is not None) else None
            an["der"][bid] = d
        if OURS_ID in ok and R1_STOCK in an["der"]:
            same = an["identity"].get(OURS_ID, {}).get("rttm_md5_vs_r1_stock") or {}
            an["der"][OURS_ID] = {"note": "ours writes no RTTM files in this run; its RTTM md5s equal the R1 stock-4.0.7 RTTMs on "
                                          f"{sum(1 for v in same.values() if v)}/{len(same)} files, so the R1 stock DER applies" if same and all(same.values()) else
                                          "ours RTTM md5s differ from R1 stock on some files; DER not transferred",
                                  "pooled_with_ref": an["der"][R1_STOCK]["pooled_with_ref"] if same and all(same.values()) else None,
                                  "n_files_with_ref": an["der"][R1_STOCK]["n_files_with_ref"] if same and all(same.values()) else 0}

    # ---- the paper's question: ours vs the best patched whisperX stack
    ours = ok.get(OURS_ID)
    patched = {bid: ok[bid] for bid in PATCHED_IDS if bid in ok}
    comp: dict[str, Any] = {"ours_s_per_h": ours["total_s_per_h_median"] if ours else None, "ours_ci95": ours["total_s_per_h_ci95"] if ours else None,
                            "control_s_per_h": ctrl["total_s_per_h_median"] if ctrl else None,
                            "patched": {bid: {"total_s_per_h": v["total_s_per_h_median"], "ci95": v["total_s_per_h_ci95"], "diar_s_per_h": v["stages_s_per_h_median"].get("diar_s"),
                                              "speedup_vs_control": v.get("speedup_vs_control_total")} for bid, v in patched.items()}}
    if patched:
        best = min(patched, key=lambda k: patched[k]["total_s_per_h_median"])
        comp["best_patched"] = {"block": best, "total_s_per_h": patched[best]["total_s_per_h_median"], "ci95": patched[best]["total_s_per_h_ci95"]}
        if ours:
            comp["ratio_best_patched_over_ours"] = patched[best]["total_s_per_h_median"] / ours["total_s_per_h_median"]
            comp["ratio_control_over_ours"] = (ctrl["total_s_per_h_median"] / ours["total_s_per_h_median"]) if ctrl else None
            comp["ci_overlap_best_patched_vs_ours"] = not (patched[best]["total_s_per_h_ci95"][0] > ours["total_s_per_h_ci95"][1] or
                                                           patched[best]["total_s_per_h_ci95"][1] < ours["total_s_per_h_ci95"][0])
            # what the PRs can and cannot remove: whisperX's non-diarization stages
            wx = patched[best]["stages_s_per_h_median"]
            comp["best_patched_non_diarization_s_per_h"] = wx.get("asr_s", 0.0) + wx.get("assign_s", 0.0)
            comp["best_patched_diar_s_per_h"] = wx.get("diar_s")
            comp["ours_diar_s_per_h"] = ours["stages_s_per_h_median"].get("diar_s")
            comp["verdict"] = (f"the best patched whisperX stack ({best}) is {comp['ratio_best_patched_over_ours']:.2f}x slower than ours "
                               f"({patched[best]['total_s_per_h_median']:.1f} vs {ours['total_s_per_h_median']:.1f} s/h); even with its diarization stage set to zero it would "
                               f"still need {comp['best_patched_non_diarization_s_per_h']:.1f} s/h for ASR + wav2vec2 alignment + assignment")
    an["comparison"] = comp
    return an


# ============================================================================================ summary
def render_summary(results: dict[str, Any]) -> str:
    A = results.get("analysis") or {}
    B = A.get("blocks", {})
    env = results["environment"]
    files = results["files"]
    hours = sum(f["audio_s"] for f in files) / 3600.0
    L: list[str] = []
    L.append(f"# R3 whisperX + pyannote with upstream PRs #1996 / #2048 - `{results['exp_id']}`")
    L.append("")
    tier_desc = ", ".join(f"{f['uri']} {f['audio_s']:.0f} s {f['language']}" for f in files)
    L.append(f"Protocol: {results['protocol']['version']}. Speed tier {len(files)} files / {hours:.2f} h ({tier_desc}); warm, pre-decoded in-memory, "
             f"1 warm-up ({sp.WARMUP_URI} + first {sp.WARMUP_ZH_S:.0f} s of {sp.WARMUP_ZH_URI}) + {results['protocol']['passes']} hook-free measured passes, "
             f"CUDA-synchronised at the pipelines' own stage boundaries, languages en / zh (VC Coach); s/h = pooled seconds per audio hour per pass, median over "
             f"passes; CI95 = bootstrap over files x passes (n = {sp.BOOT_N}); torch peak = max over files of torch.cuda.max_memory_allocated (CTranslate2 excluded); "
             f"nvidia-smi peak = device memory.used at 1 Hz during the block minus the idle baseline before launch. Quiet GPU: {env.get('quiet_logic', {}).get('window')}; "
             f"{env.get('quiet_logic', {}).get('gate')}{' - DISABLED (smoke run)' if env.get('quiet_logic', {}).get('disabled') else ''}. "
             f"GPU: {(env.get('gpu') or {}).get('nvidia_smi')}; {env.get('host', {}).get('platform')}.")
    L.append("")
    L.append("Blocks (one process each; whisperX blocks import pyannote.audio from the worktree put FIRST on PYTHONPATH, asserted in the worker):")
    L.append("")
    L.append("| block | pyannote.audio code | git head | pyannote.audio imported from | pipeline state | embedding path (warm-up counters) |")
    L.append("|---|---|---|---|---|---|")
    tw = env.get("worktrees", {})
    for b in BLOCKS:
        bid = b["id"]
        r = B.get(bid, {})
        w = tw.get(bid, {})
        L.append(f"| {bid} | {b['ref']} | {(w.get('head') or '')[:9]}{' (dirty)' if w.get('dirty') else ''} | {r.get('pyannote_audio_file') or r.get('status', 'not run')} | "
                 f"{json.dumps(r.get('pipeline_state')) if r.get('pipeline_state') else '-'} | {r.get('warmup_path_verdict') or '-'} |")
    L.append("")
    L.append("Warm-up counters include pyannote's one-time `min_num_samples` bisection probe (13 single unmasked `model.forward` calls, mask ndim None); "
             "the instrumented-pass counters below are free of it.")
    L.append("")
    for pid, p in env.get("patches", {}).items():
        L.append(f"- `{pid}` ({p['author']}, \"{p['title']}\", targets `{p['targets_branch']}`): sha256 `{p['sha256']}`; {p['adaptation']}")
    if A.get("notes"):
        L.append("")
        L.append("**Notes:** " + "; ".join(A["notes"]))
    # ---- main table
    L.append("")
    L.append("## Main table (warm, in-memory; seconds per audio hour)")
    L.append("")
    L.append("| block | ASR s/h | diar s/h | align s/h (wav2vec2) | assign s/h | **total s/h** (median) | CI95 | min-max over passes | speed-up vs block 1 (total / diar) | "
             "torch peak MB | nvidia-smi peak MB over idle (abs) | identical across passes | RTTM / words / segments identical to control | identical to C7 (RTTM / words / segments) | "
             "DER pooled (files with refs) | delta DER vs control | C7 reproduction | GPU quiet during passes |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for b in BLOCKS:
        bid = b["id"]
        r = B.get(bid)
        if not r or r.get("status") != "ok":
            L.append(f"| {bid} | {(r or {}).get('status', 'not run')} | | | | | | | | | | | | | | | | |")
            continue
        st = r["stages_s_per_h_median"]
        ex = r.get("extras", {})
        if b["kind"] == "whisperx":
            align, assign = fmt(ex.get("align_s_per_h_median"), 2), fmt(ex.get("assign_only_s_per_h_median"), 3)
        else:
            align, assign = "-", fmt(st.get("assign_s"), 3)
        ci, mm = r["total_s_per_h_ci95"], r["total_s_per_h_min_max"]
        su = r.get("speedup_vs_control_total")
        sud = r.get("speedup_vs_control_diar")
        sutxt = "reference" if bid == CONTROL_ID else (f"{su:.2f}x / {sud:.2f}x" if su and sud else "n/a")
        ident = A.get("identity", {}).get(bid, {})
        vc = ident.get("vs_control")
        if bid == CONTROL_ID:
            vctxt = "control"
        elif vc and "words_identical" in vc:
            vctxt = f"{vc['rttm_identical']}/{vc['n']} / {vc['words_identical']}/{vc['n']} / {vc['segments_identical']}/{vc['n']}"
        elif vc:
            vctxt = f"{vc['rttm_identical']}/{vc['n']} (R1 stock RTTMs) / - / -"
        else:
            vctxt = "n/a"
        c7i = ident.get("vs_c7")
        c7txt = f"{c7i['rttm_identical']}/{c7i['n']} / {c7i['words_identical']}/{c7i['n']} / {c7i['segments_identical']}/{c7i['n']}" if c7i else "n/a"
        der = A.get("der", {}).get(bid, {})
        dertxt = f"{der['pooled_with_ref']:.2f} % ({der.get('n_files_with_ref')} files)" if der.get("pooled_with_ref") is not None else "n/a"
        dd = der.get("delta_pooled_vs_control")
        ddtxt = "control" if bid == CONTROL_ID else (f"{dd:+.3f} pt" if dd is not None else "n/a")
        c7c = r.get("c7") or {}
        c7ctxt = (f"C7 {c7c['c7_median']:.2f} -> {c7c['deviation'] * 100:+.1f} %" + (f" ({'OK' if c7c['within_tolerance'] else 'OUT'} of +-{c7c['tolerance'] * 100:.0f} %)" if c7c.get("tolerance") is not None else "")) if c7c else "n/a"
        L.append(f"| {bid} | {fmt(st.get('asr_s'), 2)} | {fmt(st.get('diar_s'), 2)} | {align} | {assign} | **{fmt(r['total_s_per_h_median'], 2)}** | [{fmt(ci[0], 2)}, {fmt(ci[1], 2)}] | "
                 f"{fmt(mm[0], 2)}-{fmt(mm[1], 2)} | {sutxt} | {fmt(r['torch_peak_vram_mb'], 0)} | +{fmt(r['nvidia_smi_peak_delta_mb'], 0)} ({fmt(r['nvidia_smi_peak_mb'], 0)}) | "
                 f"{r['identical_across_passes']} | {vctxt} | {c7txt} | {dertxt} | {ddtxt} | {c7ctxt} | {r['all_measured_passes_quiet']} |")
    L.append("")
    L.append("Stage columns are the pipelines' own boundaries (whisperX: transcribe = VAD + batched faster-whisper; DiarizationPipeline call; wav2vec2 alignment; "
             "assign_word_speakers + output. ours: ASR incl. silero chunk planning; fork diarization; word assignment). 'identical to control' compares this run's RTTM bytes "
             "and word / segment md5s with block 1 (3.1 blocks) or R1's stock-4.0.7 tier RTTMs (community-1 block); 'identical to C7' compares the md5s with "
             "`20261001-0949_p10_speed_protocol` (whisperx-pyannote31 / whisperx-community1 / ours-wordassign). DER = collar 0, overlap scored, harness references + UEM "
             "(AMI, VoxConverse; VC Coach has none); delta vs the control's DER on the same files.")
    # ---- the paper's question
    comp = A.get("comparison", {})
    L.append("")
    L.append("## Ours vs the best patched whisperX stack")
    L.append("")
    if comp.get("best_patched") and comp.get("ours_s_per_h"):
        bp = comp["best_patched"]
        L.append(f"- ours-wordassign **{comp['ours_s_per_h']:.2f}** s/h [{comp['ours_ci95'][0]:.2f}, {comp['ours_ci95'][1]:.2f}]; best patched whisperX stack = `{bp['block']}` "
                 f"**{bp['total_s_per_h']:.2f}** s/h [{bp['ci95'][0]:.2f}, {bp['ci95'][1]:.2f}]; **ratio best-patched / ours = {comp['ratio_best_patched_over_ours']:.2f}x** "
                 f"(control whisperx-pyannote31 on stock 4.0.7 / ours = {comp['ratio_control_over_ours']:.2f}x); CIs overlap: {comp['ci_overlap_best_patched_vs_ours']}.")
        L.append(f"- {comp['verdict']}.")
        for bid, p in comp.get("patched", {}).items():
            L.append(f"- `{bid}`: {p['total_s_per_h']:.2f} s/h [{p['ci95'][0]:.2f}, {p['ci95'][1]:.2f}], diarization {fmt(p['diar_s_per_h'], 2)} s/h, "
                     f"{p['speedup_vs_control']:.2f}x vs block 1" if p.get("speedup_vs_control") else f"- `{bid}`: {p['total_s_per_h']:.2f} s/h")
    else:
        L.append("- not computable (ours or every patched block missing)")
    # ---- path evidence
    L.append("")
    L.append("## Embedding-path evidence inside whisperX (one instrumented in-memory pass; counts pooled over the tier)")
    L.append("")
    L.append("| block | pyannote gets a waveform dict | model.forward calls / waveforms (mask ndim) | model.forward_frames | resnet.forward_frames (trunk) | "
             "resnet.forward_embedding (pooling) calls / items (mask ndim) | Audio.crop calls (in-memory) | verdict | diar-internal split seg / count / emb / clust / tail s/h | "
             "embeddings NaN rows / fully-NaN chunks | instrumented total s/h | outputs = pass 1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for b in BLOCKS:
        bid = b["id"]
        r = B.get(bid)
        if not r or r.get("status") != "ok" or b["kind"] != "whisperx":
            continue
        ip = r.get("instrumented_pass") or {}
        c = ip.get("counters", {})

        def cell(key: str, ndim: bool = False) -> str:
            e = c.get(key)
            if not e:
                return "0"
            s = f"{e.get('calls')} / {e.get('items')}"
            if ndim and e.get("weights_ndim"):
                s += f" (ndim {e.get('weights_ndim')})"
            if key == "audio_crop" and e.get("in_memory") is not None:
                s += f" (in-memory {e.get('in_memory')})"
            return s

        ds = ip.get("diar_stages_s_per_h", {})
        L.append(f"| {bid} | {ip.get('input_is_waveform_dict')} ({(r.get('whisperx_diarization_input') or {}).get('passes_waveform_dict')}) | {cell('model_forward', True)} | "
                 f"{cell('model_forward_frames')} | {cell('resnet_forward_frames')} | {cell('resnet_forward_embedding', True)} | {cell('audio_crop')} | {r.get('path_verdict')} | "
                 f"{fmt(ds.get('seg_s'), 2)} / {fmt(ds.get('count_s'), 2)} / {fmt(ds.get('emb_s'), 2)} / {fmt(ds.get('clu_s'), 2)} / {fmt(ds.get('tail_s'), 2)} | "
                 f"{ip.get('nan_rows')} / {ip.get('nan_chunks')} | {fmt(ip.get('total_s_per_h'), 2)} | {ip.get('identical_to_pass1')} |")
    L.append("")
    L.append("whisperX hands pyannote an in-memory `{'waveform': torch.from_numpy(audio[None, :]), 'sample_rate': 16000}` dict "
             "(`whisperx.diarize.DiarizationPipeline.__call__`, checked by source inspection in every worker), so PR #1996's in-memory-only fast path applies to "
             "whisperX; the counters above show whether it ran (0 `Audio.crop`, trunk `forward_frames` + pooling `forward_embedding`). Capabilities recorded per block in `results.json`.")
    # ---- DER details
    if A.get("der"):
        L.append("")
        L.append("## DER per file (collar 0, overlap scored; files with references) and divergence from the control")
        L.append("")
        rows = [(k, v) for k, v in A["der"].items() if v.get("per_file")]
        L.append("| file | " + " | ".join(k for k, _ in rows) + " |")
        L.append("|---|" + "---|" * len(rows))
        for f in files:
            cells = []
            for _, d in rows:
                pf = next((x for x in d["per_file"] if x["uri"] == f["uri"]), None)
                if not pf or pf.get("missing"):
                    cells.append("n/a")
                else:
                    s = f"{pf['der_c0']:.2f} (spk {pf['n_speakers']}/{pf.get('n_ref_speakers')})" if pf.get("der_c0") is not None else f"no ref (spk {pf['n_speakers']})"
                    if pf.get("der_vs_control_as_ref") is not None:
                        s += f"; vs control {pf['der_vs_control_as_ref']:.3f} %"
                    cells.append(s)
            L.append(f"| {f['uri']} | " + " | ".join(cells) + " |")
        L.append("| **pooled** | " + " | ".join((f"**{d['pooled_with_ref']:.2f}** ({d.get('n_files_with_ref')} files)" if d.get("pooled_with_ref") is not None else "n/a")
                                                 + (f"; vs control {d['pooled_vs_control_all']:.3f} %" if d.get("pooled_vs_control_all") is not None else "") for _, d in rows) + " |")
        o = A["der"].get(OURS_ID)
        if o:
            L.append("")
            L.append(f"ours-wordassign: {o.get('note')}" + (f" -> pooled DER {o['pooled_with_ref']:.2f} % ({o['n_files_with_ref']} files)." if o.get("pooled_with_ref") is not None else "."))
    # ---- per-pass totals and GPU
    L.append("")
    L.append("## Per-pass totals (s/h), load, GPU state")
    L.append("")
    L.append("| block | per-pass total s/h | load s | attempts | quiet windows waited | gate quiet before | quiet during passes | foreign python pids | idle mem MB | util mean / max % | wall s |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for b in BLOCKS:
        bid = b["id"]
        r = B.get(bid)
        if not r or r.get("status") != "ok":
            L.append(f"| {bid} | {(r or {}).get('status', 'not run')} | | | | | | | | | |")
            continue
        qw = r.get("quiet_windows") or []
        L.append(f"| {bid} | {', '.join(fmt(x, 2) for x in r['per_pass_total_s_per_h'])} | {fmt(r.get('load_s'), 1)} | {r.get('attempts')} | "
                 f"{len(qw)} (retries {sum(w.get('n_retries', 0) for w in qw)}) | {r.get('gpu_quiet_before')} | {r.get('all_measured_passes_quiet')} | {r.get('foreign_python_pids') or 'none'} | "
                 f"{fmt(r.get('nvidia_smi_idle_mb'), 0)} | {fmt(r.get('gpu_util_mean_block'), 0)} / {fmt(r.get('gpu_util_max_block'), 0)} | {fmt(r.get('wall_s'), 0)} |")
    # ---- per-file medians
    L.append("")
    L.append("## Per-file median seconds (hook-free passes; s/h in brackets)")
    L.append("")
    okb = [(b["id"], B[b["id"]]) for b in BLOCKS if B.get(b["id"], {}).get("status") == "ok"]
    L.append("| file (audio s) | " + " | ".join(bid for bid, _ in okb) + " |")
    L.append("|---|" + "---|" * len(okb))
    for f in files:
        cells = []
        for _, r in okb:
            pf = r["per_file"].get(f["uri"])
            cells.append(f"{fmt(pf['median_s'], 2)} [{fmt(pf['s_per_h'], 1)}]" if pf else "n/a")
        L.append(f"| {f['uri']} ({f['audio_s']:.0f}) | " + " | ".join(cells) + " |")
    L.append("")
    L.append("Raw per-pass timings, counters, diar-internal stage splits, GPU samples, environment, commands: `results.json`; worker logs: `logs/`; "
             "RTTMs: `rttm/<block>/`; words + segments: `out/<block>/`.")
    return "\n".join(L) + "\n"


# ============================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="whisperx_with_prs.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="driver: run every block (or --only) and write the experiment folder")
    r.add_argument("--passes", type=int, default=sp.DEFAULT_PASSES)
    r.add_argument("--only", default=None, help="comma-separated block ids")
    r.add_argument("--subset", default=None, help="comma-separated tier uris (smoke tests only; not the protocol)")
    r.add_argument("--exclude-corpus", default=None, help="comma-separated tier corpora to drop, e.g. 'private' (public-only tier)")
    r.add_argument("--data-root", default=None)
    r.add_argument("--out-root", default=None, help="default pyannote_work/experiments")
    r.add_argument("--stamp", default=None)
    r.add_argument("--resume", default=None)
    r.add_argument("--redo", action="store_true")
    r.add_argument("--allow-few-passes", action="store_true")
    r.add_argument("--no-quiet-gate", action="store_true", help="smoke tests only: skip the quiet-window wait and the C7 gate (recorded)")
    r.set_defaults(func="run")
    w = sub.add_parser("worker", help=argparse.SUPPRESS)
    w.add_argument("--kind", required=True, choices=sorted(WORKERS))
    w.add_argument("--block", required=True)
    w.add_argument("--block-json", required=True)
    w.add_argument("--files", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--passes", type=int, default=sp.DEFAULT_PASSES)
    w.add_argument("--warmup-uri", default=sp.WARMUP_URI)
    w.add_argument("--warmup-zh-uri", default=sp.WARMUP_ZH_URI)
    w.add_argument("--warmup-zh-s", type=float, default=sp.WARMUP_ZH_S)
    w.add_argument("--rttm-out", default=None)
    w.add_argument("--words-out", default=None)
    w.set_defaults(func="worker")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.func == "worker":
        return WORKERS[a.kind](a)
    if a.passes < 3 and not a.allow_few_passes:
        raise SystemExit("the protocol needs >= 3 measured passes (use --allow-few-passes for smoke tests)")
    return Driver(a).run()


if __name__ == "__main__":
    sys.exit(main())
