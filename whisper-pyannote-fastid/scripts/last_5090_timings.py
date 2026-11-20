"""Last timing measurements on the RTX 5090 before the GPU swap (task R4) - driver + workers in one file.

Driver (pinned venv, stdlib only; run from ``Sound_Process/``)::

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/last_5090_timings.py run \\
        --exp-dir pyannote_work/experiments/<YYYYMMDD-HHMM>_p10_last_5090_timings [--passes 5] [--long-passes 3]
        [--only BLOCK,...] [--subset URI,...] [--longfile-dir DIR] [--no-quiet-gate] [--no-window] [--allow-few-passes] [--redo]

``--exp-dir`` is created on the first call and RESUMED by every later call (blocks with a final status are skipped), so the
detached launcher ``pyannote_work/experiments/_r4_launch.cmd`` can simply be re-run. The folder holds ``results.json`` (every
raw timing, GPU snapshots and 1 Hz samples, environment incl. GPU name / NVIDIA driver / torch, output md5s), ``summary.md``
(one table per block next to the matching C7 / R1 / R3 numbers), ``raw/<block>.json``, ``logs/<block>.log``,
``rttm/<block>/``, ``work/spans/<block>/`` (cascade inputs), ``out/<block>/`` (ASR outputs of pass 1), ``blocks/``, ``env/``.

Blocks, in queue order (one process each; every GPU block follows the C7 speed protocol, REPORT_FULL section 4.5: quiet GPU, warm,
pre-decoded in-memory input, 1 warm-up + 5 measured passes unless stated, CUDA-synchronised where torch is involved, pooled s per
audio hour per pass with the median over passes, bootstrap CI95 over files x passes, torch ``max_memory_allocated`` + nvidia-smi
device memory over the idle baseline, outputs identical across passes):

0. **Sanity** ``sanity-ours-wordassign`` (= C7 ``ours-wordassign`` incl. its file-path pass; ``speed_protocol.worker_ours``) and
   ``sanity-diar-fork-fast`` (= C7 ``diar-fork-fast``; ``speed_protocol.worker_diar --variant fork``, RTTMs kept). Each is compared
   with C7 and flagged when it differs by more than 3 %.
1. **Sequential faster-whisper ASR** ``seqasr-faster-whisper``: ``WhisperModel("large-v3", float16).transcribe(audio, language=<per
   file>, beam_size=5, word_timestamps=True)`` - no ``BatchedInferencePipeline``, no VAD, all other 1.2.1 ``transcribe()`` defaults
   (temperature fallback 0 -> 1.0 included); language en, zh for VC Coach R1 as in C7. Replaces the single-run "indicative" row of
   ``paper/tables/bench_asr.tex``.
2. **Per-span Whisper cascade stage**: ``diar-diarizen-v2`` (= C7 block, ``speed_protocol.worker_diarizen`` in venv_baselines; its
   RTTMs are produced here) then ``segwhisper-on-fork`` / ``segwhisper-on-diarizen`` = ``wpf.baselines.whisper_segments_runner``
   semantics (large-v3 fp16, sequential ``WhisperModel.transcribe`` per merged span, beam 5, ``vad_filter=False``,
   ``condition_on_previous_text=False``, ``word_timestamps=False``, spans < 0.3 s empty, > 30 s split, merge-gap 1.0 s as D1) on
   the RTTMs of the sanity fork block / the DiariZen block, language per file. Cascade totals ``ours-segasr-whisper`` /
   ``diarizen-large-whisper`` = diarization + per-span ASR, pass k + pass k ("sum of separate runs", as the Paraformer cascades of C7).
3. **Long-file scaling**: ``longfile-build`` concatenates the speed-tier files back to back (PCM16 16 kHz mono, list order, sha256
   recorded) into ``pyannote_work/data/_p10/longfile/speedtier_concat.wav`` (~2.95 h), then diarization only with 1 warm-up (hycgx) +
   **3** measured in-memory passes and one file-path pass for ``longfile-stock-4.0.7`` (``wt/base407``), ``longfile-pr2048``
   (``wt/pr2048``), ``longfile-pr1996-fp32`` (``wt/pr1996``) and ``longfile-fork-fast-seg128`` (fork ``work/main``, fast_embeddings +
   seg batch 128); ``<worktree>/src`` first on PYTHONPATH and ``pyannote.audio.__file__`` asserted (R1 / R3 procedure). A CUDA OOM is
   caught, recorded (time to OOM, torch peak / reserved) and IS the result - batch sizes are never shrunk.
4. **Fork fp16 trunk** ``fork-fp16-trunk``: static check whether the fork exposes an embedding precision option (constructor
   parameters / pipeline attributes / autocast in the pipeline sources). Absent -> ``skipped_absent`` (not implemented here).

GPU hygiene (the GPU must be quiet): before every GPU block (and before every retry) the driver waits for a full 5-minute window
with utilisation <= 3 % (30 samples x 10 s = the ``experiments/_r1_rerun_when_quiet.sh`` rule; retry every 60 s), then the C7
gate runs (``speed_protocol.wait_for_quiet_gpu``: util <= 5 % and no python compute process, else wait 60 s, max 15 min); a block
skipped by the gate is retried after the next quiet window; a measured pass with a foreign python process on the GPU -> the block is
re-run (max 3 attempts) and, if every attempt was contaminated, it is NOT reported (status ``contaminated``). The driver gives up
once it has spent 12 h in total WAITING for a quiet GPU (quiet windows + gate waits; measuring time does not count): the remaining
blocks get ``deadline_gpu_never_quiet`` and the summary is still written.

Workers are started by the driver as ``python last_5090_timings.py worker --kind seqasr|segwhisper|longfile|fp16check ...`` and
``python speed_protocol.py worker --kind ours|diar|diarizen ...``. Helpers (tier resolution, GPU gate / sampler, bootstrap CI, block
statistics, identity check, cascade construction) come from ``speed_protocol.py`` (C7); variant definitions, config path and git /
GPU-window helpers from ``compare_upstream_prs.py`` (R1); the quiet-window logic is the one of ``whisperx_with_prs.py`` (R3).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Callable, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import speed_protocol as sp  # noqa: E402  (C7 helpers; also puts the release repo root on sys.path for ``wpf``)
import compare_upstream_prs as cu  # noqa: E402  (R1 variants / config / git helpers)

SOUND_PROCESS = sp.SOUND_PROCESS
WORK = SOUND_PROCESS / "pyannote_work"
VENV_PY = sp.venv_python(WORK / "venv", "WPF_PYTHON_PINNED")                     # Scripts/python.exe on Windows,
BASELINES_PY = sp.venv_python(SOUND_PROCESS / "venv_baselines", "WPF_PYTHON_BASELINES")  # bin/python on Linux
FFMPEG_DLL = WORK / "ffmpeg71" / "bin"
UPSTREAM = WORK / "upstream" / "pyannote-audio"
MODEL_CFG = cu.MODEL_CFG
SP_PATH = SCRIPTS_DIR / "speed_protocol.py"
THIS = Path(__file__).resolve()
# Reference runs the sanity / context numbers are compared with (same GPU expected). WPF_REF_C7_DIR / WPF_REF_R1_DIR /
# WPF_REF_R3_DIR / WPF_REF_DRIVER override the RTX 5090 values (E10, 2026-11-05: RTX PRO 6000 runs on Linux).
C7_DIR = Path(os.environ.get("WPF_REF_C7_DIR") or WORK / "experiments" / "20261001-0949_p10_speed_protocol")
R1_DIR = Path(os.environ.get("WPF_REF_R1_DIR") or WORK / "experiments" / "20261021-0033_p10_upstream_pr_comparison")
R3_DIR = Path(os.environ.get("WPF_REF_R3_DIR") or WORK / "experiments" / "20261023-1249_p10_whisperx_with_prs")
DEFAULT_LONGFILE_DIR = WORK / "data" / "_p10" / "longfile"
LONGFILE_URI = "speedtier_concat"
PROTOCOL_VERSION = "R4 last-5090-timings v1 (2026-10-27) on top of " + sp.PROTOCOL_VERSION
C7_DRIVER = os.environ.get("WPF_REF_DRIVER") or "610.74"   # NVIDIA driver of the reference C7 / R1 / R3 runs
SANITY_TOL = 0.03               # sanity blocks: flag when |delta| vs C7 > 3 %
SEQ_MODEL = "large-v3"
SEQ_BEAM = 5
MIN_DUR_S, MAX_CHUNK_S = 0.3, 30.0   # whisper_segments_runner span rules
CT2_SEED = sp.BOOT_SEED
QUIET_WINDOW_S = 300.0          # _r1_rerun_when_quiet.sh: 30 samples x 10 s, all <= 3 %
QUIET_SAMPLE_S = 10.0
QUIET_WINDOW_UTIL = 3.0
QUIET_RETRY_S = 60.0
DEADLINE_S = 12 * 3600.0
MAX_ATTEMPTS = 3
DEFAULT_PASSES = sp.DEFAULT_PASSES
DEFAULT_LONG_PASSES = 3
SR = sp.SR
FINAL_STATUSES = {"ok", "oom", "oom_crash", "skipped_absent", "present_not_run", "contaminated"}

LONG_VARIANTS = ("stock-4.0.7", "pr2048", "pr1996-fp32", "fork-fast-seg128")   # ids of compare_upstream_prs.VARIANTS

BLOCKS: list[dict[str, Any]] = [
    {"id": "sanity-ours-wordassign", "group": 0, "kind": "sp", "sp_kind": "ours", "venv": "pinned", "gpu": True,
     "sp_args": ["--vad-mode", "chunk", "--file-path-pass"], "c7": ("e2e", "ours-wordassign"), "r3": "ours-wordassign", "tol": SANITY_TOL,
     "label": "ours-wordassign end to end (C7 block, speed_protocol.worker_ours: faster-whisper batched large-v3 fp16 + fork fast path + word assignment; + file-path pass)"},
    {"id": "sanity-diar-fork-fast", "group": 0, "kind": "sp", "sp_kind": "diar", "venv": "pinned", "gpu": True,
     "sp_args": ["--variant", "fork"], "rttm_out": True, "c7": ("diarization_only", "diar-fork-fast"), "r1": "fork-fast-seg128", "tol": SANITY_TOL,
     "label": "fork diarization only (C7 block diar-fork-fast: fast_embeddings=True, segmentation_batch_size=128)"},
    {"id": "seqasr-faster-whisper", "group": 1, "kind": "seqasr", "venv": "pinned", "gpu": True,
     "label": "faster-whisper 1.2.1 sequential WhisperModel.transcribe, large-v3 fp16, beam 5, word_timestamps=True, language per file"},
    {"id": "diar-diarizen-v2", "group": 2, "kind": "sp", "sp_kind": "diarizen", "venv": "baselines", "gpu": True,
     "sp_args": [], "rttm_out": True, "c7": ("diarization_only", "diar-diarizen-v2"),
     "label": "DiariZen wavlm-large-s80-md-v2 diarization only (C7 block, venv_baselines); RTTMs for the whisper cascade"},
    {"id": "segwhisper-on-fork", "group": 2, "kind": "segwhisper", "venv": "pinned", "gpu": True, "spans_from": "sanity-diar-fork-fast",
     "cascade": "ours-segasr-whisper", "c7_cascade": "ours-segasr-para",
     "label": "per-span Whisper (whisper_segments_runner semantics, merge-gap 1.0 s) on the fork fast-path RTTMs"},
    {"id": "segwhisper-on-diarizen", "group": 2, "kind": "segwhisper", "venv": "pinned", "gpu": True, "spans_from": "diar-diarizen-v2",
     "cascade": "diarizen-large-whisper", "c7_cascade": "diarizen-large-para",
     "label": "per-span Whisper (whisper_segments_runner semantics, merge-gap 1.0 s) on the DiariZen v2 RTTMs"},
    {"id": "longfile-build", "group": 3, "kind": "build", "gpu": False,
     "label": "build the ~3 h long file (speed-tier wavs concatenated in list order)"},
    {"id": "longfile-stock-4.0.7", "group": 3, "kind": "longfile", "venv": "pinned", "gpu": True, "variant": "stock-4.0.7",
     "label": "long file, stock pyannote.audio 4.0.7 (wt/base407), shipped community-1 config"},
    {"id": "longfile-pr2048", "group": 3, "kind": "longfile", "venv": "pinned", "gpu": True, "variant": "pr2048",
     "label": "long file, 4.0.7 + PR #2048 (wt/pr2048)"},
    {"id": "longfile-pr1996-fp32", "group": 3, "kind": "longfile", "venv": "pinned", "gpu": True, "variant": "pr1996-fp32",
     "label": "long file, 4.0.7 + PR #1996 fp32 (wt/pr1996)"},
    {"id": "longfile-fork-fast-seg128", "group": 3, "kind": "longfile", "venv": "pinned", "gpu": True, "variant": "fork-fast-seg128",
     "label": "long file, fork work/main fast_embeddings=True, segmentation_batch_size=128"},
    {"id": "fork-fp16-trunk", "group": 4, "kind": "fp16check", "venv": "pinned", "gpu": False,
     "label": "fork fp16 trunk: only if the fork exposes a precision option (static check; absent -> skipped)"},
]
BLOCK_BY_ID = {b["id"]: b for b in BLOCKS}
GROUP_TITLES = {0: "Block 0 - sanity (C7 blocks re-run)", 1: "Block 1 - faster-whisper sequential ASR",
                2: "Block 2 - per-span Whisper cascade stage", 3: "Block 3 - long-file scaling (~3 h)", 4: "Block 4 - fork fp16 trunk"}

now_iso, md5_text, json_md5, sha256_file, write_json, read_json, fmt = (sp.now_iso, sp.md5_text, sp.json_md5, sp.sha256_file,
                                                                        sp.write_json, sp.read_json, sp.fmt)


# ============================================================================================ small helpers
def jsonable(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj).replace("\\", "/")
    if isinstance(obj, dict):
        return {k: jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    return obj


def driver_version() -> Optional[str]:
    rows = sp.nvidia_smi(["--query-gpu=driver_version", "--format=csv,noheader"])
    return rows[0][0] if rows and rows[0] else None


def gpu_name() -> Optional[str]:
    rows = sp.nvidia_smi(["--query-gpu=name", "--format=csv,noheader"])
    return rows[0][0] if rows and rows[0] else None


def pct(a: Optional[float], b: Optional[float]) -> Optional[float]:
    try:
        return (float(a) - float(b)) / float(b) * 100.0
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def log_tail(path: Path, n: int = 40) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-n:])
    except OSError:
        return ""


# ============================================================================================ long file
def build_longfile(files: list[dict[str, Any]], out_dir: Path, log: Callable[[str], None], drv: Optional[str]) -> dict[str, Any]:
    """Concatenate the tier wavs (list order) into ``<out_dir>/speedtier_concat.wav`` + manifest; reused when it already matches."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_out = out_dir / f"{LONGFILE_URI}.wav"
    man_path = out_dir / f"{LONGFILE_URI}.json"
    order = [{"uri": f["uri"], "corpus": f["corpus"], "wav": f["wav"], "audio_s": f["audio_s"], "sha256": sha256_file(Path(f["wav"]))} for f in files]
    if wav_out.is_file() and man_path.is_file():
        man = read_json(man_path)
        if [o["sha256"] for o in man.get("order", [])] == [o["sha256"] for o in order] and sha256_file(wav_out) == man.get("sha256"):
            log(f"long file exists and matches its manifest -> reused ({wav_out}, {man['duration_s'] / 3600:.3f} h)")
            man["reused"] = True
            man["wav"] = str(wav_out).replace("\\", "/")   # E10: the manifest may come from another machine (paths differ, bytes match)
            return man
        log("long file / manifest present but different -> rebuilding")
    t0 = time.perf_counter()
    offset = 0
    with wave.open(str(wav_out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        for o in order:
            with wave.open(o["wav"], "rb") as r:
                if (r.getnchannels(), r.getsampwidth(), r.getframerate()) != (1, 2, SR):
                    raise ValueError(f"{o['wav']}: expected PCM16 16 kHz mono")
                n = r.getnframes()
                o["offset_s"] = offset / SR
                o["n_frames"] = n
                w.writeframes(r.readframes(n))
                offset += n
    man = {"uri": LONGFILE_URI, "wav": str(wav_out).replace("\\", "/"), "created": now_iso(), "order": order, "n_files": len(order),
           "n_samples": offset, "duration_s": offset / SR, "duration_h": offset / SR / 3600.0, "sample_rate": SR, "channels": 1,
           "sample_width": 2, "sha256": sha256_file(wav_out), "build_s": time.perf_counter() - t0, "driver_version": drv, "reused": False,
           "corpora": sorted({o["corpus"] for o in order}),
           "note": "speed-tier files concatenated back to back in list order (the tier lists recorded in files.json / results.json); "
                   "PCM16 16 kHz mono, no gaps, no resampling; built by last_5090_timings.py (R4)"}
    write_json(man_path, man)
    log(f"long file built: {wav_out} ({man['duration_h']:.3f} h, sha256 {man['sha256'][:16]}...) in {man['build_s']:.1f} s")
    return man


def longfile_entry(man: dict[str, Any]) -> dict[str, Any]:
    langs = sorted({sp.LANGUAGES.get(o["uri"], sp.DEFAULT_LANGUAGE) for o in man.get("order", [])}) or ["en"]
    return {"uri": LONGFILE_URI, "corpus": "_p10/longfile", "subset": "longfile", "language": "+".join(langs) + " (concatenation)",
            "audio_s": man["duration_s"], "wav": man["wav"], "wav_sha256": man["sha256"]}


# ============================================================================================ workers (common)
def _new_record(a: argparse.Namespace, files: list[dict[str, Any]], venv: str) -> dict[str, Any]:
    rec = sp._new_record(a, files, venv)
    rec["driver_version"] = driver_version()
    rec["gpu_name"] = gpu_name()
    return rec


def _run_passes_nosync(rec: dict[str, Any], files: list[dict[str, Any]], run_one: Callable[[dict[str, Any]], dict[str, Any]],
                       passes: int, out: Path) -> None:
    """``speed_protocol._run_passes`` without torch: CTranslate2 calls are synchronous, and torch is deliberately not imported in
    the faster-whisper workers so that no torch CUDA context inflates the nvidia-smi delta. The raw record is saved after every pass."""
    hours = sum(f["audio_s"] for f in files) / 3600.0
    for k in range(passes):
        t_start = time.time()
        p0 = time.perf_counter()
        entries = [run_one(f) for f in files]
        t_end = time.time()
        rec["passes"].append({"index": k, "t_start": t_start, "t_end": t_end, "wall_s": time.perf_counter() - p0, "files": entries,
                              "device_used_mb_after": sp.gpu_query().get("mem_mb"),
                              "n_fallback_segments": sum(int(e.get("n_fallback_segments") or 0) for e in entries)})
        tot = sum(e["total_s"] for e in entries)
        print(f"[{rec['block']}] pass {k + 1}/{passes}: {tot:.2f} s for {hours:.3f} h = {tot / hours:.2f} s/h "
              f"(segments decoded with T > 0: {rec['passes'][-1]['n_fallback_segments']})", flush=True)
        write_json(out, rec)


def _fw_versions() -> dict[str, Any]:
    import importlib.metadata as md
    import platform

    out: dict[str, Any] = {"python": platform.python_version()}
    for dist in ("faster-whisper", "ctranslate2", "numpy", "soundfile", "onnxruntime"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = None
    out["torch_imported"] = "torch" in sys.modules
    return out


# ============================================================================================ worker: sequential faster-whisper ASR
def worker_seqasr(a: argparse.Namespace) -> int:
    from wpf.env import prepare_environment

    prepare_environment()
    import ctranslate2
    from faster_whisper import WhisperModel

    from wpf.audio import load_audio
    from wpf.baselines.whisper_segments_runner import effective_options, local_model_dir

    files = read_json(Path(a.files))
    rec = _new_record(a, files, "pinned")
    t = time.perf_counter()
    cache = {f["uri"]: load_audio(f["wav"]).samples for f in files}
    rec["predecode_s"] = time.perf_counter() - t
    rec["decoder"] = "wpf.audio.load_audio (soundfile, float32 mono 16 kHz) -> numpy array handed to WhisperModel.transcribe"
    t0 = time.perf_counter()
    model = WhisperModel(SEQ_MODEL, device="cuda", device_index=0, compute_type="float16")
    rec["load_s"] = time.perf_counter() - t0
    base = {"task": "transcribe", "beam_size": SEQ_BEAM, "word_timestamps": True}
    rec["options"] = effective_options(WhisperModel, {"language": "<per file: en | zh>", **base})
    rec["describe"] = (f"faster-whisper {_fw_versions().get('faster-whisper')} WhisperModel.transcribe SEQUENTIAL (no BatchedInferencePipeline, "
                       f"no VAD), {SEQ_MODEL} float16, beam {SEQ_BEAM}, word_timestamps=True, language per file (en; zh for VC Coach R1), "
                       f"every other transcribe() default (vad_filter False, condition_on_previous_text True, temperature fallback 0 -> 1.0)")
    rec["model_dir"] = local_model_dir(SEQ_MODEL)
    rec["versions"] = _fw_versions()
    rec["in_memory_mechanism"] = ("pre-decoded float32 array passed directly to WhisperModel.transcribe (no decode inside); CTranslate2 "
                                  "calls are synchronous so no CUDA synchronisation is needed; torch is NOT imported in this worker, so "
                                  "the nvidia-smi delta over idle is CTranslate2's memory alone")
    rec["seed_note"] = (f"ctranslate2.set_random_seed({a.seed}) before every file: the temperature fallback samples at T > 0, the seed "
                        f"makes that reproducible across passes without changing any decoding option; n_fallback_segments is recorded")
    rec["timing_semantics"] = "asr_s = total_s = WhisperModel.transcribe + consumption of the segment generator (decoding is lazy), per file"
    out_dir = Path(a.out_dir) if a.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    stored: set[str] = set()

    def run_one(f: dict[str, Any], key: Optional[str] = None, uri: Optional[str] = None) -> dict[str, Any]:
        audio = cache[key or f["uri"]]
        ctranslate2.set_random_seed(a.seed)
        t0 = time.perf_counter()
        segments, info = model.transcribe(audio, language=f["language"], **base)
        segs: list[dict[str, Any]] = []
        words: list[dict[str, Any]] = []
        n_fb = 0
        temps: dict[str, int] = {}
        for seg in segments:
            segs.append({"start": float(seg.start), "end": float(seg.end), "text": seg.text, "avg_logprob": float(seg.avg_logprob),
                         "compression_ratio": float(seg.compression_ratio), "no_speech_prob": float(seg.no_speech_prob),
                         "temperature": seg.temperature, "n_words": len(seg.words or [])})
            tk = str(seg.temperature)
            temps[tk] = temps.get(tk, 0) + 1
            if (seg.temperature or 0) > 0:
                n_fb += 1
            for wd in seg.words or []:
                words.append({"start": float(wd.start), "end": float(wd.end), "word": wd.word, "prob": round(float(wd.probability), 4)})
        t1 = time.perf_counter()
        text = "".join(s["text"] for s in segs)
        u = uri or f["uri"]
        if out_dir and key is None and uri is None and u not in stored:
            write_json(out_dir / f"{u}.json", {"uri": u, "language": f["language"], "segments": segs, "words": words})
            stored.add(u)
        return {"uri": u, "language": f["language"], "audio_s": len(audio) / SR, "asr_s": t1 - t0, "total_s": t1 - t0,
                "peak_vram_mb": None, "peak_vram_note": "CTranslate2 memory is invisible to torch (torch not imported); see the nvidia-smi delta",
                "n_words": len(words), "n_segments": len(segs), "n_fallback_segments": n_fb, "temperatures": temps,
                "asr_language": getattr(info, "language", None), "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
                "duration_after_vad": float(getattr(info, "duration_after_vad", 0.0) or 0.0),
                "words_md5": json_md5(words), "segments_md5": json_md5(segs), "text_md5": md5_text(text)}

    t = time.perf_counter()
    warm: list[dict[str, Any]] = []
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    warm.append(run_one(wu, uri=f"{wu['uri']}_warmup"))
    zh = next((f for f in files if f["uri"] == a.warmup_zh_uri), None)
    if zh is not None:
        cache["warmup-zh"] = cache[zh["uri"]][: int(a.warmup_zh_s * SR)]
        warm.append(run_one(zh, key="warmup-zh", uri=f"{zh['uri']}_warmup{int(a.warmup_zh_s)}s"))
    rec["warmup"] = {"files": warm, "wall_s": time.perf_counter() - t}
    print(f"[{a.block}] loaded in {rec['load_s']:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)
    _run_passes_nosync(rec, files, run_one, a.passes, Path(a.out))
    sp._finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: per-span Whisper (cascade ASR stage)
def worker_segwhisper(a: argparse.Namespace) -> int:
    from wpf.env import prepare_environment

    prepare_environment()
    import ctranslate2
    from faster_whisper import WhisperModel

    from wpf.audio import load_audio
    from wpf.baselines.paraformer_runner import join_chunk_texts, load_spans, plan_chunks
    from wpf.baselines.whisper_segments_runner import DEFAULT_MODEL, FIXED_OPTIONS, MODEL_REPOS, effective_options, local_model_dir, transcribe_options

    files = read_json(Path(a.files))
    rec = _new_record(a, files, "pinned")
    spans_dir = Path(a.spans)
    spans = {f["uri"]: load_spans(spans_dir / f"{f['uri']}.spans.json") for f in files}
    t = time.perf_counter()
    cache = {f["uri"]: load_audio(f["wav"]).samples for f in files}
    rec["predecode_s"] = time.perf_counter() - t
    rec["decoder"] = "wpf.audio.load_audio (soundfile, float32 mono 16 kHz); spans cut from the array in memory (as the runner does)"
    t0 = time.perf_counter()
    model = WhisperModel(DEFAULT_MODEL, device="cuda", device_index=0, compute_type="float16")
    rec["load_s"] = time.perf_counter() - t0
    opts = {lang: transcribe_options(lang, SEQ_BEAM) for lang in sorted({f["language"] for f in files})}
    rec["options"] = {lang: effective_options(WhisperModel, o) for lang, o in opts.items()}
    rec["fixed_options"] = dict(FIXED_OPTIONS)
    rec["describe"] = (f"faster-whisper {_fw_versions().get('faster-whisper')} {DEFAULT_MODEL} float16, SEQUENTIAL WhisperModel.transcribe per merged "
                       f"span (wpf.baselines.whisper_segments_runner semantics: beam {SEQ_BEAM}, vad_filter False, condition_on_previous_text False, "
                       f"word_timestamps False; spans < {MIN_DUR_S} s empty, > {MAX_CHUNK_S:.0f} s split into equal chunks, texts joined), "
                       f"language per file (en; zh for VC Coach R1); spans from {spans_dir.parent.name}/{spans_dir.name} (merge-gap {sp.MERGE_GAP_S} s)")
    rec["model_dir"] = local_model_dir(DEFAULT_MODEL)
    rec["model_repo"] = MODEL_REPOS.get(DEFAULT_MODEL)
    rec["versions"] = _fw_versions()
    rec["spans_dir"] = str(spans_dir).replace("\\", "/")
    rec["in_memory_mechanism"] = ("spans cut from the pre-decoded float32 array; asr_s = cutting + sequential WhisperModel.transcribe over every "
                                  "chunk (CTranslate2 calls are synchronous; torch not imported -> nvidia-smi delta = CTranslate2 only), as the "
                                  "runner's asr_s")
    rec["seed_note"] = f"ctranslate2.set_random_seed({a.seed}) before every file (temperature fallback reproducible); n_fallback_segments recorded"
    rec["transcribe_chunk_note"] = ("the chunk call is whisper_segments_runner.transcribe_chunk re-implemented inline so that the per-segment "
                                    "fallback temperature can be counted: same model.transcribe(audio, **options), same join_chunk_texts")
    out_dir = Path(a.out_dir) if a.out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
    stored: set[str] = set()

    def transcribe_chunk(audio: Any, options: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        segments, info = model.transcribe(audio, **options)
        parts: list[str] = []
        n_fb = 0
        for seg in segments:
            parts.append(seg.text)
            if (seg.temperature or 0) > 0:
                n_fb += 1
        return join_chunk_texts(parts), {"n_segments": len(parts), "language": getattr(info, "language", None), "n_fallback": n_fb}

    def run_one(f: dict[str, Any], uri: Optional[str] = None, spans_override: Optional[list[dict[str, Any]]] = None) -> dict[str, Any]:
        audio = cache[f["uri"]]
        sps = spans[f["uri"]] if spans_override is None else spans_override
        options = opts[f["language"]]
        ctranslate2.set_random_seed(a.seed)
        t0 = time.perf_counter()
        chunks = plan_chunks(sps, len(audio), MIN_DUR_S, MAX_CHUNK_S)
        chunk_text: list[str] = []
        n_ws = n_fb = 0
        langs: dict[str, int] = {}
        for _, _, s0, s1 in chunks:
            text, info = transcribe_chunk(audio[s0:s1], options)
            chunk_text.append(text)
            n_ws += info["n_segments"]
            n_fb += info["n_fallback"]
            lang = str(info["language"])
            langs[lang] = langs.get(lang, 0) + 1
        t1 = time.perf_counter()
        per_span: dict[int, list[tuple[int, str]]] = {}
        for (si, ci, _, _), text in zip(chunks, chunk_text):
            per_span.setdefault(si, []).append((ci, text))
        rows = [{"start": round(s["start"], 3), "end": round(s["end"], 3), "speaker": s["speaker"],
                 "text": join_chunk_texts([t for _, t in sorted(per_span.get(si, []))])} for si, s in enumerate(sps)]
        u = uri or f["uri"]
        if out_dir and uri is None and spans_override is None and u not in stored:
            write_json(out_dir / f"{u}.segasr.json", rows)
            stored.add(u)
        return {"uri": u, "language": f["language"], "audio_s": f["audio_s"], "asr_s": t1 - t0, "total_s": t1 - t0,
                "peak_vram_mb": None, "peak_vram_note": "CTranslate2 memory is invisible to torch (torch not imported); see the nvidia-smi delta",
                "n_spans": len(sps), "n_chunks": len(chunks), "n_short_skipped": sum(1 for si in range(len(sps)) if si not in per_span),
                "speech_s": sum((c[3] - c[2]) / SR for c in chunks), "n_nonempty": sum(1 for r in rows if r["text"]),
                "n_whisper_segments": n_ws, "n_fallback_segments": n_fb, "languages_detected": langs, "text_md5": json_md5([r["text"] for r in rows])}

    t = time.perf_counter()
    warm: list[dict[str, Any]] = []
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    warm.append(run_one(wu, uri=f"{wu['uri']}_warmup"))
    zh = next((f for f in files if f["uri"] == a.warmup_zh_uri), None)
    if zh is not None:   # zh path: the spans of VC Coach that end within the first 60 s
        sub = [s for s in spans[zh["uri"]] if s["end"] <= a.warmup_zh_s]
        if sub:
            warm.append(run_one(zh, uri=f"{zh['uri']}_warmup{int(a.warmup_zh_s)}s", spans_override=sub))
    rec["warmup"] = {"files": warm, "wall_s": time.perf_counter() - t}
    print(f"[{a.block}] loaded in {rec['load_s']:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)
    _run_passes_nosync(rec, files, run_one, a.passes, Path(a.out))
    sp._finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: long-file diarization (worktree variants)
def worker_longfile(a: argparse.Namespace) -> int:
    import gc

    variant = read_json(Path(a.variant_json))
    src = Path(variant["src"]).resolve()
    for k, v in (("PYANNOTE_METRICS_ENABLED", "false"), ("HF_HUB_OFFLINE", "1"), ("USE_TF", "0")):
        os.environ.setdefault(k, v)
    dll_dir = os.environ.get("PYANNOTE_FFMPEG_DLL_DIR") or str(FFMPEG_DLL)
    _dll_handle = os.add_dll_directory(dll_dir) if (os.name == "nt" and Path(dll_dir).is_dir()) else None  # noqa: F841

    import torch
    import pyannote.audio

    pa_file = Path(pyannote.audio.__file__).resolve()
    if src not in pa_file.parents:
        raise RuntimeError(f"pyannote.audio imported from {pa_file}, expected under {src}")
    from pyannote.audio import Pipeline

    from wpf.audio import load_audio
    from wpf.diarize import DIARIZATION_CLASS, build_config, rttm_text
    from wpf.env import pkg_version

    files = read_json(Path(a.files))
    warm_files = read_json(Path(a.warmup_files)) if a.warmup_files else []
    rec = _new_record(a, files, "pinned")
    rec.update({"variant": jsonable(variant), "pyannote_audio_file": str(pa_file).replace("\\", "/"),
                "pyannote_audio_version": getattr(pyannote.audio, "__version__", None), "sys_path_head": sys.path[:4],
                "pythonpath": os.environ.get("PYTHONPATH"), "git": cu.git_info(Path(variant["repo"])), "file_path_pass": None})
    t = time.perf_counter()
    audio = {f["uri"]: load_audio(f["wav"]) for f in files}
    wu = next((f for f in warm_files if f["uri"] == a.warmup_uri), warm_files[0] if warm_files else None)
    if wu is not None:
        audio[wu["uri"]] = load_audio(wu["wav"])
    inputs = {uri: ad.pyannote_file(uri) for uri, ad in audio.items()}
    rec["predecode_s"] = time.perf_counter() - t
    rec["predecode"] = {uri: ad.describe() for uri, ad in audio.items()}
    rec["decoder"] = "wpf.audio.load_audio -> {'waveform': (1, T) float32 tensor, 'sample_rate': 16000, 'uri'}"
    device = torch.device("cuda")
    sp._sync(torch)
    t0 = time.perf_counter()
    cfg = build_config(MODEL_CFG, variant.get("kwargs") or {}, None, DIARIZATION_CLASS)
    pipe = Pipeline.from_pretrained(cfg)
    pipe.to(device)
    sp._sync(torch)
    rec["load_s"] = time.perf_counter() - t0
    rec["config_params"] = jsonable(build_config(MODEL_CFG, variant.get("kwargs") or {}, None, DIARIZATION_CLASS, expand=False)["pipeline"]["params"])
    rec["pipeline_state"] = {k: cu.jsonable(getattr(pipe, k, "<absent>")) for k in
                             ("legacy", "segmentation_batch_size", "embedding_batch_size", "embedding_exclude_overlap", "fast_embeddings",
                              "embedding_chunk_batch_size", "embedding_precision")}
    rec["torch_info"] = sp._torch_info(torch)
    rec["versions"] = {k: pkg_version(k) for k in ("pyannote.audio", "pyannote.core", "torch", "torchaudio", "torchcodec")}
    rec["model_config_sha256"] = sha256_file(MODEL_CFG)
    rec["in_memory_mechanism"] = "pipeline(dict(file)) on the pre-decoded waveform dict (CUDA-synchronised before/after); no decode inside"
    rec["oom_policy"] = ("torch.cuda.OutOfMemoryError (or any CUDA 'out of memory' / allocation error) is caught per pass and recorded with the "
                         "time to failure and torch peak / reserved memory; the run continues with the next pass; batch sizes are never changed")
    print(f"[{a.block}] pyannote.audio {rec['pyannote_audio_version']} from {pa_file}; state {rec['pipeline_state']}", flush=True)
    rttm_dir = Path(a.rttm_out) if a.rttm_out else None
    if rttm_dir:
        rttm_dir.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()

    def run_one(f: dict[str, Any], source: str = "memory", uri_override: Optional[str] = None) -> dict[str, Any]:
        uri = f["uri"]
        file: Any = dict(inputs[uri]) if source == "memory" else f["wav"]
        if source == "memory" and uri_override:
            file["uri"] = uri_override
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        sp._sync(torch)
        t0 = time.perf_counter()
        try:
            out = pipe(file)
            sp._sync(torch)
        except Exception as exc:  # noqa: BLE001 - OOM is a result here
            try:
                sp._sync(torch)
            except Exception:  # noqa: BLE001
                pass
            t1 = time.perf_counter()
            msg = repr(exc)
            oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in msg.lower() or "alloc" in msg.lower()
            entry = {"uri": uri_override or uri, "source": source, "audio_s": f["audio_s"], "diar_s": t1 - t0, "total_s": t1 - t0,
                     "oom": oom, "error": msg[:1200], "error_type": type(exc).__name__,
                     "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "max_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
                     "device_used_mb_at_failure": sp._device_used_mb(torch), "rttm_md5": None, "n_speakers": None, "n_turns": None}
            print(f"[{a.block}] {'OOM' if oom else 'ERROR'} on {uri} ({source}) after {t1 - t0:.1f} s: torch peak {entry['peak_vram_mb']:.0f} MB, "
                  f"reserved {entry['max_reserved_mb']:.0f} MB: {msg[:300]}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            return entry
        t1 = time.perf_counter()
        ann = out.speaker_diarization if hasattr(out, "speaker_diarization") else out
        ann.uri = uri_override or uri
        rttm = rttm_text(ann)
        entry = {"uri": uri_override or uri, "source": source, "audio_s": f["audio_s"], "diar_s": t1 - t0, "total_s": t1 - t0, "oom": False,
                 "error": None, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "max_reserved_mb": torch.cuda.max_memory_reserved() / 2**20,
                 "device_used_mb_after": sp._device_used_mb(torch), "n_speakers": len(ann.labels()), "n_turns": sum(1 for _ in ann.itertracks()),
                 "rttm_md5": md5_text(rttm)}
        if rttm_dir is not None and not uri_override:
            name = f"{uri}.rttm" if source == "memory" else f"{uri}.filepath.rttm"
            if name not in written:
                (rttm_dir / name).write_text(rttm, encoding="utf-8", newline="\n")
                written.add(name)
        del out, ann
        return entry

    hours = sum(f["audio_s"] for f in files) / 3600.0
    t = time.perf_counter()
    if wu is not None:
        rec["warmup"] = {"files": [run_one(wu, uri_override=f"{wu['uri']}_warmup")], "wall_s": time.perf_counter() - t}
    else:
        rec["warmup"] = {"files": [], "wall_s": 0.0}
    print(f"[{a.block}] loaded in {rec['load_s']:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)
    write_json(Path(a.out), rec)
    for k in range(a.passes):
        sp._sync(torch)
        t_start = time.time()
        p0 = time.perf_counter()
        entries = [run_one(f) for f in files]
        sp._sync(torch)
        t_end = time.time()
        rec["passes"].append({"index": k, "t_start": t_start, "t_end": t_end, "wall_s": time.perf_counter() - p0, "files": entries,
                              "device_used_mb_after": sp._device_used_mb(torch), "oom": any(e["oom"] for e in entries),
                              "torch_max_reserved_mb": max(float(e.get("max_reserved_mb") or 0) for e in entries)})
        tot = sum(e["total_s"] for e in entries)
        print(f"[{a.block}] pass {k + 1}/{a.passes}: {tot:.2f} s for {hours:.3f} h = {tot / hours:.2f} s/h; OOM {rec['passes'][-1]['oom']}; "
              f"torch peak {max(e['peak_vram_mb'] for e in entries):.0f} MB", flush=True)
        write_json(Path(a.out), rec)
    if not a.no_file_path:
        sp._sync(torch)
        t_start = time.time()
        entries = [run_one(f, source="path") for f in files]
        sp._sync(torch)
        ref = {e["uri"]: e for e in rec["passes"][-1]["files"]} if rec["passes"] else {}
        for e in entries:
            r = ref.get(e["uri"])
            e["identical_to_in_memory"] = (e["rttm_md5"] == r["rttm_md5"]) if (r and e["rttm_md5"] and r.get("rttm_md5")) else None
        rec["file_path_pass"] = {"t_start": t_start, "t_end": time.time(), "files": entries, "decoder": "the pipeline's own Audio decode (per chunk for "
                                 "stock / PRs, once per file for the fork)", "note": "undecoded input: pipeline(wav_path), one warm pass"}
        tot = sum(e["total_s"] for e in entries)
        print(f"[{a.block}] file-path pass: {tot:.2f} s = {tot / hours:.2f} s/h; OOM {any(e['oom'] for e in entries)}", flush=True)
    sp._finish(rec, Path(a.out))
    if any(p["oom"] for p in rec["passes"]):
        rec["identical_across_passes"] = None
        rec["notes"].append("identity across passes not applicable: at least one in-memory pass ended in OOM")
        write_json(Path(a.out), rec)
    return 0


# ============================================================================================ worker: fork fp16 option check (static)
def worker_fp16check(a: argparse.Namespace) -> int:
    import inspect
    import re

    from wpf.env import prepare_environment

    prepare_environment()
    import pyannote.audio
    from pyannote.audio.pipelines import SpeakerDiarization
    from pyannote.audio.pipelines import speaker_diarization as sd_mod
    from pyannote.audio.pipelines import speaker_verification as sv_mod
    from pyannote.audio.pipelines.speaker_verification import PyannoteAudioPretrainedSpeakerEmbedding

    pa_file = Path(pyannote.audio.__file__).resolve()
    keys = ("precision", "fp16", "half", "autocast", "dtype", "float16", "bfloat16")
    sig = inspect.signature(SpeakerDiarization.__init__)
    ctor_hits = [p for p in sig.parameters if any(k in p.lower() for k in keys)]
    attr_hits = {c.__name__: [n for n in dir(c) if any(k in n.lower() for k in ("precision", "fp16", "autocast", "half"))]
                 for c in (SpeakerDiarization, PyannoteAudioPretrainedSpeakerEmbedding)}
    pat = re.compile(r"autocast|float16|bfloat16|\.half\(|embedding_precision|precision\s*[:=]", re.I)
    src_hits: dict[str, list[str]] = {}
    for mod in (sd_mod, sv_mod):
        p = Path(mod.__file__)
        hits = [f"{i}: {ln.strip()[:160]}" for i, ln in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1) if pat.search(ln)]
        src_hits[str(p).replace("\\", "/")] = hits
    try:
        import yaml

        cfg = yaml.safe_load(MODEL_CFG.read_text(encoding="utf-8"))
        cfg_params = sorted(((cfg.get("pipeline") or {}).get("params") or {}).keys())
    except Exception as exc:  # noqa: BLE001
        cfg_params = [f"error: {exc!r}"]
    ident = Path(sv_mod.__file__).parent / "speaker_identification.py"
    ident_note = None
    if ident.is_file():
        txt = ident.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^PRECISION\s*=\s*(.+)$", txt, re.M)
        ident_note = {"PRECISION_constant": m.group(1).strip() if m else None,
                      "comment": next((ln.strip() for ln in txt.splitlines() if "fp16" in ln.lower() and ln.strip().startswith("#")), None)}
    exposed = bool(ctor_hits) or any(attr_hits.values()) or any(src_hits.values())
    rec = {"block": a.block, "kind": "fp16check", "pid": os.getpid(), "pyannote_audio_file": str(pa_file).replace("\\", "/"),
           "pyannote_audio_version": getattr(pyannote.audio, "__version__", None), "git": cu.git_info(UPSTREAM), "driver_version": driver_version(),
           "constructor_parameters": list(sig.parameters), "constructor_hits": ctor_hits, "attribute_hits": attr_hits, "source_hits": src_hits,
           "config_pipeline_params": cfg_params, "speaker_identification_precision_tag": ident_note, "exposed": exposed,
           "verdict": ("the fork exposes a precision option -> lead decides how to run it (not run here)" if exposed else
                       "the fork work/main exposes NO fp16 / precision option on SpeakerDiarization or the WeSpeaker embedding wrapper (no "
                       "constructor parameter, no attribute, no autocast in speaker_diarization.py / speaker_verification.py); the only "
                       "'precision' in the fork is the fp32 model-tag constant of speaker_identification.py -> block skipped, nothing implemented"),
           "passes": [], "identical_across_passes": None, "mismatches": [], "t_worker_end": time.time()}
    write_json(Path(a.out), rec)
    print(f"[{a.block}] exposed={exposed}: {rec['verdict']}", flush=True)
    return 0


WORKERS = {"seqasr": worker_seqasr, "segwhisper": worker_segwhisper, "longfile": worker_longfile, "fp16check": worker_fp16check}


# ============================================================================================ driver
class Driver:
    def __init__(self, a: argparse.Namespace):
        from wpf.segasr import subprocess_env

        self.a = a
        self.subprocess_env = subprocess_env
        for py in (VENV_PY, BASELINES_PY):
            if not py.is_file():
                raise FileNotFoundError(f"interpreter not found: {py}")
        self.pythons = {"pinned": VENV_PY, "baselines": BASELINES_PY}
        self.data_root = Path(a.data_root).resolve() if a.data_root else WORK / "data"
        subset = set(a.subset.split(",")) if a.subset else None
        self.files, self.lists = sp.resolve_tier(self.data_root, subset)
        # E9 (2026-10-28): --exclude-corpus private drops the private recording from the tier so that every benchmark
        # file is public (the long file is then the concatenation of the public files only).
        self.excluded_corpora = sorted({c.strip() for c in (getattr(a, "exclude_corpus", None) or "").split(",") if c.strip()})
        if self.excluded_corpora:
            dropped = [f["uri"] for f in self.files if f["corpus"] in self.excluded_corpora]
            self.files = [f for f in self.files if f["corpus"] not in self.excluded_corpora]
            self.lists = [lst for lst in self.lists if lst["corpus"] not in self.excluded_corpora]
            if not self.files:
                raise SystemExit(f"--exclude-corpus {a.exclude_corpus}: no tier file left")
            self.excluded_uris = dropped
        else:
            self.excluded_uris = []
        self.longfile_dir = Path(a.longfile_dir).resolve() if a.longfile_dir else DEFAULT_LONGFILE_DIR
        self.exp_dir = Path(a.exp_dir).resolve()
        if (self.exp_dir / "results.json").is_file():
            self.results = read_json(self.exp_dir / "results.json")
            self.resumed = True
        else:
            self.exp_dir.mkdir(parents=True, exist_ok=True)
            self.results = None
            self.resumed = False
        for sub in ("raw", "logs", "rttm", "work", "out", "blocks", "env"):
            (self.exp_dir / sub).mkdir(exist_ok=True)
        self.log_path = self.exp_dir / "log.txt"
        self.files_json = self.exp_dir / "files.json"
        write_json(self.files_json, self.files)
        self.t_driver_start = time.time()
        self.waited_s = 0.0              # cumulative time spent waiting for a quiet GPU (budget DEADLINE_S)
        self.drv = driver_version()
        self.window_util = float(getattr(a, "window_util", QUIET_WINDOW_UTIL))   # quiet-window threshold, recorded per block
        if self.window_util > sp.GPU_QUIET_UTIL:
            raise SystemExit(f"--window-util {self.window_util} % is above the C7 gate ({sp.GPU_QUIET_UTIL:.0f} %): not allowed")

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
        env = self.subprocess_env(block.get("venv", "pinned"))
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["PYANNOTE_METRICS_ENABLED"] = "false"
        env["USE_TF"] = "0"
        env.setdefault("PYANNOTE_FFMPEG_DLL_DIR", str(FFMPEG_DLL))
        if block["kind"] == "longfile":
            variant = cu.VARIANT_BY_ID[block["variant"]]
            if Path(variant["repo"]).resolve() != UPSTREAM.resolve():       # worktree src FIRST; the fork = the venv's editable install
                env["PYTHONPATH"] = str(variant["src"]) + os.pathsep + env["PYTHONPATH"]
        return env

    def worker_cmd(self, block: dict[str, Any], raw: Path) -> list[str]:
        bid = block["id"]
        py = str(self.pythons[block.get("venv", "pinned")])
        if block["kind"] == "sp":
            cmd = [py, str(SP_PATH), "worker", "--kind", block["sp_kind"], "--block", bid, "--files", str(self.files_json), "--out", str(raw),
                   "--passes", str(self.a.passes), "--warmup-uri", sp.WARMUP_URI, "--warmup-zh-uri", sp.WARMUP_ZH_URI,
                   "--warmup-zh-s", str(sp.WARMUP_ZH_S)] + list(block.get("sp_args", []))
            if block.get("rttm_out"):
                cmd += ["--rttm-out", str(self.exp_dir / "rttm" / bid)]
            return cmd
        cmd = [py, str(THIS), "worker", "--kind", block["kind"], "--block", bid, "--files", str(self.files_json), "--out", str(raw),
               "--passes", str(self.a.passes), "--warmup-uri", sp.WARMUP_URI, "--warmup-zh-uri", sp.WARMUP_ZH_URI,
               "--warmup-zh-s", str(sp.WARMUP_ZH_S), "--seed", str(CT2_SEED)]
        if block["kind"] in ("seqasr", "segwhisper"):
            cmd += ["--out-dir", str(self.exp_dir / "out" / bid)]
        if block["kind"] == "segwhisper":
            cmd += ["--spans", str(self.exp_dir / "work" / "spans" / block["spans_from"])]
        if block["kind"] == "longfile":
            vjson = self.exp_dir / "blocks" / f"{bid}.variant.json"
            write_json(vjson, jsonable(cu.VARIANT_BY_ID[block["variant"]]))
            cmd[cmd.index("--files") + 1] = str(self.exp_dir / "longfile.json")
            cmd[cmd.index("--passes") + 1] = str(self.a.long_passes)
            cmd += ["--warmup-files", str(self.files_json), "--variant-json", str(vjson), "--rttm-out", str(self.exp_dir / "rttm" / bid)]
            if self.a.no_file_path:
                cmd.append("--no-file-path")
        return cmd

    def build_spans(self, source_block: str) -> dict[str, Any]:
        from wpf.baselines.rttm_to_spans import read_rttm, to_spans

        rttm_dir = self.exp_dir / "rttm" / source_block
        spans_dir = self.exp_dir / "work" / "spans" / source_block
        spans_dir.mkdir(parents=True, exist_ok=True)
        info: dict[str, Any] = {"source_block": source_block, "merge_gap_s": sp.MERGE_GAP_S, "rttm_dir": str(rttm_dir).replace("\\", "/"),
                                "spans_dir": str(spans_dir).replace("\\", "/"), "files": {}}
        for f in self.files:
            rttm = rttm_dir / f"{f['uri']}.rttm"
            if not rttm.is_file():
                raise FileNotFoundError(f"RTTM for spans missing: {rttm} (block {source_block} must have run)")
            segs = read_rttm(rttm).get(f["uri"], [])
            spans = to_spans(segs, merge_gap=sp.MERGE_GAP_S)
            (spans_dir / f"{f['uri']}.spans.json").write_text(json.dumps(spans, ensure_ascii=False, indent=1), encoding="utf-8")
            info["files"][f["uri"]] = {"n_rttm_turns": len(segs), "n_spans": len(spans), "n_spans_lt_min_dur": sum(1 for s in spans if s["end"] - s["start"] < MIN_DUR_S),
                                       "rttm_md5": md5_text(rttm.read_bytes()), "n_speakers": len({s["speaker"] for s in segs})}
        return info

    # ------------------------------------------------------------------------------ GPU quiet logic (R3)
    def wait_quiet_window(self) -> dict[str, Any]:
        """Full 5-min window with util <= 3 % (30 samples x 10 s); retry every 60 s until 12 h of cumulative waiting are used up."""
        thr = self.window_util
        info: dict[str, Any] = {"rule": f"{int(QUIET_WINDOW_S / QUIET_SAMPLE_S)} samples x {QUIET_SAMPLE_S:.0f} s all <= {thr:.0f} % utilisation",
                                "util_threshold": thr, "t_start": time.time(), "attempts": [], "ok": False,
                                "skipped": bool(self.a.no_quiet_gate or self.a.no_window)}
        if info["skipped"]:
            info["ok"] = True
            info["t_end"] = time.time()
            return info
        n = int(QUIET_WINDOW_S / QUIET_SAMPLE_S)
        while self.waited_s < DEADLINE_S:
            t_att = time.time()
            maxu = 0.0
            samples = []
            for i in range(n):
                q = sp.gpu_query()
                u = q["util"] if q["util"] is not None else 100.0
                samples.append({"t": q["t"], "util": u, "mem_mb": q["mem_mb"]})
                maxu = max(maxu, u)
                if maxu > thr:
                    break
                if i < n - 1:
                    time.sleep(QUIET_SAMPLE_S)
            att = {"t": time.time(), "n_samples": len(samples), "max_util": maxu, "mem_mb_last": samples[-1]["mem_mb"] if samples else None}
            info["attempts"].append(att)
            if maxu <= thr and len(samples) == n:
                info["ok"] = True
                info["t_end"] = time.time()
                self.waited_s += time.time() - t_att
                self.log(f"quiet window found: {n} samples over {QUIET_WINDOW_S:.0f} s, max util {maxu:.0f} % (threshold {thr:.0f} %), mem {att['mem_mb_last']} MB")
                return info
            time.sleep(QUIET_RETRY_S)
            self.waited_s += time.time() - t_att
            self.log(f"GPU busy (max util {maxu:.0f} % after {len(samples)} samples of the {QUIET_WINDOW_S:.0f} s window); retried after {QUIET_RETRY_S:.0f} s "
                     f"({(DEADLINE_S - self.waited_s) / 3600:.1f} h of waiting budget left)")
        info["t_end"] = time.time()
        return info

    # ------------------------------------------------------------------------------ blocks
    def run_block_once(self, block: dict[str, Any], attempt: int) -> dict[str, Any]:
        bid = block["id"]
        if self.a.no_quiet_gate:
            quiet, snaps = True, [sp.gpu_snapshot()]
        else:
            t_gate = time.time()
            quiet, snaps = sp.wait_for_quiet_gpu(self.log)
            self.waited_s += max(0.0, time.time() - t_gate - 1.0)   # the gate's two snapshots cost ~1 s even when quiet
        idle_mem = snaps[-1].get("mem_mb") if snaps else None
        result: dict[str, Any] = {"block": bid, "kind": block["kind"], "group": block["group"], "label": block["label"], "attempt": attempt,
                                  "window_util_threshold": self.window_util,
                                  "gpu_quiet_before": quiet, "gpu_snapshots_before": snaps, "compute_apps_before": sp.gpu_compute_apps(),
                                  "quiet_gate_disabled": bool(self.a.no_quiet_gate), "driver_version": self.drv, "status": None}
        if not quiet:
            result["status"] = "skipped_gpu_busy"
            self.log(f"[{bid}] gate: GPU not quiet after {sp.GPU_MAX_WAIT_S:.0f} s -> will retry after the next quiet window")
            return result
        raw_path = self.exp_dir / "raw" / f"{bid}.json"
        if raw_path.exists():
            raw_path.unlink()
        for d in (self.exp_dir / "rttm" / bid, self.exp_dir / "out" / bid):
            if d.is_dir():
                for p in list(d.glob("*.rttm")) + list(d.glob("*.json")):
                    p.unlink()
        cmd = self.worker_cmd(block, raw_path)
        env = self.worker_env(block)
        write_json(self.exp_dir / "blocks" / f"{bid}.json", {**jsonable(block), "cmd": cmd, "pythonpath": env.get("PYTHONPATH")})
        log_path = self.exp_dir / "logs" / f"{bid}{'' if attempt == 1 else f'.attempt{attempt}'}.log"
        self.log(f"[{bid}] start attempt {attempt} ({block.get('venv', 'pinned')} venv); PYTHONPATH={env.get('PYTHONPATH')}; idle GPU mem {idle_mem} MB; "
                 f"driver {self.drv}; log {log_path.name}")
        sampler = sp.GpuSampler()
        sampler.start()
        t_launch = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"# {now_iso()} driver {self.drv} PYTHONPATH={env.get('PYTHONPATH')}\n# $ {' '.join(cmd)}\n")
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
        result.update({"cmd": cmd, "pythonpath": env.get("PYTHONPATH"), "log": str(log_path.relative_to(self.exp_dir)).replace("\\", "/"), "rc": rc,
                       "t_launch": t_launch, "t_exit": t_exit, "wall_s": t_exit - t_launch, "compute_apps_after": sp.gpu_compute_apps(),
                       "raw_path": str(raw_path.relative_to(self.exp_dir)).replace("\\", "/") if raw else None, "gpu": gpu, "raw": raw})
        tail = log_tail(log_path)
        oom_in_log = "out of memory" in tail.lower() or "OutOfMemoryError" in tail
        if rc != 0 or raw is None or not raw.get("passes"):
            if block["kind"] == "longfile" and raw and (any(p.get("oom") for p in raw.get("passes", [])) or oom_in_log):
                result["status"] = "oom_crash"
                result["log_tail"] = tail[-2000:]
                self.log(f"[{bid}] process ended rc={rc} after a CUDA OOM (recorded passes {len(raw.get('passes', []))}) -> status oom_crash (final)")
                return result
            result["status"] = "failed"
            result["log_tail"] = tail[-2000:]
            self.log(f"[{bid}] FAILED rc={rc}, raw={'present' if raw else 'missing'}; see {log_path}")
            return result
        result["status"] = "oom" if (block["kind"] == "longfile" and any(p.get("oom") for p in raw["passes"])) else "ok"
        key = "asr_s" if block["kind"] in ("seqasr", "segwhisper") else "diar_s"
        try:
            st = sp.block_stats(raw, (key,) if block["kind"] != "sp" or block["sp_kind"] != "ours" else sp.E2E_STAGES)
            tot = f"{fmt(st['total_s_per_h_median'], 2)} s/h [{fmt(st['total_s_per_h_ci95'][0], 2)}, {fmt(st['total_s_per_h_ci95'][1], 2)}]"
        except Exception as exc:  # noqa: BLE001
            tot = f"(stats error {exc!r})"
        self.log(f"[{bid}] {result['status']} in {t_exit - t_launch:.0f} s; load {fmt(raw.get('load_s'))} s; passes {len(raw['passes'])}; total {tot}; "
                 f"identical across passes: {raw.get('identical_across_passes')}; GPU quiet during passes: {gpu['all_measured_passes_quiet']}; "
                 f"nvidia-smi peak +{fmt(gpu['block']['mem_peak_delta_mb'], 0)} MB over idle")
        if raw.get("identical_across_passes") is False:
            self.log(f"[{bid}] WARNING outputs differ across passes: {json.dumps(raw.get('mismatches'))[:600]}")
        return result

    def run_gpu_block(self, block: dict[str, Any]) -> dict[str, Any]:
        attempts: list[dict[str, Any]] = []
        windows: list[dict[str, Any]] = []
        attempt = 0
        while True:
            if self.waited_s >= DEADLINE_S:
                self.log(f"[{block['id']}] 12 h of cumulative waiting for a quiet GPU used up before a quiet run could be completed")
                final: dict[str, Any] = {"block": block["id"], "kind": block["kind"], "group": block["group"], "label": block["label"],
                                         "status": "deadline_gpu_never_quiet", "driver_version": self.drv, "window_util_threshold": self.window_util}
                break
            win = self.wait_quiet_window()
            windows.append({k: v for k, v in win.items() if k != "attempts"} | {"n_retries": len(win.get("attempts", []))})
            if not win["ok"]:
                final = {"block": block["id"], "kind": block["kind"], "group": block["group"], "label": block["label"],
                         "status": "deadline_gpu_never_quiet", "driver_version": self.drv, "window_util_threshold": self.window_util}
                break
            attempt += 1
            res = self.run_block_once(block, attempt)
            attempts.append(res)
            if res["status"] == "skipped_gpu_busy":
                continue
            if res["status"] not in ("ok", "oom"):
                final = res
                break
            if res["gpu"]["all_measured_passes_quiet"]:
                final = res
                break
            if attempt >= MAX_ATTEMPTS:
                self.log(f"[{block['id']}] foreign python process on the GPU in every attempt ({MAX_ATTEMPTS}) -> status contaminated, NOT reported")
                final = res
                final["status"] = "contaminated"
                break
            self.log(f"[{block['id']}] a foreign python process held the GPU during a measured pass -> re-running the block after the next quiet window")
        final["quiet_windows"] = windows
        final["window_util_threshold"] = self.window_util
        if len(attempts) > 1 or (attempts and attempts[-1] is not final):
            final["previous_attempts"] = [{k: v for k, v in r.items() if k != "raw"} for r in attempts if r is not final]
        return final

    def run_cpu_block(self, block: dict[str, Any]) -> dict[str, Any]:
        bid = block["id"]
        result: dict[str, Any] = {"block": bid, "kind": block["kind"], "group": block["group"], "label": block["label"], "driver_version": self.drv,
                                  "t_launch": time.time(), "status": None}
        if block["kind"] == "build":
            try:
                man = build_longfile(self.files, self.longfile_dir, self.log, self.drv)
                self.results["longfile"] = man
                write_json(self.exp_dir / "longfile.json", [longfile_entry(man)])
                result.update({"status": "ok", "manifest": {k: v for k, v in man.items() if k != "order"}, "n_files": man["n_files"]})
            except Exception as exc:  # noqa: BLE001
                result.update({"status": "failed", "error": repr(exc)})
                self.log(f"[{bid}] FAILED: {exc!r}")
        elif block["kind"] == "fp16check":
            raw_path = self.exp_dir / "raw" / f"{bid}.json"
            cmd = [str(VENV_PY), str(THIS), "worker", "--kind", "fp16check", "--block", bid, "--files", str(self.files_json), "--out", str(raw_path)]
            env = self.worker_env(block)
            log_path = self.exp_dir / "logs" / f"{bid}.log"
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(f"# {now_iso()} $ {' '.join(cmd)}\n")
                lf.flush()
                rc = subprocess.run(cmd, cwd=str(SOUND_PROCESS), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
            raw = read_json(raw_path) if raw_path.is_file() else None
            result.update({"cmd": cmd, "rc": rc, "log": str(log_path.relative_to(self.exp_dir)).replace("\\", "/"), "raw": raw})
            if rc != 0 or raw is None:
                result["status"] = "failed"
                self.log(f"[{bid}] FAILED rc={rc}; see {log_path}")
            else:
                result["status"] = "present_not_run" if raw.get("exposed") else "skipped_absent"
                self.log(f"[{bid}] {result['status']}: {raw.get('verdict')}")
        result["t_exit"] = time.time()
        result["wall_s"] = result["t_exit"] - result["t_launch"]
        return result

    def run_block(self, block: dict[str, Any]) -> dict[str, Any]:
        if not block.get("gpu", True):
            return self.run_cpu_block(block)
        if block["kind"] == "longfile":
            if not (self.exp_dir / "longfile.json").is_file():
                return {"block": block["id"], "kind": block["kind"], "group": block["group"], "label": block["label"], "status": "skipped_missing_source",
                        "source": "longfile-build", "driver_version": self.drv}
        if block.get("spans_from"):
            src = self.results["blocks"].get(block["spans_from"])
            if not src or src.get("status") != "ok":
                return {"block": block["id"], "kind": block["kind"], "group": block["group"], "label": block["label"], "status": "skipped_missing_source",
                        "source": block["spans_from"], "driver_version": self.drv}
            self.results.setdefault("spans", {})[block["spans_from"]] = self.build_spans(block["spans_from"])
            self.save()
        return self.run_gpu_block(block)

    # ------------------------------------------------------------------------------ environment record
    def environment(self) -> dict[str, Any]:
        env = sp.collect_environment(self.pythons, self.exp_dir, self.lists)
        env["protocol"] = PROTOCOL_VERSION
        env["driver_version"] = self.drv
        env["driver_version_c7_r1_r3"] = C7_DRIVER
        env["driver_changed_since_c7"] = (self.drv != C7_DRIVER) if self.drv else None
        env["gpu_name"] = gpu_name()
        env["worktrees"] = {vid: {"src": jsonable(cu.VARIANT_BY_ID[vid]["src"]), "ref": cu.VARIANT_BY_ID[vid]["ref"], **cu.git_info(Path(cu.VARIANT_BY_ID[vid]["repo"]))}
                            for vid in LONG_VARIANTS}
        env["patches"] = {pid: {"title": p["title"], "author": p["author"], "targets_branch": p["target"], "url": p["url"], "sha256": sha256_file(p["saved"]),
                                "adaptation": cu.ADAPTATION_NOTES[pid]} for pid, p in cu.PATCHES.items()}
        env["community1_config_sha256"] = sha256_file(MODEL_CFG)
        env["references"] = {"c7": {"dir": jsonable(C7_DIR), "speed_json_sha256": sha256_file(C7_DIR / "speed.json")},
                             "r1": {"dir": jsonable(R1_DIR), "results_json_sha256": sha256_file(R1_DIR / "results.json")},
                             "r3": {"dir": jsonable(R3_DIR), "results_json_sha256": sha256_file(R3_DIR / "results.json")}}
        env["quiet_logic"] = {"window": f"{QUIET_WINDOW_S:.0f} s with every {QUIET_SAMPLE_S:.0f} s sample <= {self.window_util:.0f} % utilisation before every GPU block "
                                        f"and before every retry (retry every {QUIET_RETRY_S:.0f} s)" + (" - DISABLED (--no-window / smoke)" if (self.a.no_window or self.a.no_quiet_gate) else ""),
                              "gate": f"C7 gate before every GPU block: util <= {sp.GPU_QUIET_UTIL:.0f} % and no python compute process (wait {sp.GPU_WAIT_S:.0f} s, "
                                      f"max {sp.GPU_MAX_WAIT_S:.0f} s); skipped block -> retried after the next quiet window" + (" - DISABLED (smoke)" if self.a.no_quiet_gate else ""),
                              "foreign_process_rule": f"a measured pass with a foreign python process -> block re-run after the next quiet window (max {MAX_ATTEMPTS} attempts), "
                                                      "then status 'contaminated' and not reported",
                              "deadline_h": DEADLINE_S / 3600.0, "deadline_semantics": "cumulative time spent waiting for a quiet GPU (windows + gate), measuring time excluded"}
        return env

    # ------------------------------------------------------------------------------ main
    def run(self) -> int:
        a = self.a
        if self.results is None:
            self.log(f"experiment {self.exp_dir}")
            self.log(f"tier: {len(self.files)} files, {sum(f['audio_s'] for f in self.files) / 3600:.3f} h; passes {a.passes} (long file {a.long_passes}); "
                     f"GPU {gpu_name()} driver {self.drv} (C7/R1/R3: {C7_DRIVER}); quiet window {'off' if (a.no_window or a.no_quiet_gate) else 'on'}, "
                     f"gate {'off' if a.no_quiet_gate else 'on'}")
            self.results = {"exp_id": self.exp_dir.name, "created": now_iso(), "protocol": {
                "version": PROTOCOL_VERSION, "passes": a.passes, "long_passes": a.long_passes,
                "warmup": {"uri": sp.WARMUP_URI, "zh_uri": sp.WARMUP_ZH_URI, "zh_s": sp.WARMUP_ZH_S, "longfile": sp.WARMUP_URI},
                "merge_gap_s": sp.MERGE_GAP_S, "span_rules": {"min_dur_s": MIN_DUR_S, "max_chunk_s": MAX_CHUNK_S},
                "bootstrap": {"n": sp.BOOT_N, "seed": sp.BOOT_SEED, "scheme": "files resampled with replacement, one random pass per drawn file; pooled s/h"},
                "ct2_seed": CT2_SEED, "sanity_tolerance": SANITY_TOL, "description": __doc__,
                "excluded_corpora": self.excluded_corpora, "excluded_uris": self.excluded_uris},
                "files": self.files, "longfile": None, "environment": self.environment(), "blocks": {}, "spans": {}, "analysis": None}
            self.save()
        else:
            self.log(f"resuming {self.exp_dir} (driver now {self.drv}; recorded {self.results['environment'].get('driver_version')}; "
                     f"quiet-window threshold now {self.window_util:.0f} %)")
            self.results["environment"].setdefault("window_util_history", []).append(
                {"when": now_iso(), "threshold": self.window_util, "note": "threshold of the 5-min quiet window for the blocks run from this (re)launch; "
                 "blocks without a recorded window_util_threshold ran with the original 3 % constant"})
            if self.results["environment"].get("driver_version") != self.drv:
                self.results["environment"].setdefault("driver_versions_seen", []).append({"when": now_iso(), "driver": self.drv})
        ran_any = False
        for block in self.selected_blocks():
            prev = self.results["blocks"].get(block["id"])
            if prev and prev.get("status") in FINAL_STATUSES and not a.redo:
                self.log(f"[{block['id']}] already done ({prev['status']}; resume) - skipped")
                if block["kind"] == "build" and not (self.exp_dir / "longfile.json").is_file() and self.results.get("longfile"):
                    write_json(self.exp_dir / "longfile.json", [longfile_entry(self.results["longfile"])])
                continue
            self.results["blocks"][block["id"]] = self.run_block(block)
            self.save()
            ran_any = True
        self.results["analysis"] = analyze(self.results, self.log)
        if ran_any or not self.results.get("finished"):
            self.results["finished"] = now_iso()          # time the last block finished; a summary-only re-run keeps it
        else:
            self.results["summary_regenerated"] = now_iso()
        self.save()
        reading = extract_reading((self.exp_dir / "summary.md").read_text(encoding="utf-8")) if (self.exp_dir / "summary.md").is_file() else None
        (self.exp_dir / "summary.md").write_text(render_summary(self.results, reading), encoding="utf-8", newline="\n")
        self.log(f"summary written: {self.exp_dir / 'summary.md'}")
        return 0


# ============================================================================================ analysis
def _load_refs(log: Callable[[str], None]) -> dict[str, Any]:
    refs: dict[str, Any] = {"c7": None, "r1": None, "r3": None}
    for key, path in (("c7", C7_DIR / "speed.json"), ("r1", R1_DIR / "results.json"), ("r3", R3_DIR / "results.json")):
        try:
            refs[key] = read_json(path)
        except Exception as exc:  # noqa: BLE001
            log(f"reference {key} not readable ({path}): {exc!r}")
    return refs


def _gpu_bits(res: dict[str, Any]) -> dict[str, Any]:
    g = res.get("gpu") or {}
    b = g.get("block") or {}
    return {"nvidia_smi_peak_mb": b.get("mem_peak_mb"), "nvidia_smi_peak_delta_mb": b.get("mem_peak_delta_mb"), "idle_mem_mb": g.get("idle_mem_mb"),
            "util_max_during_block": b.get("util_max"), "all_measured_passes_quiet": g.get("all_measured_passes_quiet"), "gpu_quiet_before": res.get("gpu_quiet_before")}


def _c7_block_md5s(c7: Optional[dict[str, Any]], bid: str) -> dict[str, dict[str, Any]]:
    try:
        return {e["uri"]: {k: e.get(k) for k in ("rttm_md5", "words_md5", "segments_md5", "n_words", "n_speakers")} for e in c7["blocks"][bid]["raw"]["passes"][0]["files"]}
    except (KeyError, TypeError, IndexError):
        return {}


def _identity_vs(raw: dict[str, Any], ref: dict[str, dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
    if not ref or not raw.get("passes"):
        return {"compared": 0, "identical": None, "per_file": {}}
    per: dict[str, Any] = {}
    for e in raw["passes"][0]["files"]:
        r = ref.get(e["uri"])
        if r is None:
            continue
        per[e["uri"]] = {k: (e.get(k) == r.get(k)) for k in keys if r.get(k) is not None}
    n = len(per)
    ok = sum(1 for v in per.values() if all(v.values()))
    return {"compared": n, "identical_files": ok, "identical": (ok == n) if n else None, "per_file": per}


def analyze(results: dict[str, Any], log: Callable[[str], None]) -> dict[str, Any]:
    refs = _load_refs(log)
    c7, r1, r3 = refs["c7"], refs["r1"], refs["r3"]
    blocks = results["blocks"]
    drv = results["environment"].get("driver_version")
    A: dict[str, Any] = {"driver_version": drv, "driver_changed_since_c7": drv != C7_DRIVER, "flags": [], "sanity": {}, "seqasr": None,
                         "cascades": {}, "segwhisper": {}, "diarizen": None, "longfile": {}, "fp16": None, "references": {
                             "c7": jsonable(C7_DIR), "r1": jsonable(R1_DIR), "r3": jsonable(R3_DIR)}}
    A["window_util_thresholds"] = {bid: (res.get("window_util_threshold", QUIET_WINDOW_UTIL) if res.get("kind") not in ("build", "fp16check") else None)
                                   for bid, res in blocks.items()}
    if A["driver_changed_since_c7"]:
        A["flags"].append(f"NVIDIA driver {drv} differs from the C7 / R1 / R3 runs ({C7_DRIVER}); sanity blocks are compared with C7 below")

    def reported(bid: str) -> Optional[dict[str, Any]]:
        res = blocks.get(bid)
        if not res or res.get("status") not in ("ok", "oom"):
            return None
        return res

    def common_flags(bid: str, res: dict[str, Any]) -> None:
        raw = res.get("raw") or {}
        if raw.get("identical_across_passes") is False:
            A["flags"].append(f"{bid}: outputs differ across passes ({len(raw.get('mismatches') or [])} files)")
        if not (res.get("gpu") or {}).get("all_measured_passes_quiet", True):
            A["flags"].append(f"{bid}: foreign python process on the GPU during a measured pass")

    # ---- block 0: sanity
    c7s = (c7 or {}).get("summary") or {}
    for bid in ("sanity-ours-wordassign", "sanity-diar-fork-fast"):
        blk = BLOCK_BY_ID[bid]
        res = reported(bid)
        if res is None:
            A["sanity"][bid] = {"status": (blocks.get(bid) or {}).get("status", "not run")}
            continue
        raw = res["raw"]
        st = sp.block_stats(raw, sp.E2E_STAGES if blk["sp_kind"] == "ours" else ("diar_s",))
        sec, c7id = blk["c7"]
        c7v = (c7s.get(sec) or {}).get(c7id) or {}
        ref_med = c7v.get("total_s_per_h_median")
        delta = pct(st["total_s_per_h_median"], ref_med)
        within = (abs(delta) <= blk["tol"] * 100) if delta is not None else None
        ident_c7 = _identity_vs(raw, _c7_block_md5s(c7, c7id), ("rttm_md5", "words_md5", "segments_md5") if blk["sp_kind"] == "ours" else ("rttm_md5",))
        entry = {"status": res["status"], "label": blk["label"], **st, "identical_across_passes": raw.get("identical_across_passes"), "mismatches": raw.get("mismatches"),
                 "load_s": raw.get("load_s"), **_gpu_bits(res), "c7": {"block": c7id, "total_s_per_h_median": ref_med, "ci95": c7v.get("total_s_per_h_ci95"),
                 "min_max": c7v.get("total_s_per_h_min_max"), "stages": c7v.get("stages_s_per_h_median"), "torch_peak_vram_mb": c7v.get("torch_peak_vram_mb"),
                 "nvidia_smi_peak_delta_mb": c7v.get("nvidia_smi_peak_delta_mb"), "driver": C7_DRIVER},
                 "delta_vs_c7_pct": delta, "within_tolerance": within, "tolerance_pct": blk["tol"] * 100, "identity_vs_c7": ident_c7}
        if blk.get("r3") and r3:
            r3v = ((r3.get("analysis") or {}).get("blocks") or {}).get(blk["r3"]) or {}
            entry["r3"] = {"total_s_per_h_median": r3v.get("total_s_per_h_median"), "ci95": r3v.get("total_s_per_h_ci95"), "stages": r3v.get("stages_s_per_h_median")}
        if blk.get("r1") and r1:
            r1v = ((r1.get("analysis") or {}).get("variants") or {}).get(blk["r1"]) or {}
            entry["r1"] = {"total_s_per_h_median": r1v.get("total_s_per_h_median"), "ci95": r1v.get("total_s_per_h_ci95")}
        fp = raw.get("file_path_pass")
        if fp:
            hours = st["audio_h"]
            tot = sum(e["total_s"] for e in fp["files"])
            entry["file_path"] = {"s_per_h": tot / hours, "identical_to_in_memory": all(e.get("identical_to_in_memory") for e in fp["files"]),
                                  "c7_s_per_h": ((c7s.get("file_path") or {}).get(c7id) or {}).get("s_per_h")}
        if within is False:
            A["flags"].append(f"SANITY {bid}: {st['total_s_per_h_median']:.2f} s/h vs C7 {ref_med:.2f} = {delta:+.1f} % (> {blk['tol'] * 100:.0f} %) with driver {drv} - lead decides")
        if ident_c7.get("identical") is False:
            A["flags"].append(f"{bid}: outputs differ from C7 on {ident_c7['compared'] - ident_c7['identical_files']} file(s)")
        common_flags(bid, res)
        A["sanity"][bid] = entry

    # ---- block 1: sequential ASR
    res = reported("seqasr-faster-whisper")
    if res is None:
        A["seqasr"] = {"status": (blocks.get("seqasr-faster-whisper") or {}).get("status", "not run")}
    else:
        raw = res["raw"]
        st = sp.block_stats(raw, ("asr_s",))
        words = {e["uri"]: e["n_words"] for e in raw["passes"][0]["files"]}
        fb = [p.get("n_fallback_segments") for p in raw["passes"]]
        c7_ours = (c7s.get("e2e") or {}).get("ours-wordassign") or {}
        c7_wx = (c7s.get("e2e") or {}).get("whisperx-pyannote31") or {}
        A["seqasr"] = {"status": "ok", "label": BLOCK_BY_ID["seqasr-faster-whisper"]["label"], "describe": raw.get("describe"), **st,
                       "torch_peak_vram_mb": None, "torch_note": "torch not imported in this worker: CTranslate2 memory is only visible to nvidia-smi",
                       "identical_across_passes": raw.get("identical_across_passes"), "mismatches": raw.get("mismatches"), "n_words_per_file": words,
                       "n_words_total": sum(words.values()), "n_fallback_segments_per_pass": fb, "load_s": raw.get("load_s"), "options": raw.get("options"),
                       "device_used_mb_after_pass": [p.get("device_used_mb_after") for p in raw["passes"]], **_gpu_bits(res),
                       "context": {"c7_ours_batched_asr_s_per_h": (c7_ours.get("stages_s_per_h_median") or {}).get("asr_s"),
                                   "c7_ours_chunking_s_per_h": ((c7_ours.get("extras") or {}).get("chunking_s_per_h_median")),
                                   "c7_ours_n_words": sum(v.get("n_words") or 0 for v in _c7_block_md5s(c7, "ours-wordassign").values()) or None,
                                   "c7_whisperx_asr_s_per_h": (c7_wx.get("stages_s_per_h_median") or {}).get("asr_s"),
                                   "c7_ours_nvidia_smi_peak_delta_mb": c7_ours.get("nvidia_smi_peak_delta_mb"),
                                   "old_indicative_row": "78-188 s/h, single warm run on two private Mandarin recordings (26 / 56 min), whisper_capacity_benchmark.json"}}
        common_flags("seqasr-faster-whisper", res)

    # ---- block 2: DiariZen + per-span whisper cascades
    dz = reported("diar-diarizen-v2")
    if dz is not None:
        raw = dz["raw"]
        st = sp.block_stats(raw, ("diar_s",))
        c7v = (c7s.get("diarization_only") or {}).get("diar-diarizen-v2") or {}
        A["diarizen"] = {"status": "ok", **st, "identical_across_passes": raw.get("identical_across_passes"), "load_s": raw.get("load_s"), **_gpu_bits(dz),
                         "identity_vs_c7": _identity_vs(raw, _c7_block_md5s(c7, "diar-diarizen-v2"), ("rttm_md5",)),
                         "c7": {"total_s_per_h_median": c7v.get("total_s_per_h_median"), "ci95": c7v.get("total_s_per_h_ci95"), "torch_peak_vram_mb": c7v.get("torch_peak_vram_mb"),
                                "nvidia_smi_peak_delta_mb": c7v.get("nvidia_smi_peak_delta_mb")}, "delta_vs_c7_pct": pct(st["total_s_per_h_median"], c7v.get("total_s_per_h_median"))}
        common_flags("diar-diarizen-v2", dz)
    else:
        A["diarizen"] = {"status": (blocks.get("diar-diarizen-v2") or {}).get("status", "not run")}
    for bid in ("segwhisper-on-fork", "segwhisper-on-diarizen"):
        blk = BLOCK_BY_ID[bid]
        res = reported(bid)
        dres = reported(blk["spans_from"])
        if res is None:
            A["segwhisper"][bid] = {"status": (blocks.get(bid) or {}).get("status", "not run")}
            continue
        raw = res["raw"]
        ast = sp.block_stats(raw, ("asr_s",))
        entry: dict[str, Any] = {"status": "ok", "label": blk["label"], "describe": raw.get("describe"), "asr": ast, "identical_across_passes": raw.get("identical_across_passes"),
                                 "mismatches": raw.get("mismatches"), "n_fallback_segments_per_pass": [p.get("n_fallback_segments") for p in raw["passes"]],
                                 "spans": (results.get("spans") or {}).get(blk["spans_from"]), "load_s": raw.get("load_s"), **_gpu_bits(res),
                                 "per_file_counts": {e["uri"]: {k: e.get(k) for k in ("n_spans", "n_chunks", "n_short_skipped", "speech_s", "n_nonempty", "n_whisper_segments")}
                                                     for e in raw["passes"][0]["files"]}}
        c7_casc = (c7s.get("cascades") or {}).get(blk["c7_cascade"]) or {}
        c7_diar_id = BLOCK_BY_ID[blk["spans_from"]]["c7"][1]
        c7_diar = (c7s.get("diarization_only") or {}).get(c7_diar_id) or {}
        entry["context"] = {"c7_paraformer_cascade": blk["c7_cascade"], "c7_paraformer_total_s_per_h": c7_casc.get("total_s_per_h_median"),
                            "c7_paraformer_ci95": c7_casc.get("total_s_per_h_ci95"), "c7_paraformer_asr_s_per_h": c7_casc.get("asr_total_s_per_h_median"),
                            "c7_diar_block": c7_diar_id, "c7_diar_s_per_h": c7_diar.get("total_s_per_h_median"), "c7_diar_ci95": c7_diar.get("total_s_per_h_ci95")}
        if dres is not None:
            craw = sp.cascade_raw(dres["raw"], raw)
            cst = sp.block_stats(craw, sp.E2E_STAGES)
            dst = sp.block_stats(dres["raw"], ("diar_s",))
            entry["cascade"] = {"system": blk["cascade"], "diar_block": blk["spans_from"], "asr_block": bid, "note": "sum of two separate runs, pass k + pass k", **cst,
                                "diar_total_s_per_h_median": dst["total_s_per_h_median"], "diar_ci95": dst["total_s_per_h_ci95"],
                                "asr_total_s_per_h_median": ast["total_s_per_h_median"], "asr_ci95": ast["total_s_per_h_ci95"],
                                "torch_peak_vram_mb_diar": dst["torch_peak_vram_mb"], "nvidia_smi_peak_delta_mb_diar": _gpu_bits(dres)["nvidia_smi_peak_delta_mb"],
                                "nvidia_smi_peak_delta_mb_asr": _gpu_bits(res)["nvidia_smi_peak_delta_mb"],
                                "identical_across_passes": bool(dres["raw"].get("identical_across_passes")) and bool(raw.get("identical_across_passes")),
                                "alt_total_with_c7_diar_s_per_h": (c7_diar.get("total_s_per_h_median") + ast["total_s_per_h_median"]) if c7_diar.get("total_s_per_h_median") is not None else None}
        else:
            entry["cascade"] = {"status": f"diarization block {blk['spans_from']} not reported"}
        common_flags(bid, res)
        A["segwhisper"][bid] = entry
        A["cascades"][blk["cascade"]] = entry.get("cascade")

    # ---- block 3: long file
    man = results.get("longfile")
    r1v_all = ((r1 or {}).get("analysis") or {}).get("variants") or {}
    stock_md5 = None
    for bid in ("longfile-stock-4.0.7", "longfile-pr2048", "longfile-pr1996-fp32", "longfile-fork-fast-seg128"):
        blk = BLOCK_BY_ID[bid]
        res = blocks.get(bid)
        if not res or res.get("status") not in ("ok", "oom", "oom_crash") or not res.get("raw"):
            A["longfile"][bid] = {"status": (res or {}).get("status", "not run"), "variant": blk["variant"]}
            continue
        raw = res["raw"]
        hours = (man or {}).get("duration_s", 0) / 3600.0 if man else sum(f["audio_s"] for f in raw["files"]) / 3600.0
        passes = []
        for p in raw.get("passes", []):
            e = p["files"][0]
            passes.append({"index": p["index"], "s_per_h": e["total_s"] / hours if hours else None, "diar_s": e["total_s"], "oom": e.get("oom"), "error_type": e.get("error_type"),
                           "error": (e.get("error") or "")[:300] or None, "torch_peak_mb": e.get("peak_vram_mb"), "torch_max_reserved_mb": e.get("max_reserved_mb"),
                           "device_used_mb_after": e.get("device_used_mb_after") or e.get("device_used_mb_at_failure"), "rttm_md5": e.get("rttm_md5"),
                           "n_speakers": e.get("n_speakers"), "n_turns": e.get("n_turns")})
        ok_sph = [p["s_per_h"] for p in passes if not p["oom"] and p["s_per_h"] is not None]
        per_pass_gpu = {pp["index"]: pp for pp in (res.get("gpu") or {}).get("per_pass", [])}
        for p in passes:
            g = per_pass_gpu.get(p["index"]) or {}
            p["nvidia_smi_peak_mb"] = g.get("mem_peak_mb")
            p["nvidia_smi_peak_delta_mb"] = g.get("mem_peak_delta_mb")
        fp = raw.get("file_path_pass")
        fpe = fp["files"][0] if fp and fp.get("files") else None
        md5s = {p["rttm_md5"] for p in passes if p["rttm_md5"]}
        if blk["variant"] == "stock-4.0.7" and len(md5s) == 1:
            stock_md5 = next(iter(md5s))
        r1v = r1v_all.get(blk["variant"]) or {}
        r1_raw = ((r1 or {}).get("variants") or {}).get(blk["variant"]) or {}
        r1_peak_50min = None
        try:
            r1_peak_50min = next(e["peak_vram_mb"] for e in r1_raw["raw"]["instrumented_pass"]["files"] if e["uri"] == "EN2002c")
        except (KeyError, TypeError, StopIteration):
            pass
        entry = {"status": res["status"], "variant": blk["variant"], "label": blk["label"], "ref": cu.VARIANT_BY_ID[blk["variant"]]["ref"], "git": raw.get("git"),
                 "pyannote_audio_file": raw.get("pyannote_audio_file"), "pipeline_state": raw.get("pipeline_state"), "audio_h": hours, "n_passes": len(passes), "passes": passes,
                 "n_oom_passes": sum(1 for p in passes if p["oom"]), "any_oom": any(p["oom"] for p in passes),
                 "s_per_h_median": statistics.median(ok_sph) if ok_sph else None, "s_per_h_min_max": [min(ok_sph), max(ok_sph)] if ok_sph else None,
                 "torch_peak_vram_mb": max((p["torch_peak_mb"] or 0) for p in passes) if passes else None,
                 "torch_max_reserved_mb": max((p["torch_max_reserved_mb"] or 0) for p in passes) if passes else None,
                 "rttm_identical_across_passes": (len(md5s) == 1) if ok_sph and len(ok_sph) > 1 else None, "rttm_md5": next(iter(md5s)) if len(md5s) == 1 else sorted(md5s),
                 "n_speakers": next((p["n_speakers"] for p in passes if p["n_speakers"] is not None), None),
                 "file_path": ({"s_per_h": fpe["total_s"] / hours if hours else None, "diar_s": fpe["total_s"], "oom": fpe.get("oom"), "error": (fpe.get("error") or "")[:300] or None,
                                "torch_peak_mb": fpe.get("peak_vram_mb"), "identical_to_in_memory": fpe.get("identical_to_in_memory"),
                                "nvidia_smi_peak_delta_mb": ((res.get("gpu") or {}).get("file_path_pass") or {}).get("mem_peak_delta_mb")} if fpe else None),
                 "load_s": raw.get("load_s"), "warmup": raw.get("warmup"), **_gpu_bits(res), "wall_s": res.get("wall_s"), "log_tail": res.get("log_tail"),
                 "r1_tier": {"in_memory_s_per_h_median": r1v.get("total_s_per_h_median"), "ci95": r1v.get("total_s_per_h_ci95"),
                             "file_path_s_per_h": (r1v.get("file_path_pass") or {}).get("total_s_per_h"), "torch_peak_vram_mb": r1v.get("torch_peak_vram_mb"),
                             "torch_peak_vram_mb_50min_file": r1_peak_50min, "nvidia_smi_peak_delta_mb": r1v.get("nvidia_smi_peak_delta_mb")}}
        if entry["any_oom"]:
            A["flags"].append(f"{bid}: CUDA OOM on the {hours:.2f} h file in {entry['n_oom_passes']}/{len(passes)} in-memory pass(es) (torch peak before failure "
                              f"{fmt(entry['torch_peak_vram_mb'], 0)} MB, reserved {fmt(entry['torch_max_reserved_mb'], 0)} MB) - this is the result")
        if res["status"] == "oom_crash":
            A["flags"].append(f"{bid}: the worker process died after the OOM (rc {res.get('rc')}); passes recorded before the crash are reported")
        if not (res.get("gpu") or {}).get("all_measured_passes_quiet", True):
            A["flags"].append(f"{bid}: foreign python process on the GPU during a measured pass")
        A["longfile"][bid] = entry
    for bid, e in A["longfile"].items():
        if e.get("status") in ("ok", "oom", "oom_crash") and stock_md5 and e.get("rttm_md5"):
            e["rttm_identical_to_stock"] = (e["rttm_md5"] == stock_md5) if isinstance(e["rttm_md5"], str) else False
    A["longfile_manifest"] = {k: v for k, v in (man or {}).items() if k != "order"} | ({"order": [o["uri"] for o in man["order"]]} if man else {})

    # ---- block 4
    res = blocks.get("fork-fp16-trunk")
    if res:
        A["fp16"] = {"status": res.get("status"), "verdict": (res.get("raw") or {}).get("verdict"), "exposed": (res.get("raw") or {}).get("exposed"),
                     "constructor_hits": (res.get("raw") or {}).get("constructor_hits"), "attribute_hits": (res.get("raw") or {}).get("attribute_hits"),
                     "source_hits": {k: len(v) for k, v in ((res.get("raw") or {}).get("source_hits") or {}).items()},
                     "precision_tag": (res.get("raw") or {}).get("speaker_identification_precision_tag"), "git": (res.get("raw") or {}).get("git")}
        if res.get("status") == "present_not_run":
            A["flags"].append("fork-fp16-trunk: the fork DOES expose a precision option - not run here, lead decides")
    else:
        A["fp16"] = {"status": "not run"}

    # ---- not reported
    for bid, res in blocks.items():
        if res.get("status") == "contaminated":
            A["flags"].append(f"{bid}: every attempt had a foreign python process on the GPU -> NOT reported (raw data kept in results.json)")
        elif res.get("status") in ("failed", "deadline_gpu_never_quiet", "skipped_missing_source"):
            A["flags"].append(f"{bid}: {res['status']}")
    return A


# ============================================================================================ summary
def _ci(v: Optional[list[float]], nd: int = 2) -> str:
    return f"[{fmt(v[0], nd)}, {fmt(v[1], nd)}]" if v else "n/a"


def _mm(v: Optional[list[float]], nd: int = 2) -> str:
    return f"{fmt(v[0], nd)}-{fmt(v[1], nd)}" if v else "n/a"


def extract_reading(text: str) -> Optional[str]:
    """The hand-written ``## Reading`` section of an existing summary.md (kept verbatim when the summary is regenerated)."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.startswith("## Reading")), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")), len(lines))
    return "\n".join(lines[start:end]).rstrip()


def render_summary(results: dict[str, Any], reading: Optional[str] = None) -> str:
    A = results["analysis"]
    P = results["protocol"]
    env = results["environment"]
    files = results["files"]
    hours = sum(f["audio_s"] for f in files) / 3600.0
    drv = env.get("driver_version")
    L: list[str] = []
    L.append(f"# R4 last RTX 5090 timings - `{results['exp_id']}`")
    L.append("")
    L.append(f"Created {results['created']}, finished {results.get('finished', 'n/a')}. {P['version']}. **GPU {env.get('gpu_name')}, NVIDIA driver {drv}** "
             f"(C7 / R1 / R3 ran on {C7_DRIVER}{' - driver CHANGED' if A.get('driver_changed_since_c7') else ''}); torch "
             f"{((results['blocks'].get('sanity-diar-fork-fast') or {}).get('raw') or {}).get('torch_info', {}).get('torch', 'n/a')}; "
             f"pinned venv python {(env.get('pythons') or {}).get('pinned', {}).get('version')}, baselines {(env.get('pythons') or {}).get('baselines', {}).get('version')}; "
             f"fork {((env.get('git') or {}).get('pyannote_fork') or {}).get('commit')}; worktrees "
             + ", ".join(f"{k} {(v.get('head') or v.get('commit') or '')[:9]}".strip() for k, v in (env.get('worktrees') or {}).items()) + ".")
    tier_desc = ", ".join(f"{f['uri']} {f['audio_s']:.0f} s {f['language']}" for f in files)
    thr_used = sorted({v for v in (A.get("window_util_thresholds") or {}).values() if v is not None})
    thr_txt = " / ".join(f"{t:.0f}" for t in thr_used) if thr_used else f"{QUIET_WINDOW_UTIL:.0f}"
    L.append(f"Speed tier: {len(files)} files, {hours:.3f} h ({tier_desc}). Protocol per GPU block: 5-min quiet window (every 10 s sample <= {thr_txt} % utilisation; "
             f"the threshold used by each block is in the GPU-state table) + C7 gate (util <= {sp.GPU_QUIET_UTIL:.0f} %, no python compute process) "
             f"before launch, warm, pre-decoded in-memory, 1 warm-up ({P['warmup']['uri']} + first {P['warmup']['zh_s']:.0f} s of {P['warmup']['zh_uri']} for the ASR "
             f"blocks) then {P['passes']} measured passes ({P['long_passes']} for the long file), CUDA-synchronised where torch is involved (CTranslate2 calls are "
             f"synchronous); s/h = pooled seconds per audio hour per pass, median over passes; CI95 = bootstrap over files x passes ({P['bootstrap']['n']} resamples); "
             f"torch peak = max over files of torch.cuda.max_memory_allocated (CTranslate2 excluded); nvidia-smi peak = device memory.used sampled at 1 Hz during the "
             f"block minus the idle baseline sampled before launch (WDDM: no per-process figures). Outputs checked identical across passes.")
    if A.get("flags"):
        L.append("")
        L.append("**Flags:** " + "; ".join(A["flags"]))
    if reading:
        L.append("")
        L.append(reading)
        L.append("")
        L.append("Everything below this block is generated by `last_5090_timings.py` from `results.json`.")

    # ---- block 0
    L.append("")
    L.append(f"## {GROUP_TITLES[0]} - driver {drv} vs C7 ({C7_DRIVER})")
    L.append("")
    L.append("| block | this run s/h (median) | CI95 | min-max | stages s/h (ASR / diar / assign) | C7 s/h [CI95] | delta vs C7 | within 3 % | R3 / R1 s/h | torch peak MB (C7) | nvidia-smi over idle MB (C7) | identical across passes | identical to C7 outputs | file-path s/h (C7) | GPU quiet |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for bid, r in A["sanity"].items():
        if r.get("status") not in ("ok",):
            L.append(f"| {bid} | {r.get('status')} | | | | | | | | | | | | | |")
            continue
        st = r["stages_s_per_h_median"]
        stages = f"{fmt(st.get('asr_s'), 2)} / {fmt(st.get('diar_s'), 2)} / {fmt(st.get('assign_s'), 2)}" if "asr_s" in st else f"- / {fmt(st.get('diar_s'), 2)} / -"
        other = f"R3 {fmt((r.get('r3') or {}).get('total_s_per_h_median'), 2)}" if r.get("r3") else (f"R1 {fmt((r.get('r1') or {}).get('total_s_per_h_median'), 2)}" if r.get("r1") else "-")
        idc7 = r.get("identity_vs_c7") or {}
        fp = r.get("file_path") or {}
        L.append(f"| {bid} | **{fmt(r['total_s_per_h_median'], 2)}** | {_ci(r['total_s_per_h_ci95'])} | {_mm(r['total_s_per_h_min_max'])} | {stages} | "
                 f"{fmt(r['c7']['total_s_per_h_median'], 2)} {_ci(r['c7'].get('ci95'))} | {fmt(r['delta_vs_c7_pct'], 1)} % | {r['within_tolerance']} | {other} | "
                 f"{fmt(r['torch_peak_vram_mb'], 0)} ({fmt(r['c7'].get('torch_peak_vram_mb'), 0)}) | +{fmt(r['nvidia_smi_peak_delta_mb'], 0)} (+{fmt(r['c7'].get('nvidia_smi_peak_delta_mb'), 0)}) | "
                 f"{r['identical_across_passes']} | {idc7.get('identical_files')}/{idc7.get('compared')} | {fmt(fp.get('s_per_h'), 2) if fp else '-'} ({fmt(fp.get('c7_s_per_h'), 2) if fp else '-'}) | "
                 f"{r['all_measured_passes_quiet']} |")

    # ---- block 1
    L.append("")
    L.append(f"## {GROUP_TITLES[1]} (replaces the 'indicative' row of bench_asr.tex) - driver {drv}")
    L.append("")
    s = A.get("seqasr") or {}
    L.append("| ASR configuration | s/h (median) | CI95 | min-max over passes | passes | torch peak | nvidia-smi over idle MB (abs) | words total | words identical across passes | segments decoded with T > 0 per pass | GPU quiet | source |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    if s.get("status") == "ok":
        ctx = s["context"]
        L.append(f"| **faster-whisper 1.2.1 sequential WhisperModel.transcribe, large-v3 fp16, beam 5, word_timestamps** | **{fmt(s['total_s_per_h_median'], 2)}** | {_ci(s['total_s_per_h_ci95'])} | "
                 f"{_mm(s['total_s_per_h_min_max'])} | {s['n_passes']} | n/a (CTranslate2) | +{fmt(s['nvidia_smi_peak_delta_mb'], 0)} ({fmt(s['nvidia_smi_peak_mb'], 0)}) | {s['n_words_total']} | "
                 f"{s['identical_across_passes']} | {s['n_fallback_segments_per_pass']} | {s['all_measured_passes_quiet']} | this run |")
        L.append(f"| old indicative row (to be replaced) | {ctx['old_indicative_row']} | | | 1 run | | +5.7 GB | | | | | whisper_capacity_benchmark.json |")
        L.append(f"| C7 ours: faster-whisper batched (batch 16) full-coverage chunking, ASR stage of ours-wordassign | {fmt(ctx['c7_ours_batched_asr_s_per_h'], 2)} (incl. {fmt(ctx['c7_ours_chunking_s_per_h'], 1)} silero planning) | | | 5 | | +{fmt(ctx['c7_ours_nvidia_smi_peak_delta_mb'], 0)} (whole pipeline) | {ctx['c7_ours_n_words']} | True | - | True | C7 speed.json |")
        L.append(f"| C7 whisperX 3.8.6 batched ASR stage (pyannote-segmentation VAD) | {fmt(ctx['c7_whisperx_asr_s_per_h'], 2)} | | | 5 | | | | True | - | True | C7 speed.json |")
        L.append("")
        L.append(f"Words per file (pass 1): {json.dumps(s['n_words_per_file'])}. Options: `{json.dumps({k: v for k, v in (s.get('options') or {}).items() if k != 'defaults'})}` + faster-whisper 1.2.1 defaults "
                 f"(temperature fallback [0.0 ... 1.0], compression-ratio / log-prob / no-speech thresholds, condition_on_previous_text True, vad_filter False). "
                 f"CTranslate2 RNG re-seeded before every file (seed {P['ct2_seed']}) so the T > 0 fallback is reproducible; torch not imported in this worker (nvidia-smi delta = CTranslate2 only). "
                 f"Device memory after each pass: {[round(x) if x else None for x in s['device_used_mb_after_pass']]} MB.")
    else:
        L.append(f"| seqasr-faster-whisper | {s.get('status')} | | | | | | | | | | |")

    # ---- block 2
    L.append("")
    L.append(f"## {GROUP_TITLES[2]} (ours-segasr-whisper / diarizen-large-whisper = diarization + per-span ASR, sum of separate runs) - driver {drv}")
    L.append("")
    dz = A.get("diarizen") or {}
    L.append("| diarization block (this run) | s/h (median) | CI95 | min-max | C7 s/h [CI95] | delta | torch peak MB (C7) | nvidia-smi over idle MB (C7) | identical across passes | RTTM = C7 | GPU quiet |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    fk = A["sanity"].get("sanity-diar-fork-fast") or {}
    if fk.get("status") == "ok":
        idc7 = fk.get("identity_vs_c7") or {}
        L.append(f"| fork fast path (sanity-diar-fork-fast) | **{fmt(fk['total_s_per_h_median'], 2)}** | {_ci(fk['total_s_per_h_ci95'])} | {_mm(fk['total_s_per_h_min_max'])} | "
                 f"{fmt(fk['c7']['total_s_per_h_median'], 2)} {_ci(fk['c7'].get('ci95'))} | {fmt(fk['delta_vs_c7_pct'], 1)} % | {fmt(fk['torch_peak_vram_mb'], 0)} ({fmt(fk['c7'].get('torch_peak_vram_mb'), 0)}) | "
                 f"+{fmt(fk['nvidia_smi_peak_delta_mb'], 0)} (+{fmt(fk['c7'].get('nvidia_smi_peak_delta_mb'), 0)}) | {fk['identical_across_passes']} | {idc7.get('identical_files')}/{idc7.get('compared')} | {fk['all_measured_passes_quiet']} |")
    if dz.get("status") == "ok":
        idc7 = dz.get("identity_vs_c7") or {}
        L.append(f"| DiariZen v2 (diar-diarizen-v2, venv_baselines) | **{fmt(dz['total_s_per_h_median'], 2)}** | {_ci(dz['total_s_per_h_ci95'])} | {_mm(dz['total_s_per_h_min_max'])} | "
                 f"{fmt(dz['c7']['total_s_per_h_median'], 2)} {_ci(dz['c7'].get('ci95'))} | {fmt(dz['delta_vs_c7_pct'], 1)} % | {fmt(dz['torch_peak_vram_mb'], 0)} ({fmt(dz['c7'].get('torch_peak_vram_mb'), 0)}) | "
                 f"+{fmt(dz['nvidia_smi_peak_delta_mb'], 0)} (+{fmt(dz['c7'].get('nvidia_smi_peak_delta_mb'), 0)}) | {dz['identical_across_passes']} | {idc7.get('identical_files')}/{idc7.get('compared')} | {dz['all_measured_passes_quiet']} |")
    else:
        L.append(f"| DiariZen v2 | {dz.get('status')} | | | | | | | | | |")
    L.append("")
    L.append("| cascade | diar s/h [CI95] (this run) | per-span Whisper ASR s/h [CI95] | min-max ASR | **total s/h (median of pass sums)** | CI95 | alt. total with the C7 diar median | C7 Paraformer cascade total [CI95] (ASR) | nvidia-smi over idle MB (diar / ASR) | torch peak MB diar | spans (turns -> spans, merge-gap 1.0) | identical across passes (diar & ASR) | T > 0 segments per pass | GPU quiet |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for bid, r in A["segwhisper"].items():
        blk = BLOCK_BY_ID[bid]
        if r.get("status") != "ok":
            L.append(f"| {blk['cascade']} ({bid}) | {r.get('status')} | | | | | | | | | | | | |")
            continue
        c = r.get("cascade") or {}
        ast = r["asr"]
        ctx = r["context"]
        sp_info = r.get("spans") or {}
        n_turns = sum(v.get("n_rttm_turns", 0) for v in (sp_info.get("files") or {}).values())
        n_spans = sum(v.get("n_spans", 0) for v in (sp_info.get("files") or {}).values())
        if c.get("total_s_per_h_median") is not None:
            L.append(f"| **{blk['cascade']}** ({bid}) | {fmt(c['diar_total_s_per_h_median'], 2)} {_ci(c['diar_ci95'])} | {fmt(ast['total_s_per_h_median'], 2)} {_ci(ast['total_s_per_h_ci95'])} | "
                     f"{_mm(ast['total_s_per_h_min_max'])} | **{fmt(c['total_s_per_h_median'], 2)}** | {_ci(c['total_s_per_h_ci95'])} | {fmt(c.get('alt_total_with_c7_diar_s_per_h'), 2)} "
                     f"(C7 diar {fmt(ctx.get('c7_diar_s_per_h'), 2)}) | {fmt(ctx.get('c7_paraformer_total_s_per_h'), 2)} {_ci(ctx.get('c7_paraformer_ci95'))} ({fmt(ctx.get('c7_paraformer_asr_s_per_h'), 2)}) | "
                     f"+{fmt(c['nvidia_smi_peak_delta_mb_diar'], 0)} / +{fmt(c['nvidia_smi_peak_delta_mb_asr'], 0)} | {fmt(c['torch_peak_vram_mb_diar'], 0)} | {n_turns} -> {n_spans} | "
                     f"{c['identical_across_passes']} | {r['n_fallback_segments_per_pass']} | {r['all_measured_passes_quiet']} |")
        else:
            L.append(f"| {blk['cascade']} ({bid}) | {c.get('status')} | {fmt(ast['total_s_per_h_median'], 2)} {_ci(ast['total_s_per_h_ci95'])} | {_mm(ast['total_s_per_h_min_max'])} | | | | "
                     f"{fmt(ctx.get('c7_paraformer_total_s_per_h'), 2)} | / +{fmt(r['nvidia_smi_peak_delta_mb'], 0)} | | {n_turns} -> {n_spans} | {r['identical_across_passes']} | {r['n_fallback_segments_per_pass']} | {r['all_measured_passes_quiet']} |")
    L.append("")
    L.append("Per-span Whisper = `wpf.baselines.whisper_segments_runner` semantics (large-v3 fp16, sequential `WhisperModel.transcribe` per merged span, beam 5, vad_filter False, "
             "condition_on_previous_text False, word_timestamps False, spans < 0.3 s empty, > 30 s split), language per file (en; zh for VC Coach); spans from the RTTMs produced in "
             "this folder (`rttm/`), merge-gap 1.0 s as D1. Total = diarization pass k + ASR pass k ('sum of separate runs', as the C7 Paraformer cascades). The alt. total uses the C7 "
             "DiariZen / fork diarization median instead of this run's.")
    for bid, r in A["segwhisper"].items():
        if r.get("status") == "ok":
            L.append(f"- {bid} per file (pass 1): " + "; ".join(f"{u}: {v['n_spans']} spans / {v['n_chunks']} chunks / {v['n_short_skipped']} < 0.3 s / {fmt(v['speech_s'], 0)} s speech / {v['n_nonempty']} non-empty"
                                                           for u, v in r["per_file_counts"].items()))

    # ---- block 3
    L.append("")
    man = A.get("longfile_manifest") or {}
    L.append(f"## {GROUP_TITLES[3]}: `{man.get('wav', 'n/a')}` {fmt(man.get('duration_h'), 3)} h, sha256 `{(man.get('sha256') or 'n/a')[:16]}...`, order {man.get('order')} - driver {drv}")
    L.append("")
    L.append(f"Diarization only, in-memory, 1 warm-up ({P['warmup']['longfile']}) + {P['long_passes']} measured passes + one file-path pass; one file, so the CI is replaced by the per-pass values. "
             "A CUDA OOM is caught and recorded as the result (batch sizes unchanged). R1 columns = the 7-file speed tier (2.95 h) of `20261021-0033_p10_upstream_pr_comparison` and its "
             "torch peak on the longest tier file (EN2002c, 49.5 min).")
    L.append("")
    L.append("| variant | status | passes s/h (OOM marked) | **median s/h** | R1 tier s/h in-memory | torch peak MB | torch max reserved MB | R1 torch peak MB (tier / 50-min file) | nvidia-smi peak over idle MB (abs) | R1 nvidia-smi over idle | OOM | speakers | RTTM identical across passes / = stock | file-path s/h (OOM?) | R1 file-path s/h | GPU quiet |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for bid, r in A["longfile"].items():
        if r.get("status") not in ("ok", "oom", "oom_crash"):
            L.append(f"| {r.get('variant')} | {r.get('status')} | | | | | | | | | | | | | | |")
            continue
        pl = ", ".join((f"OOM after {fmt(p['diar_s'], 0)} s" if p["oom"] else fmt(p["s_per_h"], 2)) for p in r["passes"])
        r1t = r.get("r1_tier") or {}
        fp = r.get("file_path") or {}
        fps = ("OOM" if fp.get("oom") else fmt(fp.get("s_per_h"), 2)) if fp else "n/a"
        L.append(f"| **{r['variant']}** | {r['status']} | {pl} | **{fmt(r['s_per_h_median'], 2)}** | {fmt(r1t.get('in_memory_s_per_h_median'), 2)} | {fmt(r['torch_peak_vram_mb'], 0)} | "
                 f"{fmt(r['torch_max_reserved_mb'], 0)} | {fmt(r1t.get('torch_peak_vram_mb'), 0)} / {fmt(r1t.get('torch_peak_vram_mb_50min_file'), 0)} | +{fmt(r['nvidia_smi_peak_delta_mb'], 0)} ({fmt(r['nvidia_smi_peak_mb'], 0)}) | "
                 f"+{fmt(r1t.get('nvidia_smi_peak_delta_mb'), 0)} | {'YES (' + str(r['n_oom_passes']) + '/' + str(r['n_passes']) + ')' if r['any_oom'] else 'no'} | {r.get('n_speakers')} | "
                 f"{r.get('rttm_identical_across_passes')} / {r.get('rttm_identical_to_stock', 'n/a')} | {fps} | {fmt(r1t.get('file_path_s_per_h'), 2)} | {r['all_measured_passes_quiet']} |")
    for bid, r in A["longfile"].items():
        if r.get("any_oom"):
            errs = {p["error_type"]: p["error"] for p in r["passes"] if p["oom"]}
            L.append(f"- {r['variant']} OOM detail: " + "; ".join(f"{k}: {v}" for k, v in errs.items()))
        if r.get("status") in ("ok", "oom", "oom_crash") and r.get("pipeline_state"):
            L.append(f"- {r['variant']}: pyannote.audio from `{r.get('pyannote_audio_file')}` ({(r.get('git') or {}).get('head') or (r.get('git') or {}).get('commit')}); pipeline state {json.dumps(r['pipeline_state'])}; "
                     f"per pass torch peak / reserved / nvidia-smi delta MB: " + ", ".join(f"{fmt(p['torch_peak_mb'], 0)} / {fmt(p['torch_max_reserved_mb'], 0)} / +{fmt(p['nvidia_smi_peak_delta_mb'], 0)}" for p in r["passes"]))

    # ---- block 4
    L.append("")
    L.append(f"## {GROUP_TITLES[4]}")
    L.append("")
    f16 = A.get("fp16") or {}
    L.append(f"Status **{f16.get('status')}**: {f16.get('verdict') or 'n/a'}")
    if f16.get("status") in ("skipped_absent", "present_not_run"):
        L.append(f"Evidence: constructor parameter hits {f16.get('constructor_hits')}, attribute hits {f16.get('attribute_hits')}, autocast/float16 source hits "
                 f"{f16.get('source_hits')}, speaker_identification precision tag {f16.get('precision_tag')}; fork {(f16.get('git') or {}).get('head') or (f16.get('git') or {}).get('commit')}.")

    # ---- per-file
    L.append("")
    L.append("## Per-file medians for the tier blocks (seconds per file, median over passes; s/h in brackets)")
    L.append("")
    rows: list[tuple[str, dict[str, Any]]] = []
    for bid, r in A["sanity"].items():
        if r.get("status") == "ok":
            rows.append((bid, r["per_file"]))
    if (A.get("seqasr") or {}).get("status") == "ok":
        rows.append(("seqasr-faster-whisper", A["seqasr"]["per_file"]))
    if (A.get("diarizen") or {}).get("status") == "ok":
        rows.append(("diar-diarizen-v2", A["diarizen"]["per_file"]))
    for bid, r in A["segwhisper"].items():
        if r.get("status") == "ok":
            rows.append((bid + " (ASR)", r["asr"]["per_file"]))
            if (r.get("cascade") or {}).get("per_file"):
                rows.append((BLOCK_BY_ID[bid]["cascade"], r["cascade"]["per_file"]))
    L.append("| file (audio s) | " + " | ".join(b for b, _ in rows) + " |")
    L.append("|---|" + "---|" * len(rows))
    for f in files:
        cells = []
        for _, pf in rows:
            e = pf.get(f["uri"])
            cells.append(f"{fmt(e['median_s'], 2)} [{fmt(e['s_per_h'], 1)}]" if e else "n/a")
        L.append(f"| {f['uri']} ({f['audio_s']:.0f}) | " + " | ".join(cells) + " |")

    # ---- GPU state
    L.append("")
    L.append("## GPU state per block")
    L.append("")
    L.append("| block | status | quiet-window util threshold % | quiet windows waited (retries) | gate quiet before | idle mem MB | peak mem MB during block | util max % | foreign python pids during measured passes | wall s | attempts |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for bid, res in results["blocks"].items():
        g = res.get("gpu") or {}
        b = g.get("block") or {}
        foreign = sorted({p for pp in g.get("per_pass", []) for p in pp.get("foreign_python_pids", [])})
        qw = res.get("quiet_windows") or []
        thr_cell = "-" if res.get("kind") in ("build", "fp16check") else fmt(res.get("window_util_threshold", QUIET_WINDOW_UTIL), 0)
        L.append(f"| {bid} | {res.get('status')} | {thr_cell} | {len(qw)} ({sum(w.get('n_retries', 0) - 1 for w in qw if w.get('n_retries'))}) | {res.get('gpu_quiet_before', '-')} | {fmt(g.get('idle_mem_mb'), 0)} | "
                 f"{fmt(b.get('mem_peak_mb'), 0)} | {fmt(b.get('util_max'), 0)} | {foreign or 'none'} | {fmt(res.get('wall_s'), 0)} | {res.get('attempt', '-')} |")
    L.append("")
    L.append("Raw per-pass timings, GPU samples, environment (GPU name, NVIDIA driver, torch, pip freeze hashes), md5s and commands: `results.json` + `raw/`; worker logs: `logs/`; "
             "RTTMs: `rttm/<block>/`; spans: `work/spans/`; ASR outputs of pass 1: `out/<block>/`; long-file manifest: `longfile.json` + the `.json` next to the wav.")
    return "\n".join(L) + "\n"


# ============================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="last_5090_timings.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="driver: run every block (or --only) into --exp-dir (created or resumed)")
    r.add_argument("--exp-dir", required=True, help="experiment folder, e.g. pyannote_work/experiments/<stamp>_p10_last_5090_timings (resumed if it exists)")
    r.add_argument("--passes", type=int, default=DEFAULT_PASSES, help=f"measured passes per tier block (>= 3; default {DEFAULT_PASSES})")
    r.add_argument("--long-passes", type=int, default=DEFAULT_LONG_PASSES, help=f"measured passes on the long file (default {DEFAULT_LONG_PASSES})")
    r.add_argument("--only", default=None, help="comma-separated block ids")
    r.add_argument("--subset", default=None, help="comma-separated uris (smoke tests only; not the protocol)")
    r.add_argument("--data-root", default=None)
    r.add_argument("--longfile-dir", default=None, help=f"where the long wav is built (default {DEFAULT_LONGFILE_DIR})")
    r.add_argument("--exclude-corpus", default=None, help="comma-separated tier corpora to drop, e.g. 'private' (public-only tier; recorded in results.json)")
    r.add_argument("--no-quiet-gate", action="store_true", help="smoke only: skip the quiet window AND the C7 gate")
    r.add_argument("--no-window", action="store_true", help="skip the 5-min quiet window (keep the C7 gate)")
    r.add_argument("--window-util", type=float, default=QUIET_WINDOW_UTIL,
                   help=f"utilisation threshold of the 5-min quiet window in %% (default {QUIET_WINDOW_UTIL:.0f}; never above the C7 gate "
                        f"{sp.GPU_QUIET_UTIL:.0f}; recorded per block). Lead decision 2026-10-27: 5 for the blocks after the first three")
    r.add_argument("--no-file-path", action="store_true", help="long file: skip the file-path pass")
    r.add_argument("--allow-few-passes", action="store_true", help="allow --passes < 3 (smoke tests)")
    r.add_argument("--redo", action="store_true", help="re-run the selected blocks even if they are done")
    r.set_defaults(func="run")
    w = sub.add_parser("worker", help=argparse.SUPPRESS)
    w.add_argument("--kind", required=True, choices=sorted(WORKERS))
    w.add_argument("--block", required=True)
    w.add_argument("--files", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    w.add_argument("--warmup-uri", default=sp.WARMUP_URI)
    w.add_argument("--warmup-zh-uri", default=sp.WARMUP_ZH_URI)
    w.add_argument("--warmup-zh-s", type=float, default=sp.WARMUP_ZH_S)
    w.add_argument("--seed", type=int, default=CT2_SEED)
    w.add_argument("--spans", default=None)
    w.add_argument("--out-dir", default=None)
    w.add_argument("--variant-json", default=None)
    w.add_argument("--warmup-files", default=None)
    w.add_argument("--rttm-out", default=None)
    w.add_argument("--no-file-path", action="store_true")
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
