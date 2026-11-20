"""Equal-footing CUDA comparison of the fork's fast embedding path with upstream PRs #1996 and #2048 (task R1).

Driver (pinned venv; run from ``Sound_Process/``)::

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/compare_upstream_prs.py run \\
        [--passes 5] [--only VARIANT,...] [--subset URI,...] [--out-root DIR] [--stamp S] [--resume DIR] [--redo]

It writes ``<out-root>/<YYYYMMDD-HHMM>_p10_upstream_pr_comparison/`` with ``results.json`` (every raw timing, stage
split, path counters, GPU snapshots and 1 Hz samples, environment, patch sha256s and adaptation notes, RTTM identity
and DER analysis), ``summary.md``, ``raw/<variant>.json``, ``logs/<variant>.log``, ``rttm/<variant>/{tier,smoke}/``,
``variants/<variant>.json`` and ``env/``.

Variants (one process each; ``<src>`` is put FIRST on PYTHONPATH and ``pyannote.audio.__file__`` is asserted to live
under it before anything runs):

* ``stock-4.0.7``      ``pyannote_work/wt/base407`` = detached checkout of ``work/base-4.0.7``, shipped config.yaml
* ``pr2048``           ``pyannote_work/wt/pr2048``  = 4.0.7 + PR #2048 "one model call per chunk" (stacked masks +
                       capability probe; engages automatically), shipped config
* ``pr1996-fp32``      ``pyannote_work/wt/pr1996``  = 4.0.7 + PR #1996 "perf(pipeline): optimize embedding extraction"
                       (fast path for in-memory input + inactive-pair skipping), shipped config
* ``pr1996-fp16``      same with ``pipeline.embedding_precision = torch.float16`` (autocast around ``forward_frames``;
                       changes numerics -> reported separately)
* ``fork-fast-seg128`` ``pyannote_work/upstream/pyannote-audio`` (``work/main``) with ``fast_embeddings=True,
                       segmentation_batch_size=128`` (= C7 ``diar-fork-fast`` = release default)
* ``fork-fast-seg32``  same with the shipped segmentation batch 32 (isolates lever E so the embedding stage is
                       like for like with the PRs)

Protocol = C7 (``speed_protocol.py``; REPORT_FULL section 4.5), per variant: load once, warm-up on the shortest tier
file (``hycgx``), ``--passes`` (default 5) hook-free measured passes over the whole speed tier (7 files / 2.95 h of
``data/{ami,voxconverse,private}/lists/speed.lst``) on PRE-DECODED IN-MEMORY input (``wpf.audio.load_audio`` ->
``{"waveform", "sample_rate", "uri"}``; ``pipeline(dict(file))``, CUDA-synchronised before/after every file);
pooled s per audio hour per pass, median over passes, bootstrap CI95 over files x passes (files resampled with
replacement, one random pass per drawn file, 9999 resamples), torch ``max_memory_allocated`` (per file, max over the
block), nvidia-smi device ``memory.used`` peak sampled at 1 Hz minus the idle baseline sampled before launch, and
outputs (RTTM md5, exclusive RTTM md5, speaker/turn counts) checked identical across passes. Then, still in the same
process: (a) one INSTRUMENTED in-memory pass over the tier - a CUDA-synchronising hook records the stage boundaries
the pipelines themselves emit (segmentation = start -> ``hook("segmentation", artifact)``; counting = -> first
``speaker_counting``; embeddings = -> ``hook("embeddings", artifact)``, i.e. the whole ``get_embeddings`` including
PR #1996's trunk loop and PR #2048's per-chunk crops; clustering+reconstruction = -> first ``discrete_diarization``;
tail = -> end), and instance-level counters on the embedding model (``model.forward`` with the mask rank,
``model.forward_frames``, ``resnet.forward_frames``, ``resnet.forward_embedding``, ``Audio.crop``) prove which path
ran; (b) one instrumented FILE-PATH pass (undecoded input: stock and #2048 re-decode per chunk, #1996's fast path is
in-memory only, the fork decodes once = lever A); (c) one instrumented in-memory pass over the 5 smoke_v2 files
(``data/*/lists/smoke.lst``; RTTM identity / DER only). GPU hygiene as in C7: utilisation <= 5 % and no python
compute process before every variant (wait 60 s, max 15 min), 1 Hz sampling, a measured pass during which a foreign
python process held the GPU -> the variant is re-run once.

RTTMs of every variant are compared with stock (byte identity per file; differing segments = symmetric difference of
RTTM lines; DER collar 0 / overlap scored against the harness references where they exist - AMI, VoxConverse,
AliMeeting - using the harness ``pyeval.score.Scorer``; and DER against the stock RTTM taken as reference on every
file, VC Coach included, as a pure divergence measure).

Workers are started by the driver as ``python compare_upstream_prs.py worker --variant variants/<id>.json ...``.
Helpers (tier resolution, GPU gate / sampler, bootstrap CI, block statistics, pass runner, identity check) are
imported from ``speed_protocol.py``; the diarization worker below is a copy of its ``worker_diar`` extended with the
instrumentation (provenance: speed_protocol.py, C7, 2026-10-01).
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
from pathlib import Path
from typing import Any, Callable, Optional

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
import speed_protocol as sp  # noqa: E402  (C7 helpers; also puts the release repo root on sys.path for ``wpf``)

SOUND_PROCESS = sp.SOUND_PROCESS
WORK = SOUND_PROCESS / "pyannote_work"
VENV_PY = sp.venv_python(WORK / "venv", "WPF_PYTHON_PINNED")   # Scripts/python.exe on Windows, bin/python on Linux
FFMPEG_DLL = WORK / "ffmpeg71" / "bin"
MODEL_CFG = WORK / "models" / "speaker-diarization-community-1" / "config.yaml"
UPSTREAM = WORK / "upstream" / "pyannote-audio"
WT = WORK / "wt"
EVAL_DIR = WORK / "eval"
PATCHES = {"pr1996": {"saved": WORK / "research" / "pr1996.diff", "redownload": WORK / "research" / "_p10_prs" / "pr1996_new.diff",
                      "url": "https://github.com/pyannote/pyannote-audio/pull/1996.diff", "title": "perf(pipeline): optimize embedding extraction",
                      "author": "leochiodi", "target": "main"},
           "pr2048": {"saved": WORK / "research" / "pr2048.diff", "redownload": WORK / "research" / "_p10_prs" / "pr2048_new.diff",
                      "url": "https://github.com/pyannote/pyannote-audio/pull/2048.diff", "title": "one model call per chunk",
                      "author": "YUNGC0DE", "target": "develop"}}
ADAPTATION_NOTES = {
    "pr1996": "git apply --3way onto work/base-4.0.7 (b749285): 1 file (pipelines/speaker_diarization.py), every hunk applied cleanly; "
              "the patch preimage blob e197d0312 IS the 4.0.7 blob, so nothing was adapted and no helper had to be ported "
              "(4.0.7's WeSpeaker model already has forward_frames / forward_embedding). Committed as cmp/pr1996.",
    "pr2048": "git apply --3way onto work/base-4.0.7 (b749285): 4 files (core/inference.py, pipelines/speaker_diarization.py, "
              "pipelines/speaker_verification.py, new tests/test_speaker_embedding_masks.py), every hunk applied cleanly; preimage blobs "
              "8d8775a4a / e197d0312 / 8c0edd878 ARE the 4.0.7 blobs, nothing adapted, nothing ported. Committed as cmp/pr2048.",
}
PROTOCOL_VERSION = "R1 upstream-PR comparison v1 (2026-10-20) on top of " + sp.PROTOCOL_VERSION
WARMUP_URI = sp.WARMUP_URI
SR = sp.SR

#: smoke_v2 lists (RTTM identity / DER only): (corpus, subset, list, wav dir candidates)
SMOKE = (
    ("alimeeting", "eval", "alimeeting/lists/smoke.lst", ("alimeeting/wav/eval",)),
    ("ami", "dev", "ami/lists/smoke.lst", ("ami/wav/dev",)),
    ("private", "test", "private/lists/smoke.lst", ("private/wav/test", "private/wav")),
    ("voxconverse", "dev", "voxconverse/lists/smoke.lst", ("voxconverse/wav/dev",)),
)

VARIANTS: list[dict[str, Any]] = [
    {"id": "stock-4.0.7", "src": WT / "base407" / "src", "repo": WT / "base407", "ref": "work/base-4.0.7 (detached worktree)",
     "kwargs": {}, "embedding_precision": None, "patch": None,
     "label": "stock pyannote.audio 4.0.7 (work/base-4.0.7), shipped config.yaml",
     "expect": "one forward per (chunk, speaker) pair in batches of 32 pairs, Audio.crop per chunk; should reproduce C7 23.55 s/h"},
    {"id": "pr2048", "src": WT / "pr2048" / "src", "repo": WT / "pr2048", "ref": "cmp/pr2048 = work/base-4.0.7 + PR #2048",
     "kwargs": {}, "embedding_precision": None, "patch": "pr2048",
     "label": "PR #2048 (YUNGC0DE, 'one model call per chunk': stacked (batch, speakers, frames) masks + capability probe)",
     "expect": "fast path engages automatically via supports_multi_speaker_masks: one forward per chunk with 3-D masks, "
               "embedding_batch_size // 3 = 10 chunks per batch, still Audio.crop per chunk, no inactive-chunk skip"},
    {"id": "pr1996-fp32", "src": WT / "pr1996" / "src", "repo": WT / "pr1996", "ref": "cmp/pr1996 = work/base-4.0.7 + PR #1996",
     "kwargs": {}, "embedding_precision": None, "patch": "pr1996",
     "label": "PR #1996 (leochiodi, 'perf(pipeline): optimize embedding extraction'), fp32",
     "expect": "fast path engages for in-memory input (waveform in file + split API): all chunks pre-sliced into one "
               "(num_chunks, 1, 160000) CPU tensor, forward_frames per 32 chunks, forward_embedding per 32 active (chunk, speaker) "
               "pairs, inactive pairs skipped (left NaN); file-path input falls back to the legacy per-pair path"},
    {"id": "pr1996-fp16", "src": WT / "pr1996" / "src", "repo": WT / "pr1996", "ref": "cmp/pr1996 = work/base-4.0.7 + PR #1996",
     "kwargs": {}, "embedding_precision": "float16", "patch": "pr1996",
     "label": "PR #1996 with embedding_precision=torch.float16 (autocast around forward_frames, i.e. including compute_fbank)",
     "expect": "numerics change (reported separately); PLAN 4.2 predicts NaN fbank under fp16 autocast on this box"},
    {"id": "fork-fast-seg128", "src": UPSTREAM / "src", "repo": UPSTREAM, "ref": "work/main",
     "kwargs": {"fast_embeddings": True, "segmentation_batch_size": 128}, "embedding_precision": None, "patch": None,
     "label": "fork work/main, fast_embeddings=True, segmentation_batch_size=128 (= C7 diar-fork-fast = release default)",
     "expect": "levers A-E: decode once, zero-copy unfold view, one trunk forward per ACTIVE chunk (32 chunks per batch), "
               "GPU-resident masks + single D2H, seg batch 128; should reproduce C7 9.13 s/h"},
    {"id": "fork-fast-seg32", "src": UPSTREAM / "src", "repo": UPSTREAM, "ref": "work/main",
     "kwargs": {"fast_embeddings": True}, "embedding_precision": None, "patch": None,
     "label": "fork work/main, fast_embeddings=True, shipped segmentation batch 32 (isolates lever E)",
     "expect": "same embedding stage as fork-fast-seg128 with the stock segmentation batch -> like-for-like embedding comparison with the PRs"},
]
VARIANT_BY_ID = {v["id"]: v for v in VARIANTS}
STOCK_ID = "stock-4.0.7"
STAGES = ("seg_s", "count_s", "emb_s", "clu_s", "tail_s")
STAGE_LABELS = {"seg_s": "segmentation (start -> segmentation artifact; incl. decode for file-path input on the fork)",
                "count_s": "binarize + speaker counting (-> speaker_counting artifact)",
                "emb_s": "get_embeddings (-> embeddings artifact; whole stage incl. crops / pre-slicing / trunk / pooling)",
                "clu_s": "clustering + reconstruction (-> first discrete_diarization call)",
                "tail_s": "to_annotation + exclusive diarization + output (-> end)"}

now_iso, md5_text, sha256_file, write_json, read_json, fmt = sp.now_iso, sp.md5_text, sp.sha256_file, sp.write_json, sp.read_json, sp.fmt


# ============================================================================================ small helpers
def jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj).replace("\\", "/")
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


def resolve_files(data_root: Path, spec: tuple, subset: Optional[set[str]] = None,
                  exclude: Optional[set[str]] = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``speed_protocol.resolve_tier`` generalised to any (corpus, subset, list, wav dirs) spec (copy, C7 provenance);
    corpora in ``exclude`` are skipped entirely."""
    files: list[dict[str, Any]] = []
    lists: list[dict[str, Any]] = []
    for corpus, sub, lst_rel, wav_dirs in spec:
        if exclude and corpus in exclude:
            continue
        lst = data_root / lst_rel
        if not lst.is_file():
            raise FileNotFoundError(f"list not found: {lst}")
        uris = [ln.split("#", 1)[0].strip() for ln in lst.read_text(encoding="utf-8").splitlines()]
        uris = [u.split()[0] for u in uris if u]
        lists.append({"corpus": corpus, "subset": sub, "path": str(lst).replace("\\", "/"), "sha256": sha256_file(lst), "uris": uris})
        for uri in uris:
            if subset and uri not in subset:
                continue
            wav = next((data_root / d / f"{uri}.wav" for d in wav_dirs if (data_root / d / f"{uri}.wav").is_file()), None)
            if wav is None:
                raise FileNotFoundError(f"wav for {corpus}/{uri} not found under {[str(data_root / d) for d in wav_dirs]}")
            info = sp.wav_info(wav)
            if info["sample_rate"] != SR or info["channels"] != 1 or info["sample_width"] != 2:
                raise ValueError(f"{wav}: expected 16 kHz mono PCM16, got {info}")
            files.append({"uri": uri, "corpus": corpus, "subset": sub, "wav": str(wav.resolve()).replace("\\", "/"),
                          "language": sp.LANGUAGES.get(uri, sp.DEFAULT_LANGUAGE), "audio_s": info["duration_s"]})
    return files, lists


def git_info(repo: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"path": str(repo).replace("\\", "/")}
    for key, args in (("head", ["rev-parse", "HEAD"]), ("branch", ["rev-parse", "--abbrev-ref", "HEAD"]),
                      ("subject", ["log", "-1", "--format=%s"]), ("dirty", ["status", "--porcelain", "--untracked-files=no"])):
        try:
            r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, timeout=20)
            out[key] = r.stdout.strip() if r.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            out[key] = None
    out["dirty"] = bool(out.get("dirty"))
    return out


def gpu_window(samples: list[dict[str, Any]], t0: float, t1: float, idle_mem_mb: Optional[float], own: set[int]) -> dict[str, Any]:
    """Same window statistics as ``speed_protocol.analyze_gpu`` (copy) for an arbitrary [t0, t1]."""
    inside = [s for s in samples if t0 - 1.5 <= s["t"] <= t1 + 1.5]
    mems = [s["mem_mb"] for s in inside if s.get("mem_mb") is not None]
    utils = [s["util"] for s in inside if s.get("util") is not None]
    pids: set[int] = set()
    for s in inside:
        pids |= set(s.get("python_pids") or [])
    peak = max(mems) if mems else None
    return {"n_samples": len(inside), "mem_peak_mb": peak,
            "mem_peak_delta_mb": (peak - idle_mem_mb) if (peak is not None and idle_mem_mb is not None) else None,
            "util_mean": round(sum(utils) / len(utils), 1) if utils else None, "util_max": max(utils) if utils else None,
            "foreign_python_pids": sorted(pids - own), "quiet": not (pids - own)}


# ============================================================================================ worker instrumentation
class SyncHook:
    """CUDA-synchronising pipeline hook: timestamps of every step name the pipeline emits.

    ``stages(t0, t1)`` derives the uniform split described in the module docstring from the artifact calls every
    variant emits (``segmentation``, ``speaker_counting``, ``embeddings``, ``discrete_diarization``). TimingHook-style
    start/end (first ``completed=0`` -> first ``completed >= total``) and the fork's extra steps are kept alongside.
    """

    def __init__(self, torch: Any):
        self.torch = torch
        self.first: dict[str, float] = {}
        self.last: dict[str, float] = {}
        self.start: dict[str, float] = {}
        self.end: dict[str, float] = {}
        self.totals: dict[str, Optional[int]] = {}
        self.calls = 0
        self.embeddings_info: Optional[dict[str, Any]] = None
        self.embeddings_array: Any = None

    def __call__(self, step_name: str, step_artifact: Any = None, file: Any = None, total: Optional[int] = None,
                 completed: Optional[int] = None, **kwargs: Any) -> None:
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        now = time.perf_counter()
        self.calls += 1
        self.first.setdefault(step_name, now)
        self.last[step_name] = now
        if completed is None:
            if step_name == "embeddings" and step_artifact is not None and hasattr(step_artifact, "shape"):
                try:
                    import numpy as np

                    arr = np.asarray(step_artifact)
                    self.embeddings_array = arr
                    nan_rows = np.isnan(arr).any(axis=-1)
                    self.embeddings_info = {"shape": list(arr.shape), "n_nan_rows": int(nan_rows.sum()),
                                            "n_nan_chunks_all_speakers": int(nan_rows.all(axis=-1).sum()) if arr.ndim == 3 else None}
                except Exception as exc:  # noqa: BLE001
                    self.embeddings_info = {"error": repr(exc)[:200]}
            return
        if completed == 0 and step_name not in self.start:
            self.start[step_name] = now
            self.totals[step_name] = total
        if total is not None and completed >= total:
            self.end.setdefault(step_name, now)

    def stages(self, t0: float, t1: float) -> dict[str, Any]:
        seg_end = self.last.get("segmentation")
        count_t = self.first.get("speaker_counting")
        emb_end = self.last.get("embeddings")
        dd_t = self.first.get("discrete_diarization")
        out: dict[str, Any] = {"seg_s": None, "count_s": None, "emb_s": None, "clu_s": None, "tail_s": None}
        if seg_end is not None:
            out["seg_s"] = seg_end - t0
        if seg_end is not None and count_t is not None:
            out["count_s"] = count_t - seg_end
        if count_t is not None and emb_end is not None:
            out["emb_s"] = emb_end - count_t
        if emb_end is not None and dd_t is not None:
            out["clu_s"] = dd_t - emb_end
        if dd_t is not None:
            out["tail_s"] = t1 - dd_t
        out["hooked"] = {k: self.end[k] - self.start[k] for k in self.start if k in self.end}
        out["hook_totals"] = dict(self.totals)
        out["hook_calls"] = self.calls
        out["step_names"] = list(self.first)
        out["embeddings_artifact"] = self.embeddings_info
        return out


def compare_embeddings(a: Any, b: Any) -> dict[str, Any]:
    """Row-wise comparison of two (chunks, speakers, dim) embedding arrays (variant ``a`` vs stock ``b``)."""
    import numpy as np

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return {"shape_a": list(a.shape), "shape_b": list(b.shape), "error": "shape mismatch"}
    fa, fb = np.isfinite(a).all(axis=-1), np.isfinite(b).all(axis=-1)
    both = fa & fb
    out: dict[str, Any] = {"shape": list(a.shape), "n_rows": int(fa.size), "n_rows_compared": int(both.sum()),
                           "n_rows_nan_variant_only": int((~fa & fb).sum()), "n_rows_nan_stock_only": int((fa & ~fb).sum()),
                           "n_rows_nan_both": int((~fa & ~fb).sum())}
    if both.any():
        x, y = a[both], b[both]
        diff = np.abs(x - y)
        cos = (x * y).sum(-1) / np.maximum(np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1), 1e-30)
        out.update({"max_abs_diff": float(diff.max()), "median_row_max_abs_diff": float(np.median(diff.max(axis=-1))),
                    "max_one_minus_cos": float((1.0 - cos).max()), "median_one_minus_cos": float(np.median(1.0 - cos)),
                    "n_rows_identical": int((diff.max(axis=-1) == 0).sum()), "allclose_1e-5": bool(np.allclose(x, y, rtol=0, atol=1e-5))})
    return out


def autocast_diagnosis(pipe: Any, waveform: Any, torch: Any, dtype: Any) -> dict[str, Any]:
    """Where fp16 autocast breaks: fbank under autocast (PR #1996 boundary) vs ResNet trunk under autocast on an fp32 fbank."""
    model = pipe._embedding.model_
    w = waveform[:, :160000].to(pipe._embedding.device)[None]
    out: dict[str, Any] = {"dtype": str(dtype), "input_samples": int(w.shape[-1])}
    try:
        with torch.inference_mode():
            fb32 = model.compute_fbank(w)
            fr32 = model.resnet.forward_frames(fb32)
            with torch.autocast(device_type="cuda", dtype=dtype):
                fb_ac = model.compute_fbank(w)
                fr_ac_from32 = model.resnet.forward_frames(fb32)
                full_ac = model.forward_frames(w)
        cos = torch.nn.functional.cosine_similarity(fr_ac_from32.float().flatten(), fr32.flatten(), dim=0)
        out.update({"fbank_fp32_finite_fraction": float(torch.isfinite(fb32).float().mean()),
                    "fbank_under_autocast": {"dtype": str(fb_ac.dtype), "finite_fraction": float(torch.isfinite(fb_ac).float().mean())},
                    "model_forward_frames_under_autocast (PR #1996 boundary, includes compute_fbank)": {
                        "dtype": str(full_ac.dtype), "finite_fraction": float(torch.isfinite(full_ac).float().mean())},
                    "resnet_forward_frames_under_autocast_on_fp32_fbank (fork boundary)": {
                        "dtype": str(fr_ac_from32.dtype), "finite_fraction": float(torch.isfinite(fr_ac_from32).float().mean()),
                        "max_abs_diff_vs_fp32_frames": float((fr_ac_from32.float() - fr32).abs().max()), "one_minus_cos_vs_fp32_frames": float(1.0 - cos)}})
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)[:300]
    return out


class Counters:
    def __init__(self) -> None:
        self.d: dict[str, dict[str, Any]] = {}

    def reset(self) -> None:
        self.d = {}

    def hit(self, key: str, batch: int, extra: Optional[dict[str, Any]] = None) -> None:
        e = self.d.setdefault(key, {"calls": 0, "items": 0, "max_batch": 0})
        e["calls"] += 1
        e["items"] += int(batch)
        e["max_batch"] = max(e["max_batch"], int(batch))
        for k, v in (extra or {}).items():
            e.setdefault(k, set()).add(v)

    def summary(self) -> dict[str, Any]:
        return {k: {kk: (sorted(vv, key=str) if isinstance(vv, set) else vv) for kk, vv in e.items()} for k, e in self.d.items()}


def install_counters(pipe: Any, counters: Counters) -> Callable[[], None]:
    """Instance-level wrappers (no class patching) on the embedding model and the pipeline's Audio instance."""
    model = pipe._embedding.model_
    targets: list[tuple[Any, str]] = []

    def wrap(obj: Any, name: str, key: str, batch_fn: Callable[..., int], extra_fn: Optional[Callable[..., dict[str, Any]]] = None) -> None:
        if not hasattr(obj, name):
            return
        orig = getattr(obj, name)

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            try:
                counters.hit(key, batch_fn(*args, **kwargs), extra_fn(*args, **kwargs) if extra_fn else None)
            except Exception:  # noqa: BLE001
                counters.hit(key, 0, {"count_error": True})
            return orig(*args, **kwargs)

        setattr(obj, name, wrapped)
        targets.append((obj, name))

    def _ndim(weights: Any) -> Optional[int]:
        return None if weights is None else int(weights.dim())

    wrap(model, "forward", "model_forward", lambda waveforms, weights=None, **kw: waveforms.shape[0],
         lambda waveforms, weights=None, **kw: {"weights_ndim": _ndim(weights), "dtype": str(waveforms.dtype)})
    wrap(model, "forward_frames", "model_forward_frames", lambda waveforms, **kw: waveforms.shape[0],
         lambda waveforms, **kw: {"dtype": str(waveforms.dtype)})
    resnet = getattr(model, "resnet", None)
    if resnet is not None:
        wrap(resnet, "forward_frames", "resnet_forward_frames", lambda fbank, **kw: fbank.shape[0],
             lambda fbank, **kw: {"dtype": str(fbank.dtype)})
        wrap(resnet, "forward_embedding", "resnet_forward_embedding", lambda frames, weights=None, **kw: frames.shape[0],
             lambda frames, weights=None, **kw: {"weights_ndim": _ndim(weights), "frames_dtype": str(frames.dtype)})
    audio = getattr(pipe, "_audio", None)
    if audio is not None:
        wrap(audio, "crop", "audio_crop", lambda file, segment, *a, **kw: 1,
             lambda file, segment, *a, **kw: {"in_memory": isinstance(file, dict) and "waveform" in file})

    def restore() -> None:
        for obj, name in targets:
            try:
                delattr(obj, name)
            except AttributeError:
                pass

    return restore


# ============================================================================================ worker
def worker(a: argparse.Namespace) -> int:
    variant = read_json(Path(a.variant))
    src = Path(variant["src"]).resolve()
    for k, v in (("PYANNOTE_METRICS_ENABLED", "false"), ("HF_HUB_OFFLINE", "1"), ("USE_TF", "0")):
        os.environ.setdefault(k, v)
    dll_dir = os.environ.get("PYANNOTE_FFMPEG_DLL_DIR") or str(FFMPEG_DLL)
    _dll_handle = os.add_dll_directory(dll_dir) if (os.name == "nt" and Path(dll_dir).is_dir()) else None  # noqa: F841

    import numpy as np  # noqa: F401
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
    smoke = read_json(Path(a.smoke)) if a.smoke else []
    rec: dict[str, Any] = {"block": variant["id"], "variant": jsonable(variant), "pid": os.getpid(), "t_worker_start": time.time(),
                           "passes_requested": a.passes, "argv": sys.argv, "pyannote_audio_file": str(pa_file).replace("\\", "/"),
                           "pyannote_audio_version": getattr(pyannote.audio, "__version__", None), "sys_path_head": sys.path[:4],
                           "files": [{k: f[k] for k in ("uri", "corpus", "subset", "language", "audio_s", "wav")} for f in files],
                           "smoke_files": [{k: f[k] for k in ("uri", "corpus", "subset", "language", "audio_s", "wav")} for f in smoke],
                           "warmup": None, "passes": [], "instrumented_pass": None, "file_path_pass": None, "smoke_pass": None, "notes": []}
    rec["git"] = git_info(Path(variant["repo"]))

    t = time.perf_counter()
    audio = {f["uri"]: load_audio(f["wav"]) for f in files + smoke}
    inputs = {uri: ad.pyannote_file(uri) for uri, ad in audio.items()}
    rec["predecode_s"] = time.perf_counter() - t
    rec["decoder"] = "wpf.audio.load_audio -> {'waveform': (1, T) float32 tensor, 'sample_rate': 16000, 'uri'}"
    device = torch.device("cuda")

    sp._sync(torch)
    t0 = time.perf_counter()
    cfg = build_config(MODEL_CFG, variant.get("kwargs") or {}, None, DIARIZATION_CLASS)
    pipe = Pipeline.from_pretrained(cfg)
    pipe.to(device)
    prec = variant.get("embedding_precision")
    if prec:
        if not hasattr(pipe, "embedding_precision"):
            raise RuntimeError("this variant's pipeline has no embedding_precision attribute")
        pipe.embedding_precision = getattr(torch, prec)
    sp._sync(torch)
    rec["load_s"] = time.perf_counter() - t0
    rec["config_params"] = jsonable(build_config(MODEL_CFG, variant.get("kwargs") or {}, None, DIARIZATION_CLASS, expand=False)["pipeline"]["params"])
    rec["instantiated_params"] = jsonable(pipe.parameters(instantiated=True))
    rec["pipeline_state"] = {k: jsonable(getattr(pipe, k, "<absent>")) for k in
                             ("legacy", "segmentation_batch_size", "embedding_batch_size", "embedding_exclude_overlap", "fast_embeddings",
                              "embedding_chunk_batch_size", "embedding_precision")}
    emb = pipe._embedding
    caps: dict[str, Any] = {"wrapper_class": type(emb).__name__, "model_class": type(emb.model_).__name__}
    for attr in ("supports_multi_speaker_masks", "supports_split_forward"):
        try:
            caps[attr] = jsonable(getattr(emb, attr)) if hasattr(type(emb), attr) else "<absent>"
        except Exception as exc:  # noqa: BLE001
            caps[attr] = f"error: {exc!r}"[:200]
    caps["pr1996_has_split_embedding_api"] = jsonable(pipe._has_split_embedding_api()) if hasattr(pipe, "_has_split_embedding_api") else "<absent>"
    caps["pipeline_methods"] = sorted(m for m in ("_get_embeddings_fast", "_get_embeddings_legacy", "_get_embeddings_per_chunk",
                                                   "_get_embeddings_per_pair", "_ensure_waveform", "_preslice_waveforms") if hasattr(pipe, m))
    rec["capabilities"] = caps
    rec["torch_info"] = sp._torch_info(torch)
    rec["versions"] = {k: pkg_version(k) for k in ("pyannote.audio", "pyannote.core", "pyannote.metrics", "torch", "torchaudio", "torchcodec")}
    rec["in_memory_mechanism"] = "pipeline(dict(file)) on the pre-decoded waveform dict (CUDA-synchronised before/after); no decode inside"
    rec["model_config_sha256"] = sha256_file(MODEL_CFG)
    print(f"[{variant['id']}] pyannote.audio {rec['pyannote_audio_version']} from {pa_file}; state {rec['pipeline_state']}; caps {caps}", flush=True)

    rttm_root = Path(a.rttm_out) if a.rttm_out else None
    emb_save_root = Path(a.emb_save) if a.emb_save else None
    emb_ref_root = Path(a.emb_ref) if a.emb_ref else None
    counters = Counters()
    if prec:
        wu0 = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
        rec["autocast_diagnosis"] = autocast_diagnosis(pipe, inputs[wu0["uri"]]["waveform"], torch, getattr(torch, prec))
        print(f"[{variant['id']}] autocast diagnosis: {rec['autocast_diagnosis']}", flush=True)

    def run_one(f: dict[str, Any], source: str = "memory", instrumented: bool = False, uri_override: Optional[str] = None,
                rttm_dir: Optional[Path] = None, group: Optional[str] = None) -> dict[str, Any]:
        uri = f["uri"]
        if source == "memory":
            file: Any = dict(inputs[uri])
            if uri_override:
                file["uri"] = uri_override
        else:
            file = f["wav"]
        hook = SyncHook(torch) if instrumented else None
        if instrumented:
            counters.reset()
        torch.cuda.reset_peak_memory_stats()
        sp._sync(torch)
        t0 = time.perf_counter()
        try:
            out = pipe(file, hook=hook) if hook is not None else pipe(file)
        except Exception as exc:  # noqa: BLE001
            sp._sync(torch)
            t1 = time.perf_counter()
            entry = {"uri": uri_override or uri, "source": source, "audio_s": f["audio_s"], "error": repr(exc)[:800],
                     "diar_s": t1 - t0, "total_s": t1 - t0, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20}
            if hook is not None:
                entry["stages"] = hook.stages(t0, t1)
                entry["counters"] = counters.summary()
            print(f"[{variant['id']}] ERROR on {uri} ({source}): {entry['error'][:300]}", flush=True)
            return entry
        sp._sync(torch)
        t1 = time.perf_counter()
        ann = out.speaker_diarization if hasattr(out, "speaker_diarization") else out
        ann.uri = uri_override or uri
        rttm = rttm_text(ann)
        excl = getattr(out, "exclusive_speaker_diarization", None)
        entry = {"uri": uri_override or uri, "source": source, "audio_s": f["audio_s"], "diar_s": t1 - t0, "total_s": t1 - t0,
                 "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "n_speakers": len(ann.labels()),
                 "n_turns": sum(1 for _ in ann.itertracks()), "rttm_md5": md5_text(rttm),
                 "excl_rttm_md5": md5_text(rttm_text(excl)) if excl is not None else None}
        if hook is not None:
            entry["stages"] = hook.stages(t0, t1)
            entry["counters"] = counters.summary()
            if source == "memory" and group and hook.embeddings_array is not None and not uri_override:
                import numpy as np

                arr = np.asarray(hook.embeddings_array, dtype=np.float32)
                if emb_save_root is not None:
                    d = emb_save_root / group
                    d.mkdir(parents=True, exist_ok=True)
                    np.save(d / f"{uri}.npy", arr)
                    entry["emb_saved"] = str((d / f"{uri}.npy").resolve()).replace("\\", "/")
                if emb_ref_root is not None and (emb_ref_root / group / f"{uri}.npy").is_file():
                    entry["emb_vs_stock"] = compare_embeddings(arr, np.load(emb_ref_root / group / f"{uri}.npy"))
        if rttm_dir is not None and not uri_override:
            rttm_dir.mkdir(parents=True, exist_ok=True)
            p = rttm_dir / f"{uri}.rttm"
            if not p.exists():
                p.write_text(rttm, encoding="utf-8", newline="\n")
        return entry

    def timed_pass(label: str, flist: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
        sp._sync(torch)
        t_start = time.time()
        p0 = time.perf_counter()
        entries = [run_one(f, **kw) for f in flist]
        sp._sync(torch)
        t_end = time.time()
        hours = sum(f["audio_s"] for f in flist) / 3600.0
        tot = sum(e["total_s"] for e in entries)
        print(f"[{variant['id']}] {label}: {tot:.2f} s for {hours:.3f} h = {tot / hours:.2f} s/h", flush=True)
        return {"label": label, "t_start": t_start, "t_end": t_end, "wall_s": time.perf_counter() - p0, "files": entries,
                "device_used_mb_after": sp._device_used_mb(torch)}

    # warm-up (instrumented so that the capability probes / autocast algorithm selection happen here)
    restore = install_counters(pipe, counters)
    t = time.perf_counter()
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    rec["warmup"] = {"files": [run_one(wu, source="memory", instrumented=True, uri_override=f"{wu['uri']}_warmup")], "wall_s": time.perf_counter() - t}
    restore()
    print(f"[{variant['id']}] loaded in {rec['load_s']:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s; "
          f"warm-up counters {rec['warmup']['files'][0].get('counters')}", flush=True)

    # hook-free measured passes (C7 protocol)
    tier_rttm = (rttm_root / "tier") if rttm_root else None
    sp._run_passes(rec, files, lambda f: run_one(f, source="memory", rttm_dir=tier_rttm), a.passes, torch)
    write_json(Path(a.out), rec)

    # instrumented passes
    restore = install_counters(pipe, counters)
    try:
        rec["instrumented_pass"] = timed_pass("instrumented in-memory pass", files, source="memory", instrumented=True, group="tier")
        write_json(Path(a.out), rec)
        if not a.no_file_path:
            rec["file_path_pass"] = timed_pass("file-path pass", files, source="path", instrumented=True)
            write_json(Path(a.out), rec)
        if smoke:
            rec["smoke_pass"] = timed_pass("smoke_v2 in-memory pass", smoke, source="memory", instrumented=True,
                                           rttm_dir=(rttm_root / "smoke") if rttm_root else None, group="smoke")
    finally:
        restore()
    sp._finish(rec, Path(a.out))
    return 0


# ============================================================================================ driver
class Driver:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        if not VENV_PY.is_file():
            raise FileNotFoundError(f"pinned interpreter not found: {VENV_PY}")
        self.data_root = Path(a.data_root).resolve() if a.data_root else WORK / "data"
        subset = set(a.subset.split(",")) if a.subset else None
        self.excluded = sp.parse_excluded(getattr(a, "exclude_corpus", None))
        self.files, self.lists = resolve_files(self.data_root, sp.TIER, subset, self.excluded)
        self.smoke, self.smoke_lists = ([], []) if a.no_smoke else resolve_files(self.data_root, SMOKE, subset if (subset and a.subset_smoke) else None,
                                                                                 self.excluded)
        if not self.files:
            raise ValueError("no tier files selected")
        if a.resume:
            self.exp_dir = Path(a.resume).resolve()
            self.results = read_json(self.exp_dir / "results.json")
        else:
            root = Path(a.out_root).resolve() if a.out_root else WORK / "experiments"
            stamp = a.stamp or _dt.datetime.now().strftime("%Y%m%d-%H%M")
            self.exp_dir = root / f"{stamp}_p10_upstream_pr_comparison"
            if self.exp_dir.exists():
                raise FileExistsError(f"experiment folder exists: {self.exp_dir}")
            self.exp_dir.mkdir(parents=True)
            self.results = None
        for sub in ("raw", "logs", "rttm", "variants", "env"):
            (self.exp_dir / sub).mkdir(exist_ok=True)
        self.log_path = self.exp_dir / "log.txt"
        self.files_json = self.exp_dir / "files.json"
        self.smoke_json = self.exp_dir / "smoke_files.json"
        write_json(self.files_json, self.files)
        write_json(self.smoke_json, self.smoke)

    def log(self, msg: str) -> None:
        line = f"{now_iso()} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fp:
            fp.write(line + "\n")

    def save(self) -> None:
        write_json(self.exp_dir / "results.json", self.results)

    def selected_variants(self) -> list[dict[str, Any]]:
        only = set(self.a.only.split(",")) if self.a.only else None
        unknown = (only or set()) - set(VARIANT_BY_ID)
        if unknown:
            raise ValueError(f"unknown variant ids: {sorted(unknown)}")
        return [v for v in VARIANTS if only is None or v["id"] in only]

    def worker_env(self, variant: dict[str, Any]) -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(variant["src"])
        env["PYTHONIOENCODING"] = "utf-8"
        env["HF_HUB_OFFLINE"] = "1"
        env["PYANNOTE_METRICS_ENABLED"] = "false"
        env["USE_TF"] = "0"
        env.setdefault("PYANNOTE_FFMPEG_DLL_DIR", str(FFMPEG_DLL))
        return env

    def worker_cmd(self, variant: dict[str, Any], vjson: Path, raw: Path) -> list[str]:
        cmd = [str(VENV_PY), str(Path(__file__).resolve()), "worker", "--variant", str(vjson), "--files", str(self.files_json),
               "--out", str(raw), "--passes", str(self.a.passes), "--warmup-uri", WARMUP_URI,
               "--rttm-out", str(self.exp_dir / "rttm" / variant["id"])]
        if self.smoke:
            cmd += ["--smoke", str(self.smoke_json)]
        if self.a.no_file_path:
            cmd.append("--no-file-path")
        emb_dir = self.exp_dir / "emb" / STOCK_ID
        if variant["id"] == STOCK_ID:
            cmd += ["--emb-save", str(emb_dir)]
        elif emb_dir.is_dir():
            cmd += ["--emb-ref", str(emb_dir)]
        return cmd

    def run_variant_once(self, variant: dict[str, Any], attempt: int) -> dict[str, Any]:
        vid = variant["id"]
        quiet, snaps = sp.wait_for_quiet_gpu(self.log)
        idle_mem = snaps[-1].get("mem_mb") if snaps else None
        result: dict[str, Any] = {"variant": vid, "attempt": attempt, "gpu_quiet_before": quiet, "gpu_snapshots_before": snaps, "status": None}
        if not quiet:
            result["status"] = "skipped_gpu_busy"
            self.log(f"[{vid}] SKIPPED: GPU not quiet after {sp.GPU_MAX_WAIT_S:.0f} s")
            return result
        vjson = self.exp_dir / "variants" / f"{vid}.json"
        write_json(vjson, jsonable(variant))
        raw_path = self.exp_dir / "raw" / f"{vid}.json"
        if raw_path.exists():
            raw_path.unlink()
        for d in (self.exp_dir / "rttm" / vid / "tier", self.exp_dir / "rttm" / vid / "smoke"):
            if d.is_dir():
                for p in d.glob("*.rttm"):
                    p.unlink()
        cmd = self.worker_cmd(variant, vjson, raw_path)
        env = self.worker_env(variant)
        log_path = self.exp_dir / "logs" / f"{vid}{'' if attempt == 1 else f'.attempt{attempt}'}.log"
        self.log(f"[{vid}] start attempt {attempt} ({self.a.passes} passes); PYTHONPATH={env['PYTHONPATH']}; idle GPU mem {idle_mem} MB; log {log_path.name}")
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
        if raw:
            for key in ("instrumented_pass", "smoke_pass"):
                w = raw.get(key)
                gpu[key] = gpu_window(samples, w["t_start"], w["t_end"], idle_mem, own) if w else None
        result.update({"cmd": cmd, "pythonpath": env["PYTHONPATH"], "log": str(log_path.relative_to(self.exp_dir)).replace("\\", "/"), "rc": rc,
                       "t_launch": t_launch, "t_exit": t_exit, "wall_s": t_exit - t_launch,
                       "raw_path": str(raw_path.relative_to(self.exp_dir)).replace("\\", "/") if raw else None, "gpu": gpu, "raw": raw})
        if rc != 0 or raw is None or not raw.get("passes"):
            result["status"] = "failed"
            self.log(f"[{vid}] FAILED rc={rc}, raw={'present' if raw else 'missing'}; see {log_path}")
            return result
        result["status"] = "ok"
        ident = raw.get("identical_across_passes")
        st = sp.block_stats(raw, ("diar_s",))
        self.log(f"[{vid}] done in {t_exit - t_launch:.0f} s; load {fmt(raw.get('load_s'))} s; passes {len(raw['passes'])}; "
                 f"total {fmt(st.get('total_s_per_h_median'), 2)} s/h; identical across passes: {ident}; "
                 f"GPU quiet during passes: {gpu['all_measured_passes_quiet']}; nvidia-smi peak +{fmt(gpu['block']['mem_peak_delta_mb'], 0)} MB over idle")
        if ident is False:
            self.log(f"[{vid}] WARNING outputs differ across passes: {json.dumps(raw.get('mismatches'))[:600]}")
        return result

    def run_variant(self, variant: dict[str, Any]) -> dict[str, Any]:
        attempts = []
        for attempt in (1, 2):
            res = self.run_variant_once(variant, attempt)
            attempts.append(res)
            if res["status"] != "ok" or res["gpu"]["all_measured_passes_quiet"]:
                break
            self.log(f"[{variant['id']}] a foreign python process held the GPU during a measured pass -> re-running the variant once")
        final = attempts[-1]
        if len(attempts) > 1:
            final["previous_attempts"] = [{k: v for k, v in r.items() if k != "raw"} for r in attempts[:-1]]
        return final

    def environment(self) -> dict[str, Any]:
        env = sp.collect_environment({"pinned": VENV_PY}, self.exp_dir, self.lists + self.smoke_lists)
        env["protocol"] = PROTOCOL_VERSION
        env["worktrees"] = {v["id"]: {"src": jsonable(v["src"]), "ref": v["ref"], **git_info(Path(v["repo"]))} for v in VARIANTS}
        patches: dict[str, Any] = {}
        for pid, p in PATCHES.items():
            saved, redl = p["saved"], p["redownload"]
            sha_saved, sha_redl = sha256_file(saved), sha256_file(redl) if redl.is_file() else None
            patches[pid] = {"title": p["title"], "author": p["author"], "targets_branch": p["target"], "url": p["url"],
                            "saved_path": jsonable(saved), "saved_fetched": "2026-08-29", "sha256_used": sha_saved,
                            "redownloaded_path": jsonable(redl), "redownloaded": "2026-10-20", "sha256_redownloaded": sha_redl,
                            "redownload_identical": (sha_saved == sha_redl) if sha_redl else None,
                            "files_touched": sorted({ln.split(" b/")[-1].strip() for ln in saved.read_text(encoding="utf-8", errors="replace").splitlines()
                                                     if ln.startswith("diff --git")}),
                            "adaptation": ADAPTATION_NOTES[pid]}
        env["patches"] = patches
        env["model_config_sha256"] = sha256_file(MODEL_CFG)
        return env

    def run(self) -> int:
        a = self.a
        if self.results is None:
            self.log(f"experiment {self.exp_dir}")
            self.log(f"tier: {len(self.files)} files, {sum(f['audio_s'] for f in self.files) / 3600:.3f} h; smoke: {len(self.smoke)} files; passes {a.passes}")
            self.results = {"exp_id": self.exp_dir.name, "created": now_iso(), "protocol": {
                "version": PROTOCOL_VERSION, "passes": a.passes, "warmup_uri": WARMUP_URI, "excluded_corpora": sorted(self.excluded),
                "bootstrap": {"n": sp.BOOT_N, "seed": sp.BOOT_SEED, "scheme": "files resampled with replacement, one random pass per drawn file; pooled s/h"},
                "gpu_quiet_rule": f"util <= {sp.GPU_QUIET_UTIL} % and no python compute process before every variant; wait {sp.GPU_WAIT_S:.0f} s, "
                                  f"max {sp.GPU_MAX_WAIT_S:.0f} s; a measured pass with a foreign python process on the GPU -> variant re-run once",
                "stages": STAGE_LABELS, "description": __doc__},
                "files": self.files, "smoke_files": self.smoke, "environment": self.environment(), "variants": {}, "analysis": None}
            self.save()
        else:
            self.log(f"resuming {self.exp_dir}")
        for variant in self.selected_variants():
            prev = self.results["variants"].get(variant["id"])
            if prev and prev.get("status") == "ok" and not a.redo:
                self.log(f"[{variant['id']}] already done (resume) - skipped")
                continue
            self.results["variants"][variant["id"]] = self.run_variant(variant)
            self.save()
        self.results["analysis"] = analyze(self.results, self.exp_dir, self.log)
        self.results["finished"] = now_iso()
        self.save()
        (self.exp_dir / "summary.md").write_text(render_summary(self.results), encoding="utf-8", newline="\n")
        self.log(f"summary written: {self.exp_dir / 'summary.md'}")
        return 0


# ============================================================================================ analysis
def _pooled_stage_sph(pass_rec: Optional[dict[str, Any]]) -> dict[str, Any]:
    if not pass_rec:
        return {}
    entries = [e for e in pass_rec["files"] if "error" not in e]
    hours = sum(e["audio_s"] for e in entries) / 3600.0
    if hours <= 0:
        return {"error": "no successful files"}
    out: dict[str, Any] = {"n_files": len(entries), "n_errors": len(pass_rec["files"]) - len(entries), "audio_h": hours,
                           "total_s_per_h": sum(e["total_s"] for e in entries) / hours, "stages_s_per_h": {}, "hooked_s_per_h": {},
                           "counters": {}, "hook_totals": {}, "nan_rows": 0, "nan_chunks": 0, "embeddings_shape": None}
    for k in STAGES:
        vals = [e["stages"].get(k) for e in entries if e.get("stages")]
        out["stages_s_per_h"][k] = (sum(v for v in vals if v is not None) / hours) if vals and any(v is not None for v in vals) else None
    hooked: dict[str, float] = {}
    for e in entries:
        for k, v in (e.get("stages") or {}).get("hooked", {}).items():
            hooked[k] = hooked.get(k, 0.0) + v
    out["hooked_s_per_h"] = {k: v / hours for k, v in hooked.items()}
    for e in entries:
        for k, c in (e.get("counters") or {}).items():
            acc = out["counters"].setdefault(k, {"calls": 0, "items": 0, "max_batch": 0})
            acc["calls"] += c.get("calls", 0)
            acc["items"] += c.get("items", 0)
            acc["max_batch"] = max(acc["max_batch"], c.get("max_batch", 0))
            for kk, vv in c.items():
                if isinstance(vv, list):
                    acc[kk] = sorted(set(acc.get(kk, [])) | set(vv), key=str)
        for k, v in (e.get("stages") or {}).get("hook_totals", {}).items():
            out["hook_totals"][k] = out["hook_totals"].get(k, 0) + (v or 0)
        info = (e.get("stages") or {}).get("embeddings_artifact") or {}
        out["nan_rows"] += info.get("n_nan_rows") or 0
        out["nan_chunks"] += info.get("n_nan_chunks_all_speakers") or 0
        out["embeddings_shape"] = out["embeddings_shape"] or info.get("shape")
    ev = [e["emb_vs_stock"] for e in entries if isinstance(e.get("emb_vs_stock"), dict) and "error" not in e["emb_vs_stock"]]
    if ev:
        cmp_rows = [x for x in ev if "max_abs_diff" in x]
        out["emb_vs_stock"] = {"n_files": len(ev), "n_rows_compared": sum(x["n_rows_compared"] for x in ev),
                               "n_rows_nan_variant_only": sum(x["n_rows_nan_variant_only"] for x in ev),
                               "n_rows_nan_stock_only": sum(x["n_rows_nan_stock_only"] for x in ev),
                               "n_rows_nan_both": sum(x["n_rows_nan_both"] for x in ev),
                               "n_rows_identical": sum(x.get("n_rows_identical", 0) for x in cmp_rows),
                               "max_abs_diff": max((x["max_abs_diff"] for x in cmp_rows), default=None),
                               "max_one_minus_cos": max((x["max_one_minus_cos"] for x in cmp_rows), default=None),
                               "median_one_minus_cos_worst_file": max((x["median_one_minus_cos"] for x in cmp_rows), default=None),
                               "allclose_1e-5_all_files": all(x.get("allclose_1e-5") for x in cmp_rows) if cmp_rows else None}
    out["per_file"] = [{"uri": e["uri"], "total_s": e["total_s"], **{k: (e.get("stages") or {}).get(k) for k in STAGES},
                        "emb_vs_stock": e.get("emb_vs_stock"),
                        "n_speakers": e.get("n_speakers"), "rttm_md5": e.get("rttm_md5"), "peak_vram_mb": e.get("peak_vram_mb"),
                        "counters": e.get("counters"), "hook_totals": (e.get("stages") or {}).get("hook_totals"),
                        "embeddings_artifact": (e.get("stages") or {}).get("embeddings_artifact")} for e in pass_rec["files"]]
    out["errors"] = [{"uri": e["uri"], "error": e["error"]} for e in pass_rec["files"] if "error" in e]
    return out


def _rttm_lines(path: Path) -> list[tuple[str, str, str]]:
    out = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        p = ln.split()
        if len(p) >= 8 and p[0] == "SPEAKER":
            out.append((p[3], p[4], p[7]))
    return out


def analyze(results: dict[str, Any], exp_dir: Path, log: Callable[[str], None]) -> dict[str, Any]:
    """Speed statistics, path-engagement evidence, RTTM identity and DER vs stock for every finished variant."""
    from collections import Counter

    an: dict[str, Any] = {"variants": {}, "identity_vs_stock": {}, "der": {}, "notes": []}
    for vid, res in results["variants"].items():
        if res.get("status") != "ok":
            an["variants"][vid] = {"status": res.get("status")}
            continue
        raw = res["raw"]
        st = sp.block_stats(raw, ("diar_s",))
        g = res["gpu"]
        inst = _pooled_stage_sph(raw.get("instrumented_pass"))
        fp = _pooled_stage_sph(raw.get("file_path_pass"))
        sm = _pooled_stage_sph(raw.get("smoke_pass"))
        pass1 = {e["uri"]: e.get("rttm_md5") for e in raw["passes"][0]["files"]}
        inst_same = all(e.get("rttm_md5") == pass1.get(e["uri"]) for e in (raw.get("instrumented_pass") or {}).get("files", []))
        fp_same = all(e.get("rttm_md5") == pass1.get(e["uri"]) for e in (raw.get("file_path_pass") or {}).get("files", [])) if raw.get("file_path_pass") else None
        an["variants"][vid] = {"status": "ok", "label": VARIANT_BY_ID[vid]["label"], "describe": raw.get("pipeline_state"), "capabilities": raw.get("capabilities"),
                               "load_s": raw.get("load_s"), "git": raw.get("git"), **st,
                               "nvidia_smi_peak_mb": g["block"]["mem_peak_mb"], "nvidia_smi_peak_delta_mb": g["block"]["mem_peak_delta_mb"],
                               "nvidia_smi_idle_mb": g["idle_mem_mb"], "gpu_util_mean_block": g["block"]["util_mean"],
                               "gpu_quiet_before": res.get("gpu_quiet_before"), "all_measured_passes_quiet": g["all_measured_passes_quiet"],
                               "identical_across_passes": raw.get("identical_across_passes"), "mismatches": raw.get("mismatches"),
                               "instrumented_pass": inst, "instrumented_rttm_identical_to_pass1": inst_same,
                               "file_path_pass": fp, "file_path_rttm_identical_to_in_memory": fp_same, "smoke_pass": sm,
                               "warmup_counters": (raw.get("warmup") or {}).get("files", [{}])[0].get("counters"),
                               "autocast_diagnosis": raw.get("autocast_diagnosis")}
    # ---- RTTM identity + DER vs stock
    stock_dir = exp_dir / "rttm" / STOCK_ID
    if not (stock_dir / "tier").is_dir():
        an["notes"].append("stock RTTMs missing: identity / DER analysis skipped")
        return an
    refs: dict[str, Any] = {}
    scorer = None
    try:
        if str(EVAL_DIR) not in sys.path:
            sys.path.insert(0, str(EVAL_DIR))
        from pyannote.core import Segment, Timeline
        from pyannote.metrics.diarization import DiarizationErrorRate
        from pyeval import data as pdata
        from pyeval.score import Scorer, load_rttm

        scorer = Scorer()
    except Exception as exc:  # noqa: BLE001
        an["notes"].append(f"scoring unavailable: {exc!r}")
        log(f"scoring unavailable: {exc!r}")
        return an
    all_files = [("tier", f) for f in results["files"]] + [("smoke", f) for f in results.get("smoke_files", [])]
    for group, f in all_files:
        try:
            if pdata.has_reference(f["corpus"], f["subset"], f["uri"]):
                ann, uem = pdata.load_reference(f["corpus"], f["subset"], f["uri"])
                refs[f["uri"]] = {"ref": ann, "uem": uem, "has_ref": True}
            else:
                refs[f["uri"]] = {"ref": None, "uem": Timeline([Segment(0.0, f["audio_s"])], uri=f["uri"]), "has_ref": False}
        except Exception as exc:  # noqa: BLE001
            refs[f["uri"]] = {"ref": None, "uem": Timeline([Segment(0.0, f["audio_s"])], uri=f["uri"]), "has_ref": False, "error": repr(exc)[:200]}
    an["references"] = {u: {"has_ref": r["has_ref"], "uem_s": float(r["uem"].duration()), **({"error": r["error"]} if "error" in r else {})} for u, r in refs.items()}
    der0 = DiarizationErrorRate(collar=0.0, skip_overlap=False)
    stock_scores: dict[str, Any] = {}
    for vid in results["variants"]:
        if an["variants"].get(vid, {}).get("status") != "ok":
            continue
        vdir = exp_dir / "rttm" / vid
        ident: dict[str, Any] = {"tier": {"n": 0, "identical": 0, "differ": []}, "smoke": {"n": 0, "identical": 0, "differ": []}, "missing": []}
        der: dict[str, Any] = {"per_file": [], "pooled_with_ref": None, "pooled_with_ref_stock": None, "delta_pooled": None, "pooled_vs_stock_all": None}
        comps = {"fa": 0.0, "miss": 0.0, "conf": 0.0, "total": 0.0}
        comps_stock = {"fa": 0.0, "miss": 0.0, "conf": 0.0, "total": 0.0}
        vs_stock = {"err": 0.0, "total": 0.0}
        for group, f in all_files:
            u = f["uri"]
            hp, spth = vdir / group / f"{u}.rttm", stock_dir / group / f"{u}.rttm"
            if not hp.is_file() or not spth.is_file():
                ident["missing"].append(u)
                continue
            ident[group]["n"] += 1
            same = hp.read_bytes() == spth.read_bytes()
            row: dict[str, Any] = {"uri": u, "group": group, "corpus": f["corpus"], "identical_to_stock": same, "has_ref": refs[u]["has_ref"]}
            hyp, sto = load_rttm(hp, uri=u), load_rttm(spth, uri=u)
            row["n_speakers"], row["n_speakers_stock"] = len(hyp.labels()), len(sto.labels())
            if same:
                ident[group]["identical"] += 1
            else:
                lh, ls = Counter(_rttm_lines(hp)), Counter(_rttm_lines(spth))
                row["n_segments"], row["n_segments_stock"] = sum(lh.values()), sum(ls.values())
                row["n_segments_differ"] = sum(((lh - ls) + (ls - lh)).values())
                ident[group]["differ"].append({"uri": u, "n_segments_differ": row["n_segments_differ"], "n_segments": row["n_segments"],
                                               "n_segments_stock": row["n_segments_stock"], "n_speakers": row["n_speakers"], "n_speakers_stock": row["n_speakers_stock"]})
            uem = refs[u]["uem"]
            d = der0(sto, hyp, uem=uem, detailed=True)
            row["der_vs_stock_as_ref"] = 100.0 * float(d["diarization error rate"])
            vs_stock["err"] += float(d["false alarm"]) + float(d["missed detection"]) + float(d["confusion"])
            vs_stock["total"] += float(d["total"])
            if refs[u]["has_ref"] and scorer is not None:
                r_hyp = scorer.score_file(u, refs[u]["ref"], uem, hyp, dataset=f["corpus"])
                if u not in stock_scores:
                    stock_scores[u] = scorer.score_file(u, refs[u]["ref"], uem, sto, dataset=f["corpus"])
                r_sto = stock_scores[u]
                row.update({"der_c0": r_hyp["der_c0"], "der_c0_stock": r_sto["der_c0"], "der_c0_delta": r_hyp["der_c0"] - r_sto["der_c0"],
                            "jer": r_hyp["jer"], "jer_stock": r_sto["jer"], "n_ref_speakers": r_hyp["n_ref"]})
                for k in comps:
                    comps[k] += r_hyp["components"][k]
                    comps_stock[k] += r_sto["components"][k]
            der["per_file"].append(row)
        if comps["total"] > 0:
            der["pooled_with_ref"] = 100.0 * (comps["fa"] + comps["miss"] + comps["conf"]) / comps["total"]
            der["pooled_with_ref_stock"] = 100.0 * (comps_stock["fa"] + comps_stock["miss"] + comps_stock["conf"]) / comps_stock["total"]
            der["delta_pooled"] = der["pooled_with_ref"] - der["pooled_with_ref_stock"]
            der["n_files_with_ref"] = sum(1 for r in der["per_file"] if r["has_ref"])
        if vs_stock["total"] > 0:
            der["pooled_vs_stock_all"] = 100.0 * vs_stock["err"] / vs_stock["total"]
        ident["all_identical"] = (ident["tier"]["identical"] == ident["tier"]["n"] and ident["smoke"]["identical"] == ident["smoke"]["n"]
                                  and not ident["missing"] and ident["tier"]["n"] > 0)
        an["identity_vs_stock"][vid] = ident
        an["der"][vid] = der
    return an


# ============================================================================================ summary
def render_summary(results: dict[str, Any]) -> str:
    A = results.get("analysis") or {}
    V = A.get("variants", {})
    env = results["environment"]
    L: list[str] = []
    L.append(f"# R1 upstream-PR comparison - `{results['exp_id']}`")
    L.append("")
    L.append(f"Protocol: {results['protocol']['version']}. Speed tier {len(results['files'])} files / "
             f"{sum(f['audio_s'] for f in results['files']) / 3600:.2f} h, warm, pre-decoded in-memory input, 1 warm-up + {results['protocol']['passes']} "
             f"hook-free measured passes, CUDA-synchronised; pooled s per audio hour per pass, median over passes, bootstrap CI95 over files x passes "
             f"(n = {sp.BOOT_N}); stage split from one instrumented in-memory pass (CUDA-synchronising hook); file-path = one instrumented pass on "
             f"undecoded input; RTTM identity / DER on the tier + {len(results.get('smoke_files', []))} smoke_v2 files. GPU: {(env.get('gpu') or {}).get('nvidia_smi')}.")
    tw = env.get("worktrees", {})
    L.append("")
    L.append("Variants (one process each, `<src>` first on PYTHONPATH, `pyannote.audio.__file__` asserted):")
    L.append("")
    L.append("| id | code | git head | constructor overrides | pipeline state (worker) | fast path evidence (warm-up counters) |")
    L.append("|---|---|---|---|---|---|")
    for v in VARIANTS:
        vid = v["id"]
        w = tw.get(vid, {})
        r = V.get(vid, {})
        wc = r.get("warmup_counters") or {}
        ev = ", ".join(f"{k}: {c.get('calls')} calls / {c.get('items')} items" + (f" (mask ndim {c.get('weights_ndim')})" if c.get("weights_ndim") else "")
                       for k, c in wc.items()) or r.get("status", "not run")
        over = dict(v["kwargs"])
        if v.get("embedding_precision"):
            over["embedding_precision"] = f"torch.{v['embedding_precision']} (set after construction)"
        L.append(f"| {vid} | {v['ref']} | {(w.get('head') or '')[:9]}{' (dirty)' if w.get('dirty') else ''} | {json.dumps(over) if over else 'none (shipped config)'} | "
                 f"{json.dumps(r.get('describe')) if r.get('describe') else ''} | {ev} |")
    pt = env.get("patches", {})
    L.append("")
    for pid, p in pt.items():
        L.append(f"- `{pid}` ({p['author']}, \"{p['title']}\", targets `{p['targets_branch']}`): sha256 `{p['sha256_used']}` "
                 f"(re-downloaded {p['redownloaded']}: {'identical' if p['redownload_identical'] else 'DIFFERENT: ' + str(p['sha256_redownloaded'])}); "
                 f"files {p['files_touched']}. {p['adaptation']}")
    L.append("")
    L.append("## Main table (in-memory unless stated; s per audio hour)")
    L.append("")
    L.append("| variant | seg s/h | emb s/h | clust+recon s/h | other s/h | **total s/h in-memory** (median) | CI95 | min-max over passes | total s/h file-path | torch peak MB | nvidia-smi peak MB over idle (abs) | RTTM identical to stock (tier / smoke) | DER delta vs stock (pooled, files with refs) | DER vs stock-as-ref (all files) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        vid = v["id"]
        r = V.get(vid)
        if not r or r.get("status") != "ok":
            L.append(f"| {vid} | | | | | {(r or {}).get('status', 'not run')} | | | | | | | | |")
            continue
        st = (r.get("instrumented_pass") or {}).get("stages_s_per_h", {})
        other = None
        if st.get("count_s") is not None and st.get("tail_s") is not None:
            other = st["count_s"] + st["tail_s"]
        fp = (r.get("file_path_pass") or {}).get("total_s_per_h")
        ci = r["total_s_per_h_ci95"]
        mm = r["total_s_per_h_min_max"]
        ident = A.get("identity_vs_stock", {}).get(vid, {})
        der = A.get("der", {}).get(vid, {})
        idtxt = (f"{ident['tier']['identical']}/{ident['tier']['n']} / {ident['smoke']['identical']}/{ident['smoke']['n']}" if ident else "n/a")
        dd = der.get("delta_pooled")
        ddtxt = "n/a" if dd is None else (f"{dd:+.3f} pt ({der.get('pooled_with_ref'):.2f} vs {der.get('pooled_with_ref_stock'):.2f}, {der.get('n_files_with_ref')} files)")
        vs = der.get("pooled_vs_stock_all")
        passq = "" if r.get("all_measured_passes_quiet") else " (GPU NOT quiet)"
        L.append(f"| {vid} | {fmt(st.get('seg_s'), 2)} | {fmt(st.get('emb_s'), 2)} | {fmt(st.get('clu_s'), 2)} | {fmt(other, 2)} | "
                 f"**{fmt(r['total_s_per_h_median'], 2)}**{passq} | [{fmt(ci[0], 2)}, {fmt(ci[1], 2)}] | {fmt(mm[0], 2)}-{fmt(mm[1], 2)} | {fmt(fp, 2)} | "
                 f"{fmt(r['torch_peak_vram_mb'], 0)} | +{fmt(r['nvidia_smi_peak_delta_mb'], 0)} ({fmt(r['nvidia_smi_peak_mb'], 0)}) | {idtxt} | {ddtxt} | {fmt(vs, 3)} % |")
    L.append("")
    L.append("Stage columns = instrumented in-memory pass (the hook synchronises CUDA at every call; the hook-free passes give the total column). "
             "seg = start -> segmentation artifact; emb = speaker_counting artifact -> embeddings artifact (= the whole get_embeddings); "
             "clust+recon = -> first discrete_diarization call; other = binarize/counting + to_annotation/exclusive/output. "
             "DER = collar 0, overlap scored, harness references + UEM (AMI, VoxConverse, AliMeeting; VC Coach has no reference); "
             "'DER vs stock-as-ref' scores every file against the stock RTTM, so 0 = byte-identical outputs.")
    # ---- instrumented pass cross-check + path evidence
    L.append("")
    L.append("## Path evidence (instrumented in-memory pass over the tier; counts pooled over the 7 files)")
    L.append("")
    L.append("| variant | instrumented total s/h | model.forward (full fwd) calls / waveforms, mask ndim | resnet.forward_frames (trunk-only) calls / waveforms | resnet.forward_embedding (pooling) calls / items, mask ndim | Audio.crop calls | hook embeddings total (batches) | embeddings artifact shape, NaN rows / fully-NaN chunks | embeddings vs stock: max abs diff / max 1-cos / rows identical of compared / rows NaN only in variant | RTTM = pass 1 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        vid = v["id"]
        r = V.get(vid)
        if not r or r.get("status") != "ok":
            continue
        ip = r.get("instrumented_pass") or {}
        c = ip.get("counters", {})

        def cell(key: str, ndim: bool = False) -> str:
            e = c.get(key)
            if not e:
                return "0"
            s = f"{e.get('calls')} / {e.get('items')}"
            if ndim and e.get("weights_ndim"):
                s += f", ndim {e.get('weights_ndim')}"
            return s

        ev = ip.get("emb_vs_stock")
        evtxt = "(stock)" if vid == STOCK_ID else ("n/a" if not ev else
                                                     f"{ev.get('max_abs_diff'):.2e} / {ev.get('max_one_minus_cos'):.2e} / {ev.get('n_rows_identical')} of {ev.get('n_rows_compared')} / {ev.get('n_rows_nan_variant_only')}"
                                                     if ev.get("max_abs_diff") is not None else f"no comparable rows; NaN only in variant {ev.get('n_rows_nan_variant_only')}")
        L.append(f"| {vid} | {fmt(ip.get('total_s_per_h'), 2)} | {cell('model_forward', True)} | {cell('resnet_forward_frames')} | {cell('resnet_forward_embedding', True)} | "
                 f"{cell('audio_crop')} | {ip.get('hook_totals', {}).get('embeddings')} | {ip.get('embeddings_shape')}, {ip.get('nan_rows')} / {ip.get('nan_chunks')} | {evtxt} | "
                 f"{r.get('instrumented_rttm_identical_to_pass1')} |")
    for v in VARIANTS:
        r = V.get(v["id"]) or {}
        d = r.get("autocast_diagnosis")
        if d:
            L.append("")
            L.append(f"Autocast diagnosis for `{v['id']}` (first 10 s of {WARMUP_URI}, {d.get('dtype')}): fbank fp32 finite fraction {d.get('fbank_fp32_finite_fraction')}; "
                     f"fbank under autocast finite fraction {d.get('fbank_under_autocast', {}).get('finite_fraction')} (dtype {d.get('fbank_under_autocast', {}).get('dtype')}); "
                     f"PR #1996 boundary `model.forward_frames` under autocast finite fraction {d.get('model_forward_frames_under_autocast (PR #1996 boundary, includes compute_fbank)', {}).get('finite_fraction')}; "
                     f"fork boundary (`resnet.forward_frames` on an fp32 fbank under autocast) finite fraction "
                     f"{d.get('resnet_forward_frames_under_autocast_on_fp32_fbank (fork boundary)', {}).get('finite_fraction')}, max abs diff vs fp32 frames "
                     f"{fmt(d.get('resnet_forward_frames_under_autocast_on_fp32_fbank (fork boundary)', {}).get('max_abs_diff_vs_fp32_frames'), 4)}, 1-cos "
                     f"{d.get('resnet_forward_frames_under_autocast_on_fp32_fbank (fork boundary)', {}).get('one_minus_cos_vs_fp32_frames')}.")
    L.append("")
    L.append("## File-path pass (undecoded input, one instrumented pass; s per audio hour)")
    L.append("")
    L.append("| variant | seg s/h (incl. decode where it happens there) | emb s/h | clust+recon s/h | other s/h | total s/h | Audio.crop calls (in-memory?) | model.forward / resnet.forward_frames calls | RTTM = in-memory |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        vid = v["id"]
        r = V.get(vid)
        if not r or r.get("status") != "ok" or not r.get("file_path_pass"):
            continue
        fp = r["file_path_pass"]
        st = fp.get("stages_s_per_h", {})
        other = (st.get("count_s") or 0) + (st.get("tail_s") or 0)
        c = fp.get("counters", {})
        crop = c.get("audio_crop", {})
        L.append(f"| {vid} | {fmt(st.get('seg_s'), 2)} | {fmt(st.get('emb_s'), 2)} | {fmt(st.get('clu_s'), 2)} | {fmt(other, 2)} | **{fmt(fp.get('total_s_per_h'), 2)}** | "
                 f"{crop.get('calls', 0)} ({crop.get('in_memory')}) | {c.get('model_forward', {}).get('calls', 0)} / {c.get('resnet_forward_frames', {}).get('calls', 0)} | "
                 f"{r.get('file_path_rttm_identical_to_in_memory')} |")
    # ---- identity / DER details
    L.append("")
    L.append("## RTTM identity and DER vs stock (tier 7 + smoke_v2 5)")
    L.append("")
    for v in VARIANTS:
        vid = v["id"]
        ident = A.get("identity_vs_stock", {}).get(vid)
        der = A.get("der", {}).get(vid, {})
        if not ident:
            continue
        sm_ev = ((V.get(vid) or {}).get("smoke_pass") or {}).get("emb_vs_stock")
        smtxt = (f"; smoke embeddings vs stock: max abs diff {sm_ev.get('max_abs_diff'):.2e}, max 1-cos {sm_ev.get('max_one_minus_cos'):.2e}, "
                 f"rows NaN only in variant {sm_ev.get('n_rows_nan_variant_only')}") if sm_ev and sm_ev.get("max_abs_diff") is not None else ""
        L.append(f"- **{vid}**: tier {ident['tier']['identical']}/{ident['tier']['n']} identical, smoke {ident['smoke']['identical']}/{ident['smoke']['n']} identical"
                 + (f", missing {ident['missing']}" if ident["missing"] else "") + smtxt + ".")
        for d in ident["tier"]["differ"] + ident["smoke"]["differ"]:
            row = next((x for x in der.get("per_file", []) if x["uri"] == d["uri"]), {})
            L.append(f"  - {d['uri']}: {d['n_segments_differ']} differing RTTM lines ({d['n_segments']} vs {d['n_segments_stock']} segments), "
                     f"speakers {d['n_speakers']} vs {d['n_speakers_stock']}, DER vs stock-as-ref {fmt(row.get('der_vs_stock_as_ref'), 3)} %"
                     + (f", DER c0 {fmt(row.get('der_c0'), 3)} vs stock {fmt(row.get('der_c0_stock'), 3)} (delta {row.get('der_c0_delta'):+.3f})" if row.get("der_c0") is not None else ""))
    # ---- per-pass totals
    L.append("")
    L.append("## Per-pass totals (s/h) and GPU state")
    L.append("")
    L.append("| variant | per-pass total s/h | load s | identical across passes | GPU quiet before | quiet during passes | idle mem MB | block util mean % | wall s |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for v in VARIANTS:
        vid = v["id"]
        r = V.get(vid)
        res = results["variants"].get(vid, {})
        if not r or r.get("status") != "ok":
            L.append(f"| {vid} | {res.get('status', 'not run')} | | | | | | | |")
            continue
        L.append(f"| {vid} | {', '.join(fmt(x, 2) for x in r['per_pass_total_s_per_h'])} | {fmt(r.get('load_s'), 1)} | {r.get('identical_across_passes')} | "
                 f"{r.get('gpu_quiet_before')} | {r.get('all_measured_passes_quiet')} | {fmt(r.get('nvidia_smi_idle_mb'), 0)} | {fmt(r.get('gpu_util_mean_block'), 0)} | {fmt(res.get('wall_s'), 0)} |")
    # ---- per-file medians
    L.append("")
    L.append("## Per-file median seconds (in-memory, hook-free passes)")
    L.append("")
    uris = [f["uri"] for f in results["files"]]
    L.append("| variant | " + " | ".join(f"{u} ({f['audio_s'] / 60:.0f} min)" for u, f in zip(uris, results["files"])) + " |")
    L.append("|---|" + "---|" * len(uris))
    for v in VARIANTS:
        r = V.get(v["id"])
        if not r or r.get("status") != "ok":
            continue
        L.append(f"| {v['id']} | " + " | ".join(fmt(r["per_file"].get(u, {}).get("median_s"), 2) for u in uris) + " |")
    notes = A.get("notes", [])
    if notes:
        L.append("")
        L.append("Notes: " + "; ".join(notes))
    L.append("")
    L.append("Raw per-pass timings, stage splits, counters, GPU samples, environment, patch provenance: `results.json`; worker logs: `logs/`; RTTMs: `rttm/<variant>/{tier,smoke}/`.")
    return "\n".join(L) + "\n"


# ============================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="compare_upstream_prs.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="driver: run every variant (or --only) and write the experiment folder")
    r.add_argument("--passes", type=int, default=sp.DEFAULT_PASSES)
    r.add_argument("--only", default=None, help="comma-separated variant ids")
    r.add_argument("--subset", default=None, help="comma-separated tier uris (smoke tests only; not the protocol)")
    r.add_argument("--exclude-corpus", default=None, help="comma-separated corpora to drop from the tier AND the smoke list, e.g. 'private'")
    r.add_argument("--subset-smoke", action="store_true", help="apply --subset to the smoke list as well (default: full smoke list)")
    r.add_argument("--no-smoke", action="store_true")
    r.add_argument("--no-file-path", action="store_true")
    r.add_argument("--data-root", default=None)
    r.add_argument("--out-root", default=None, help="default pyannote_work/experiments")
    r.add_argument("--stamp", default=None)
    r.add_argument("--resume", default=None)
    r.add_argument("--redo", action="store_true")
    r.add_argument("--allow-few-passes", action="store_true")
    r.set_defaults(func="run")
    w = sub.add_parser("worker", help=argparse.SUPPRESS)
    w.add_argument("--variant", required=True)
    w.add_argument("--files", required=True)
    w.add_argument("--smoke", default=None)
    w.add_argument("--out", required=True)
    w.add_argument("--passes", type=int, default=sp.DEFAULT_PASSES)
    w.add_argument("--warmup-uri", default=WARMUP_URI)
    w.add_argument("--rttm-out", default=None)
    w.add_argument("--emb-save", default=None, help="save the instrumented-pass embedding arrays (stock only)")
    w.add_argument("--emb-ref", default=None, help="stock embedding arrays to compare against")
    w.add_argument("--no-file-path", action="store_true")
    w.set_defaults(func="worker")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    if a.func == "worker":
        return worker(a)
    if a.passes < 3 and not a.allow_few_passes:
        raise SystemExit("the protocol needs >= 3 measured passes (use --allow-few-passes for smoke tests)")
    return Driver(a).run()


if __name__ == "__main__":
    sys.exit(main())
