"""End-to-end speed protocol (task C7; ``docs/REPORT_FULL.md`` section 4.5) - driver + per-venv workers in one file.

Driver (pinned venv, stdlib only; run from ``Sound_Process/``)::

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/speed_protocol.py run \\
        [--passes 5] [--only BLOCK,...] [--skip BLOCK,...] [--subset URI,...] [--out-root DIR] [--resume DIR]

It writes ``<out-root>/<YYYYMMDD-HHMM>_p10_speed_protocol/`` with ``speed.json`` (every raw timing, GPU-state
snapshots and 1 Hz samples, environment), ``summary.md``, ``raw/<block>.json``, ``logs/<block>.log``,
``work/rttm/<block>/`` + ``work/spans/<block>/`` (cascade inputs) and ``env/*_freeze.txt``.

Protocol (binding, REPORT_FULL section 4.5): the speed tier = the 7 files of ``data/{ami,voxconverse,private}/lists/speed.lst``
(2.95 h). Per system: load once, one warm-up (the shortest file ``hycgx`` and, for the end-to-end systems, the first
60 s of VC Coach R1 so that both language paths are warm), then ``--passes`` (>= 3, default 5) measured passes over
the whole tier, CUDA-synchronised at every stage boundary, **audio pre-decoded in memory**: each system runs its own
``run()`` code path with the audio decode replaced by a lookup of the pre-decoded waveform
(``wpf.pipeline.load_audio`` / ``whisperx.load_audio`` / DiariZen's ``torchaudio.load``), so stage boundaries and
synchronisation are exactly the pipelines' own. Reported: per-stage seconds per audio hour (pooled over the tier,
median over passes), total s/h as the median over passes with a bootstrap 95 % CI over files x passes (files
resampled with replacement, one random pass per drawn file, 9999 resamples), torch ``max_memory_allocated`` (per
file, max over the block) AND the nvidia-smi device ``memory.used`` peak sampled at 1 Hz during the block minus the
idle baseline sampled just before launch (per-process figures are unavailable in WDDM mode; CTranslate2 memory is
invisible to torch, which is why the second number exists). Outputs must be identical across passes (RTTM md5, word
/ segment / text md5, counts) - checked and reported. Languages: ``en`` for the English files, ``zh`` for VC Coach
R1, for ours and the whisperX baselines alike. File-path (undecoded input, one pass) and cold start (fresh
process; process start -> first result incl. imports + model load, then the rest of the tier) are reported
separately for ``ours-wordassign`` and ``whisperx-pyannote31``.

GPU hygiene: before every block the driver requires utilisation <= 5 % and no python compute process (nvidia-smi);
otherwise it waits 60 s and re-checks (max 15 min). During a block it samples utilisation / memory / compute
processes; a measured pass during which a foreign python process held the GPU is flagged and the block is re-run
once. Every snapshot is stored.

Blocks (one process each): ``ours-wordassign`` (+ file-path pass), ``ours-wordassign-vadfilter``,
``whisperx-pyannote31`` (+ file-path pass), ``whisperx-community1``, diarization-only ``diar-fork-fast``,
``diar-community1-stock`` (``fast_embeddings=False``, shipped config), ``diar-pyannote31``, ``diar-diarizen-v2``
(venv_baselines), Paraformer-large per diarized span (merge-gap 1.0, batch 32, dither 0) ``para-on-fork`` and
``para-on-diarizen`` (venv_baselines), ``cold-ours-wordassign``, ``cold-whisperx-pyannote31``. The cascades
``ours-segasr-para`` = diar-fork-fast + para-on-fork and ``diarizen-large-para`` = diar-diarizen-v2 + para-on-diarizen
are sums of separate runs (two venvs), pass k + pass k.

Workers are started by the driver as ``python speed_protocol.py worker --kind ... --files files.json --out raw.json``.
"""
from __future__ import annotations

import time

T_SCRIPT_START = time.time()  # cold-start anchor: first statement after the future import

import argparse  # noqa: E402
import datetime as _dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import random  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import wave  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any, Callable, Optional  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SOUND_PROCESS = REPO_ROOT.parents[1]

PROTOCOL_VERSION = "C7 speed protocol v1 (2026-10-01)"
DEFAULT_PASSES = 5
WARMUP_URI = "hycgx"            # shortest tier file (250 s, en)
WARMUP_ZH_URI = "private_rec_r1"    # first WARMUP_ZH_S seconds warm the zh decoding / alignment path
WARMUP_ZH_S = 60.0
MERGE_GAP_S = 1.0               # cascade standard (TASKS.md lead decision)
PARAFORMER_BATCH = 32
GPU_QUIET_UTIL = 5.0
GPU_WAIT_S = 60.0
GPU_MAX_WAIT_S = 900.0
SAMPLE_INTERVAL_S = 1.0
BOOT_N = 9999
BOOT_SEED = 20261001
SR = 16000

#: speed tier: (corpus, subset, list, wav dir candidates)
TIER = (
    ("ami", "test", "ami/lists/speed.lst", ("ami/wav/test",)),
    ("voxconverse", "dev", "voxconverse/lists/speed.lst", ("voxconverse/wav/dev",)),
    ("private", "test", "private/lists/speed.lst", ("private/wav", "private/wav/test")),
)
LANGUAGES = {"private_rec_r1": "zh"}  # everything else: en
DEFAULT_LANGUAGE = "en"


def venv_python(venv_dir: Path, env_key: str) -> Path:
    """Interpreter of ``venv_dir`` on this OS (``Scripts/python.exe`` on Windows, ``bin/python`` elsewhere); the environment
    variable ``env_key`` overrides it -- the same overrides as ``wpf.segasr.default_pythons`` (WPF_PYTHON_PINNED /
    WPF_PYTHON_BASELINES). Used by the R1 / R3 / R4 drivers (E10, 2026-11-05: Linux runs on the RTX PRO 6000)."""
    bindir, exe = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return Path(os.environ.get(env_key) or venv_dir / bindir / exe)


def parse_excluded(spec: Optional[str]) -> set[str]:
    """``--exclude-corpus private,...`` -> {"private", ...} (E9/E10: the paper's speed tier is the public files only)."""
    return {c.strip() for c in (spec or "").split(",") if c.strip()}

BLOCKS: list[dict[str, Any]] = [
    {"id": "ours-wordassign", "kind": "ours", "venv": "pinned", "args": ["--vad-mode", "chunk"], "file_path_pass": True},
    {"id": "ours-wordassign-vadfilter", "kind": "ours", "venv": "pinned", "args": ["--vad-mode", "filter"]},
    {"id": "whisperx-pyannote31", "kind": "whisperx", "venv": "pinned", "args": ["--diarization", "pyannote31"], "file_path_pass": True},
    {"id": "whisperx-community1", "kind": "whisperx", "venv": "pinned", "args": ["--diarization", "community1"]},
    {"id": "diar-fork-fast", "kind": "diar", "venv": "pinned", "args": ["--variant", "fork"], "rttm_out": True},
    {"id": "diar-community1-stock", "kind": "diar", "venv": "pinned", "args": ["--variant", "stock"]},
    {"id": "diar-pyannote31", "kind": "diar", "venv": "pinned", "args": ["--variant", "pyannote31"]},
    {"id": "diar-diarizen-v2", "kind": "diarizen", "venv": "baselines", "args": [], "rttm_out": True},
    {"id": "para-on-fork", "kind": "paraformer", "venv": "baselines", "args": [], "spans_from": "diar-fork-fast"},
    {"id": "para-on-diarizen", "kind": "paraformer", "venv": "baselines", "args": [], "spans_from": "diar-diarizen-v2"},
    {"id": "cold-ours-wordassign", "kind": "cold", "venv": "pinned", "args": ["--system", "ours-wordassign"]},
    {"id": "cold-whisperx-pyannote31", "kind": "cold", "venv": "pinned", "args": ["--system", "whisperx-pyannote31"]},
]
BLOCK_BY_ID = {b["id"]: b for b in BLOCKS}
E2E_BLOCKS = ("ours-wordassign", "ours-wordassign-vadfilter", "whisperx-pyannote31", "whisperx-community1")
DIAR_BLOCKS = ("diar-fork-fast", "diar-community1-stock", "diar-pyannote31", "diar-diarizen-v2")
DIAR_LABELS = {"diar-fork-fast": "community-1 fork fast path (fast_embeddings=True, seg batch 128) = ours",
               "diar-community1-stock": "community-1 stock (fast_embeddings=False, shipped config == 4.0.7)",
               "diar-pyannote31": "pyannote/speaker-diarization-3.1",
               "diar-diarizen-v2": "DiariZen wavlm-large-s80-md-v2 (venv_baselines)"}
CASCADES = {"ours-segasr-para": ("diar-fork-fast", "para-on-fork"),
            "diarizen-large-para": ("diar-diarizen-v2", "para-on-diarizen")}
E2E_STAGES = ("asr_s", "diar_s", "assign_s", "ident_s")


# ============================================================================================ small helpers
def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def md5_text(s: str | bytes) -> str:
    return hashlib.md5(s.encode("utf-8") if isinstance(s, str) else bytes(s)).hexdigest()


def json_md5(obj: Any) -> str:
    return md5_text(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")))


def sha256_file(path: Path) -> Optional[str]:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fp:
            for block in iter(lambda: fp.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest()
    except OSError:
        return None


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=1, default=str)
        fp.write("\n")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with open(path, encoding="utf-8") as fp:
        return json.load(fp)


def wav_info(path: Path) -> dict[str, Any]:
    with wave.open(str(path), "rb") as w:
        n, rate, ch, width = w.getnframes(), w.getframerate(), w.getnchannels(), w.getsampwidth()
    return {"duration_s": n / rate, "sample_rate": rate, "channels": ch, "sample_width": width}


def fmt(x: Any, nd: int = 1) -> str:
    if x is None:
        return "n/a"
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


# ============================================================================================ tier
def resolve_tier(data_root: Path, subset: Optional[set[str]] = None,
                 exclude: Optional[set[str]] = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """-> (files, lists). ``files``: ``{uri, corpus, subset, wav, language, audio_s}`` in list order. Corpora in ``exclude``
    are skipped entirely (their list file need not exist)."""
    files: list[dict[str, Any]] = []
    lists: list[dict[str, Any]] = []
    for corpus, sub, lst_rel, wav_dirs in TIER:
        if exclude and corpus in exclude:
            continue
        lst = data_root / lst_rel
        if not lst.is_file():
            raise FileNotFoundError(f"speed list not found: {lst}")
        uris = [ln.split("#", 1)[0].strip() for ln in lst.read_text(encoding="utf-8").splitlines()]
        uris = [u.split()[0] for u in uris if u]
        lists.append({"corpus": corpus, "subset": sub, "path": str(lst), "sha256": sha256_file(lst),
                      "sha256_lf": hashlib.sha256(lst.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), "uris": uris})
        for uri in uris:
            if subset and uri not in subset:
                continue
            wav = next((data_root / d / f"{uri}.wav" for d in wav_dirs if (data_root / d / f"{uri}.wav").is_file()), None)
            if wav is None:
                raise FileNotFoundError(f"wav for {corpus}/{uri} not found under {[str(data_root / d) for d in wav_dirs]}")
            info = wav_info(wav)
            if info["sample_rate"] != SR or info["channels"] != 1 or info["sample_width"] != 2:
                raise ValueError(f"{wav}: expected 16 kHz mono PCM16, got {info}")
            files.append({"uri": uri, "corpus": corpus, "subset": sub, "wav": str(wav.resolve()).replace("\\", "/"),
                          "language": LANGUAGES.get(uri, DEFAULT_LANGUAGE), "audio_s": info["duration_s"],
                          "wav_sha256": None})
    if not files:
        raise ValueError("no tier files selected")
    return files, lists


# ============================================================================================ GPU state
def nvidia_smi(args: list[str]) -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    rows = []
    for ln in out.splitlines():
        ln = ln.strip()
        if ln and not ln.lower().startswith("no running"):
            rows.append([c.strip() for c in ln.split(",")])
    return rows


def gpu_query() -> dict[str, Any]:
    rows = nvidia_smi(["--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm",
                       "--format=csv,noheader,nounits"])
    r = rows[0] if rows else []
    def _f(i: int) -> Optional[float]:
        try:
            return float(r[i])
        except (IndexError, ValueError):
            return None
    return {"t": time.time(), "util": _f(0), "mem_mb": _f(1), "mem_total_mb": _f(2), "temp_c": _f(3), "sm_mhz": _f(4)}


def gpu_compute_apps() -> list[dict[str, Any]]:
    rows = nvidia_smi(["--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"])
    apps = []
    for r in rows:
        if len(r) < 2:
            continue
        try:
            pid = int(r[0])
        except ValueError:
            continue
        apps.append({"pid": pid, "name": r[1], "used_memory": r[2] if len(r) > 2 else None})
    return apps


def python_apps(apps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [a for a in apps if "python" in a["name"].lower()]


def gpu_snapshot() -> dict[str, Any]:
    q = gpu_query()
    apps = gpu_compute_apps()
    q["python_procs"] = python_apps(apps)
    q["n_compute_apps_listed"] = len(apps)
    q["when"] = now_iso()
    return q


class GpuSampler(threading.Thread):
    """1 Hz nvidia-smi sampler (utilisation + memory every sample, compute processes every other sample)."""

    def __init__(self, interval: float = SAMPLE_INTERVAL_S):
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict[str, Any]] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        n = 0
        while not self._stop_event.is_set():
            q = gpu_query()
            if n % 2 == 0:
                q["python_pids"] = [a["pid"] for a in python_apps(gpu_compute_apps())]
            self.samples.append(q)
            n += 1
            self._stop_event.wait(self.interval)

    def stop(self) -> list[dict[str, Any]]:
        self._stop_event.set()
        self.join(timeout=30)
        return self.samples


def wait_for_quiet_gpu(log: Callable[[str], None], max_wait_s: float = GPU_MAX_WAIT_S) -> tuple[bool, list[dict[str, Any]]]:
    """Two consecutive snapshots 1 s apart with util <= 5 % and no python compute process; else wait 60 s (max 15 min)."""
    deadline = time.time() + max_wait_s
    snaps: list[dict[str, Any]] = []
    while True:
        s1 = gpu_snapshot()
        time.sleep(1.0)
        s2 = gpu_snapshot()
        snaps += [s1, s2]
        busy = []
        for s in (s1, s2):
            if s["util"] is None or s["util"] > GPU_QUIET_UTIL:
                busy.append(f"util {s['util']} %")
            if s["python_procs"]:
                busy.append("python procs " + ", ".join(f"{p['pid']} {Path(p['name']).name}" for p in s["python_procs"]))
        if not busy:
            return True, snaps
        if time.time() > deadline:
            log(f"GPU still busy after {max_wait_s:.0f} s ({'; '.join(busy)})")
            return False, snaps
        log(f"GPU busy ({'; '.join(sorted(set(busy)))}); waiting {GPU_WAIT_S:.0f} s")
        time.sleep(GPU_WAIT_S)


def analyze_gpu(samples: list[dict[str, Any]], raw: Optional[dict[str, Any]], idle_mem_mb: Optional[float],
                own_pids: set[int], t_launch: float, t_exit: float) -> dict[str, Any]:
    def window(t0: float, t1: float) -> dict[str, Any]:
        inside = [s for s in samples if t0 - 1.5 <= s["t"] <= t1 + 1.5]
        mems = [s["mem_mb"] for s in inside if s.get("mem_mb") is not None]
        utils = [s["util"] for s in inside if s.get("util") is not None]
        pids: set[int] = set()
        for s in inside:
            pids |= set(s.get("python_pids") or [])
        foreign = sorted(pids - own_pids)
        peak = max(mems) if mems else None
        return {"n_samples": len(inside), "mem_peak_mb": peak,
                "mem_peak_delta_mb": (peak - idle_mem_mb) if (peak is not None and idle_mem_mb is not None) else None,
                "util_mean": round(sum(utils) / len(utils), 1) if utils else None, "util_max": max(utils) if utils else None,
                "python_pids_seen": sorted(pids), "foreign_python_pids": foreign, "quiet": not foreign}

    out: dict[str, Any] = {"idle_mem_mb": idle_mem_mb, "own_pids": sorted(own_pids), "n_samples": len(samples),
                           "block": window(t_launch, t_exit), "per_pass": [], "file_path_pass": None, "samples": samples}
    if raw:
        for p in raw.get("passes", []):
            out["per_pass"].append({"index": p["index"], **window(p["t_start"], p["t_end"])})
        fp = raw.get("file_path_pass")
        if fp:
            out["file_path_pass"] = window(fp["t_start"], fp["t_end"])
    out["all_measured_passes_quiet"] = all(p["quiet"] for p in out["per_pass"]) if out["per_pass"] else out["block"]["quiet"]
    return out


# ============================================================================================ environment
def collect_environment(pythons: dict[str, Path], exp_dir: Path, lists: list[dict[str, Any]]) -> dict[str, Any]:
    from wpf.env import git_state

    gpu = nvidia_smi(["--query-gpu=name,driver_version,memory.total,compute_mode,pstate", "--format=csv,noheader"])
    env: dict[str, Any] = {
        "protocol": PROTOCOL_VERSION,
        "host": {"platform": platform.platform(), "machine": platform.machine(), "cpu_count": os.cpu_count(),
                 "processor": platform.processor()},
        "gpu": {"nvidia_smi": gpu[0] if gpu else None,
                "note": "nvidia-smi cannot report per-process memory in WDDM mode; the second VRAM number is the device "
                        "memory.used peak during the block minus the idle baseline sampled before launch"},
        "pythons": {}, "git": {}, "lists": lists,
        "env_vars": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "PYANNOTE_METRICS_ENABLED", "PYANNOTE_FFMPEG_DLL_DIR",
                                                    "PYTHONIOENCODING", "CUDA_VISIBLE_DEVICES")},
    }
    (exp_dir / "env").mkdir(parents=True, exist_ok=True)
    for label, py in pythons.items():
        info: dict[str, Any] = {"path": str(py)}
        try:
            info["version"] = subprocess.run([str(py), "-c", "import sys; print(sys.version.split()[0])"], capture_output=True,
                                             text=True, timeout=60).stdout.strip()
            freeze = subprocess.run([str(py), "-m", "pip", "freeze"], capture_output=True, text=True, timeout=300).stdout
            fp = exp_dir / "env" / f"{label}_freeze.txt"
            fp.write_text(freeze, encoding="utf-8")
            info["pip_freeze_sha256"] = hashlib.sha256(freeze.encode("utf-8")).hexdigest()
            info["pip_freeze_file"] = str(fp.relative_to(exp_dir)).replace("\\", "/")
        except (OSError, subprocess.TimeoutExpired) as exc:
            info["error"] = repr(exc)
        env["pythons"][label] = info
    for label, path in (("release_repo", REPO_ROOT), ("pyannote_fork", SOUND_PROCESS / "pyannote_work" / "upstream" / "pyannote-audio"),
                        ("pyannote_work", SOUND_PROCESS / "pyannote_work")):
        env["git"][label] = {"path": str(path), **git_state(path)}
    return env


# ============================================================================================ statistics
def bootstrap_ci(T: dict[str, list[float]], D: dict[str, float], n: int = BOOT_N, seed: int = BOOT_SEED) -> tuple[float, float]:
    """95 % CI of pooled s/h: resample files with replacement, one random pass per drawn file."""
    uris = list(T)
    F = len(uris)
    rng = random.Random(seed)
    vals = []
    for _ in range(n):
        num = den = 0.0
        for _ in range(F):
            u = uris[rng.randrange(F)]
            runs = T[u]
            num += runs[rng.randrange(len(runs))]
            den += D[u]
        vals.append(num / den * 3600.0)
    vals.sort()
    lo = vals[max(0, int(round(0.025 * (n - 1))))]
    hi = vals[min(n - 1, int(round(0.975 * (n - 1))))]
    return lo, hi


def block_stats(raw: dict[str, Any], stage_keys: tuple[str, ...], total_key: str = "total_s") -> dict[str, Any]:
    """Pooled s/h per stage (median over passes), total median + bootstrap CI, per-file medians, torch peak."""
    passes = raw.get("passes") or []
    files = raw["files"]
    if not passes:
        return {"error": "no measured passes"}
    D = {f["uri"]: float(f["audio_s"]) for f in files}
    hours = sum(D.values()) / 3600.0
    uris = [f["uri"] for f in files]
    T = {u: [] for u in uris}
    stage_sph: dict[str, list[float]] = {k: [] for k in (*stage_keys, total_key)}
    for p in passes:
        by_uri = {e["uri"]: e for e in p["files"]}
        for u in uris:
            T[u].append(float(by_uri[u][total_key]))
        for k in stage_sph:
            stage_sph[k].append(sum(float(by_uri[u].get(k) or 0.0) for u in uris) / hours)
    lo, hi = bootstrap_ci(T, D)
    per_file = {}
    for u in uris:
        med = statistics.median(T[u])
        per_file[u] = {"audio_s": D[u], "runs_s": T[u], "median_s": med, "s_per_h": med / D[u] * 3600.0}
    peaks = [float(e.get("peak_vram_mb") or 0.0) for p in passes for e in p["files"]]
    return {
        "n_passes": len(passes), "n_files": len(uris), "audio_h": hours,
        "per_pass_total_s_per_h": stage_sph[total_key],
        "total_s_per_h_median": statistics.median(stage_sph[total_key]),
        "total_s_per_h_ci95": [lo, hi],
        "total_s_per_h_min_max": [min(stage_sph[total_key]), max(stage_sph[total_key])],
        "stages_s_per_h_median": {k: statistics.median(v) for k, v in stage_sph.items() if k != total_key},
        "per_pass_stages_s_per_h": {k: v for k, v in stage_sph.items() if k != total_key},
        "per_file": per_file,
        "torch_peak_vram_mb": max(peaks) if peaks else None,
    }


def cascade_raw(diar_raw: dict[str, Any], para_raw: dict[str, Any]) -> dict[str, Any]:
    """Synthetic raw record whose pass k = diar pass k + Paraformer pass k (per file)."""
    K = min(len(diar_raw["passes"]), len(para_raw["passes"]))
    uris = [f["uri"] for f in diar_raw["files"]]
    passes = []
    for k in range(K):
        d = {e["uri"]: e for e in diar_raw["passes"][k]["files"]}
        a = {e["uri"]: e for e in para_raw["passes"][k]["files"]}
        entries = []
        for u in uris:
            entries.append({"uri": u, "diar_s": d[u]["diar_s"], "asr_s": a[u]["asr_s"], "assign_s": 0.0, "ident_s": 0.0,
                            "total_s": d[u]["diar_s"] + a[u]["asr_s"],
                            "peak_vram_mb": max(float(d[u].get("peak_vram_mb") or 0), float(a[u].get("peak_vram_mb") or 0))})
        passes.append({"index": k, "files": entries})
    return {"files": diar_raw["files"], "passes": passes}


# ============================================================================================ driver
class Driver:
    def __init__(self, a: argparse.Namespace):
        from wpf.env import find_work_dir
        from wpf.segasr import default_pythons

        self.a = a
        work = find_work_dir()
        if work is None:
            raise FileNotFoundError("pyannote_work/ not found (run from Sound_Process/ or set WPF_WORK_DIR)")
        self.work = work
        self.data_root = Path(a.data_root).resolve() if a.data_root else work / "data"
        self.pythons = default_pythons()
        for label, py in self.pythons.items():
            if not py.is_file():
                raise FileNotFoundError(f"{label} interpreter not found: {py}")
        subset = set(a.subset.split(",")) if a.subset else None
        self.excluded = parse_excluded(getattr(a, "exclude_corpus", None))
        self.files, self.lists = resolve_tier(self.data_root, subset, self.excluded)
        if a.resume:
            self.exp_dir = Path(a.resume).resolve()
            self.speed = read_json(self.exp_dir / "speed.json")
        else:
            root = Path(a.out_root).resolve() if a.out_root else work / "experiments"
            stamp = a.stamp or _dt.datetime.now().strftime("%Y%m%d-%H%M")
            self.exp_dir = root / f"{stamp}_p10_speed_protocol"
            if self.exp_dir.exists():
                raise FileExistsError(f"experiment folder exists: {self.exp_dir}")
            self.exp_dir.mkdir(parents=True)
            self.speed = None
        for sub in ("raw", "logs", "work", "env"):
            (self.exp_dir / sub).mkdir(exist_ok=True)
        self.log_path = self.exp_dir / "log.txt"
        self.files_json = self.exp_dir / "files.json"
        write_json(self.files_json, self.files)

    # ------------------------------------------------------------------------------ logging
    def log(self, msg: str) -> None:
        line = f"{now_iso()} {msg}"
        print(line, flush=True)
        with open(self.log_path, "a", encoding="utf-8") as fp:
            fp.write(line + "\n")

    def save(self) -> None:
        write_json(self.exp_dir / "speed.json", self.speed)

    # ------------------------------------------------------------------------------ blocks
    def selected_blocks(self) -> list[dict[str, Any]]:
        only = set(self.a.only.split(",")) if self.a.only else None
        skip = set(self.a.skip.split(",")) if self.a.skip else set()
        blocks = [b for b in BLOCKS if (only is None or b["id"] in only) and b["id"] not in skip]
        unknown = (only or set()) - set(BLOCK_BY_ID)
        if unknown:
            raise ValueError(f"unknown block ids: {sorted(unknown)}")
        return blocks

    def worker_cmd(self, block: dict[str, Any], passes: int) -> list[str]:
        py = self.pythons[block["venv"]]
        raw = self.exp_dir / "raw" / f"{block['id']}.json"
        cmd = [str(py), str(Path(__file__).resolve()), "worker", "--kind", block["kind"], "--block", block["id"],
               "--files", str(self.files_json), "--out", str(raw), "--passes", str(passes), "--warmup-uri", WARMUP_URI,
               "--warmup-zh-uri", WARMUP_ZH_URI, "--warmup-zh-s", str(WARMUP_ZH_S)] + list(block.get("args", []))
        if block.get("file_path_pass"):
            cmd.append("--file-path-pass")
        if block.get("rttm_out"):
            cmd += ["--rttm-out", str(self.exp_dir / "work" / "rttm" / block["id"])]
        if block.get("spans_from"):
            cmd += ["--spans", str(self.exp_dir / "work" / "spans" / block["spans_from"])]
        return cmd

    def build_spans(self, source_block: str) -> dict[str, Any]:
        from wpf.baselines.rttm_to_spans import read_rttm, to_spans

        rttm_dir = self.exp_dir / "work" / "rttm" / source_block
        spans_dir = self.exp_dir / "work" / "spans" / source_block
        spans_dir.mkdir(parents=True, exist_ok=True)
        info: dict[str, Any] = {"source_block": source_block, "merge_gap_s": MERGE_GAP_S, "files": {}}
        for f in self.files:
            rttm = rttm_dir / f"{f['uri']}.rttm"
            if not rttm.is_file():
                raise FileNotFoundError(f"RTTM for spans missing: {rttm} (block {source_block} must have run)")
            per_uri = read_rttm(rttm)
            segs = per_uri.get(f["uri"], [])
            spans = to_spans(segs, merge_gap=MERGE_GAP_S)
            (spans_dir / f"{f['uri']}.spans.json").write_text(json.dumps(spans, ensure_ascii=False, indent=1), encoding="utf-8")
            info["files"][f["uri"]] = {"n_rttm_turns": len(segs), "n_spans": len(spans), "rttm_md5": md5_text(rttm.read_bytes())}
        return info

    def run_block_once(self, block: dict[str, Any], passes: int, attempt: int) -> dict[str, Any]:
        from wpf.segasr import subprocess_env

        bid = block["id"]
        quiet, snaps = wait_for_quiet_gpu(self.log)
        idle_mem = snaps[-1].get("mem_mb") if snaps else None
        result: dict[str, Any] = {"block": bid, "kind": block["kind"], "venv": block["venv"], "attempt": attempt,
                                  "gpu_quiet_before": quiet, "gpu_snapshots_before": snaps, "status": None}
        if not quiet:
            result["status"] = "skipped_gpu_busy"
            self.log(f"[{bid}] SKIPPED: GPU not quiet after {GPU_MAX_WAIT_S:.0f} s")
            return result
        cmd = self.worker_cmd(block, passes)
        log_path = self.exp_dir / "logs" / f"{bid}{'' if attempt == 1 else f'.attempt{attempt}'}.log"
        raw_path = Path(cmd[cmd.index("--out") + 1])
        if raw_path.exists():
            raw_path.unlink()
        env = subprocess_env(block["venv"])
        self.log(f"[{bid}] start attempt {attempt} ({block['venv']} venv, {passes} passes); idle GPU mem {idle_mem} MB; log {log_path.name}")
        sampler = GpuSampler()
        sampler.start()
        t_launch = time.time()
        with open(log_path, "a", encoding="utf-8") as lf:
            lf.write(f"# {now_iso()} $ {' '.join(cmd)}\n")
            lf.flush()
            proc = subprocess.Popen(cmd, cwd=str(SOUND_PROCESS), env=env, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
        t_exit = time.time()
        time.sleep(2.0)  # let the context teardown land in the samples
        samples = sampler.stop()
        raw = read_json(raw_path) if raw_path.is_file() else None
        own = {proc.pid}
        if raw and raw.get("pid"):
            own.add(int(raw["pid"]))
        gpu = analyze_gpu(samples, raw, idle_mem, own, t_launch, t_exit)
        result.update({"cmd": cmd, "log": str(log_path.relative_to(self.exp_dir)).replace("\\", "/"), "rc": rc,
                       "t_launch": t_launch, "t_exit": t_exit, "wall_s": t_exit - t_launch,
                       "raw_path": str(raw_path.relative_to(self.exp_dir)).replace("\\", "/") if raw else None,
                       "gpu": gpu, "raw": raw})
        if rc != 0 or raw is None:
            result["status"] = "failed"
            self.log(f"[{bid}] FAILED rc={rc}, raw={'present' if raw else 'missing'}; see {log_path}")
            return result
        result["status"] = "ok"
        ident = raw.get("identical_across_passes")
        self.log(f"[{bid}] done in {t_exit - t_launch:.0f} s; load {fmt(raw.get('load_s'))} s; passes {len(raw.get('passes', []))}; "
                 f"identical outputs: {ident}; GPU quiet during passes: {gpu['all_measured_passes_quiet']}; "
                 f"nvidia-smi peak {fmt(gpu['block']['mem_peak_mb'], 0)} MB (+{fmt(gpu['block']['mem_peak_delta_mb'], 0)} over idle)")
        if ident is False:
            self.log(f"[{bid}] WARNING outputs differ across passes: {json.dumps(raw.get('mismatches'))[:600]}")
        return result

    def run_block(self, block: dict[str, Any]) -> dict[str, Any]:
        passes = 1 if block["kind"] == "cold" else self.a.passes
        if block.get("spans_from"):
            src = self.speed["blocks"].get(block["spans_from"])
            if not src or src.get("status") != "ok":
                return {"block": block["id"], "status": "skipped_missing_source", "source": block["spans_from"]}
            self.speed.setdefault("spans", {})[block["spans_from"]] = self.build_spans(block["spans_from"])
            self.save()
        attempts = []
        for attempt in (1, 2):
            res = self.run_block_once(block, passes, attempt)
            attempts.append(res)
            if res["status"] != "ok":
                break
            if res["gpu"]["all_measured_passes_quiet"]:
                break
            self.log(f"[{block['id']}] a foreign python process held the GPU during a measured pass -> re-running the block once")
        final = attempts[-1]
        if len(attempts) > 1:
            final["previous_attempts"] = [{k: v for k, v in r.items() if k != "raw"} for r in attempts[:-1]]
        return final

    # ------------------------------------------------------------------------------ main
    def run(self) -> int:
        a = self.a
        if self.speed is None:
            self.log(f"experiment {self.exp_dir}")
            self.log(f"tier: {len(self.files)} files, {sum(f['audio_s'] for f in self.files) / 3600:.3f} h; passes {a.passes}")
            env = collect_environment(self.pythons, self.exp_dir, self.lists)
            self.speed = {"exp_id": self.exp_dir.name, "created": now_iso(), "protocol": {
                "version": PROTOCOL_VERSION, "passes": a.passes, "excluded_corpora": sorted(self.excluded),
                "warmup": {"uri": WARMUP_URI, "zh_uri": WARMUP_ZH_URI, "zh_s": WARMUP_ZH_S},
                "merge_gap_s": MERGE_GAP_S, "paraformer_batch": PARAFORMER_BATCH, "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED,
                "scheme": "files resampled with replacement, one random pass per drawn file; pooled s/h"},
                "gpu_quiet_rule": f"util <= {GPU_QUIET_UTIL} % and no python compute process before every block; wait {GPU_WAIT_S:.0f} s, max {GPU_MAX_WAIT_S:.0f} s; "
                                  "a measured pass with a foreign python process on the GPU -> block re-run once",
                "in_memory": "system run() with the audio decode replaced by a lookup of the pre-decoded waveform (see module docstring)",
                "description": __doc__},
                "files": self.files, "environment": env, "blocks": {}, "spans": {}, "summary": None}
            self.save()
        else:
            self.log(f"resuming {self.exp_dir}")
        for block in self.selected_blocks():
            prev = self.speed["blocks"].get(block["id"])
            if prev and prev.get("status") == "ok" and not a.redo:
                self.log(f"[{block['id']}] already done (resume) - skipped")
                continue
            res = self.run_block(block)
            self.speed["blocks"][block["id"]] = res
            self.save()
        self.speed["summary"] = summarize(self.speed)
        self.speed["finished"] = now_iso()
        self.save()
        (self.exp_dir / "summary.md").write_text(render_summary(self.speed), encoding="utf-8", newline="\n")
        self.log(f"summary written: {self.exp_dir / 'summary.md'}")
        return 0


# ============================================================================================ summary
def summarize(speed: dict[str, Any]) -> dict[str, Any]:
    blocks = speed["blocks"]
    summary: dict[str, Any] = {"e2e": {}, "diarization_only": {}, "cascades": {}, "file_path": {}, "cold": {}, "flags": []}

    def gpu_bits(res: dict[str, Any]) -> dict[str, Any]:
        g = res.get("gpu") or {}
        b = g.get("block") or {}
        return {"nvidia_smi_peak_mb": b.get("mem_peak_mb"), "nvidia_smi_peak_delta_mb": b.get("mem_peak_delta_mb"),
                "idle_mem_mb": g.get("idle_mem_mb"), "util_max_during_block": b.get("util_max"),
                "all_measured_passes_quiet": g.get("all_measured_passes_quiet"), "gpu_quiet_before": res.get("gpu_quiet_before")}

    for bid in E2E_BLOCKS:
        res = blocks.get(bid)
        if not res or res.get("status") != "ok":
            summary["e2e"][bid] = {"status": (res or {}).get("status", "not run")}
            continue
        raw = res["raw"]
        st = block_stats(raw, E2E_STAGES)
        extra_keys = ("decode_s", "align_s", "assign_only_s", "chunking_s")
        extras = {}
        hours = st["audio_h"]
        for k in extra_keys:
            vals = [sum(float(e.get(k) or 0.0) for e in p["files"]) / hours for p in raw["passes"] if any(k in e for e in p["files"])]
            if vals:
                extras[k + "_per_h_median"] = statistics.median(vals)
        summary["e2e"][bid] = {"status": "ok", "system": raw.get("system", bid), "describe": raw.get("describe"), **st,
                               "extras": extras, "identical_across_passes": raw.get("identical_across_passes"),
                               "mismatches": raw.get("mismatches"), "languages": {f["uri"]: f["language"] for f in raw["files"]},
                               "load_s": raw.get("load_s"), **gpu_bits(res)}
        if raw.get("identical_across_passes") is False:
            summary["flags"].append(f"{bid}: outputs differ across passes")
        if not (res.get("gpu") or {}).get("all_measured_passes_quiet", True):
            summary["flags"].append(f"{bid}: foreign python process on the GPU during a measured pass")
        fp = raw.get("file_path_pass")
        if fp:
            D = {f["uri"]: f["audio_s"] for f in raw["files"]}
            tot = sum(e["total_s"] for e in fp["files"])
            dec = sum(float(e.get("decode_s") or 0.0) for e in fp["files"])
            summary["file_path"][bid] = {"total_s": tot, "s_per_h": tot / hours, "decode_s": dec, "decode_s_per_h": dec / hours,
                                         "in_memory_median_s_per_h": st["total_s_per_h_median"],
                                         "per_file": {e["uri"]: {"total_s": e["total_s"], "decode_s": e.get("decode_s"), "audio_s": D[e["uri"]],
                                                                  "identical_to_in_memory": e.get("identical_to_in_memory")} for e in fp["files"]},
                                         "decoder": fp.get("decoder"), "gpu": (res.get("gpu") or {}).get("file_path_pass")}
    for bid in DIAR_BLOCKS:
        res = blocks.get(bid)
        if not res or res.get("status") != "ok":
            summary["diarization_only"][bid] = {"status": (res or {}).get("status", "not run")}
            continue
        raw = res["raw"]
        st = block_stats(raw, ("diar_s",))
        summary["diarization_only"][bid] = {"status": "ok", "label": DIAR_LABELS[bid], "describe": raw.get("describe"), **st,
                                            "identical_across_passes": raw.get("identical_across_passes"), "mismatches": raw.get("mismatches"),
                                            "load_s": raw.get("load_s"), **gpu_bits(res)}
        if raw.get("identical_across_passes") is False:
            summary["flags"].append(f"{bid}: outputs differ across passes")
    for cid, (dbid, pbid) in CASCADES.items():
        d, p = blocks.get(dbid), blocks.get(pbid)
        if not d or not p or d.get("status") != "ok" or p.get("status") != "ok":
            summary["cascades"][cid] = {"status": f"missing ({dbid}: {(d or {}).get('status', 'not run')}, {pbid}: {(p or {}).get('status', 'not run')})"}
            continue
        craw = cascade_raw(d["raw"], p["raw"])
        st = block_stats(craw, E2E_STAGES)
        pst = block_stats(p["raw"], ("asr_s",))
        dst = block_stats(d["raw"], ("diar_s",))
        summary["cascades"][cid] = {"status": "ok", "note": "sum of two separate runs (diarization in its venv, Paraformer-large in venv_baselines), pass k + pass k",
                                    "diar_block": dbid, "asr_block": pbid, **st,
                                    "diar_total_s_per_h_median": dst["total_s_per_h_median"], "diar_ci95": dst["total_s_per_h_ci95"],
                                    "asr_total_s_per_h_median": pst["total_s_per_h_median"], "asr_ci95": pst["total_s_per_h_ci95"],
                                    "torch_peak_vram_mb_diar": dst["torch_peak_vram_mb"], "torch_peak_vram_mb_asr": pst["torch_peak_vram_mb"],
                                    "nvidia_smi_peak_delta_mb_diar": gpu_bits(d)["nvidia_smi_peak_delta_mb"],
                                    "nvidia_smi_peak_delta_mb_asr": gpu_bits(p)["nvidia_smi_peak_delta_mb"],
                                    "nvidia_smi_peak_mb_diar": gpu_bits(d)["nvidia_smi_peak_mb"], "nvidia_smi_peak_mb_asr": gpu_bits(p)["nvidia_smi_peak_mb"],
                                    "identical_across_passes": bool(d["raw"].get("identical_across_passes")) and bool(p["raw"].get("identical_across_passes")),
                                    "asr_describe": p["raw"].get("describe"), "spans": speed.get("spans", {}).get(dbid),
                                    "asr_text_note": p["raw"].get("text_note")}
        if p["raw"].get("identical_across_passes") is False:
            summary["flags"].append(f"{pbid}: Paraformer outputs differ across passes")
    for bid in ("cold-ours-wordassign", "cold-whisperx-pyannote31"):
        res = blocks.get(bid)
        if not res or res.get("status") != "ok":
            summary["cold"][bid] = {"status": (res or {}).get("status", "not run")}
            continue
        raw = res["raw"]
        t_launch = res["t_launch"]
        first = raw["files"][0]
        audio_h = sum(f["audio_s"] for f in raw["files"]) / 3600.0
        summary["cold"][bid] = {"status": "ok", "system": raw.get("system"),
                                "first_result_s_from_launch": raw["t_first_result"] - t_launch,
                                "first_result_s_from_script_start": raw["t_first_result"] - raw["t_script_start"],
                                "interpreter_startup_s": raw["t_script_start"] - t_launch,
                                "imports_s": raw["t_imports_done"] - raw["t_script_start"],
                                "load_s": raw["t_loaded"] - raw["t_imports_done"],
                                "first_file": {"uri": first["uri"], "audio_s": first["audio_s"], "total_s": first["total_s"],
                                               "decode_s": first.get("decode_s"), "language": first["language"]},
                                "all_files_s_from_launch": raw["t_all_done"] - t_launch,
                                "cold_tier_s_per_h_incl_load": (raw["t_all_done"] - t_launch) / audio_h,
                                "process_wall_s": res["wall_s"], "per_file": raw["files"], **gpu_bits(res)}
    return summary


def render_summary(speed: dict[str, Any]) -> str:
    S = speed["summary"]
    P = speed["protocol"]
    files = speed["files"]
    hours = sum(f["audio_s"] for f in files) / 3600.0
    L: list[str] = []
    L.append(f"# C7 end-to-end speed protocol - {speed['exp_id']}")
    L.append("")
    tier_desc = ", ".join(f"{f['uri']} {f['audio_s']:.0f} s {f['language']}" for f in files)
    L.append(f"Created {speed['created']}, finished {speed.get('finished', 'n/a')}. {P['version']}. Speed tier: {len(files)} files, "
             f"{hours:.3f} h ({tier_desc}).")
    L.append(f"Warm, in-memory (pre-decoded), CUDA-synchronised; 1 warm-up ({P['warmup']['uri']} + first {P['warmup']['zh_s']:.0f} s of "
             f"{P['warmup']['zh_uri']}) then {P['passes']} measured passes over the tier per system; s/h = pooled seconds per audio hour "
             f"per pass, median over passes; CI95 = bootstrap over files x passes ({P['bootstrap']['n']} resamples). torch peak = "
             f"max over files of torch.cuda.max_memory_allocated (CTranslate2 excluded); nvidia-smi peak = device memory.used sampled at "
             f"1 Hz during the block, reported as delta over the idle baseline sampled before launch (WDDM: no per-process figures) and absolute.")
    env = speed.get("environment", {})
    gpu = (env.get("gpu") or {}).get("nvidia_smi")
    L.append(f"GPU: {', '.join(gpu) if gpu else 'n/a'}; {env.get('host', {}).get('platform')}. Pinned venv python "
             f"{(env.get('pythons') or {}).get('pinned', {}).get('version')}, baselines {(env.get('pythons') or {}).get('baselines', {}).get('version')}; "
             f"fork {((env.get('git') or {}).get('pyannote_fork') or {}).get('commit')}, release repo {((env.get('git') or {}).get('release_repo') or {}).get('commit')}.")
    if S.get("flags"):
        L.append("")
        L.append("**Flags:** " + "; ".join(S["flags"]))
    L.append("")
    L.append("## End-to-end systems (warm, in-memory)")
    L.append("")
    L.append("| system | ASR s/h | diar s/h | attribution s/h | ident s/h | total s/h (median) | CI95 | min-max over passes | torch peak MB | nvidia-smi peak MB (delta idle / abs) | identical outputs | GPU quiet |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for bid in E2E_BLOCKS:
        r = S["e2e"].get(bid, {})
        if r.get("status") != "ok":
            L.append(f"| {bid} | {r.get('status')} | | | | | | | | | | |")
            continue
        st = r["stages_s_per_h_median"]
        ident = "0 (no-regist)" if bid.startswith("ours") else "-"
        attr = fmt(st.get("assign_s"), 2)
        if bid.startswith("whisperx"):
            ex = r.get("extras", {})
            attr += f" (align {fmt(ex.get('align_s_per_h_median'), 2)} + assign {fmt(ex.get('assign_only_s_per_h_median'), 2)})"
        ci = r["total_s_per_h_ci95"]
        mm = r["total_s_per_h_min_max"]
        L.append(f"| {bid} | {fmt(st.get('asr_s'), 2)} | {fmt(st.get('diar_s'), 2)} | {attr} | {ident} | **{fmt(r['total_s_per_h_median'], 2)}** | "
                 f"[{fmt(ci[0], 2)}, {fmt(ci[1], 2)}] | {fmt(mm[0], 2)}-{fmt(mm[1], 2)} | {fmt(r['torch_peak_vram_mb'], 0)} | "
                 f"+{fmt(r['nvidia_smi_peak_delta_mb'], 0)} / {fmt(r['nvidia_smi_peak_mb'], 0)} | {r['identical_across_passes']} | "
                 f"{r['all_measured_passes_quiet']} |")
    L.append("")
    L.append("## Cascades (sum of separate runs: diarization + Paraformer-large per span, merge-gap 1.0 s, batch 32)")
    L.append("")
    L.append("| system | diar s/h [CI95] | ASR s/h [CI95] | total s/h (median of pass sums) | CI95 | torch peak MB (diar / ASR) | nvidia-smi peak delta MB (diar / ASR) | identical outputs |")
    L.append("|---|---|---|---|---|---|---|---|")
    for cid in CASCADES:
        r = S["cascades"].get(cid, {})
        if r.get("status") != "ok":
            L.append(f"| {cid} | {r.get('status')} | | | | | | |")
            continue
        ci = r["total_s_per_h_ci95"]
        L.append(f"| {cid} | {fmt(r['diar_total_s_per_h_median'], 2)} [{fmt(r['diar_ci95'][0], 2)}, {fmt(r['diar_ci95'][1], 2)}] | "
                 f"{fmt(r['asr_total_s_per_h_median'], 2)} [{fmt(r['asr_ci95'][0], 2)}, {fmt(r['asr_ci95'][1], 2)}] | **{fmt(r['total_s_per_h_median'], 2)}** | "
                 f"[{fmt(ci[0], 2)}, {fmt(ci[1], 2)}] | {fmt(r['torch_peak_vram_mb_diar'], 0)} / {fmt(r['torch_peak_vram_mb_asr'], 0)} | "
                 f"+{fmt(r['nvidia_smi_peak_delta_mb_diar'], 0)} / +{fmt(r['nvidia_smi_peak_delta_mb_asr'], 0)} | {r['identical_across_passes']} |")
    L.append("")
    L.append("Paraformer-large is a Mandarin model: on the English tier files its text is not meaningful; the cascade rows are timing-only "
             "(the spans come from the measured diarization RTTMs, merge-gap 1.0 s).")
    L.append("")
    L.append("## Diarization-only (context)")
    L.append("")
    L.append("| system | s/h (median) | CI95 | min-max over passes | torch peak MB | nvidia-smi peak MB (delta idle / abs) | identical RTTM | GPU quiet |")
    L.append("|---|---|---|---|---|---|---|---|")
    for bid in DIAR_BLOCKS:
        r = S["diarization_only"].get(bid, {})
        if r.get("status") != "ok":
            L.append(f"| {DIAR_LABELS[bid]} | {r.get('status')} | | | | | | |")
            continue
        ci = r["total_s_per_h_ci95"]
        mm = r["total_s_per_h_min_max"]
        L.append(f"| {DIAR_LABELS[bid]} | **{fmt(r['total_s_per_h_median'], 2)}** | [{fmt(ci[0], 2)}, {fmt(ci[1], 2)}] | {fmt(mm[0], 2)}-{fmt(mm[1], 2)} | "
                 f"{fmt(r['torch_peak_vram_mb'], 0)} | +{fmt(r['nvidia_smi_peak_delta_mb'], 0)} / {fmt(r['nvidia_smi_peak_mb'], 0)} | "
                 f"{r['identical_across_passes']} | {r['all_measured_passes_quiet']} |")
    L.append("")
    L.append("## File-path (undecoded input, one warm pass) and cold start (fresh process)")
    L.append("")
    L.append("| system | condition | s/h | notes |")
    L.append("|---|---|---|---|")
    for bid, r in S["file_path"].items():
        L.append(f"| {bid} | file-path, warm, 1 pass | {fmt(r['s_per_h'], 2)} | decode {fmt(r['decode_s_per_h'], 2)} s/h ({r.get('decoder')}); "
                 f"in-memory median {fmt(r['in_memory_median_s_per_h'], 2)}; outputs identical to in-memory: "
                 f"{all(v.get('identical_to_in_memory') for v in r['per_file'].values())} |")
    for bid, r in S["cold"].items():
        if r.get("status") != "ok":
            L.append(f"| {bid} | cold | {r.get('status')} | |")
            continue
        ff = r["first_file"]
        L.append(f"| {r.get('system')} | cold: process start -> first result | {fmt(r['first_result_s_from_launch'], 1)} s | "
                 f"first file {ff['uri']} ({ff['audio_s']:.0f} s audio, {ff['language']}): interpreter start {fmt(r['interpreter_startup_s'], 2)} s + imports "
                 f"{fmt(r['imports_s'], 1)} s + model load {fmt(r['load_s'], 1)} s + first file {fmt(ff['total_s'], 1)} s (decode {fmt(ff.get('decode_s'), 2)} s); "
                 f"whole tier cold incl. load {fmt(r['all_files_s_from_launch'], 1)} s = {fmt(r['cold_tier_s_per_h_incl_load'], 2)} s/h |")
    L.append("")
    L.append("## Per-file medians (seconds per file, median over passes; s/h in brackets)")
    L.append("")
    rows = [(bid, S["e2e"].get(bid)) for bid in E2E_BLOCKS] + [(bid, S["diarization_only"].get(bid)) for bid in DIAR_BLOCKS] + \
           [(cid, S["cascades"].get(cid)) for cid in CASCADES]
    rows = [(b, r) for b, r in rows if r and r.get("status") == "ok"]
    L.append("| file (audio s) | " + " | ".join(b for b, _ in rows) + " |")
    L.append("|---|" + "---|" * len(rows))
    for f in files:
        cells = []
        for _, r in rows:
            pf = r["per_file"].get(f["uri"])
            cells.append(f"{fmt(pf['median_s'], 2)} [{fmt(pf['s_per_h'], 1)}]" if pf else "n/a")
        L.append(f"| {f['uri']} ({f['audio_s']:.0f}) | " + " | ".join(cells) + " |")
    L.append("")
    L.append("## GPU state per block")
    L.append("")
    L.append("| block | status | quiet before | idle mem MB | peak mem MB during block | util max % | foreign python pids during measured passes | wall s |")
    L.append("|---|---|---|---|---|---|---|---|")
    for bid, res in speed["blocks"].items():
        g = res.get("gpu") or {}
        b = g.get("block") or {}
        foreign = sorted({p for pp in g.get("per_pass", []) for p in pp.get("foreign_python_pids", [])})
        L.append(f"| {bid} | {res.get('status')} | {res.get('gpu_quiet_before')} | {fmt(g.get('idle_mem_mb'), 0)} | {fmt(b.get('mem_peak_mb'), 0)} | "
                 f"{fmt(b.get('util_max'), 0)} | {foreign or 'none'} | {fmt(res.get('wall_s'), 0)} |")
    L.append("")
    L.append("Raw per-pass timings, GPU samples, environment and commands: `speed.json`; worker logs: `logs/`; cascade RTTMs/spans: `work/`.")
    return "\n".join(L) + "\n"


# ============================================================================================ workers (common)
def _sync(torch: Any) -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _device_used_mb(torch: Any) -> Optional[float]:
    try:
        free, total = torch.cuda.mem_get_info()
        return (total - free) / 2**20
    except Exception:  # noqa: BLE001
        return None


def _torch_info(torch: Any) -> dict[str, Any]:
    info = {"torch": torch.__version__, "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32, "tf32_cudnn": torch.backends.cudnn.allow_tf32,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "num_threads": torch.get_num_threads()}
    return info


def _new_record(a: argparse.Namespace, files: list[dict[str, Any]], venv: str) -> dict[str, Any]:
    return {"block": a.block, "kind": a.kind, "venv": venv, "pid": os.getpid(), "t_script_start": T_SCRIPT_START,
            "t_worker_start": time.time(), "passes_requested": a.passes, "argv": sys.argv,
            "files": [{k: f[k] for k in ("uri", "corpus", "language", "audio_s", "wav")} for f in files],
            "warmup": None, "passes": [], "notes": []}


def _run_passes(rec: dict[str, Any], files: list[dict[str, Any]], run_one: Callable[[dict[str, Any]], dict[str, Any]],
                passes: int, torch: Any) -> None:
    for k in range(passes):
        _sync(torch)
        t_start = time.time()
        p0 = time.perf_counter()
        entries = [run_one(f) for f in files]
        _sync(torch)
        t_end = time.time()
        rec["passes"].append({"index": k, "t_start": t_start, "t_end": t_end, "wall_s": time.perf_counter() - p0, "files": entries,
                              "device_used_mb_after": _device_used_mb(torch),
                              "torch_max_reserved_mb": torch.cuda.max_memory_reserved() / 2**20 if torch.cuda.is_available() else None})
        tot = sum(e["total_s"] for e in entries)
        hours = sum(f["audio_s"] for f in files) / 3600.0
        print(f"[{rec['block']}] pass {k + 1}/{passes}: {tot:.2f} s for {hours:.3f} h = {tot / hours:.2f} s/h", flush=True)


IDENTITY_KEYS = ("rttm_md5", "words_md5", "segments_md5", "text_md5", "n_words", "n_segments", "n_speakers", "n_spans")


def _identity(rec: dict[str, Any]) -> None:
    by_uri: dict[str, list[dict[str, Any]]] = {}
    for p in rec["passes"]:
        for e in p["files"]:
            by_uri.setdefault(e["uri"], []).append({k: e.get(k) for k in IDENTITY_KEYS if k in e})
    mismatches = []
    for u, lst in by_uri.items():
        variants = {json.dumps(x, sort_keys=True) for x in lst}
        if len(variants) > 1:
            mismatches.append({"uri": u, "variants": sorted(variants)})
    rec["identical_across_passes"] = not mismatches
    rec["mismatches"] = mismatches
    rec["t_worker_end"] = time.time()


def _finish(rec: dict[str, Any], out: Path) -> None:
    _identity(rec)
    write_json(out, rec)
    print(f"[{rec['block']}] wrote {out}; identical_across_passes={rec['identical_across_passes']}", flush=True)


def _load_files(a: argparse.Namespace) -> list[dict[str, Any]]:
    return read_json(Path(a.files))


# ============================================================================================ worker: ours
def worker_ours(a: argparse.Namespace) -> int:
    import dataclasses

    from wpf.env import prepare_environment

    prepare_environment()
    import torch

    import wpf.pipeline as wp
    from wpf.audio import load_audio
    from wpf.pipeline import OursWordAssign

    files = _load_files(a)
    rec = _new_record(a, files, "pinned")
    t = time.perf_counter()
    cache = {f["wav"]: load_audio(f["wav"]) for f in files}
    rec["predecode_s"] = time.perf_counter() - t
    rec["predecode"] = {f["uri"]: cache[f["wav"]].describe() for f in files}
    rec["decoder"] = "wpf.audio.load_audio (soundfile, float32 mono 16 kHz)"

    _sync(torch)
    system = OursWordAssign(mode="no-regist", language=files[0]["language"], asr_batch=16, vad_mode=a.vad_mode, device="cuda")
    _sync(torch)
    sm = system._static_meta
    rec.update({"system": system.system, "load_s": system.load_s, "load_breakdown": sm["load_breakdown_s"],
                "describe": {"asr": sm["asr"], "diarization": sm["diarization"]}, "config_hash": sm["config_hash"],
                "versions": sm["versions"], "device": sm["device"], "pyannote_fork": sm["pyannote_fork"], "models": sm["models"],
                "torch_info": _torch_info(torch), "timing_semantics": wp.TIMING_SEMANTICS,
                "in_memory_mechanism": "wpf.pipeline.load_audio replaced by a lookup of the pre-decoded AudioData (same object every pass); "
                                       "run() otherwise unchanged (decode_s measures the lookup)"})

    real_load = wp.load_audio

    def cached_load(path: Any) -> Any:
        return cache[str(path)]

    def run_one(f: dict[str, Any], key: Optional[str] = None, uri: Optional[str] = None) -> dict[str, Any]:
        system.asr.language = f["language"]
        res, rttm, _ = system.run(key or f["wav"], uri or f["uri"])
        tm, meta = res["timing"], res["meta"]
        tb, ai, st = meta["timing_breakdown"], meta["asr_info"], meta["stats"]
        return {"uri": res["uri"], "language": f["language"], "audio_s": res["audio_s"], "asr_s": tm["asr_s"], "diar_s": tm["diar_s"],
                "assign_s": tm["assign_s"], "ident_s": tm["ident_s"], "total_s": tm["total_s"], "decode_s": tb["decode_s"],
                "rttm_s": tb["rttm_s"], "asr_s_inner": tb["asr_s_inner"], "diar_s_inner": tb["diar_s_inner"],
                "chunking_s": ai.get("chunking_s"), "asr_language": ai.get("language"), "duration_after_vad": ai.get("duration_after_vad"),
                "n_asr_segments": ai.get("n_segments"), "peak_vram_mb": tm["peak_vram_mb"], "warm": tm["warm"],
                "n_words": len(res["words"]), "n_segments": len(res["segments"]), "n_speakers": st["n_diar_speakers"],
                "n_diar_turns": st["n_diar_turns"], "assign_counts": st["assign_counts"],
                "rttm_md5": md5_text(rttm), "words_md5": json_md5(res["words"]), "segments_md5": json_md5(res["segments"])}

    wp.load_audio = cached_load
    # warm-up: shortest file (en) + first 60 s of the zh file
    t = time.perf_counter()
    warm: list[dict[str, Any]] = []
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    warm.append(run_one(wu))
    zh = next((f for f in files if f["uri"] == a.warmup_zh_uri), None)
    if zh is not None:
        full = cache[zh["wav"]]
        cache["warmup-zh"] = dataclasses.replace(full, samples=full.samples[: int(a.warmup_zh_s * SR)], path="warmup-zh")
        warm.append(run_one(zh, key="warmup-zh", uri=f"{zh['uri']}_warmup{int(a.warmup_zh_s)}s"))
    rec["warmup"] = {"files": warm, "wall_s": time.perf_counter() - t}
    print(f"[{a.block}] loaded in {system.load_s:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)

    _run_passes(rec, files, run_one, a.passes, torch)

    if a.file_path_pass:
        wp.load_audio = real_load
        _sync(torch)
        t_start = time.time()
        entries = [run_one(f) for f in files]
        _sync(torch)
        ref = {e["uri"]: e for e in rec["passes"][-1]["files"]}
        for e in entries:
            r = ref[e["uri"]]
            e["identical_to_in_memory"] = all(e[k] == r[k] for k in ("rttm_md5", "words_md5", "segments_md5"))
        rec["file_path_pass"] = {"t_start": t_start, "t_end": time.time(), "files": entries, "decoder": rec["decoder"],
                                 "note": "undecoded input: run(wav_path) with the real soundfile decode (decode_s), one warm pass"}
        wp.load_audio = cached_load
    _finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: whisperX
def worker_whisperx(a: argparse.Namespace) -> int:
    from wpf.baselines.whisperx_runner import TIMING_NOTES, WhisperXBaseline, prepare_environment

    prepare_environment()
    import torch
    import whisperx

    files = _load_files(a)
    rec = _new_record(a, files, "pinned")
    t = time.perf_counter()
    cache = {f["wav"]: whisperx.load_audio(f["wav"]) for f in files}
    rec["predecode_s"] = time.perf_counter() - t
    rec["predecode"] = {f["uri"]: {"n_samples": int(len(cache[f["wav"]])), "duration_s": len(cache[f["wav"]]) / SR} for f in files}
    rec["decoder"] = "whisperx.load_audio (ffmpeg CLI subprocess -> float32 16 kHz)"

    _sync(torch)
    baseline = WhisperXBaseline(a.diarization, device="cuda", batch_size=16, language=files[0]["language"], align=True)
    _sync(torch)
    sm = baseline._static_meta
    rec.update({"system": baseline.system, "load_s": baseline.load_s, "load_breakdown": baseline.load_breakdown,
                "describe": {"asr": sm["asr"], "diarization": sm["diarization"]}, "config_hash": sm["config_hash"],
                "versions": sm["versions"], "device": sm["device"], "pyannote_fork": sm["pyannote_fork"], "models": sm["models"],
                "torch_info": _torch_info(torch), "timing_semantics": TIMING_NOTES,
                "in_memory_mechanism": "whisperx.load_audio replaced by a lookup of the pre-decoded float32 array (same object every pass); "
                                       "run() otherwise unchanged (decode_s measures the lookup)",
                "language_note": "per-file language passed to transcribe() via baseline.language (en for the English files, zh for VC Coach); "
                                 "meta.config_hash of the runner reflects the construction language only"})

    real_load = whisperx.load_audio

    def cached_load(path: Any) -> Any:
        return cache[str(path)]

    def run_one(f: dict[str, Any], key: Optional[str] = None, uri: Optional[str] = None) -> dict[str, Any]:
        baseline.language = f["language"]
        res = baseline.run(key or f["wav"], uri or f["uri"])
        tm, meta = res["timing"], res["meta"]
        tb, st = meta["timing_breakdown"], meta["stats"]
        return {"uri": res["uri"], "language": f["language"], "audio_s": res["audio_s"], "asr_s": tm["asr_s"], "diar_s": tm["diar_s"],
                "assign_s": tm["assign_s"], "align_s": tb["align_s"], "assign_only_s": tb["assign_only_s"], "ident_s": tm["ident_s"],
                "total_s": tm["total_s"], "decode_s": tb["decode_s"], "peak_vram_mb": tm["peak_vram_mb"], "warm": tm["warm"],
                "n_words": len(res["words"]), "n_segments": len(res["segments"]), "n_speakers": st["n_diar_speakers"],
                "n_diar_turns": st["n_diar_turns"], "n_asr_segments": st["n_asr_segments"],
                "words_unknown_speaker": st.get("words_unknown_speaker"), "align_per_file": meta["alignment"]["per_file"],
                "rttm_md5": md5_text(baseline.last_rttm), "words_md5": json_md5(res["words"]), "segments_md5": json_md5(res["segments"])}

    whisperx.load_audio = cached_load
    t = time.perf_counter()
    warm: list[dict[str, Any]] = []
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    warm.append(run_one(wu))
    zh = next((f for f in files if f["uri"] == a.warmup_zh_uri), None)
    if zh is not None:
        cache["warmup-zh"] = cache[zh["wav"]][: int(a.warmup_zh_s * SR)]
        warm.append(run_one(zh, key="warmup-zh", uri=f"{zh['uri']}_warmup{int(a.warmup_zh_s)}s"))
    rec["warmup"] = {"files": warm, "wall_s": time.perf_counter() - t}
    print(f"[{a.block}] loaded in {baseline.load_s:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)

    _run_passes(rec, files, run_one, a.passes, torch)

    if a.file_path_pass:
        whisperx.load_audio = real_load
        _sync(torch)
        t_start = time.time()
        entries = [run_one(f) for f in files]
        _sync(torch)
        ref = {e["uri"]: e for e in rec["passes"][-1]["files"]}
        for e in entries:
            r = ref[e["uri"]]
            e["identical_to_in_memory"] = all(e[k] == r[k] for k in ("rttm_md5", "words_md5", "segments_md5"))
        rec["file_path_pass"] = {"t_start": t_start, "t_end": time.time(), "files": entries, "decoder": rec["decoder"],
                                 "note": "undecoded input: run(wav_path) with the real whisperx.load_audio (ffmpeg CLI) decode (decode_s), one warm pass"}
        whisperx.load_audio = cached_load
    _finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: diarization-only (pinned)
def worker_diar(a: argparse.Namespace) -> int:
    from wpf.env import default_model_config, pkg_version, prepare_environment

    prepare_environment()
    import torch
    from pyannote.audio import Pipeline

    from wpf.audio import load_audio
    from wpf.diarize import DIARIZATION_CLASS, Diarizer, build_config, rttm_text

    files = _load_files(a)
    rec = _new_record(a, files, "pinned")
    t = time.perf_counter()
    audio = {f["uri"]: load_audio(f["wav"]) for f in files}
    inputs = {f["uri"]: audio[f["uri"]].pyannote_file(f["uri"]) for f in files}
    rec["predecode_s"] = time.perf_counter() - t
    rec["decoder"] = "wpf.audio.load_audio -> {'waveform': (1, T) float32 tensor, 'sample_rate': 16000, 'uri'}"
    device = torch.device("cuda")

    _sync(torch)
    t0 = time.perf_counter()
    if a.variant == "fork":
        d = Diarizer(device="cuda")
        pipe = d.pipeline
        rec["describe"] = d.describe()
        rec["pipeline_kwargs"] = d.pipeline_kwargs
        rec["models"] = d.models()
        rec["pyannote_fork"] = d.fork_state()
    elif a.variant == "stock":
        cfg_path = default_model_config()
        cfg = build_config(cfg_path, {}, None, DIARIZATION_CLASS)
        pipe = Pipeline.from_pretrained(cfg)
        pipe.to(device)
        portable = build_config(cfg_path, {}, None, DIARIZATION_CLASS, expand=False)
        rec["describe"] = (f"community-1 stock: shipped config.yaml, no constructor overrides (fast_embeddings={getattr(pipe, 'fast_embeddings', None)}, "
                           f"segmentation_batch_size={getattr(pipe, 'segmentation_batch_size', None)}, embedding_batch_size={getattr(pipe, 'embedding_batch_size', None)}), "
                           f"pyannote.audio {pkg_version('pyannote.audio')} fork (all flags off == 4.0.7)")
        rec["pipeline_params"] = portable["pipeline"]["params"]
        rec["models"] = {"config_yaml_sha256": sha256_file(Path(cfg_path))}
    elif a.variant == "pyannote31":
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=None)
        pipe.to(device)
        rec["describe"] = (f"pyannote/speaker-diarization-3.1 (HF cache, HF_HUB_OFFLINE=1) on pyannote.audio {pkg_version('pyannote.audio')} fork, "
                           f"default parameters (segmentation_batch_size={getattr(pipe, 'segmentation_batch_size', None)}, "
                           f"embedding_batch_size={getattr(pipe, 'embedding_batch_size', None)})")
    else:
        raise ValueError(f"unknown variant {a.variant}")
    _sync(torch)
    rec["load_s"] = time.perf_counter() - t0
    rec["variant"] = a.variant
    rec["torch_info"] = _torch_info(torch)
    rec["versions"] = {k: pkg_version(k) for k in ("pyannote.audio", "pyannote.core", "torch", "torchaudio")}
    rec["in_memory_mechanism"] = "pipeline(dict(file)) on the pre-decoded waveform dict (CUDA-synchronised before/after); no decode inside"
    rttm_dir = Path(a.rttm_out) if a.rttm_out else None
    if rttm_dir:
        rttm_dir.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()

    def run_one(f: dict[str, Any], key: Optional[str] = None, uri: Optional[str] = None) -> dict[str, Any]:
        file = dict(inputs[key or f["uri"]])
        file["uri"] = uri or f["uri"]
        torch.cuda.reset_peak_memory_stats()
        _sync(torch)
        t0 = time.perf_counter()
        out = pipe(file)
        _sync(torch)
        t1 = time.perf_counter()
        ann = out.speaker_diarization if hasattr(out, "speaker_diarization") else out
        ann.uri = file["uri"]
        rttm = rttm_text(ann)
        if rttm_dir and file["uri"] == f["uri"] and f["uri"] not in written and key is None:
            (rttm_dir / f"{f['uri']}.rttm").write_text(rttm, encoding="utf-8", newline="\n")
            written.add(f["uri"])
        return {"uri": file["uri"], "language": f["language"], "audio_s": f["audio_s"] if key is None else file["waveform"].shape[1] / SR,
                "diar_s": t1 - t0, "total_s": t1 - t0, "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20,
                "n_speakers": len(ann.labels()), "n_turns": sum(1 for _ in ann.itertracks()), "rttm_md5": md5_text(rttm)}

    t = time.perf_counter()
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    rec["warmup"] = {"files": [run_one(wu, key=wu["uri"], uri=f"{wu['uri']}_warmup")], "wall_s": time.perf_counter() - t}
    print(f"[{a.block}] loaded in {rec['load_s']:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)
    _run_passes(rec, files, run_one, a.passes, torch)
    _finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: DiariZen (venv_baselines)
def worker_diarizen(a: argparse.Namespace) -> int:
    import torch
    import torchaudio

    from wpf.baselines.diarizen_runner import (EMBEDDING_MODEL_ID, EMBEDDING_REVISION, MODEL_ALIASES, _versions,
                                               allow_pyannote3_checkpoint_globals, annotation_to_rttm_lines, load_pipeline)

    allow_pyannote3_checkpoint_globals(torch)
    import diarizen.pipelines.inference as inf

    files = _load_files(a)
    rec = _new_record(a, files, "baselines")
    t = time.perf_counter()
    cache: dict[str, tuple[Any, int]] = {}
    for f in files:
        wav, sr = torchaudio.load(f["wav"])
        cache[f["uri"]] = (wav, int(sr))
    rec["predecode_s"] = time.perf_counter() - t
    rec["decoder"] = "torchaudio.load (what DiariZenPipeline.__call__ uses) -> (1, T) float32 tensor, 16000"
    device = torch.device("cuda:0")
    repo_id, revision = MODEL_ALIASES["v2"]
    _sync(torch)
    t0 = time.perf_counter()
    pipeline, hub_dir, emb_path = load_pipeline(repo_id, revision)
    pipeline.to(device)
    _sync(torch)
    rec["load_s"] = time.perf_counter() - t0
    rec["describe"] = f"DiariZen {repo_id} @ {hub_dir.name} (alias v2) + {EMBEDDING_MODEL_ID}@{EMBEDDING_REVISION[:8]}, pyannote.audio 3.1 pipeline (venv_baselines)"
    rec["versions"] = _versions()
    rec["torch_info"] = _torch_info(torch)
    rec["in_memory_mechanism"] = ("diarizen.pipelines.inference.torchaudio.load replaced by a lookup of the pre-decoded (waveform, sr) tensors; "
                                  "pipeline(uri, sess_name=uri) otherwise unchanged (DiariZenPipeline accepts only str/BytesIO inputs)")

    class _Shim:
        @staticmethod
        def load(key: Any, *args: Any, **kwargs: Any) -> tuple[Any, int]:
            return cache[str(key)]

    inf.torchaudio = _Shim()
    rttm_dir = Path(a.rttm_out) if a.rttm_out else None
    if rttm_dir:
        rttm_dir.mkdir(parents=True, exist_ok=True)
    written: set[str] = set()

    def run_one(f: dict[str, Any], key: Optional[str] = None, uri: Optional[str] = None) -> dict[str, Any]:
        k = key or f["uri"]
        u = uri or f["uri"]
        torch.cuda.reset_peak_memory_stats(device)
        _sync(torch)
        t0 = time.perf_counter()
        ann = pipeline(k, sess_name=u)
        _sync(torch)
        t1 = time.perf_counter()
        lines = annotation_to_rttm_lines(ann, u)
        rttm = "".join(lines)
        if rttm_dir and key is None and f["uri"] not in written:
            (rttm_dir / f"{f['uri']}.rttm").write_text(rttm, encoding="utf-8", newline="\n")
            written.add(f["uri"])
        return {"uri": u, "language": f["language"], "audio_s": cache[k][0].shape[1] / cache[k][1], "diar_s": t1 - t0, "total_s": t1 - t0,
                "peak_vram_mb": torch.cuda.max_memory_allocated(device) / 2**20, "n_speakers": len(ann.labels()), "n_turns": len(lines),
                "rttm_md5": md5_text(rttm)}

    t = time.perf_counter()
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    cache["warmup"] = cache[wu["uri"]]
    rec["warmup"] = {"files": [run_one(wu, key="warmup", uri=f"{wu['uri']}_warmup")], "wall_s": time.perf_counter() - t}
    print(f"[{a.block}] loaded in {rec['load_s']:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)
    _run_passes(rec, files, run_one, a.passes, torch)
    _finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: Paraformer per span (venv_baselines)
def worker_paraformer(a: argparse.Namespace) -> int:
    import logging

    import numpy as np
    import soundfile as sf
    import torch

    from wpf.baselines.paraformer_runner import (DEFAULT_MODEL_ID, _versions, join_chunk_texts, load_spans, plan_chunks,
                                                 resolve_model_dir, transcribe_batch)

    logging.getLogger().setLevel(logging.WARNING)
    from funasr import AutoModel

    files = _load_files(a)
    rec = _new_record(a, files, "baselines")
    spans_dir = Path(a.spans)
    spans = {f["uri"]: load_spans(spans_dir / f"{f['uri']}.spans.json") for f in files}
    t = time.perf_counter()
    cache: dict[str, Any] = {}
    for f in files:
        data, sr = sf.read(f["wav"], dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"{f['wav']}: {sr} Hz")
        cache[f["uri"]] = np.ascontiguousarray(data[:, 0])
    rec["predecode_s"] = time.perf_counter() - t
    rec["decoder"] = "soundfile float32 channel 0 (as wpf.baselines.paraformer_runner)"
    device = "cuda:0"
    model_path = resolve_model_dir(DEFAULT_MODEL_ID, None)
    _sync(torch)
    t0 = time.perf_counter()
    model = AutoModel(model=model_path, hub="ms", device=device, check_latest=False, disable_update=True, disable_pbar=True,
                      log_level="ERROR", frontend_conf={"dither": 0.0})
    _sync(torch)
    rec["load_s"] = time.perf_counter() - t0
    rec["describe"] = (f"Paraformer-large per diarized span ({DEFAULT_MODEL_ID}, batch {PARAFORMER_BATCH}, dither 0, min_dur 0.3 s, "
                       f"max_chunk 30 s; spans from {spans_dir.name} RTTMs, merge-gap {MERGE_GAP_S} s) - wpf.baselines.paraformer_runner procedure")
    rec["model_dir"] = str(model_path)
    rec["versions"] = _versions()
    rec["torch_info"] = _torch_info(torch)
    rec["spans_dir"] = str(spans_dir)
    rec["in_memory_mechanism"] = "spans cut from the pre-decoded float32 array; asr_s = cutting + length-sorted batched inference (CUDA-synchronised), as the runner's asr_s"
    rec["text_note"] = "Paraformer-large is a Mandarin model: text on the English tier files is not meaningful; used for timing and determinism only"

    def run_one(f: dict[str, Any], key: Optional[str] = None, uri: Optional[str] = None) -> dict[str, Any]:
        audio = cache[f["uri"]]
        sp = spans[f["uri"]]
        torch.cuda.reset_peak_memory_stats()
        _sync(torch)
        t0 = time.perf_counter()
        chunks = plan_chunks(sp, len(audio), 0.3, 30.0)
        order = sorted(range(len(chunks)), key=lambda k: chunks[k][3] - chunks[k][2], reverse=True)
        chunk_text = [""] * len(chunks)
        for b in range(0, len(order), PARAFORMER_BATCH):
            idx = order[b:b + PARAFORMER_BATCH]
            arrays = [audio[chunks[k][2]:chunks[k][3]] for k in idx]
            for k, text in zip(idx, transcribe_batch(model, arrays)):
                chunk_text[k] = text
        _sync(torch)
        t1 = time.perf_counter()
        per_span: dict[int, list[tuple[int, str]]] = {}
        for (si, ci, _, _), text in zip(chunks, chunk_text):
            per_span.setdefault(si, []).append((ci, text))
        rows = [join_chunk_texts([t for _, t in sorted(per_span.get(si, []))]) for si in range(len(sp))]
        return {"uri": uri or f["uri"], "language": f["language"], "audio_s": f["audio_s"], "asr_s": t1 - t0, "total_s": t1 - t0,
                "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20, "n_spans": len(sp), "n_chunks": len(chunks),
                "n_short_skipped": sum(1 for si in range(len(sp)) if si not in per_span),
                "speech_s": sum((c[3] - c[2]) / SR for c in chunks), "n_nonempty": sum(1 for r in rows if r),
                "text_md5": json_md5(rows)}

    t = time.perf_counter()
    wu = next((f for f in files if f["uri"] == a.warmup_uri), files[0])
    rec["warmup"] = {"files": [run_one(wu, uri=f"{wu['uri']}_warmup")], "wall_s": time.perf_counter() - t}
    print(f"[{a.block}] loaded in {rec['load_s']:.1f} s; warm-up {rec['warmup']['wall_s']:.1f} s", flush=True)
    _run_passes(rec, files, run_one, a.passes, torch)
    _finish(rec, Path(a.out))
    return 0


# ============================================================================================ worker: cold start (pinned)
def worker_cold(a: argparse.Namespace) -> int:
    files = _load_files(a)
    rec = _new_record(a, files, "pinned")
    rec["note"] = ("fresh process; file-path input (real decode); timestamps are time.time() so the driver can anchor them to its "
                   "launch time: t_script_start (first statement of the script), t_imports_done, t_loaded (CUDA-synchronised), "
                   "t_first_result (first file's run() returned), t_all_done (whole tier)")
    if a.system == "ours-wordassign":
        from wpf.env import prepare_environment

        prepare_environment()
        import torch
        from wpf.pipeline import OursWordAssign

        rec["t_imports_done"] = time.time()
        system = OursWordAssign(mode="no-regist", language=files[0]["language"], asr_batch=16, vad_mode="chunk", device="cuda")
        _sync(torch)
        rec["t_loaded"] = time.time()
        rec["system"] = system.system
        rec["load_s"] = system.load_s
        rec["load_breakdown"] = system._static_meta["load_breakdown_s"]

        def run_one(f: dict[str, Any]) -> dict[str, Any]:
            system.asr.language = f["language"]
            res, rttm, _ = system.run(f["wav"], f["uri"])
            tm, tb = res["timing"], res["meta"]["timing_breakdown"]
            return {"uri": f["uri"], "language": f["language"], "audio_s": res["audio_s"], "asr_s": tm["asr_s"], "diar_s": tm["diar_s"],
                    "assign_s": tm["assign_s"], "ident_s": tm["ident_s"], "total_s": tm["total_s"], "decode_s": tb["decode_s"],
                    "peak_vram_mb": tm["peak_vram_mb"], "warm": tm["warm"], "n_words": len(res["words"]), "n_segments": len(res["segments"]),
                    "n_speakers": res["meta"]["stats"]["n_diar_speakers"], "rttm_md5": md5_text(rttm), "words_md5": json_md5(res["words"]),
                    "segments_md5": json_md5(res["segments"])}
    elif a.system == "whisperx-pyannote31":
        from wpf.baselines.whisperx_runner import WhisperXBaseline, prepare_environment

        prepare_environment()
        import torch
        import whisperx  # noqa: F401

        rec["t_imports_done"] = time.time()
        baseline = WhisperXBaseline("pyannote31", device="cuda", batch_size=16, language=files[0]["language"], align=True)
        _sync(torch)
        rec["t_loaded"] = time.time()
        rec["system"] = baseline.system
        rec["load_s"] = baseline.load_s
        rec["load_breakdown"] = baseline.load_breakdown

        def run_one(f: dict[str, Any]) -> dict[str, Any]:
            baseline.language = f["language"]
            res = baseline.run(f["wav"], f["uri"])
            tm, tb = res["timing"], res["meta"]["timing_breakdown"]
            return {"uri": f["uri"], "language": f["language"], "audio_s": res["audio_s"], "asr_s": tm["asr_s"], "diar_s": tm["diar_s"],
                    "assign_s": tm["assign_s"], "align_s": tb["align_s"], "ident_s": tm["ident_s"], "total_s": tm["total_s"],
                    "decode_s": tb["decode_s"], "peak_vram_mb": tm["peak_vram_mb"], "warm": tm["warm"], "n_words": len(res["words"]),
                    "n_segments": len(res["segments"]), "n_speakers": res["meta"]["stats"]["n_diar_speakers"],
                    "rttm_md5": md5_text(baseline.last_rttm), "words_md5": json_md5(res["words"]), "segments_md5": json_md5(res["segments"])}
    else:
        raise ValueError(f"cold start not defined for {a.system}")

    entries = []
    for i, f in enumerate(files):
        e = run_one(f)
        e["t_done"] = time.time()
        entries.append(e)
        if i == 0:
            rec["t_first_result"] = e["t_done"]
        print(f"[{a.block}] {f['uri']}: total {e['total_s']:.2f} s (decode {e['decode_s']:.2f} s)", flush=True)
    rec["t_all_done"] = time.time()
    rec["files"] = [{**{k: f[k] for k in ("uri", "corpus", "language", "audio_s", "wav")}, **e} for f, e in zip(files, entries)]
    rec["passes"] = []
    rec["identical_across_passes"] = None
    rec["mismatches"] = []
    rec["t_worker_end"] = time.time()
    write_json(Path(a.out), rec)
    print(f"[{a.block}] wrote {a.out}", flush=True)
    return 0


WORKERS = {"ours": worker_ours, "whisperx": worker_whisperx, "diar": worker_diar, "diarizen": worker_diarizen,
           "paraformer": worker_paraformer, "cold": worker_cold}


# ============================================================================================ CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="speed_protocol.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="driver: run every block (or --only) and write the experiment folder")
    r.add_argument("--passes", type=int, default=DEFAULT_PASSES, help=f"measured passes per system (>= 3; default {DEFAULT_PASSES})")
    r.add_argument("--only", default=None, help="comma-separated block ids")
    r.add_argument("--skip", default=None, help="comma-separated block ids to skip")
    r.add_argument("--subset", default=None, help="comma-separated uris (smoke tests only; not the protocol)")
    r.add_argument("--exclude-corpus", default=None, help="comma-separated tier corpora to drop, e.g. 'private' (public-only tier)")
    r.add_argument("--data-root", default=None)
    r.add_argument("--out-root", default=None, help="default pyannote_work/experiments")
    r.add_argument("--stamp", default=None, help="folder stamp (default now, YYYYMMDD-HHMM)")
    r.add_argument("--resume", default=None, help="existing experiment folder: finished blocks are skipped")
    r.add_argument("--redo", action="store_true", help="with --resume: re-run the selected blocks even if done")
    r.add_argument("--allow-few-passes", action="store_true", help="allow --passes < 3 (smoke tests)")
    r.set_defaults(func="run")
    w = sub.add_parser("worker", help=argparse.SUPPRESS)
    w.add_argument("--kind", required=True, choices=sorted(WORKERS))
    w.add_argument("--block", required=True)
    w.add_argument("--files", required=True)
    w.add_argument("--out", required=True)
    w.add_argument("--passes", type=int, default=DEFAULT_PASSES)
    w.add_argument("--warmup-uri", default=WARMUP_URI)
    w.add_argument("--warmup-zh-uri", default=WARMUP_ZH_URI)
    w.add_argument("--warmup-zh-s", type=float, default=WARMUP_ZH_S)
    w.add_argument("--vad-mode", default="chunk", choices=("chunk", "filter"))
    w.add_argument("--diarization", default="pyannote31", choices=("pyannote31", "community1"))
    w.add_argument("--variant", default="fork", choices=("fork", "stock", "pyannote31"))
    w.add_argument("--system", default="ours-wordassign")
    w.add_argument("--file-path-pass", action="store_true")
    w.add_argument("--rttm-out", default=None)
    w.add_argument("--spans", default=None)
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
