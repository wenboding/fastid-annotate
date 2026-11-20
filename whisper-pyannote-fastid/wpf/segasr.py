"""Segment-ASR cascades (FORMATS §6 ``ours-segasr-*`` / ``diarizen-large-*``): diarization RTTM -> spans ->
per-segment ASR -> validated ``<uri>.sdr.json`` + ``<uri>.rttm``.

    python -m wpf.segasr --rttm-dir DIR --wav-list files.lst --asr {para,whisper} \\
        --system-id {ours-segasr-para,ours-segasr-whisper,diarizen-large-para,diarizen-large-whisper} \\
        --out DIR [--language zh] [--corpus alimeeting] [--work DIR] [--overwrite] [--asr-arg ARG ...]

Steps (each idempotent; ``--overwrite`` recomputes the ASR):
  1. ``wpf.baselines.rttm_to_spans``: ``<rttm-dir>/<uri>.rttm`` (or ``<rttm-dir>/<corpus>/<uri>.rttm`` when
     ``--rttm-dir`` is the ``rttm/`` folder of a harness / DiariZen experiment) -> ``<work>/spans/<uri>.spans.json``
     (segment = turn; ``--merge-gap`` optional).
  2. The ASR runner as a subprocess in the venv that owns the model: ``para`` -> ``wpf.baselines.paraformer_runner``
     in ``venv_baselines`` (Paraformer-large, batch 32, dither 0); ``whisper`` -> ``wpf.baselines.whisper_segments_runner``
     in the pinned venv (faster-whisper large-v3 fp16, sequential per span) -> ``<work>/asr/<uri>.segasr.json``
     (+ ``.segasr.timing.json``, ``segasr_meta.json``).
  3. ``wpf.baselines.compose_segasr.compose``: RTTM + segasr rows -> ``<out>/<uri>.sdr.json`` + ``<out>/<uri>.rttm``
     (validated with ``wpf.eval.schema``); ``<out>/segasr_run.json`` summarises the run.

Timing: ``diar_s`` comes from the RTTM producer's timing when it is found next to the RTTM - a DiariZen
``<uri>.timing.json`` (flat layout) or ``timing/<uri>.timing.json`` (experiment layout), or a harness ``timing.json``
(``files["<dataset>/<uri>"].total_s``, ``duration_s`` -> ``audio_s``). Otherwise ``diar_s`` is 0.0 (FORMATS §2 requires
a number) and ``meta.diar_timing_source`` is null with a note in ``meta.timing_note``. The diarizer description
comes from the producer's ``meta.json`` (DiariZen runner meta as is; harness meta -> ``community-1 fork <branch>@<commit>
(<constructor kwargs>)``). ``<work>`` defaults to ``<out>/../segasr`` when ``<out>`` is named ``sdr`` (experiment
layout), else ``<out>/segasr_work``. Interpreters default to ``../../pyannote_work/venv`` and ``../../venv_baselines``
relative to this repo (``--python-pinned`` / ``--python-baselines`` or ``WPF_PYTHON_PINNED`` / ``WPF_PYTHON_BASELINES``).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

if __package__ in (None, ""):  # allow `python wpf/segasr.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wpf.baselines.compose_segasr import compose  # noqa: E402
from wpf.baselines.paraformer_runner import read_list, sha256_file  # noqa: E402
from wpf.baselines.rttm_to_spans import read_rttm, to_spans  # noqa: E402
from wpf.env import REPO_ROOT  # noqa: E402

SYSTEM_ASR = {"ours-segasr-para": "para", "ours-segasr-whisper": "whisper",
              "diarizen-large-para": "para", "diarizen-large-whisper": "whisper"}
#: asr -> (interpreter label, runner module)
ASR_RUNNERS = {"para": ("baselines", "wpf.baselines.paraformer_runner"),
               "whisper": ("pinned", "wpf.baselines.whisper_segments_runner")}
PARAFORMER_BATCH = 32  # lead decision (TASKS.md): fixed batch 32 everywhere
SOUND_PROCESS = REPO_ROOT.parents[1]

RunFn = Callable[[list[str], Path, Path, dict[str, str]], int]


# ----------------------------------------------------------------------------------------- interpreters / env
def default_pythons() -> dict[str, Path]:
    """``{"pinned": ..., "baselines": ...}`` interpreter paths (env overrides win)."""
    bindir, exe = ("Scripts", "python.exe") if os.name == "nt" else ("bin", "python")
    return {"pinned": Path(os.environ.get("WPF_PYTHON_PINNED") or SOUND_PROCESS / "pyannote_work" / "venv" / bindir / exe),
            "baselines": Path(os.environ.get("WPF_PYTHON_BASELINES") or SOUND_PROCESS / "venv_baselines" / bindir / exe)}


def subprocess_env(label: str = "pinned") -> dict[str, str]:
    """Environment for a runner subprocess: utf-8 I/O, this repo on PYTHONPATH, offline hub, no metrics telemetry."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("PYANNOTE_METRICS_ENABLED", "false")
    env.setdefault("USE_TF", "0")
    if label == "baselines":
        env.setdefault("MODELSCOPE_LOG_LEVEL", "40")
    else:
        ffmpeg = SOUND_PROCESS / "pyannote_work" / "ffmpeg71" / "bin"
        if ffmpeg.is_dir():
            env.setdefault("PYANNOTE_FFMPEG_DLL_DIR", str(ffmpeg))
    return env


def run_logged(cmd: list[str], log_path: Path, cwd: Path, env: dict[str, str]) -> int:
    """Run ``cmd``, tee its output to stdout and ``log_path``; return the exit code."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n# {_dt.datetime.now().isoformat(timespec='seconds')} cwd={cwd}\n# $ {' '.join(cmd)}\n")
        lf.flush()
        try:
            proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
        except OSError as exc:
            lf.write(f"# failed to start: {exc}\n")
            raise
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
        rc = proc.wait()
        lf.write(f"# exit {rc}\n")
    return rc


# ----------------------------------------------------------------------------------------- RTTM producer lookup
def _load(path: Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def find_rttm(rttm_dir: Path, uri: str, corpus: str | None = None) -> Path:
    """``<rttm_dir>/<uri>.rttm``, else ``<rttm_dir>/<corpus>/<uri>.rttm``, else a unique ``<rttm_dir>/*/<uri>.rttm``."""
    cands = [rttm_dir / f"{uri}.rttm"]
    if corpus:
        cands.append(rttm_dir / corpus / f"{uri}.rttm")
    for c in cands:
        if c.is_file():
            return c
    hits = sorted(p for p in rttm_dir.glob(f"*/{uri}.rttm") if p.is_file())
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise ValueError(f"ambiguous RTTM for {uri} under {rttm_dir}: {[str(h) for h in hits]}")
    raise FileNotFoundError(f"no RTTM for {uri}: tried {[str(c) for c in cands]} and {rttm_dir}/*/{uri}.rttm")


def harness_timing_entry(timing: dict, dataset: str, uri: str) -> dict | None:
    """DiariZen-style timing dict from a harness ``timing.json`` (``pyeval.run``) entry, or ``None``."""
    files = timing.get("files") or {}
    entry = files.get(f"{dataset}/{uri}")
    if entry is None:
        matches = [v for k, v in files.items() if k.endswith(f"/{uri}")]
        entry = matches[0] if len(matches) == 1 else None
    if not isinstance(entry, dict):
        return None
    return {"uri": uri, "diar_s": entry.get("total_s"), "audio_s": entry.get("duration_s"),
            "load_s": timing.get("load_s"), "peak_vram_mb": entry.get("peak_vram_mb"),
            "warm": timing.get("warmup_s") is not None, "n_speakers": entry.get("n_speakers"),
            "stages": entry.get("stages"), "decode_path": timing.get("decode_path")}


def find_diar_timing(rttm_path: Path, uri: str) -> tuple[dict | None, str | None]:
    """``(timing dict, source path)`` of the RTTM producer for ``uri`` (see module docstring), or ``(None, None)``."""
    d = rttm_path.parent
    flat = d / f"{uri}.timing.json"
    if flat.is_file():
        return _load(flat), str(flat)
    for anc in (d, d.parent, d.parent.parent):
        p = anc / "timing" / f"{uri}.timing.json"
        if p.is_file():
            return _load(p), str(p)
    for anc in (d.parent, d.parent.parent):
        p = anc / "timing.json"
        if p.is_file():
            t = _load(p)
            if isinstance(t, dict) and isinstance(t.get("files"), dict):
                entry = harness_timing_entry(t, d.name, uri)
                if entry is not None:
                    return entry, str(p)
    return None, None


def describe_diarizer(meta: dict, path: Path | None = None) -> dict:
    """Diarizer description for ``compose()``: DiariZen runner meta as is; harness meta -> fork + constructor kwargs."""
    if "upstream" in meta and "pipeline" in meta:  # pyeval.run meta.json
        up = meta.get("upstream") or {}
        kw = (meta.get("pipeline") or {}).get("constructor_kwargs") or {}
        # scalar flags only (checkpoint dicts, token and cache_dir are not configuration)
        flags = ", ".join(f"{k}={v}" for k, v in sorted(kw.items())
                          if isinstance(v, (bool, int, float, str)) and k not in ("token", "cache_dir"))
        rt = meta.get("runtime") or {}
        return {"system": f"community-1 fork {up.get('branch', '?')}@{(up.get('commit') or '')[:7]}"
                          + (f" ({flags})" if flags else ""),
                "versions": {k: rt.get(k) for k in ("python", "torch", "pyannote.audio") if k in rt},
                "device": (rt.get("cuda") or {}).get("device_name"),
                "exp_id": meta.get("exp_id"), "config_hash": meta.get("config_hash"),
                "meta_path": str(path) if path else None}
    out = {k: meta[k] for k in ("system", "model_id", "model_revision", "versions", "device") if k in meta}
    out["meta_path"] = str(path) if path else None
    return out


def find_diar_meta(rttm_path: Path) -> dict:
    d = rttm_path.parent
    for anc in (d, d.parent, d.parent.parent):
        p = anc / "meta.json"
        if p.is_file():
            m = _load(p)
            if isinstance(m, dict):
                return describe_diarizer(m, p)
    return {}


# ----------------------------------------------------------------------------------------- pipeline
def default_work_dir(out: Path) -> Path:
    return out.parent / "segasr" if out.name == "sdr" else out / "segasr_work"


def asr_command(asr: str, python: Path, wav_list: Path, spans_dir: Path, asr_dir: Path, language: str = "zh",
                overwrite: bool = False, extra: tuple[str, ...] | list[str] = ()) -> list[str]:
    module = ASR_RUNNERS[asr][1]
    cmd = [str(python), "-m", module, "--list", str(wav_list), "--spans", str(spans_dir), "--out", str(asr_dir)]
    if asr == "para":
        cmd += ["--batch-size", str(PARAFORMER_BATCH)]
    else:
        cmd += ["--language", language]
    if overwrite:
        cmd.append("--overwrite")
    return cmd + list(extra)


def run_segasr(rttm_dir: Path, wav_list: Path, asr: str, system: str, out: Path, language: str = "zh",
               corpus: str | None = None, work: Path | None = None, pythons: dict[str, Path] | None = None,
               overwrite: bool = False, merge_gap: float = 0.0, extra_asr_args: tuple[str, ...] | list[str] = (),
               run: RunFn = run_logged) -> dict:
    """Full cascade for every uri of ``wav_list``; returns the run summary (also written to ``<out>/segasr_run.json``)."""
    if system not in SYSTEM_ASR:
        raise ValueError(f"system {system!r} not in {sorted(SYSTEM_ASR)}")
    if SYSTEM_ASR[system] != asr:
        raise ValueError(f"system {system} needs --asr {SYSTEM_ASR[system]}, got {asr!r}")
    if asr != "whisper" and language != "zh":
        print(f"[segasr] note: --language {language} ignored for Paraformer (zh-only model)", flush=True)
    # absolute paths everywhere: the ASR runner is a subprocess with cwd=REPO_ROOT, not the caller's cwd
    rttm_dir, wav_list, out = Path(rttm_dir).resolve(), Path(wav_list).resolve(), Path(out).resolve()
    work = Path(work).resolve() if work else default_work_dir(out)
    spans_dir, asr_dir = work / "spans", work / "asr"
    for d in (out, spans_dir, asr_dir):
        d.mkdir(parents=True, exist_ok=True)
    log_path = work / "segasr.log"
    items = read_list(wav_list)
    label, module = ASR_RUNNERS[asr]
    python = (pythons or default_pythons())[label]
    if not Path(python).is_file():
        raise FileNotFoundError(f"{label} interpreter not found: {python} (set WPF_PYTHON_{label.upper()})")
    t_start = time.perf_counter()

    # 1. RTTM -> spans
    rttms: dict[str, Path] = {}
    n_spans: dict[str, int] = {}
    for uri, _ in items:
        rttm = find_rttm(rttm_dir, uri, corpus)
        per_uri = read_rttm(rttm)
        if not per_uri:  # no SPEAKER line at all (e.g. a silent clip): zero spans, empty transcript (D2)
            per_uri = {uri: []}
        if uri not in per_uri:
            raise ValueError(f"{rttm}: RTTM file id(s) {sorted(per_uri)} != uri {uri!r}")
        spans = to_spans(per_uri[uri], merge_gap=merge_gap)
        (spans_dir / f"{uri}.spans.json").write_text(json.dumps(spans, ensure_ascii=False, indent=1), encoding="utf-8")
        rttms[uri], n_spans[uri] = rttm, len(spans)
    print(f"[segasr] {len(items)} RTTMs -> spans in {spans_dir} ({sum(n_spans.values())} spans)", flush=True)

    # 2. ASR (subprocess in the owning venv; the runner skips uris that already have a .segasr.json)
    todo = [uri for uri, _ in items if overwrite or not (asr_dir / f"{uri}.segasr.json").is_file()]
    cmd = asr_command(asr, Path(python), wav_list, spans_dir, asr_dir, language, overwrite, extra_asr_args)
    if todo:
        print(f"[segasr] ASR {asr} ({module}) on {len(todo)} file(s) with {python}", flush=True)
        rc = run(cmd, log_path, REPO_ROOT, subprocess_env(label))
        if rc != 0:
            raise RuntimeError(f"ASR runner failed (exit {rc}); see {log_path}")
    else:
        print(f"[segasr] ASR outputs present for all {len(items)} file(s); skipped (use --overwrite)", flush=True)
    missing = [uri for uri, _ in items if not (asr_dir / f"{uri}.segasr.json").is_file()]
    if missing:
        raise FileNotFoundError(f"ASR runner produced no output for {missing}")

    # 3. compose
    asr_meta = _load(asr_dir / "segasr_meta.json") if (asr_dir / "segasr_meta.json").is_file() else {}
    files: dict[str, dict] = {}
    for uri, wav in items:
        rttm = rttms[uri]
        diar_timing, timing_src = find_diar_timing(rttm, uri)
        diar_meta = find_diar_meta(rttm)
        extra_meta: dict[str, Any] = {
            "diar_timing_source": timing_src,
            "diarization_source": {"rttm": str(rttm), "meta": diar_meta.get("meta_path"),
                                   "exp_id": diar_meta.get("exp_id"), "config_hash": diar_meta.get("config_hash")},
            "segasr": {"asr": asr, "runner": module, "python": str(python), "work": str(work),
                       "merge_gap_s": merge_gap, "language": language if asr == "whisper" else "zh (Paraformer)"},
        }
        if timing_src is None:
            extra_meta["timing_note"] = ("diar_s unavailable: no RTTM-producer timing found next to the RTTM, so "
                                         "diar_s = 0.0 (FORMATS §2 requires a number) and total_s = asr_s + read_s only")
        timing_path = asr_dir / f"{uri}.segasr.timing.json"
        obj = compose(uri, system, rttm, asr_dir / f"{uri}.segasr.json", out,
                      diar_timing=diar_timing, asr_timing=_load(timing_path) if timing_path.is_file() else None,
                      diar_meta=diar_meta, asr_meta=asr_meta, wav_path=wav, extra_meta=extra_meta)
        files[uri] = {"rttm": str(rttm), "n_spans": n_spans[uri], "n_segments": len(obj["segments"]),
                      "n_empty_text": obj["meta"]["n_empty_text"],
                      "n_speakers": len({s["speaker"] for s in obj["segments"]}), "audio_s": obj["audio_s"],
                      "diar_s": obj["timing"]["diar_s"], "asr_s": obj["timing"]["asr_s"],
                      "diar_timing_source": timing_src}
        print(f"[segasr] {uri}: {files[uri]['n_segments']} segments ({files[uri]['n_empty_text']} empty), "
              f"{files[uri]['n_speakers']} speakers, diar_s {files[uri]['diar_s']} "
              f"({'from ' + timing_src if timing_src else 'unavailable'}), asr_s {files[uri]['asr_s']}", flush=True)

    summary = {
        "system": system, "asr": asr, "rttm_dir": str(rttm_dir), "wav_list": str(wav_list),
        "wav_list_sha256": sha256_file(wav_list), "out": str(out), "work": str(work), "language": language,
        "merge_gap_s": merge_gap, "asr_cmd": cmd, "asr_python": str(python), "asr_meta": {
            k: asr_meta.get(k) for k in ("system", "engine", "model_id", "model_repo", "compute_type", "batch_size",
                                         "dither", "options", "min_dur_s", "max_chunk_s", "versions", "device")},
        "n_files": len(items), "files": files, "wall_s": round(time.perf_counter() - t_start, 3),
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    with open(out / "segasr_run.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    print(f"[segasr] composed {len(files)} files as {system} -> {out}", flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.segasr", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rttm-dir", required=True, help="folder with <uri>.rttm (or an experiment's rttm/ folder)")
    ap.add_argument("--wav-list", required=True, help="<uri>\\t<wav> per line")
    ap.add_argument("--asr", required=True, choices=sorted(ASR_RUNNERS))
    ap.add_argument("--system-id", required=True, choices=sorted(SYSTEM_ASR))
    ap.add_argument("--out", required=True, help="output folder for <uri>.sdr.json + <uri>.rttm (normally <exp>/sdr)")
    ap.add_argument("--language", default="zh", help="whisper language (default zh; ignored for Paraformer)")
    ap.add_argument("--corpus", default=None, help="dataset name to resolve <rttm-dir>/<corpus>/<uri>.rttm")
    ap.add_argument("--work", default=None, help="intermediate folder (spans/, asr/, segasr.log)")
    ap.add_argument("--merge-gap", type=float, default=0.0, help="merge same-speaker gaps <= this (s); 0 = turn = segment")
    ap.add_argument("--overwrite", action="store_true", help="recompute existing ASR outputs")
    ap.add_argument("--python-pinned", default=None)
    ap.add_argument("--python-baselines", default=None)
    ap.add_argument("--asr-arg", action="append", default=[], help="extra argument for the ASR runner (repeatable)")
    args = ap.parse_args(argv)
    pythons = default_pythons()
    if args.python_pinned:
        pythons["pinned"] = Path(args.python_pinned)
    if args.python_baselines:
        pythons["baselines"] = Path(args.python_baselines)
    try:
        run_segasr(Path(args.rttm_dir), Path(args.wav_list), args.asr, args.system_id, Path(args.out),
                   language=args.language, corpus=args.corpus, work=Path(args.work) if args.work else None,
                   pythons=pythons, overwrite=args.overwrite, merge_gap=args.merge_gap, extra_asr_args=args.asr_arg)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"[segasr] ERROR: {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
