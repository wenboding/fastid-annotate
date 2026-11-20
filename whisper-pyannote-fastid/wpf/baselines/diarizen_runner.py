"""DiariZen-large speaker diarization runner (baseline system; runs in ``venv_baselines`` only).

DiariZen (BUT Speech@FIT, https://github.com/BUTSpeechFIT/DiariZen) = WavLM-large (structurally pruned,
s80) + Conformer EEND segmentation, pyannote.audio 3.1 pipeline with VBx clustering on
wespeaker-resnet34 embeddings. It needs pyannote.audio 3.x (DiariZen vendors 3.1.1), which is why it
cannot live in the pinned harness venv (pyannote.audio 4.x fork). Weights: CC BY-NC 4.0 (research only),
never redistributed.

Checkpoints (decision D9: the benchmark checkpoint is ``v2``; every alias is pinned to one HF commit)::

    v2      BUT-FIT/diarizen-wavlm-large-s80-md-v2  @ 027b3e22  (default; up to 4 overlapping speakers)
    s80-md  BUT-FIT/diarizen-wavlm-large-s80-md     @ 6285693d  (legacy model, kept selectable)

Usage (Git Bash, from the release repo root)::

    PYTHONIOENCODING=utf-8 ../../venv_baselines/Scripts/python.exe -m wpf.baselines.diarizen_runner \
        --list files.lst --out outdir [--model v2|s80-md] [--device cuda]
    # harness experiment layout (scorable with ``pyeval.score --exp <out>``):
    ... --uri-list <data>/alimeeting/lists/eval.lst --wav-dir <data>/alimeeting/wav/eval \
        --dataset alimeeting --subset eval --out experiments/<stamp>_p10_diarizen-v2_alimeeting-eval_diar

Input is either ``--list`` (one ``<uri>\\t<wav>`` per line; 16 kHz mono PCM16; blank lines and ``#``
comments skipped; relative wav paths resolve against the list's folder) or ``--uri-list`` (a harness
``.lst``, one uri per line) plus ``--wav-dir`` (``<wav-dir>/<uri>.wav``).

Outputs. Flat layout (default): ``<out>/<uri>.rttm`` (standard RTTM, labels ``SPEAKER_XX``),
``<out>/<uri>.timing.json`` and ``<out>/meta.json``. Experiment layout (``--dataset`` given):
``<out>/rttm/<dataset>/<uri>.rttm`` (what ``pyeval.score`` reads), ``<out>/timing/<uri>.timing.json``,
``<out>/meta.json`` (with ``files: ["<dataset>/<subset>/<uri>", ...]`` so the scorer resolves the
reference subset) and ``<out>/summary.json`` (totals). ``timing.json``: ``diar_s`` = CUDA-synchronised wall
time of the full pipeline call incl. reading the wav, ``load_s``, ``peak_vram_mb`` =
``torch.cuda.max_memory_allocated`` for that file. The model is loaded once. Weights come from the HF
cache (``HF_HUB_OFFLINE=1`` by default; the one-time download is ``scripts/setup_venv_baselines.sh models``).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

#: alias -> (HF repo id, pinned commit). Keep in sync with scripts/setup_venv_baselines.sh.
MODEL_ALIASES: dict[str, tuple[str, str]] = {
    "v2": ("BUT-FIT/diarizen-wavlm-large-s80-md-v2", "027b3e221b9d81dce2be794084f1dbd3ba2da403"),
    "s80-md": ("BUT-FIT/diarizen-wavlm-large-s80-md", "6285693ddd5b38e8229acb93f864f3d04a82bee1"),
}
DEFAULT_MODEL = "v2"
EMBEDDING_MODEL_ID = "pyannote/wespeaker-voxceleb-resnet34-LM"  # hard-coded in DiariZenPipeline.from_pretrained
EMBEDDING_REVISION = "837717ddb9ff5507820346191109dc79c958d614"


def read_list(path: str | Path) -> list[tuple[str, Path]]:
    """``<uri>\\t<wav>`` lines -> [(uri, wav_path)] (relative wav paths resolve against the list's folder)."""
    path = Path(path)
    items: list[tuple[str, Path]] = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 2:
            raise ValueError(f"{path}:{ln}: expected '<uri>\\t<wav>', got {line!r}")
        uri, wav = parts[0].strip(), Path(parts[1].strip())
        if not wav.is_absolute():
            wav = (path.parent / wav).resolve()
        if not wav.is_file():
            raise FileNotFoundError(f"{path}:{ln}: wav not found: {wav}")
        items.append((uri, wav))
    if len({u for u, _ in items}) != len(items):
        raise ValueError(f"{path}: duplicate uris")
    return items


def read_uri_list(path: str | Path, wav_dir: str | Path) -> list[tuple[str, Path]]:
    """Harness ``.lst`` (one uri per line, ``#`` comments) + wav dir -> [(uri, <wav_dir>/<uri>.wav)]."""
    path, wav_dir = Path(path), Path(wav_dir)
    items: list[tuple[str, Path]] = []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        uri = line.split()[0]
        wav = wav_dir / f"{uri}.wav"
        if not wav.is_file():
            raise FileNotFoundError(f"{path}:{ln}: wav not found: {wav}")
        items.append((uri, wav.resolve()))
    if len({u for u, _ in items}) != len(items):
        raise ValueError(f"{path}: duplicate uris")
    return items


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text_lf(path: str | Path) -> str:
    """sha256 of the file's UTF-8 text with CRLF -> LF (what the harness ``<list>.lst.sha256`` sidecars hash)."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def speaker_label(label) -> str:
    """DiariZen emits integer cluster labels; map them to the harness' canonical ``SPEAKER_XX``."""
    try:
        return f"SPEAKER_{int(label):02d}"
    except (TypeError, ValueError):
        return str(label)


def annotation_to_rttm_lines(annotation, uri: str) -> list[str]:
    lines = []
    for seg, _, label in annotation.itertracks(yield_label=True):
        if seg.duration <= 0:
            continue
        lines.append(
            f"SPEAKER {uri} 1 {seg.start:.3f} {seg.duration:.3f} <NA> <NA> {speaker_label(label)} <NA> <NA>\n"
        )
    return lines


def _git_commit(path: Path) -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return None


def _versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for dist in ("torch", "torchaudio", "pyannote.audio", "diarizen", "numpy", "huggingface_hub",
                 "lightning", "speechbrain", "scipy"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = None
    try:
        import diarizen

        src = Path(diarizen.__file__).resolve().parents[1]
        out["diarizen_git_commit"] = _git_commit(src)
        out["diarizen_src"] = str(src)
    except Exception:
        pass
    return out


def allow_pyannote3_checkpoint_globals(torch) -> None:
    """torch>=2.6 loads with ``weights_only=True``; pyannote.audio 3.1.1 (pre-2.6) does not opt out, and the
    wespeaker Lightning checkpoint pickles these four globals (checked with
    ``torch.serialization.get_unsafe_globals_in_checkpoint``; the DiariZen checkpoints need none).
    Allow-listing exactly them keeps weights-only loading on instead of disabling it globally."""
    from torch.torch_version import TorchVersion
    from pyannote.audio.core.task import Problem, Resolution, Specifications

    torch.serialization.add_safe_globals([TorchVersion, Problem, Resolution, Specifications])


def resolve_model(model: str, model_id: str | None, revision: str | None) -> tuple[str, str | None, str]:
    """(repo_id, pinned revision or None, alias) from ``--model`` / ``--model-id`` / ``--revision``."""
    if model_id:
        return model_id, revision, "custom"
    if model not in MODEL_ALIASES:
        raise SystemExit(f"unknown --model {model!r}; known: {sorted(MODEL_ALIASES)} (or use --model-id)")
    repo_id, rev = MODEL_ALIASES[model]
    return repo_id, (revision or rev), model


def load_pipeline(repo_id: str, revision: str | None):
    """``DiariZenPipeline`` built from a pinned snapshot (``from_pretrained`` cannot pin a revision).
    Returns (pipeline, hub_dir, embedding_path)."""
    from huggingface_hub import hf_hub_download, snapshot_download
    from diarizen.pipelines.inference import DiariZenPipeline

    hub_dir = Path(snapshot_download(repo_id=repo_id, revision=revision)).expanduser().absolute()
    emb = hf_hub_download(repo_id=EMBEDDING_MODEL_ID, filename="pytorch_model.bin", revision=EMBEDDING_REVISION)
    return DiariZenPipeline(diarizen_hub=hub_dir, embedding_model=emb), hub_dir, Path(emb)


def _sync(torch, device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--list", help="file list: <uri>\\t<wav> per line")
    src.add_argument("--uri-list", help="harness .lst (one uri per line); needs --wav-dir")
    ap.add_argument("--wav-dir", help="directory holding <uri>.wav for --uri-list")
    ap.add_argument("--out", required=True, help="output directory (experiment folder with --dataset)")
    ap.add_argument("--model", default=DEFAULT_MODEL, choices=sorted(MODEL_ALIASES),
                    help=f"checkpoint alias (default {DEFAULT_MODEL}); pinned HF commits, see MODEL_ALIASES")
    ap.add_argument("--model-id", default=None, help="raw HF repo id instead of --model (unpinned unless --revision)")
    ap.add_argument("--revision", default=None, help="HF commit to pin (overrides the alias' pin)")
    ap.add_argument("--dataset", default=None,
                    help="harness dataset name -> experiment layout rttm/<dataset>/, timing/, meta.json, summary.json")
    ap.add_argument("--subset", default=None, help="harness subset (recorded in meta.json files[] for the scorer)")
    ap.add_argument("--device", default="cuda", help="cuda | cuda:N | cpu (default cuda)")
    ap.add_argument("--warmup", action="store_true",
                    help="run the pipeline once on the first 30 s of the first file before timing (warm=true)")
    ap.add_argument("--overwrite", action="store_true", help="recompute uris whose .rttm already exists")
    ap.add_argument("--purpose", default=None, help="free text recorded in meta.json")
    args = ap.parse_args(argv)
    if args.uri_list and not args.wav_dir:
        ap.error("--uri-list needs --wav-dir")
    if args.subset and not args.dataset:
        ap.error("--subset needs --dataset")

    import soundfile as sf
    import torch

    allow_pyannote3_checkpoint_globals(torch)

    items = read_uri_list(args.uri_list, args.wav_dir) if args.uri_list else read_list(args.list)
    list_path = Path(args.uri_list or args.list).resolve()
    out = Path(args.out)
    exp_layout = args.dataset is not None
    rttm_dir = out / "rttm" / args.dataset if exp_layout else out
    timing_dir = out / "timing" if exp_layout else out
    rttm_dir.mkdir(parents=True, exist_ok=True)
    timing_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device != "cuda" else "cuda:0")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")

    repo_id, revision, alias = resolve_model(args.model, args.model_id, args.revision)

    # ---- load once -------------------------------------------------------------------------------
    _sync(torch, device)
    t0 = time.perf_counter()
    pipeline, hub_dir, emb_path = load_pipeline(repo_id, revision)
    pipeline.to(device)
    _sync(torch, device)
    load_s = time.perf_counter() - t0
    print(f"[diarizen] loaded {repo_id} @ {hub_dir.name} ({alias}) in {load_s:.2f} s on {device}", flush=True)

    warm = False
    if args.warmup and items:
        data, sr = sf.read(str(items[0][1]), dtype="int16", frames=30 * 16000, always_2d=False)
        buf = io.BytesIO()
        sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
        buf.seek(0)
        pipeline(buf, sess_name="warmup")
        _sync(torch, device)
        warm = True

    # ---- meta ------------------------------------------------------------------------------------
    import toml

    meta = {
        "system": f"diarizen-large-{alias}" if alias != "custom" else "diarizen-custom",
        "model_alias": alias,
        "model_id": repo_id,
        "model_revision": hub_dir.name,
        "model_revision_requested": revision,
        "model_sha256": sha256_file(hub_dir / "pytorch_model.bin"),
        "model_config": toml.load(hub_dir / "config.toml"),
        "embedding_model_id": EMBEDDING_MODEL_ID,
        "embedding_revision": EMBEDDING_REVISION,
        "embedding_sha256": sha256_file(emb_path),
        "device": f"{device} {torch.cuda.get_device_name(device)}" if device.type == "cuda" else str(device),
        "versions": _versions(),
        "dataset": args.dataset,
        "subset": args.subset,
        "list": str(list_path),
        "list_sha256": sha256_file(list_path),
        "list_sha256_lf": sha256_text_lf(list_path),
        "wav_dir": str(Path(args.wav_dir).resolve()) if args.wav_dir else None,
        "files": [f"{args.dataset}/{args.subset}/{u}" for u, _ in items] if exp_layout and args.subset
                 else [u for u, _ in items],
        "n_files": len(items),
        "load_s": round(load_s, 3),
        "warmup": warm,
        "purpose": args.purpose,
        "argv": sys.argv,
        "args": vars(args),
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "timing_note": "diar_s = CUDA-synchronised wall time of DiariZenPipeline.__call__ (includes wav read); "
                       "peak_vram_mb = torch.cuda.max_memory_allocated per file; GPU may be shared with other "
                       "processes -> no speed claims",
        "licence_note": "DiariZen code MIT; model weights CC BY-NC 4.0 (research use only; not redistributed); "
                        "plda/*.npz CC BY 4.0",
    }
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- run -------------------------------------------------------------------------------------
    timings: list[dict] = []
    for i, (uri, wav) in enumerate(items, 1):
        rttm_path = rttm_dir / f"{uri}.rttm"
        timing_path = timing_dir / f"{uri}.timing.json"
        if rttm_path.exists() and not args.overwrite:
            print(f"[diarizen] {i}/{len(items)} {uri}: exists, skipped", flush=True)
            if timing_path.exists():
                timings.append(json.loads(timing_path.read_text(encoding="utf-8")))
            continue
        info = sf.info(str(wav))
        if info.samplerate != 16000 or info.channels != 1:
            print(f"[diarizen] WARNING {uri}: {info.samplerate} Hz / {info.channels} ch (expected 16 kHz mono); "
                  "DiariZen uses channel 0", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        _sync(torch, device)
        t0 = time.perf_counter()
        empty_fallback = None
        try:
            annotation = pipeline(str(wav), sess_name=uri)
        except ValueError as exc:
            # DiariZen's vendored pyannote 3.1 ``reconstruct`` fails with "negative dimensions" when no speaker is
            # active anywhere in the input (silent 40-50 s clips of the D2 protocol). Record an empty diarization
            # (= no speech) and flag it; any other error still aborts the run.
            if "negative dimensions" not in str(exc):
                raise
            from pyannote.core import Annotation

            annotation = Annotation(uri=uri)
            empty_fallback = f"{type(exc).__name__}: {exc} -> empty diarization (no active speaker)"
            print(f"[diarizen] {uri}: {empty_fallback}", flush=True)
        _sync(torch, device)
        diar_s = time.perf_counter() - t0
        peak = round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else None

        lines = annotation_to_rttm_lines(annotation, uri)
        rttm_path.write_text("".join(lines), encoding="utf-8")
        timing = {
            "uri": uri,
            "audio_s": round(info.duration, 3),
            "diar_s": round(diar_s, 3),
            "load_s": round(load_s, 3),
            "peak_vram_mb": peak,
            "warm": warm,
            "n_speakers": len(annotation.labels()),
            "n_segments": len(lines),
        }
        if empty_fallback:
            timing["empty_fallback"] = empty_fallback
        timing_path.write_text(json.dumps(timing, indent=2), encoding="utf-8")
        timings.append(timing)
        print(f"[diarizen] {i}/{len(items)} {uri}: {timing['n_speakers']} spk, {len(lines)} segs, "
              f"{diar_s:.2f} s for {info.duration:.1f} s audio, peak {peak} MB", flush=True)
        warm = True  # later files run on a warm pipeline

    if exp_layout and timings:
        audio_s = sum(t["audio_s"] for t in timings)
        diar_s = sum(t["diar_s"] for t in timings)
        summary = {
            "n_files": len(timings),
            "audio_s": round(audio_s, 3),
            "audio_h": round(audio_s / 3600, 4),
            "diar_s": round(diar_s, 3),
            "diar_s_per_audio_h": round(diar_s / (audio_s / 3600), 3) if audio_s else None,
            "peak_vram_mb_max": max((t["peak_vram_mb"] or 0) for t in timings),
            "n_speakers": {t["uri"]: t["n_speakers"] for t in timings},
            "empty_fallback_uris": [t["uri"] for t in timings if t.get("empty_fallback")],
            "note": "GPU shared with other processes during this run; timing is indicative only",
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[diarizen] summary: {summary['audio_h']} h audio, {summary['diar_s']} s diar "
              f"({summary['diar_s_per_audio_h']} s/h), peak VRAM {summary['peak_vram_mb_max']} MB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
