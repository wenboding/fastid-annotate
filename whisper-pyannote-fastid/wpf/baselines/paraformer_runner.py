"""Paraformer-large (FunASR) per-segment ASR runner (``ours-segasr-para`` / ``diarizen-large-para``;
runs in ``venv_baselines`` only).

For each uri, reads diarized spans ``[{start, end, speaker}]`` (seconds) from ``<spans>/<uri>.spans.json``,
cuts each span from the 16 kHz mono wav and transcribes it with Paraformer-large
(ModelScope ``iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch``, no VAD, no
punctuation model) in length-sorted batches; results are written back in the input span order.

Usage (Git Bash, from the release repo root)::

    PYTHONIOENCODING=utf-8 ../../venv_baselines/Scripts/python.exe -m wpf.baselines.paraformer_runner \
        --list files.lst --spans spans_dir --out outdir [--batch-size 32] [--device cuda]

Outputs per uri (distinct names so they never collide with the diarization runner's files):
  * ``<uri>.segasr.json``         ``[{start, end, speaker, text}]`` - raw Paraformer text (never normalised)
  * ``<uri>.segasr.timing.json``  ``asr_s`` (CUDA-synchronised: cutting + batched inference; the wav read is
                                  reported separately as ``read_s``), ``load_s``, ``peak_vram_mb``
                                  (``torch.cuda.max_memory_allocated`` for that uri), counts
  * ``segasr_meta.json``          model id/dir, versions, settings (once per run)
The fbank dither is 0 by default (``--dither``): FunASR's default of 1.0 makes repeated runs differ.
Spans shorter than ``--min-dur`` (0.3 s) get empty text without running the model. Spans longer than
``--max-chunk-s`` (30 s; the benchmark feeds <= 30 s turns) are split into equal chunks whose texts are
concatenated, so the output keeps one row per input span.
Overlapped speech: each span is transcribed from the mixed far-field audio, so text in overlap regions
can appear under both speakers. This is the standard cascade behaviour of segment-level ASR baselines.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("MODELSCOPE_LOG_LEVEL", "40")  # ERROR

DEFAULT_MODEL_ID = "iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
SR = 16000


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
    return items


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_spans(path: Path) -> list[dict]:
    spans = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(spans, dict) and "segments" in spans:  # tolerate {"segments": [...]}
        spans = spans["segments"]
    out = []
    for k, s in enumerate(spans):
        start, end = float(s["start"]), float(s["end"])
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError(f"{path}: span {k} has non-finite times")
        out.append({"start": start, "end": end, "speaker": str(s["speaker"])})
    return out


def plan_chunks(spans: list[dict], n_samples: int, min_dur: float, max_chunk_s: float):
    """-> list of (span_idx, chunk_idx, s0, s1) sample ranges; spans < min_dur (after clamping) get none."""
    chunks = []
    for i, s in enumerate(spans):
        s0 = max(0, int(round(s["start"] * SR)))
        s1 = min(n_samples, int(round(s["end"] * SR)))
        if (s1 - s0) < min_dur * SR:
            continue
        n = max(1, math.ceil((s1 - s0) / (max_chunk_s * SR)))
        edges = [s0 + round(k * (s1 - s0) / n) for k in range(n + 1)]
        for c in range(n):
            chunks.append((i, c, edges[c], edges[c + 1]))
    return chunks


def join_chunk_texts(parts: list[str]) -> str:
    """Concatenate chunk texts of one span; a space only between two Latin/digit word characters
    (Paraformer's postprocessor already separates Latin words by spaces, CJK by nothing)."""
    text = ""
    for p in (p.strip() for p in parts):
        if not p:
            continue
        if text and text[-1].isascii() and text[-1].isalnum() and p[0].isascii() and p[0].isalnum():
            text += " "
        text += p
    return text


def transcribe_batch(model, arrays: list) -> list[str]:
    """One FunASR generate() call per batch so the one-result-per-input contract can be checked.

    Paraformer.inference returns [] when *every* item of a batch predicts zero tokens and AutoModel then
    substitutes a single {"text": ""}; any count mismatch is resolved by decoding item by item.
    """
    res = model.generate(input=arrays, batch_size=len(arrays), fs=SR)
    texts = [r.get("text", "") for r in res]
    if len(texts) == len(arrays):
        return texts
    if all(t == "" for t in texts):
        return [""] * len(arrays)
    if len(arrays) == 1:
        return ["".join(texts)]
    return [transcribe_batch(model, [a])[0] for a in arrays]


def resolve_model_dir(model_id: str, model_dir: str | None) -> str:
    """Local ModelScope snapshot dir for ``model_id`` (no network), else the id itself (downloads)."""
    if model_dir:
        return model_dir
    if os.path.isdir(model_id):
        return model_id
    try:
        from modelscope import snapshot_download

        return snapshot_download(model_id, local_files_only=True)
    except Exception as e:  # not cached yet -> let FunASR download it
        print(f"[paraformer] no local snapshot for {model_id} ({type(e).__name__}); will download", flush=True)
        return model_id


def _versions() -> dict:
    import importlib.metadata as md

    out = {"python": platform.python_version()}
    for dist in ("funasr", "modelscope", "torch", "torchaudio", "numpy", "soundfile"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = None
    return out


def _sync(torch, device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", required=True, help="file list: <uri>\\t<wav> per line")
    ap.add_argument("--spans", required=True, help="directory holding <uri>.spans.json")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="ModelScope model id")
    ap.add_argument("--model-dir", default=None, help="local model directory (overrides cache lookup)")
    ap.add_argument("--device", default="cuda", help="cuda | cuda:N | cpu (default cuda)")
    ap.add_argument("--batch-size", type=int, default=32, help="spans per batch (default 32)")
    ap.add_argument("--min-dur", type=float, default=0.3, help="spans shorter than this get empty text (s)")
    ap.add_argument("--max-chunk-s", type=float, default=30.0, help="split longer spans into equal chunks (s)")
    ap.add_argument("--dither", type=float, default=0.0,
                    help="fbank dither (default 0.0 = deterministic; FunASR's WavFrontend default 1.0 adds random "
                         "noise per call, so repeated runs differ)")
    ap.add_argument("--warmup", action="store_true", help="one untimed batch on the first file before timing")
    ap.add_argument("--overwrite", action="store_true", help="recompute uris whose .segasr.json exists")
    args = ap.parse_args(argv)

    import numpy as np
    import soundfile as sf
    import torch
    from funasr import AutoModel

    items = read_list(args.list)
    spans_dir, out = Path(args.spans), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda:0" if args.device == "cuda" else args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")

    logging.getLogger().setLevel(logging.WARNING)  # FunASR logs INFO on the root logger
    model_path = resolve_model_dir(args.model_id, args.model_dir)
    _sync(torch, device)
    t0 = time.perf_counter()
    model = AutoModel(model=model_path, hub="ms", device=device, check_latest=False, disable_update=True,
                      disable_pbar=True, log_level="ERROR", frontend_conf={"dither": args.dither})
    _sync(torch, device)
    load_s = time.perf_counter() - t0
    print(f"[paraformer] loaded {args.model_id} from {model_path} in {load_s:.2f} s on {device}", flush=True)

    def read_wav(wav: Path) -> np.ndarray:
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"{wav}: {sr} Hz, expected {SR}")
        return np.ascontiguousarray(audio[:, 0])

    warm = False
    if args.warmup and items:
        audio = read_wav(items[0][1])
        n = min(len(audio), 10 * SR)
        transcribe_batch(model, [audio[k * n // 4:(k + 1) * n // 4] for k in range(4)])
        _sync(torch, device)
        warm = True

    meta = {
        "system": "paraformer-large-segasr",
        "model_id": args.model_id,
        "model_dir": str(model_path),
        "vad": None,
        "punctuation": None,
        "dither": args.dither,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "determinism_note": "dither 0 -> identical text on repeated runs at a fixed batch size; changing the "
                            "batch size changed 1-2 of 34 span texts on the smoke file (kernel/padding numerics)",
        "device": f"{device} {torch.cuda.get_device_name(0)}" if device.startswith("cuda") else device,
        "batch_size": args.batch_size,
        "min_dur_s": args.min_dur,
        "max_chunk_s": args.max_chunk_s,
        "versions": _versions(),
        "list": str(Path(args.list).resolve()),
        "list_sha256": sha256_file(args.list),
        "spans_dir": str(spans_dir.resolve()),
        "n_files": len(items),
        "load_s": round(load_s, 3),
        "warmup": warm,
        "argv": sys.argv,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "timing_note": "asr_s = CUDA-synchronised cut + batched inference for the uri (wav read excluded, "
                       "reported as read_s); peak_vram_mb = torch.cuda.max_memory_allocated per uri",
    }
    (out / "segasr_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for i, (uri, wav) in enumerate(items, 1):
        out_path = out / f"{uri}.segasr.json"
        if out_path.exists() and not args.overwrite:
            print(f"[paraformer] {i}/{len(items)} {uri}: exists, skipped", flush=True)
            continue
        spans_path = spans_dir / f"{uri}.spans.json"
        if not spans_path.is_file():
            raise FileNotFoundError(f"missing spans for {uri}: {spans_path}")
        spans = load_spans(spans_path)

        t_read = time.perf_counter()
        audio = read_wav(wav)
        read_s = time.perf_counter() - t_read

        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        _sync(torch, device)
        t0 = time.perf_counter()
        chunks = plan_chunks(spans, len(audio), args.min_dur, args.max_chunk_s)
        order = sorted(range(len(chunks)), key=lambda k: chunks[k][3] - chunks[k][2], reverse=True)
        chunk_text = [""] * len(chunks)
        for b in range(0, len(order), args.batch_size):
            idx = order[b:b + args.batch_size]
            arrays = [audio[chunks[k][2]:chunks[k][3]] for k in idx]
            for k, text in zip(idx, transcribe_batch(model, arrays)):
                chunk_text[k] = text
        _sync(torch, device)
        asr_s = time.perf_counter() - t0
        peak = round(torch.cuda.max_memory_allocated() / 2**20, 1) if device.startswith("cuda") else None

        per_span: dict[int, list[tuple[int, str]]] = {}
        for (si, ci, _, _), text in zip(chunks, chunk_text):
            per_span.setdefault(si, []).append((ci, text))
        rows = []
        for si, s in enumerate(spans):
            text = join_chunk_texts([t for _, t in sorted(per_span.get(si, []))])
            rows.append({"start": round(s["start"], 3), "end": round(s["end"], 3), "speaker": s["speaker"],
                         "text": text})
        out_path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

        n_short = sum(1 for si in range(len(spans)) if si not in per_span)
        timing = {
            "uri": uri,
            "asr_s": round(asr_s, 3),
            "read_s": round(read_s, 3),
            "load_s": round(load_s, 3),
            "peak_vram_mb": peak,
            "warm": warm,
            "n_spans": len(spans),
            "n_short_skipped": n_short,
            "n_chunks": len(chunks),
            "speech_s": round(sum((c[3] - c[2]) / SR for c in chunks), 3),
            "batch_size": args.batch_size,
        }
        (out / f"{uri}.segasr.timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
        print(f"[paraformer] {i}/{len(items)} {uri}: {len(spans)} spans ({n_short} short), {len(chunks)} chunks, "
              f"{timing['speech_s']:.1f} s speech in {asr_s:.2f} s", flush=True)
        warm = True
    return 0


if __name__ == "__main__":
    sys.exit(main())
