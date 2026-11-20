"""faster-whisper large-v3 per-segment ASR runner (``ours-segasr-whisper`` / ``diarizen-large-whisper``;
runs in the pinned venv).

For each uri, reads diarized spans ``[{start, end, speaker}]`` (seconds) from ``<spans>/<uri>.spans.json``,
decodes the 16 kHz mono wav once with soundfile, cuts every span in memory and transcribes it with a
sequential ``WhisperModel.transcribe`` call per span chunk (no batching, no VAD, no context carry-over).

Usage (Git Bash, from the release repo root)::

    PYTHONIOENCODING=utf-8 ../../pyannote_work/venv/Scripts/python.exe -m wpf.baselines.whisper_segments_runner \
        --list files.lst --spans spans_dir --out outdir [--language zh] [--beam-size 5] [--device cuda]

Outputs per uri (the C6 format of ``paraformer_runner``, so ``compose_segasr`` reads both):
  * ``<uri>.segasr.json``         ``[{start, end, speaker, text}]`` - raw whisper text (never normalised)
  * ``<uri>.segasr.timing.json``  ``asr_s`` (cutting + sequential decoding of every chunk; CTranslate2 calls are
                                  synchronous), ``read_s`` (wav decode), ``load_s``, counts. ``peak_vram_mb`` is
                                  null: CTranslate2 owns the weights and its memory is invisible to torch.
  * ``segasr_meta.json``          model id / repo / local snapshot, compute type, the effective transcribe options
                                  (passed + faster-whisper defaults), versions, settings (once per run)
Span rules are shared with the Paraformer runner (same functions): spans shorter than ``--min-dur`` (0.3 s)
get empty text without running the model; spans longer than ``--max-chunk-s`` (30 s) are split into equal
chunks whose texts are joined, so the output keeps one row per input span.
Decoding: ``language`` (default zh; ``auto`` = detect per chunk), ``beam_size`` 5, ``vad_filter=False``,
``condition_on_previous_text=False``; everything else keeps the faster-whisper 1.2.1 defaults (temperature
fallback 0 -> 1.0, compression-ratio / log-prob / no-speech thresholds). Whisper can hallucinate on non-speech
spans; the text is kept exactly as emitted (the scorer normalises).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

from wpf.baselines.paraformer_runner import SR, join_chunk_texts, load_spans, plan_chunks, read_list, sha256_file

DEFAULT_MODEL = "large-v3"
MODEL_REPOS = {"large-v3": "Systran/faster-whisper-large-v3"}
#: options that define the per-segment protocol (never changed by CLI flags)
FIXED_OPTIONS: dict[str, Any] = {"task": "transcribe", "vad_filter": False, "condition_on_previous_text": False,
                                 "word_timestamps": False}


def parse_language(value: str | None) -> str | None:
    """``zh`` -> ``"zh"``; ``auto`` / ``none`` / empty -> ``None`` (faster-whisper detects per call)."""
    if value is None:
        return None
    v = value.strip().lower()
    return None if v in ("", "auto", "none", "null") else v


def transcribe_options(language: str | None, beam_size: int = 5) -> dict[str, Any]:
    return {"language": language, "beam_size": int(beam_size), **FIXED_OPTIONS}


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return repr(v)


def effective_options(model_cls: Any, options: dict[str, Any]) -> dict[str, Any]:
    """``options`` plus, under ``defaults``, the ``transcribe`` defaults of every parameter not passed."""
    out = dict(options)
    try:
        sig = inspect.signature(model_cls.transcribe)
    except (TypeError, ValueError):
        return out
    out["defaults"] = {name: _jsonable(p.default) for name, p in sig.parameters.items()
                       if name not in ("self", "audio") and p.default is not inspect.Parameter.empty
                       and name not in out}
    return out


def transcribe_chunk(model: Any, audio: Any, options: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """One ``WhisperModel.transcribe`` call; the segment generator is consumed here (decoding happens lazily)."""
    segments, info = model.transcribe(audio, **options)
    parts = [seg.text for seg in segments]
    return join_chunk_texts(parts), {
        "n_segments": len(parts),
        "language": getattr(info, "language", None),
        "language_probability": float(getattr(info, "language_probability", 0.0) or 0.0),
    }


def local_model_dir(model: str) -> str | None:
    """Local snapshot directory of ``model`` (no network); ``None`` when unknown."""
    if os.path.isdir(model):
        return model
    try:
        from faster_whisper.utils import download_model

        return str(download_model(model, local_files_only=True))
    except Exception:  # noqa: BLE001 - only provenance
        return None


def _versions() -> dict[str, Any]:
    import importlib.metadata as md

    out: dict[str, Any] = {"python": platform.python_version()}
    for dist in ("faster-whisper", "ctranslate2", "numpy", "soundfile", "torch"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", required=True, help="file list: <uri>\\t<wav> per line")
    ap.add_argument("--spans", required=True, help="directory holding <uri>.spans.json")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="faster-whisper model size / path (default large-v3)")
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--device", default="cuda", help="cuda | cpu (default cuda)")
    ap.add_argument("--device-index", type=int, default=0)
    ap.add_argument("--language", default="zh", help="language code (default zh); 'auto' = detect per chunk")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--min-dur", type=float, default=0.3, help="spans shorter than this get empty text (s)")
    ap.add_argument("--max-chunk-s", type=float, default=30.0, help="split longer spans into equal chunks (s)")
    ap.add_argument("--warmup", action="store_true", help="one untimed transcribe on the first file before timing")
    ap.add_argument("--overwrite", action="store_true", help="recompute uris whose .segasr.json exists")
    args = ap.parse_args(argv)

    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    items = read_list(args.list)
    spans_dir, out = Path(args.spans), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    language = parse_language(args.language)
    options = transcribe_options(language, args.beam_size)

    t0 = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, device_index=args.device_index, compute_type=args.compute_type)
    load_s = time.perf_counter() - t0
    print(f"[whisper-segasr] loaded {args.model} ({args.compute_type}) on {args.device} in {load_s:.2f} s", flush=True)

    def read_wav(wav: Path) -> np.ndarray:
        audio, sr = sf.read(str(wav), dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"{wav}: {sr} Hz, expected {SR}")
        return np.ascontiguousarray(audio[:, 0])

    warm = False
    if args.warmup and items:
        audio = read_wav(items[0][1])
        transcribe_chunk(model, audio[: min(len(audio), 10 * SR)], options)
        warm = True

    meta = {
        "system": "whisper-segasr",
        "engine": "faster-whisper",
        "model_id": args.model,
        "model_repo": MODEL_REPOS.get(args.model),
        "model_dir": local_model_dir(args.model),
        "compute_type": args.compute_type,
        "device": f"{args.device}:{args.device_index}",
        "options": effective_options(WhisperModel, options),
        "sequential": True,
        "batch_size": 1,
        "min_dur_s": args.min_dur,
        "max_chunk_s": args.max_chunk_s,
        "chunking_note": "same rules as paraformer_runner (shared functions): spans < min_dur_s -> empty text; "
                         "spans > max_chunk_s -> equal chunks, texts joined; one row per input span",
        "versions": _versions(),
        "list": str(Path(args.list).resolve()),
        "list_sha256": sha256_file(args.list),
        "spans_dir": str(spans_dir.resolve()),
        "n_files": len(items),
        "load_s": round(load_s, 3),
        "warmup": warm,
        "argv": sys.argv,
        "created": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "timing_note": "asr_s = wall time of cutting + sequential WhisperModel.transcribe over every chunk of the uri "
                       "(wav decode excluded, reported as read_s); peak_vram_mb is null because CTranslate2 memory "
                       "is not visible to torch.cuda.max_memory_allocated",
    }
    (out / "segasr_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    for i, (uri, wav) in enumerate(items, 1):
        out_path = out / f"{uri}.segasr.json"
        if out_path.exists() and not args.overwrite:
            print(f"[whisper-segasr] {i}/{len(items)} {uri}: exists, skipped", flush=True)
            continue
        spans_path = spans_dir / f"{uri}.spans.json"
        if not spans_path.is_file():
            raise FileNotFoundError(f"missing spans for {uri}: {spans_path}")
        spans = load_spans(spans_path)

        t_read = time.perf_counter()
        audio = read_wav(wav)
        read_s = time.perf_counter() - t_read

        t0 = time.perf_counter()
        chunks = plan_chunks(spans, len(audio), args.min_dur, args.max_chunk_s)
        chunk_text: list[str] = []
        n_whisper_segments = 0
        languages: dict[str, int] = {}
        for _, _, s0, s1 in chunks:
            text, info = transcribe_chunk(model, audio[s0:s1], options)
            chunk_text.append(text)
            n_whisper_segments += info["n_segments"]
            lang = str(info["language"])
            languages[lang] = languages.get(lang, 0) + 1
        asr_s = time.perf_counter() - t0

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
            "peak_vram_mb": None,
            "peak_vram_note": "CTranslate2 memory not visible to torch; not measured",
            "warm": warm,
            "n_spans": len(spans),
            "n_short_skipped": n_short,
            "n_chunks": len(chunks),
            "n_whisper_segments": n_whisper_segments,
            "n_empty_text": sum(1 for r in rows if not r["text"]),
            "languages": languages,
            "speech_s": round(sum((c[3] - c[2]) / SR for c in chunks), 3),
            "batch_size": 1,
        }
        (out / f"{uri}.segasr.timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
        print(f"[whisper-segasr] {i}/{len(items)} {uri}: {len(spans)} spans ({n_short} short), {len(chunks)} chunks, "
              f"{timing['speech_s']:.1f} s speech in {asr_s:.2f} s", flush=True)
        warm = True
    return 0


if __name__ == "__main__":
    sys.exit(main())
