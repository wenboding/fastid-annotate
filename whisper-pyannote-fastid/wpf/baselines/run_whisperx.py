"""CLI for the whisperX baselines (P10 C3/C4): load once, process a list, write FORMATS.md §2 files.

Usage::

    python -m wpf.baselines.run_whisperx --diarization pyannote31 \\
        --list files.tsv --out outputs/whisperx-pyannote31 [--language zh] [--batch-size 16] [--no-align]

``--list``: one ``uri<TAB>wav_path`` per line (blank lines and ``#`` comments ignored; a relative
wav path is resolved against the current directory, then against the list's directory).
Writes ``<out>/<uri>.sdr.json`` + ``<out>/<uri>.rttm`` and appends to ``<out>/run_whisperx.log``.
Exit code 1 if any file failed (the others are still processed).
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python wpf/baselines/run_whisperx.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wpf.baselines.whisperx_runner import SYSTEM_IDS, prepare_environment  # noqa: E402  (no torch import)


def read_list(path: Path) -> list[tuple[str, Path]]:
    items: list[tuple[str, Path]] = []
    seen: set[str] = set()
    with open(path, "r", encoding="utf-8") as fp:
        for n, raw in enumerate(fp, 1):
            line = raw.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
                raise ValueError(f"{path}:{n}: expected 'uri<TAB>wav_path', got {line!r}")
            uri, wav = parts[0].strip(), Path(parts[1].strip())
            if not wav.is_absolute() and not wav.exists():
                wav = path.parent / wav
            if not wav.is_file():
                raise FileNotFoundError(f"{path}:{n}: wav not found: {wav}")
            if uri in seen:
                raise ValueError(f"{path}:{n}: duplicate uri {uri}")
            seen.add(uri)
            items.append((uri, wav.resolve()))
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diarization", required=True, choices=sorted(SYSTEM_IDS))
    ap.add_argument("--list", required=True, type=Path, help="uri<TAB>wav_path per line")
    ap.add_argument("--out", required=True, type=Path, help="output directory")
    ap.add_argument("--language", default="zh")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--no-align", action="store_true", help="skip wav2vec2 alignment (words = [])")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-speakers", type=int, default=None, help="production uses 1 (default: none)")
    ap.add_argument("--max-speakers", type=int, default=None, help="production uses 5 (default: none)")
    ap.add_argument("--diarization-model", default=None, help="override pipeline id / config.yaml path")
    ap.add_argument("--ffmpeg-dll-dir", default=None, help="FFmpeg DLL dir (default: $PYANNOTE_FFMPEG_DLL_DIR)")
    args = ap.parse_args(argv)

    prepare_environment(args.ffmpeg_dll_dir)  # before any pyannote/whisperx import
    args.out.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(sys.stderr),
                    logging.FileHandler(args.out / "run_whisperx.log", encoding="utf-8")):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    log = logging.getLogger("wpf.baselines.run_whisperx")

    items = read_list(args.list)
    log.info("system=%s list=%s (%d files) out=%s language=%s batch=%d align=%s min/max_spk=%s/%s",
             SYSTEM_IDS[args.diarization], args.list, len(items), args.out, args.language, args.batch_size,
             not args.no_align, args.min_speakers, args.max_speakers)

    from wpf.baselines.whisperx_runner import WhisperXBaseline

    baseline = WhisperXBaseline(
        args.diarization, device=args.device, batch_size=args.batch_size, language=args.language,
        align=not args.no_align, min_speakers=args.min_speakers, max_speakers=args.max_speakers,
        diarization_model=args.diarization_model, ffmpeg_dll_dir=args.ffmpeg_dll_dir,
    )
    failed: list[str] = []
    t0 = time.perf_counter()
    for i, (uri, wav) in enumerate(items, 1):
        try:
            res = baseline.run(wav, uri, out_dir=args.out)
        except Exception:  # noqa: BLE001 - keep going, report at the end
            log.exception("[%d/%d] %s FAILED", i, len(items), uri)
            failed.append(uri)
            continue
        t, st = res["timing"], res["meta"]["stats"]
        log.info("[%d/%d] %s audio=%.1fs segs=%d words=%d spk=%d | asr=%.2f diar=%.2f assign=%.2f "
                 "(align=%.2f) total=%.2f s peak_vram=%.0f MB warm=%s",
                 i, len(items), uri, res["audio_s"], st["n_segments"], st["n_words"], st["n_diar_speakers"],
                 t["asr_s"], t["diar_s"], t["assign_s"], res["meta"]["timing_breakdown"]["align_s"],
                 t["total_s"], t["peak_vram_mb"], t["warm"])
    log.info("done: %d ok, %d failed in %.1f s%s", len(items) - len(failed), len(failed),
             time.perf_counter() - t0, f" (failed: {', '.join(failed)})" if failed else "")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
