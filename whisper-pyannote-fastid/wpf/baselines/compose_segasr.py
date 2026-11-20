"""Compose a diarization RTTM + Paraformer ``<uri>.segasr.json`` into a FORMATS §2 ``<uri>.sdr.json``.

Segment-ASR cascade (FORMATS §6 ``diarizen-large-para`` / ``ours-segasr-para``): every diarized turn is one
segment whose ``text`` is the raw Paraformer output of that span (``wpf.baselines.paraformer_runner``, C6
format ``[{start, end, speaker, text}]``); ``words`` is empty.  Pure stdlib (+ soundfile only when
``--wav-dir`` is used); runs in either venv.

    python -m wpf.baselines.compose_segasr --system diarizen-large-para \
        --rttm-dir outputs/smoke_baselines/diarizen --segasr-dir outputs/smoke_baselines/paraformer \
        --out experiments/<stamp>/sdr [--uris R8001_M8004 ...] [--wav-dir DIR | --audio-s SEC]

Per uri: ``<rttm-dir>/<uri>.rttm`` (copied next to the output as ``<uri>.rttm``),
``<segasr-dir>/<uri>.segasr.json``; optional timing: ``<rttm-dir>/<uri>.timing.json`` (DiariZen runner:
``diar_s, load_s, peak_vram_mb, warm, audio_s``) and ``<segasr-dir>/<uri>.segasr.timing.json`` (``asr_s,
read_s, load_s, peak_vram_mb``); optional ``meta.json`` / ``segasr_meta.json`` in those folders feed
``meta``.  ``audio_s`` comes from the diarization timing file, else the wav (``--wav-dir``), else
``--audio-s``, else the last segment end (recorded in ``meta.audio_s_source``).  ``timing.total_s`` =
``diar_s + asr_s`` (+ ``read_s``); ``ident_s`` = 0; ``assign_s`` = 0 (segment = turn).
The composed file is validated with ``wpf.eval.schema`` (if present) or ``wpf.eval.schema_whisperx_check``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

SYSTEMS = ("diarizen-large-para", "ours-segasr-para", "diarizen-large-whisper", "ours-segasr-whisper")


def _load_json(path: Path) -> dict | list | None:
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def read_rttm(path: Path) -> list[dict]:
    segs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            s, d = float(f[3]), float(f[4])
            segs.append({"file_id": f[1], "start": s, "end": s + d, "speaker": f[7]})
    return segs


def _validate(path: Path) -> list[str]:
    try:
        from wpf.eval.schema import validate_sdr_file  # type: ignore
    except Exception:  # noqa: BLE001 - shared schema module may not exist yet
        from wpf.eval.schema_whisperx_check import validate_sdr_file
    return list(validate_sdr_file(path))


def compose(uri: str, system: str, rttm_path: Path, segasr_path: Path, out_dir: Path,
            diar_timing: dict | None = None, asr_timing: dict | None = None, diar_meta: dict | None = None,
            asr_meta: dict | None = None, audio_s: float | None = None, wav_path: Path | None = None,
            validate: bool = True, extra_meta: dict | None = None) -> dict:
    """Write ``<out_dir>/<uri>.sdr.json`` + ``<uri>.rttm``; return the composed dict.

    ``asr_meta`` may describe the Paraformer runner (default) or ``whisper_segments_runner`` (``engine ==
    "faster-whisper"``); the engine must match the system id suffix (``-para`` / ``-whisper``). ``extra_meta``
    is merged into ``meta`` (e.g. the C2 driver's timing / provenance notes)."""
    if system not in SYSTEMS:
        raise ValueError(f"system {system!r} not in {SYSTEMS}")
    rows = _load_json(segasr_path)
    if not isinstance(rows, list):
        raise ValueError(f"{segasr_path}: expected a list of {{start, end, speaker, text}}")
    segments = []
    for r in rows:
        segments.append({"start": float(r["start"]), "end": float(r["end"]), "speaker": str(r["speaker"]),
                         "text": str(r.get("text") or "")})
    segments.sort(key=lambda s: (s["start"], s["end"], s["speaker"]))
    rttm = read_rttm(rttm_path)
    bad_ids = {s["file_id"] for s in rttm} - {uri}
    if bad_ids:
        raise ValueError(f"{rttm_path}: RTTM file id(s) {sorted(bad_ids)} != uri {uri!r}")
    diar_timing = diar_timing or {}
    asr_timing = asr_timing or {}
    # audio duration
    source = None
    if diar_timing.get("audio_s"):
        audio_s, source = float(diar_timing["audio_s"]), "diarization timing.json"
    elif wav_path is not None and wav_path.is_file():
        import soundfile as sf

        audio_s, source = float(sf.info(str(wav_path)).duration), "wav"
    elif audio_s is not None:
        source = "--audio-s"
    else:
        ends = [s["end"] for s in segments] + [s["end"] for s in rttm]
        audio_s, source = (max(ends) if ends else 0.0), "last segment end (fallback)"
    # Some diarizers (DiariZen) emit segment ends a few ms past the end of the audio (frame rounding);
    # clamp to [0, audio_s] so the FORMATS §2 schema holds, and record how many were clamped.
    n_clamped = 0
    for s in segments:
        if s["end"] > audio_s or s["start"] < 0.0:
            n_clamped += 1
            s["start"] = min(max(s["start"], 0.0), audio_s)
            s["end"] = min(max(s["end"], s["start"]), audio_s)
    diar_s = float(diar_timing.get("diar_s", 0.0))
    asr_s = float(asr_timing.get("asr_s", 0.0))
    read_s = float(asr_timing.get("read_s", 0.0))
    timing = {"load_s": float(diar_timing.get("load_s", 0.0)) + float(asr_timing.get("load_s", 0.0)),
              "asr_s": asr_s, "diar_s": diar_s, "assign_s": 0.0, "ident_s": 0.0,
              "total_s": diar_s + asr_s + read_s,
              "peak_vram_mb": max(float(diar_timing.get("peak_vram_mb") or 0.0), float(asr_timing.get("peak_vram_mb") or 0.0)),
              "warm": bool(diar_timing.get("warm", False)) and bool(asr_timing.get("warm", False))}
    diar_meta = diar_meta or {}
    asr_meta = asr_meta or {}
    diar_desc = diar_meta.get("system") or ("DiariZen-large" if system.startswith("diarizen") else "community-1 fork fast+E")
    if diar_meta.get("model_id"):
        diar_desc += f" ({diar_meta['model_id']}@{str(diar_meta.get('model_revision', ''))[:8]})"
    engine = asr_meta.get("engine") or ("faster-whisper" if str(asr_meta.get("system", "")).startswith("whisper")
                                        else "paraformer")
    if asr_meta and ((system.endswith("-whisper")) != (engine == "faster-whisper")):
        raise ValueError(f"system {system} composed with {engine} ASR outputs ({asr_meta.get('system')})")
    if engine == "faster-whisper":
        o = asr_meta.get("options") or {}
        asr_desc = (f"faster-whisper {asr_meta.get('model_id', 'large-v3')} {asr_meta.get('compute_type', '?')} per "
                    f"diarized segment (sequential, beam {o.get('beam_size', '?')}, vad_filter {o.get('vad_filter', '?')}, "
                    f"condition_on_previous_text {o.get('condition_on_previous_text', '?')}, language {o.get('language', '?')})")
    else:
        asr_desc = (f"Paraformer-large per diarized segment ({asr_meta.get('model_id', 'FunASR')}, batch "
                    f"{asr_meta.get('batch_size', '?')}, dither {asr_meta.get('dither', '?')})")
    n_empty = sum(1 for s in segments if not s["text"].strip())
    cfg = json.dumps({"system": system, "diar": diar_desc, "asr": asr_desc, "min_dur_s": asr_meta.get("min_dur_s"),
                      "max_chunk_s": asr_meta.get("max_chunk_s")}, sort_keys=True)
    obj = {
        "uri": uri, "system": system, "mode": "no-regist", "audio_s": round(audio_s, 3),
        "segments": segments, "words": [], "diarization_rttm": f"{uri}.rttm", "identification": None,
        "timing": timing,
        "meta": {"asr": asr_desc, "diarization": diar_desc,
                 "device": asr_meta.get("device") or diar_meta.get("device") or "unknown",
                 "config_hash": hashlib.sha256(cfg.encode("utf-8")).hexdigest()[:16],
                 "composed_by": "wpf.baselines.compose_segasr", "audio_s_source": source,
                 "sources": {"rttm": str(rttm_path), "segasr": str(segasr_path)},
                 "n_rttm_segments": len(rttm), "n_segasr_rows": len(segments), "n_empty_text": n_empty,
                 "rttm_matches_segasr": len(rttm) == len(segments),
                 "n_segments_clamped_to_audio": n_clamped,
                 "timing_note": "total_s = diar_s + asr_s + read_s (two separate runs; no end-to-end wall time)",
                 "diarization_meta": {k: diar_meta[k] for k in ("system", "model_id", "model_revision", "versions") if k in diar_meta},
                 "asr_meta": {k: asr_meta[k] for k in ("system", "engine", "model_id", "model_repo", "compute_type",
                                                       "options", "batch_size", "dither", "min_dur_s",
                                                       "max_chunk_s", "versions") if k in asr_meta}},
    }
    if extra_meta:
        obj["meta"].update(extra_meta)
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(rttm_path, out_dir / f"{uri}.rttm")
    out = out_dir / f"{uri}.sdr.json"
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    if validate:
        errors = _validate(out)
        if errors:
            raise ValueError(f"{out}: schema errors: {errors}")
    return obj


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.baselines.compose_segasr", description=__doc__.split("\n")[0])
    ap.add_argument("--system", required=True, choices=SYSTEMS)
    ap.add_argument("--rttm-dir", required=True)
    ap.add_argument("--segasr-dir", required=True)
    ap.add_argument("--out", required=True, help="output folder (normally <experiment>/sdr)")
    ap.add_argument("--uris", nargs="*", default=None, help="default: every <uri>.segasr.json in --segasr-dir")
    ap.add_argument("--list", default=None, help="file with one uri per line (first tab-separated field)")
    ap.add_argument("--wav-dir", default=None)
    ap.add_argument("--audio-s", type=float, default=None)
    ap.add_argument("--no-validate", action="store_true")
    args = ap.parse_args(argv)
    rttm_dir, segasr_dir, out_dir = Path(args.rttm_dir), Path(args.segasr_dir), Path(args.out)
    uris = list(args.uris or [])
    if args.list:
        uris += [ln.split("\t")[0].strip() for ln in Path(args.list).read_text(encoding="utf-8").splitlines()
                 if ln.strip() and not ln.startswith("#")]
    if not uris:
        uris = sorted(p.name[: -len(".segasr.json")] for p in segasr_dir.glob("*.segasr.json"))
    diar_meta = _load_json(rttm_dir / "meta.json") or {}
    asr_meta = _load_json(segasr_dir / "segasr_meta.json") or {}
    n = 0
    for uri in uris:
        obj = compose(uri, args.system, rttm_dir / f"{uri}.rttm", segasr_dir / f"{uri}.segasr.json", out_dir,
                      diar_timing=_load_json(rttm_dir / f"{uri}.timing.json"),
                      asr_timing=_load_json(segasr_dir / f"{uri}.segasr.timing.json"),
                      diar_meta=diar_meta, asr_meta=asr_meta, audio_s=args.audio_s,
                      wav_path=Path(args.wav_dir) / f"{uri}.wav" if args.wav_dir else None,
                      validate=not args.no_validate)
        n += 1
        print(f"{uri}: {len(obj['segments'])} segments ({obj['meta']['n_empty_text']} empty), "
              f"{len({s['speaker'] for s in obj['segments']})} speakers, audio_s {obj['audio_s']} "
              f"({obj['meta']['audio_s_source']}) -> {out_dir / (uri + '.sdr.json')}")
    print(f"composed {n} files as {args.system}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
