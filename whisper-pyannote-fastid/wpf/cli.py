"""CLI for ``ours-wordassign``: ``run`` (a list of files -> FORMATS.md §2 outputs) and ``enroll`` (voiceprints).

Run from ``Sound_Process/`` with ``PYTHONPATH=release/whisper-pyannote-fastid`` (defaults then find
``pyannote_work/``; every path can be overridden)::

    python -m wpf.cli run --list files.tsv --out outputs/ours/no-regist [--language zh] [--counting-v2] [--asr-batch 16]
    python -m wpf.cli run --list files.tsv --out outputs/ours/match-regist --mode match-regist \\
        --registration pyannote_work/data/_p10/registration/alimeeting_eval_headset.jsonl --n-over 0 \\
        --data-root pyannote_work/data
    python -m wpf.cli enroll --registration <manifest.jsonl> --data-root pyannote_work/data

``--list``: one ``uri<TAB>wav_path`` per line (blank lines and ``#`` comments ignored; a relative wav path is
resolved against the current directory, then against the list's directory). ``run`` writes
``<out>/<uri>.sdr.json`` + ``<out>/<uri>.rttm`` (from ``speaker_diarization``), ``<out>/run.log`` and
``<out>/meta.json``. Exit code 1 if any file failed (the others are still processed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

if __package__ in (None, ""):  # allow `python wpf/cli.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wpf.env import default_calib_dir, default_data_root, default_model_config, find_work_dir  # noqa: E402

log = logging.getLogger("wpf.cli")


# ----------------------------------------------------------------------------------- helpers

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
    if not items:
        raise ValueError(f"{path}: empty list")
    return items


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def setup_logging(log_file: Optional[Path]) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    sh = logging.StreamHandler(sys.stderr)
    sh.setFormatter(fmt)
    root.addHandler(sh)
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(obj, fp, ensure_ascii=False, indent=1, allow_nan=False)
        fp.write("\n")


def _resolve_paths(args: argparse.Namespace) -> dict[str, Optional[Path]]:
    model_config = Path(args.model_config) if args.model_config else default_model_config()
    data_root = Path(args.data_root) if args.data_root else default_data_root()
    cache_root = Path(args.cache_root) if getattr(args, "cache_root", None) else (data_root / "_p10" if data_root else None)
    calib_dir = default_calib_dir()
    thresholds = Path(args.thresholds) if getattr(args, "thresholds", None) else (calib_dir / "thresholds_v1.json" if calib_dir else None)
    calib = Path(args.calib) if getattr(args, "calib", None) else (calib_dir / "calib_v1.json" if calib_dir else None)
    if thresholds is not None and not thresholds.is_file():
        thresholds = None
    if calib is not None and not calib.is_file():
        calib = None
    return {"model_config": model_config, "data_root": data_root, "cache_root": cache_root,
            "thresholds": thresholds, "calib": calib}


def _add_common(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--model-config", help="community-1 config.yaml (default: pyannote_work/models/speaker-diarization-community-1/config.yaml)")
    ap.add_argument("--data-root", help="benchmark data root (default: pyannote_work/data)")
    ap.add_argument("--cache-root", help="voiceprint cache root (default: <data-root>/_p10)")
    ap.add_argument("--device", default="cuda")


# ----------------------------------------------------------------------------------- enroll

def cmd_enroll(args: argparse.Namespace) -> int:
    from wpf.enroll import Enroller, ensure_voiceprints, enrollment_key, load_manifest

    paths = _resolve_paths(args)
    setup_logging(None)
    rows = load_manifest(Path(args.registration))
    if args.uri:
        rows = [r for r in rows if r["uri"] in set(args.uri)]
    # dedupe speakers across rows: one enrollment per (key, speaker)
    merged: dict[str, dict[str, Any]] = {}
    for r in rows:
        m = merged.setdefault(enrollment_key(r), {"corpus": r["corpus"], "subset": r["subset"], "source": r["source"],
                                                  "roster": {}, "enroll_spans": {}})
        for name, rel in r["roster"].items():
            m["roster"].setdefault(name, rel)
            m["enroll_spans"].setdefault(name, r["enroll_spans"][name])
    enroller: list[Enroller] = []

    def factory() -> Enroller:
        if not enroller:
            enroller.append(Enroller(paths["model_config"], device=args.device, max_s=args.max_s))
        return enroller[0]

    total = {"n_voiceprints": 0, "n_cached": 0, "n_enrolled": 0, "enroll_s": 0.0, "n_fallback": 0, "n_failed": 0}
    failures: dict[str, dict[str, Any]] = {}
    fallbacks: dict[str, list[dict[str, Any]]] = {}
    for key, row in merged.items():
        # per-speaker failure isolation: a refused speaker is recorded and the others are still enrolled
        _, info = ensure_voiceprints(row, paths["data_root"], paths["cache_root"], factory, max_s=args.max_s, force=args.force,
                                     isolate_failures=True, min_clean_ratio_fallback=args.min_clean_ratio_fallback)
        log.info("%s: %d voiceprints (%d cached, %d enrolled, %d fallback, %d failed, %.1f s)", key, info["n_voiceprints"],
                 info["n_cached"], info["n_enrolled"], info.get("n_fallback", 0), info.get("n_failed", 0), info["enroll_s"])
        for k in total:
            total[k] += info.get(k, 0)
        if info.get("failures"):
            failures[key] = info["failures"]
            for name, f in info["failures"].items():
                log.error("%s/%s: enrollment FAILED: %s%s", key, name, f["error"],
                          f" | fallback {f.get('fallback_min_clean_ratio')}: {f.get('fallback_error')}" if f.get("fallback_error") else "")
        if info.get("fallback"):
            fallbacks[key] = info["fallback"]
            for fb in info["fallback"]:
                log.warning("%s/%s: enrolled with FALLBACK min_clean_ratio %s (quality %.3f, %d windows); standard error: %s", key,
                            fb["speaker"], fb["min_clean_ratio"], fb["quality"], fb["num_windows"], fb["standard_error"])
    print(json.dumps({"registration": str(args.registration), "cache_root": str(paths["cache_root"]), **total,
                      "min_clean_ratio_fallback": args.min_clean_ratio_fallback, "fallback": fallbacks, "failures": failures,
                      "enroller_load_s": enroller[0].load_s if enroller else 0.0}, ensure_ascii=False))
    return 1 if failures else 0


# ----------------------------------------------------------------------------------- run

def cmd_run(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "run.log")
    paths = _resolve_paths(args)
    regist = args.mode != "no-regist"
    if regist and not args.registration:
        log.error("--registration is required for mode %s", args.mode)
        return 2
    if args.mode == "match-regist" and args.n_over != 0:
        log.warning("match-regist implies --n-over 0 (got %d); using 0", args.n_over)
        args.n_over = 0
    items = read_list(Path(args.list))
    log.info("%d file(s) from %s; mode=%s out=%s", len(items), args.list, args.mode, out_dir)
    if args.reuse:
        if not regist:
            log.error("--reuse only applies to the registration modes")
            return 2
        return _cmd_run_reuse(args, items, paths, out_dir)

    from wpf.eval.schema import validate_sdr
    from wpf.pipeline import OursWordAssign, write_outputs

    rows = None
    reg_meta = None
    enroller_holder: list[Any] = []
    if regist:
        from wpf.enroll import Enroller, ensure_voiceprints, load_manifest, select_row

        reg_path = Path(args.registration)
        rows = load_manifest(reg_path)
        reg_meta = {"path": str(reg_path), "sha256": sha256_of(reg_path), "n_rows": len(rows), "n_over": args.n_over}

        def enroller_factory() -> Any:
            if not enroller_holder:
                enroller_holder.append(Enroller(paths["model_config"], device=args.device))
            return enroller_holder[0]

    t0 = time.perf_counter()
    system = OursWordAssign(mode=args.mode, language=args.language, asr_batch=args.asr_batch, counting_v2=args.counting_v2,
                            model_config=paths["model_config"], device=args.device, fill_nearest_s=args.fill_nearest_s,
                            turn_gap_s=args.turn_gap_s, thresholds=paths["thresholds"], calib=paths["calib"],
                            asr_model=args.asr_model, compute_type=args.compute_type, beam_size=args.beam_size,
                            vad_mode=args.vad_mode, assign_rule=args.assign)
    log.info("system loaded in %.1f s (config_hash %s)", time.perf_counter() - t0, system._static_meta["config_hash"])

    meta: dict[str, Any] = {
        "system": system.system, "mode": args.mode, "n_over": args.n_over if regist else None,
        "assign_rule": args.assign if regist else None,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "list": {"path": str(args.list), "sha256": sha256_of(Path(args.list)), "n_files": len(items)},
        "registration": reg_meta,
        "args": {k: v for k, v in vars(args).items() if k != "func"}
                | {"resolved_paths": {k: (str(v) if v else None) for k, v in paths.items()}},
        "work_dir": str(find_work_dir()) if find_work_dir() else None,
        "static": {k: system._static_meta[k] for k in ("asr", "diarization", "device", "config_hash", "config", "models",
                                                     "pyannote_fork", "release_repo", "versions", "environment",
                                                     "assignment", "identification_policy", "timing_semantics",
                                                     "load_s_once", "load_breakdown_s")},
        "files": [],
    }
    meta_path = out_dir / "meta.json"
    failed = 0
    for uri, wav in items:
        entry: dict[str, Any] = {"uri": uri, "wav": str(wav), "ok": False}
        try:
            voiceprints, enrollment = None, None
            if regist:
                row = select_row(rows, uri, args.mode, args.n_over)
                voiceprints, enrollment = ensure_voiceprints(row, paths["data_root"], paths["cache_root"], enroller_factory)
                entry["roster"] = sorted(voiceprints)
                log.info("%s: roster of %d voiceprints (%d cached, %d enrolled in %.1f s)", uri, len(voiceprints),
                         enrollment["n_cached"], enrollment["n_enrolled"], enrollment["enroll_s"])
            result, rttm, centroids = system.run(wav, uri, voiceprints=voiceprints, enrollment=enrollment)
            errors = validate_sdr(result)
            if errors:
                raise RuntimeError("schema violations: " + "; ".join(errors[:10]))
            sdr_path, rttm_path, npz_path = write_outputs(result, rttm, out_dir, centroids=centroids)
            st, tm = result["meta"]["stats"], result["timing"]
            entry.update({"ok": True, "sdr": sdr_path.name, "rttm": rttm_path.name, "audio_s": result["audio_s"],
                          "centroids": npz_path.name if npz_path else None,
                          "n_diar_speakers": st["n_diar_speakers"], "n_segments": st["n_segments"], "n_words": st["n_words"],
                          "timing": tm, "identification": result["identification"]})
            log.info("%s: %.1f s audio, %d speakers, %d turns, %d words; asr %.1f s diar %.1f s assign %.2f s ident %.2f s "
                     "total %.1f s peak %.0f MB", uri, result["audio_s"], st["n_diar_speakers"], st["n_segments"], st["n_words"],
                     tm["asr_s"], tm["diar_s"], tm["assign_s"], tm["ident_s"], tm["total_s"], tm["peak_vram_mb"])
            if regist:
                for d in result["meta"]["identification_details"]:
                    log.info("%s: %s -> %s (candidate %s, cos %s, conf %s, %s)", uri, d["speaker"], d["name"], d["candidate"],
                             None if d["raw_score"] is None else round(d["raw_score"], 4), d["confidence"], d["reason"])
        except Exception as exc:  # noqa: BLE001
            failed += 1
            entry["error"] = f"{type(exc).__name__}: {exc}"
            log.exception("%s: FAILED", uri)
        meta["files"].append(entry)
        write_json(meta_path, meta)
    log.info("done: %d/%d ok", len(items) - failed, len(items))
    return 1 if failed else 0


# ----------------------------------------------------------------------------------- run --reuse

def _cmd_run_reuse(args: argparse.Namespace, items: list[tuple[str, Path]], paths: dict[str, Optional[Path]], out_dir: Path) -> int:
    """Registration modes from a finished no-regist run: enrollment lookup + overlay + thresholding + relabelling only."""
    from wpf.enroll import Enroller, ensure_voiceprints, load_manifest, select_row
    from wpf.eval.schema import validate_sdr
    from wpf.identify import load_operating_point
    from wpf.pipeline import write_outputs
    from wpf.reuse import reuse_file, warm_up

    src = Path(args.reuse)
    if not src.is_dir():
        log.error("--reuse dir not found: %s", src)
        return 2
    reg_path = Path(args.registration)
    rows = load_manifest(reg_path)
    t0 = time.perf_counter()
    op = load_operating_point(paths["thresholds"], paths["calib"])
    import_s = warm_up()  # fork scoring functions (torch import) -- outside the per-file ident_s
    process_load_s = time.perf_counter() - t0
    log.info("REUSE %s -> %s: operating point raw cosine >= %.4f (%s); fork import %.1f s", src, args.mode, op.threshold_raw,
             op.threshold_key, import_s)
    enroller_holder: list[Any] = []

    def enroller_factory() -> Any:
        if not enroller_holder:
            log.warning("voiceprint not cached: loading the Voiceprint pipeline on %s", args.device)
            enroller_holder.append(Enroller(paths["model_config"], device=args.device))
        return enroller_holder[0]

    src_meta: dict[str, Any] = {}
    if (src / "meta.json").is_file():
        try:
            with open(src / "meta.json", "r", encoding="utf-8") as fp:
                src_meta = json.load(fp)
        except (OSError, ValueError) as exc:
            log.warning("cannot read %s: %s", src / "meta.json", exc)
    meta: dict[str, Any] = {
        "system": src_meta.get("system"), "mode": args.mode, "n_over": args.n_over, "assign_rule": args.assign,
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "list": {"path": str(args.list), "sha256": sha256_of(Path(args.list)), "n_files": len(items)},
        "registration": {"path": str(reg_path), "sha256": sha256_of(reg_path), "n_rows": len(rows), "n_over": args.n_over},
        "args": {k: v for k, v in vars(args).items() if k != "func"} | {"resolved_paths": {k: (str(v) if v else None) for k, v in paths.items()}},
        "reuse": {"source_dir": str(src), "source_meta_present": bool(src_meta), "source_system": src_meta.get("system"),
                  "source_mode": src_meta.get("mode"), "source_config_hash": (src_meta.get("static") or {}).get("config_hash"),
                  "identification_policy": op.describe(),
                  "process_load_s": process_load_s, "fork_import_s": import_s,
                  "note": "no ASR / diarization models loaded; timing.load_s/asr_s/diar_s/assign_s are copied from the source run"},
        "static": src_meta.get("static"),
        "files": [],
    }
    meta_path = out_dir / "meta.json"
    failed = 0
    for uri, _wav in items:
        entry: dict[str, Any] = {"uri": uri, "ok": False, "reused_from": str(src)}
        try:
            row = select_row(rows, uri, args.mode, args.n_over)
            voiceprints, enrollment = ensure_voiceprints(row, paths["data_root"], paths["cache_root"], enroller_factory)
            entry["roster"] = sorted(voiceprints)
            out = reuse_file(src, uri, voiceprints, op, args.mode, n_over=args.n_over, enrollment=enrollment, assign_rule=args.assign)
            errors = validate_sdr(out.result)
            if errors:
                raise RuntimeError("schema violations: " + "; ".join(errors[:10]))
            sdr_path, rttm_path, npz_path = write_outputs(out.result, out.rttm_bytes, out_dir, centroids_bytes=out.centroids_bytes)
            written_md5 = hashlib.md5(rttm_path.read_bytes()).hexdigest()
            if written_md5 != out.rttm_md5:
                raise RuntimeError(f"reused RTTM not byte-identical ({written_md5} != {out.rttm_md5})")
            if meta["system"] is None:
                meta["system"] = out.result["system"]
            st, tm = out.result["meta"]["stats"], out.result["timing"]
            entry.update({"ok": True, "sdr": sdr_path.name, "rttm": rttm_path.name, "rttm_md5": written_md5,
                          "centroids": npz_path.name if npz_path else None, "source_sdr_sha256": out.source_sdr_sha256,
                          "audio_s": out.result["audio_s"], "n_diar_speakers": st.get("n_diar_speakers"),
                          "n_segments": st.get("n_segments"), "n_words": st.get("n_words"), "timing": tm,
                          "identification": out.result["identification"]})
            log.info("%s: reused (%d voiceprints, %d cached, %d enrolled); ident %.4f s; RTTM md5 %s identical", uri, len(voiceprints),
                     enrollment["n_cached"], enrollment["n_enrolled"], tm["ident_s"], written_md5)
            for d in out.result["meta"]["identification_details"]:
                log.info("%s: %s -> %s (candidate %s, cos %s, conf %s, %s)", uri, d["speaker"], d["name"], d["candidate"],
                         None if d["raw_score"] is None else round(d["raw_score"], 4), d["confidence"], d["reason"])
        except Exception as exc:  # noqa: BLE001
            failed += 1
            entry["error"] = f"{type(exc).__name__}: {exc}"
            log.exception("%s: FAILED", uri)
        meta["files"].append(entry)
        write_json(meta_path, meta)
    log.info("done: %d/%d ok (reuse)", len(items) - failed, len(items))
    return 1 if failed else 0


# ----------------------------------------------------------------------------------- main

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m wpf.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="speaker-attributed transcription of a file list")
    r.add_argument("--list", required=True, help="uri<TAB>wav per line")
    r.add_argument("--out", required=True, help="output directory")
    r.add_argument("--mode", default="no-regist", choices=("no-regist", "match-regist", "over-regist"))
    r.add_argument("--registration", help="registration manifest .jsonl (registration modes)")
    r.add_argument("--n-over", type=int, default=0, help="over-regist extras (row selector); 0 for match-regist")
    r.add_argument("--language", default="zh", help="whisper language code (default zh)")
    r.add_argument("--counting-v2", action="store_true", help="VBxClusteringV2 counting guards (default off)")
    r.add_argument("--asr-batch", type=int, default=16)
    r.add_argument("--asr-model", default="large-v3")
    r.add_argument("--compute-type", default="float16")
    r.add_argument("--beam-size", type=int, default=5)
    r.add_argument("--vad-mode", default="chunk", choices=("chunk", "filter"),
                   help="chunk (default): full-coverage clips, VAD only picks cut points (system ours-wordassign); "
                        "filter: faster-whisper built-in vad_filter (system ours-wordassign-vadfilter)")
    r.add_argument("--reuse", metavar="NO_REGIST_DIR",
                   help="registration modes only: reuse <uri>.sdr.json + <uri>.centroids.npz + <uri>.rttm of a finished no-regist run; "
                        "runs enrollment-cache lookup + matching + thresholding + relabelling only (no ASR / diarization)")
    r.add_argument("--assign", default="post-filter", choices=("post-filter", "eligible-first"),
                   help="registration modes: post-filter (default, FORMATS §5: closed-set Hungarian, then reject assigned pairs below "
                        "the operating point) or eligible-first (sub-threshold pairs excluded before the one-to-one assignment; "
                        "recorded in the config hash)")
    r.add_argument("--fill-nearest-s", type=float, default=1.0)
    r.add_argument("--turn-gap-s", type=float, default=1.0)
    r.add_argument("--thresholds", help="thresholds_v1.json (default: pyannote_work/eval/calib/thresholds_v1.json)")
    r.add_argument("--calib", help="calib_v1.json (default: pyannote_work/eval/calib/calib_v1.json)")
    _add_common(r)
    r.set_defaults(func=cmd_run)

    e = sub.add_parser("enroll", help="enroll (and cache) the voiceprints of a registration manifest")
    e.add_argument("--registration", required=True)
    e.add_argument("--uri", nargs="*", help="only these uris (default: every row)")
    e.add_argument("--max-s", type=float, default=30.0)
    e.add_argument("--force", action="store_true", help="re-enroll even when cached")
    e.add_argument("--min-clean-ratio-fallback", type=float, default=None, metavar="X",
                   help="retry a refused speaker once with Voiceprint.min_clean_ratio = X (fork default 0.5) and flag the sidecar "
                        "`fallback: {...}` (same format as scripts/enroll_registration.py); failures are isolated per speaker either way")
    _add_common(e)
    e.set_defaults(func=cmd_enroll)
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
