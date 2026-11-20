"""Per-speaker enrollment of registration manifests with failure isolation (D3 enrollment cache).

``python -m wpf.cli enroll`` enrolls the merged roster of a manifest in one ``ensure_voiceprints`` call, so the
first speaker the fork's ``Voiceprint`` pipeline refuses aborts every speaker after it (sorted order).  This driver
uses the very same code path (``wpf.enroll.Enroller`` + ``ensure_voiceprints`` -> identical PYVP bytes / sidecars /
cache paths) but one speaker at a time, records every failure, and -- only when asked with
``--fallback-min-clean-ratio`` -- retries a refused speaker with a relaxed ``Voiceprint.min_clean_ratio`` (the fork
default 0.5 keeps only 3 s windows whose frames are >= 50 % single-speaker; a far-field speaker whose first 20 s are
almost entirely overlapped has no such window).  Same audio, same spans, same model: only the window-selection
strictness changes, and the sidecar gets ``fallback`` fields plus ``<cache dir>/_fallbacks.json`` so every cell that
uses such a voiceprint is auditable.

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/enroll_registration.py \\
        --registration pyannote_work/data/_p10/registration/alimeeting_test_farfield.jsonl [more manifests ...] \\
        [--data-root pyannote_work/data] [--fallback-min-clean-ratio 0.25 0.1] [--device cuda] [--out summary.json]
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wpf.enroll import Enroller, ensure_voiceprints, enrollment_key, load_manifest, voiceprint_path  # noqa: E402
from wpf.env import default_data_root, default_model_config  # noqa: E402


def merged_speakers(rows: list[dict]) -> dict[str, dict[str, Any]]:
    """``{key: {corpus, subset, source, roster, enroll_spans}}`` -- the same merge as ``wpf.cli enroll``."""
    merged: dict[str, dict[str, Any]] = {}
    for r in rows:
        m = merged.setdefault(enrollment_key(r), {"corpus": r["corpus"], "subset": r["subset"], "source": r["source"],
                                                  "roster": {}, "enroll_spans": {}})
        for name, rel in r["roster"].items():
            m["roster"].setdefault(name, rel)
            m["enroll_spans"].setdefault(name, r["enroll_spans"][name])
    return merged


def single_speaker_row(group: dict[str, Any], name: str) -> dict[str, Any]:
    return {"corpus": group["corpus"], "subset": group["subset"], "source": group["source"],
            "roster": {name: group["roster"][name]}, "enroll_spans": {name: group["enroll_spans"][name]}}


def enroll_manifest(manifest: Path, data_root: Path, cache_root: Path, device: str, max_s: float,
                    fallback_ratios: list[float], model_config: Optional[Path] = None) -> dict[str, Any]:
    rows = load_manifest(manifest)
    enrollers: dict[float, Enroller] = {}

    def factory(ratio: Optional[float]):
        def make() -> Enroller:
            key = -1.0 if ratio is None else ratio
            if key not in enrollers:
                e = Enroller(model_config, device=device, max_s=max_s)
                if ratio is not None:
                    e.pipeline.min_clean_ratio = float(ratio)  # the only change vs the standard enroller
                enrollers[key] = e
            return enrollers[key]
        return make

    out: dict[str, Any] = {"manifest": str(manifest), "groups": {}}
    for key, group in merged_speakers(rows).items():
        cache_dir = cache_root / "voiceprints" / key
        g: dict[str, Any] = {"n_speakers": len(group["roster"]), "cached": 0, "enrolled": 0, "fallback": [], "failed": {},
                             "warnings": {}, "enroll_s": 0.0}
        t_group = time.perf_counter()
        for name in sorted(group["roster"]):
            row = single_speaker_row(group, name)
            if voiceprint_path(cache_root, row, name).is_file():
                g["cached"] += 1
                continue
            attempts: list[Optional[float]] = [None] + list(fallback_ratios)
            last_error = None
            for ratio in attempts:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        _, info = ensure_voiceprints(row, data_root, cache_root, factory(ratio), max_s=max_s)
                    except ValueError as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                        if ratio is None:
                            g["failed"][name] = {"standard_error": last_error}
                        continue
                msgs = sorted({str(w.message) for w in caught if "overlapped speech" in str(w.message) or "quality" in str(w.message)})
                if msgs:
                    g["warnings"][name] = msgs
                g["enrolled"] += 1
                g["enroll_s"] += float(info["enroll_s"])
                if ratio is not None:
                    side_path = voiceprint_path(cache_root, row, name).with_suffix(".json")
                    side = json.loads(side_path.read_text(encoding="utf-8"))
                    side["fallback"] = {"min_clean_ratio": ratio, "standard_min_clean_ratio": 0.5,
                                        "standard_error": g["failed"][name]["standard_error"],
                                        "note": "same audio / spans / model; only the Voiceprint window-selection strictness was relaxed"}
                    side_path.write_text(json.dumps(side, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                    g["fallback"].append({"speaker": name, "min_clean_ratio": ratio, "quality": round(side["quality"], 4),
                                          "num_windows": side["num_windows"], "standard_error": g["failed"][name]["standard_error"]})
                    g["failed"].pop(name, None)
                    fb_path = cache_dir / "_fallbacks.json"
                    fb = json.loads(fb_path.read_text(encoding="utf-8")) if fb_path.is_file() else []
                    fb = [x for x in fb if x.get("speaker") != name] + [dict(g["fallback"][-1], created_utc=side.get("created_utc"))]
                    fb_path.write_text(json.dumps(fb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                break
            else:
                g["failed"][name] = {"standard_error": g["failed"].get(name, {}).get("standard_error"),
                                     "last_error": last_error, "fallback_ratios_tried": fallback_ratios}
        g["wall_s"] = round(time.perf_counter() - t_group, 1)
        # quality statistics of the whole cache dir after this pass
        qs, fbq = [], []
        for side_path in sorted(cache_dir.glob("*.json")):
            if side_path.name.startswith("_"):
                continue
            side = json.loads(side_path.read_text(encoding="utf-8"))
            qs.append(float(side["quality"]))
            if side.get("fallback"):
                fbq.append(float(side["quality"]))
        g["cache_dir"] = str(cache_dir)
        g["n_cached_after"] = len(list(cache_dir.glob("*.pyvp"))) if cache_dir.is_dir() else 0
        g["quality"] = {"min": round(min(qs), 4), "median": round(statistics.median(qs), 4), "max": round(max(qs), 4),
                        "n": len(qs), "fallback_qualities": [round(q, 4) for q in fbq]} if qs else None
        g["complete"] = g["n_cached_after"] == g["n_speakers"]
        out["groups"][key] = g
        print(json.dumps({"key": key, **{k: v for k, v in g.items() if k not in ("warnings",)}}, ensure_ascii=False), flush=True)
    out["enroller_load_s"] = {str(k): round(e.load_s, 3) for k, e in enrollers.items()}
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--registration", nargs="+", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--cache-root")
    ap.add_argument("--model-config")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-s", type=float, default=30.0)
    ap.add_argument("--fallback-min-clean-ratio", type=float, nargs="*", default=[],
                    help="relaxed Voiceprint.min_clean_ratio values tried, in order, for speakers the standard enrollment refuses")
    ap.add_argument("--out", help="summary json")
    args = ap.parse_args(argv)
    data_root = Path(args.data_root).resolve() if args.data_root else default_data_root()
    cache_root = Path(args.cache_root).resolve() if args.cache_root else data_root / "_p10"
    model_config = Path(args.model_config) if args.model_config else default_model_config()
    t0 = time.perf_counter()
    summary = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "manifests": [], "fallback_ratios": args.fallback_min_clean_ratio}
    rc = 0
    for m in args.registration:
        res = enroll_manifest(Path(m), data_root, cache_root, args.device, args.max_s, args.fallback_min_clean_ratio, model_config)
        summary["manifests"].append(res)
        if any(g["failed"] or not g["complete"] for g in res["groups"].values()):
            rc = 1
    summary["wall_s"] = round(time.perf_counter() - t0, 1)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({"wall_s": summary["wall_s"], "exit": rc}, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    sys.exit(main())
