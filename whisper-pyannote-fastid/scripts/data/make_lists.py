# Provenance: copied 2026-10-03 (release task E3) from the research harness
#   pyannote_work/eval/tools/make_lists.py (sha256 4d2aaac18f35d9fa...).
# Release changes: env_setup() uses to_mono16k.workspace() instead of pyeval.env.setup(); docstring paths. --smoke builds the research smoke list (needs VoxConverse dev + the private crop).
# Runs standalone: no import of the harness package `pyeval`; sibling imports only (scripts/data/).
"""Build frozen URI lists ``data/<dataset>/lists/<name>.lst`` from the wav/rttm on disk.

A URI qualifies when ``wav/<subset>/<uri>.wav`` exists and (unless
``--allow-missing-rttm``) ``rttm/<subset>/<uri>.rttm`` too.  Lists are frozen:
an existing list with different content is only overwritten with ``--force``.
Every list gets a ``<name>.lst.sha256`` sidecar and a ``<name>.meta.json``
(uris, durations, speaker counts, selection options) so tier hashes can be
recorded in ``meta.json`` of each experiment.

Examples::

    python scripts/data/make_lists.py --dataset voxconverse --subset dev --name dev            # every file
    python scripts/data/make_lists.py --dataset voxconverse --subset dev --name dev_short --max-duration 300 --n 3 --seed 0
    python scripts/data/make_lists.py --smoke        # 2 VoxConverse dev files < 2 min + the private 3-min crop
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))


def env_setup() -> dict:
    """Workspace paths (``data_dir`` etc.) from :func:`to_mono16k.workspace` (no harness import); also sets the
    hygiene variables the harness set (``PYANNOTE_METRICS_ENABLED=false``, ``HF_HUB_OFFLINE=1``, ``USE_TF=0``)."""
    from to_mono16k import workspace  # sibling module

    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("USE_TF", "0")
    return workspace()


@dataclass
class FileEntry:
    """One candidate recording."""

    uri: str
    duration: float
    n_speakers: Optional[int]
    has_rttm: bool


def rttm_speakers(path: Path) -> int:
    """Number of distinct speaker labels in an RTTM file (no pyannote import needed)."""
    labels = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 8 and parts[0] == "SPEAKER":
                labels.add(parts[7])
    return len(labels)


def scan_dataset(data_dir: Path, dataset: str, subset: str, require_rttm: bool = True) -> list[FileEntry]:
    """Return every URI of ``data/<dataset>`` that has a wav (and rttm) in ``subset``, sorted by name."""
    wav_dir = data_dir / dataset / "wav" / subset
    rttm_dir = data_dir / dataset / "rttm" / subset
    if not wav_dir.is_dir():
        return []
    entries: list[FileEntry] = []
    for wav in sorted(wav_dir.glob("*.wav")):
        rttm = rttm_dir / f"{wav.stem}.rttm"
        has_rttm = rttm.is_file()
        if require_rttm and not has_rttm:
            continue
        info = sf.info(str(wav))
        entries.append(FileEntry(wav.stem, info.frames / info.samplerate, rttm_speakers(rttm) if has_rttm else None, has_rttm))
    return entries


def select(entries: list[FileEntry], min_duration: float = 0.0, max_duration: Optional[float] = None,
           min_speakers: Optional[int] = None, n: Optional[int] = None, seed: int = 0,
           order: str = "name") -> list[FileEntry]:
    """Filter by duration / speaker count, then keep ``n`` entries (random with ``seed`` or by ``order``)."""
    keep = [e for e in entries if e.duration >= min_duration and (max_duration is None or e.duration < max_duration)
            and (min_speakers is None or (e.n_speakers or 0) >= min_speakers)]
    if order == "shortest":
        keep.sort(key=lambda e: (e.duration, e.uri))
    elif order == "longest":
        keep.sort(key=lambda e: (-e.duration, e.uri))
    elif order == "random":
        rng = np.random.default_rng(seed)
        keep = [keep[i] for i in rng.permutation(len(keep))]
    else:
        keep.sort(key=lambda e: e.uri)
    if n is not None:
        keep = keep[:n]
    return keep


def sha256_text(text: str) -> str:
    """sha256 of a UTF-8 string."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_list(data_dir: Path, dataset: str, name: str, entries: list[FileEntry], options: dict,
               force: bool = False) -> Path:
    """Write ``lists/<name>.lst`` (+ ``.sha256`` sidecar and ``.meta.json``); frozen unless ``force``."""
    lists_dir = data_dir / dataset / "lists"
    lists_dir.mkdir(parents=True, exist_ok=True)
    path = lists_dir / f"{name}.lst"
    text = "".join(f"{e.uri}\n" for e in entries)
    digest = sha256_text(text)
    if path.is_file():
        old = path.read_text(encoding="utf-8")
        if old == text:
            print(f"unchanged: {path} ({len(entries)} uris, sha256 {digest[:16]}...)")
        elif not force:
            raise SystemExit(f"{path} exists with different content (frozen list); use --force to replace it")
        else:
            print(f"WARNING: replacing frozen list {path} (old sha256 {sha256_text(old)[:16]}...)")
    path.write_text(text, encoding="utf-8")
    path.with_name(path.name + ".sha256").write_text(f"{digest} *{path.as_posix()}\n", encoding="utf-8")
    meta = {
        "dataset": dataset,
        "name": name,
        "sha256": digest,
        "n_files": len(entries),
        "total_hours": round(sum(e.duration for e in entries) / 3600.0, 4),
        "options": options,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": [asdict(e) for e in entries],
    }
    (lists_dir / f"{name}.meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {path}: {len(entries)} uris, {meta['total_hours']:.3f} h, sha256 {digest[:16]}...")
    return path


def build_smoke(data_dir: Path, max_duration: float, seed: int, force: bool,
                private_uri: str = "private_rec_r1_crop3min", private_subset: str = "test") -> None:
    """Smoke list v1: 2 VoxConverse dev files < ``max_duration`` s (>= 2 speakers preferred) + the private crop."""
    vox = scan_dataset(data_dir, "voxconverse", "dev", require_rttm=True)
    if not vox:
        print("WARNING: no VoxConverse dev wav+rttm pairs found (download/extract first); skipping voxconverse/smoke")
    else:
        cand = select(vox, min_duration=45.0, max_duration=max_duration, min_speakers=2, n=None, order="name")
        if len(cand) < 2:
            cand = select(vox, max_duration=max_duration, n=None, order="name")
        chosen = select(cand, n=2, seed=seed, order="random")
        chosen.sort(key=lambda e: e.uri)
        if len(chosen) < 2:
            print(f"WARNING: only {len(chosen)} VoxConverse dev files < {max_duration}s available")
        write_list(data_dir, "voxconverse", "smoke", chosen,
                   {"subset": "dev", "max_duration": max_duration, "min_speakers": 2, "n": 2, "seed": seed, "smoke": "v1"},
                   force=force)
    priv = scan_dataset(data_dir, "private", private_subset, require_rttm=False)
    crop = [e for e in priv if e.uri == private_uri]
    if not crop:
        print(f"WARNING: {private_uri} not found under data/private/wav/{private_subset}; "
              f"run the harness's tools/make_private_crop.py --start <s> first; skipping private/smoke")
        return
    write_list(data_dir, "private", "smoke", crop,
               {"subset": private_subset, "uris": [private_uri], "smoke": "v1", "note": "reference RTTM arrives with hand labelling"},
               force=force)


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entry point."""
    cfg = env_setup()
    data_dir = Path(cfg["data_dir"])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", help="dataset dir under data/ (voxconverse, ami, aishell4, alimeeting, private, ...)")
    ap.add_argument("--subset", default="dev", help="subset dir under wav/ and rttm/ (default dev)")
    ap.add_argument("--name", help="list name -> data/<dataset>/lists/<name>.lst (default = subset)")
    ap.add_argument("--min-duration", type=float, default=0.0, help="keep files with duration >= this (s)")
    ap.add_argument("--max-duration", type=float, default=None, help="keep files with duration < this (s)")
    ap.add_argument("--min-speakers", type=int, default=None, help="keep files with >= this many reference speakers")
    ap.add_argument("--n", type=int, default=None, help="keep at most n files")
    ap.add_argument("--seed", type=int, default=0, help="seed for --order random")
    ap.add_argument("--order", choices=["name", "random", "shortest", "longest"], default="name",
                    help="ordering used before truncating to --n (default name; random uses --seed)")
    ap.add_argument("--allow-missing-rttm", action="store_true", help="include wavs without a reference RTTM")
    ap.add_argument("--smoke", action="store_true",
                    help="build smoke.lst v1 (2 VoxConverse dev files < --max-duration [120] + private crop)")
    ap.add_argument("--force", action="store_true", help="overwrite a frozen list with different content")
    args = ap.parse_args(argv)

    if args.smoke:
        build_smoke(data_dir, args.max_duration or 120.0, args.seed, args.force)
        return 0
    if not args.dataset:
        ap.error("--dataset is required unless --smoke")
    entries = scan_dataset(data_dir, args.dataset, args.subset, require_rttm=not args.allow_missing_rttm)
    if not entries:
        raise SystemExit(f"no candidates in {data_dir / args.dataset / 'wav' / args.subset}"
                         + ("" if args.allow_missing_rttm else " with matching rttm"))
    chosen = select(entries, args.min_duration, args.max_duration, args.min_speakers, args.n, args.seed, args.order)
    if not chosen:
        raise SystemExit("no files left after filtering")
    opts = {k: getattr(args, k) for k in ("subset", "min_duration", "max_duration", "min_speakers", "n", "seed", "order",
                                          "allow_missing_rttm")}
    write_list(data_dir, args.dataset, args.name or args.subset, chosen, opts, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
