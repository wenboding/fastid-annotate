"""Cross-corpus Over-Regist variant of the AISHELL-4 far-field registration manifest (lead decision 2026-10-01).

AISHELL-4 speaker ids are per meeting: the same participants recur across the sessions of a room under different
labels, so same-corpus Over-Regist extras can be the *same person* as a meeting speaker and every such "false accept"
is a label artefact (D3 report, "D3 eligible-first ablation" section 5).  This variant keeps every AISHELL-4 row as it is
(same-meeting far-field enrollment, same ``exclude_spans``, same n_over 0 row) but draws the Over-Regist extras from a
corpus with **global** speaker ids: the 60 AliMeeting **Test** speakers with far-field enrollment
(``registration/alimeeting_test_farfield.jsonl``; their voiceprints are already cached).

Rows (``registration/aishell4_test_farfield_xcorpus.jsonl``): ``source = "farfield_xcorpus"``,
``extras_source = "alimeeting_test_farfield"``, ``extras`` = the first n_over names of one deterministic permutation per
meeting -- ``numpy.random.default_rng(seed + stable_hash(uri)).permutation(len(pool))`` over the sorted pool, the B4
recipe with the AliMeeting-test pool, so the extras are nested across n_over -- and the extras' ``roster`` /
``enroll_spans`` / ``enroll_s`` / ``roster_uri`` / ``labels`` entries copied from the AliMeeting rows (the wav path is
rewritten relative to ``<data_root>/aishell4/``: ``../alimeeting/wav/test/<uri>.wav``).

Cache mapping: ``wpf.enroll`` keys the voiceprint cache by ``<corpus>_<subset>_<source>`` of the *row*, so these rows
resolve ``<data_root>/_p10/voiceprints/aishell4_test_farfield_xcorpus/<name>.pyvp``.  ``build`` populates that folder
with **byte-identical copies** of the 116 ``aishell4_test_farfield`` and the 60 ``alimeeting_test_farfield`` voiceprints
(+ their ``.json`` sidecars, which gain an ``xcorpus_copy`` block, and the merged ``_fallbacks.json``), verifies every
copy by sha256 and lists the origins in ``_provenance.json``.  No new enrollment happens.

The per-clip manifest (``registration/clips/aishell4_test_farfield_xcorpus.jsonl``) is derived with
``wpf.eval.registration_clips`` (``extras_source`` is propagated into every clip row).  Clip protocol v2 (utterance-aligned
clips): ``python -m wpf.eval.registration_clips build --corpus aishell4 --subset test --source farfield_xcorpus
--clips-version 2`` (or ``build-all --clips-version 2 --include-xcorpus``) -> ``registration/clips_v2/`` from the unchanged
meeting-level manifest of this module; the voiceprint cache is unchanged.

CLI (from ``Sound_Process/`` with ``PYTHONPATH=release/whisper-pyannote-fastid``)::

    python -m wpf.eval.registration_xcorpus build [--data-root pyannote_work/data] [--seed 20260930] [--no-clips]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np

from wpf.eval.clips import DEFAULT_SEED, read_manifest, sha256_file, stable_hash, write_manifest
from wpf.eval.registration_clips import VOICEPRINT_DIRNAME, build_and_write as build_clip_manifest, default_data_root

BASE_KEY = "aishell4_test_farfield"            # the rows we keep (same-meeting far-field enrollment)
EXTRAS_KEY = "alimeeting_test_farfield"        # the pool with global speaker ids
SOURCE_TAG = "farfield_xcorpus"
EXTRAS_REL_PREFIX = "../alimeeting/"           # roster paths are relative to <data_root>/<corpus>/ = data/aishell4/
MANIFEST_NAME = "aishell4_test_farfield_xcorpus.jsonl"


# ----------------------------------------------------------------------------------------------- building blocks
def speaker_table(rows: list[dict]) -> dict[str, dict[str, Any]]:
    """``{name: {path, enroll_spans, enroll_s, roster_uri, label}}`` from a manifest; entries must agree across rows."""
    table: dict[str, dict[str, Any]] = {}
    for r in rows:
        for name, path in r["roster"].items():
            entry = {"path": path, "enroll_spans": r["enroll_spans"][name], "enroll_s": (r.get("enroll_s") or {}).get(name),
                     "roster_uri": (r.get("roster_uri") or {}).get(name), "label": (r.get("labels") or {}).get(name)}
            if name in table and table[name] != entry:
                raise ValueError(f"speaker {name} has inconsistent entries across rows")
            table.setdefault(name, entry)
    return table


def xcorpus_extras(uri: str, pool: list[str], seed: int = DEFAULT_SEED) -> list[str]:
    """One deterministic permutation of the (sorted) cross-corpus pool per meeting (B4 rng recipe)."""
    pool = sorted(pool)
    perm = np.random.default_rng(seed + stable_hash(uri)).permutation(len(pool))
    return [pool[i] for i in perm]


def meeting_speakers(row: dict) -> list[str]:
    extras = set(row.get("extras") or [])
    return sorted(k for k in row["roster"] if k not in extras)


def build_xcorpus_rows(base_rows: list[dict], extras_rows: list[dict], seed: int = DEFAULT_SEED, source_tag: str = SOURCE_TAG,
                       extras_source: str = EXTRAS_KEY, extras_rel_prefix: str = EXTRAS_REL_PREFIX) -> tuple[list[dict], dict[str, Any]]:
    """Rewrite ``base_rows`` with cross-corpus extras; returns ``(rows, info)``."""
    table = speaker_table(extras_rows)
    pool = sorted(table)
    base_names = {n for r in base_rows for n in meeting_speakers(r)}
    clash = base_names & set(pool)
    if clash:
        raise ValueError(f"pool speakers collide with base speaker names: {sorted(clash)[:5]}")
    rows: list[dict] = []
    perms: dict[str, list[str]] = {}
    for r in sorted(base_rows, key=lambda x: (x["uri"], int(x["n_over"]))):
        uri = r["uri"]
        order = perms.setdefault(uri, xcorpus_extras(uri, pool, seed))
        n_over = int(r["n_over"])
        extras = order[:n_over]
        meeting = meeting_speakers(r)
        roster = {n: r["roster"][n] for n in meeting}
        roster.update({e: extras_rel_prefix + table[e]["path"] for e in extras})
        names = sorted(roster)
        row = dict(r)
        row.update({
            "source": source_tag, "n_over_actual": len(extras),
            "roster": {n: roster[n] for n in names},
            "enroll_spans": {n: (r["enroll_spans"][n] if n in meeting else table[n]["enroll_spans"]) for n in names},
            "enroll_s": {n: ((r.get("enroll_s") or {}).get(n) if n in meeting else table[n]["enroll_s"]) for n in names},
            "roster_uri": {n: ((r.get("roster_uri") or {}).get(n) if n in meeting else table[n]["roster_uri"]) for n in names},
            "labels": {n: ((r.get("labels") or {}).get(n) if n in meeting else table[n]["label"]) for n in names},
            "extras": extras, "extras_source": extras_source,
        })
        rows.append(row)
    info = {"pool": pool, "n_pool": len(pool), "n_meetings": len(perms), "n_rows": len(rows),
            "roster_size_by_n_over": {str(n): [min(len(r["roster"]) for r in rows if int(r["n_over"]) == n),
                                               max(len(r["roster"]) for r in rows if int(r["n_over"]) == n)]
                                      for n in sorted({int(r["n_over"]) for r in rows})},
            "rows_over_50_voiceprints": sum(1 for r in rows if len(r["roster"]) > 50),
            "capped_rows": sum(1 for r in rows if r["n_over_actual"] < int(r["n_over"]))}
    return rows, info


# ----------------------------------------------------------------------------------------------- cache mapping
def populate_cache(cache_root: Path, target_key: str, sources: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Copy ``<cache>/voiceprints/<src key>/<name>.pyvp`` (+ sidecar) into ``<cache>/voiceprints/<target_key>/`` for every
    ``{src key: [names]}``; byte-identity is verified by sha256 (an existing different target file is an error).
    Returns the provenance list (also written to ``_provenance.json``); ``_fallbacks.json`` entries are merged."""
    vp_root = Path(cache_root) / VOICEPRINT_DIRNAME
    target = vp_root / target_key
    target.mkdir(parents=True, exist_ok=True)
    provenance: list[dict[str, Any]] = []
    fallbacks: list[dict[str, Any]] = []
    for key, names in sources.items():
        src_dir = vp_root / key
        src_fb = {x["speaker"]: x for x in (json.loads((src_dir / "_fallbacks.json").read_text(encoding="utf-8"))
                                             if (src_dir / "_fallbacks.json").is_file() else [])}
        for name in sorted(names):
            src = src_dir / f"{name}.pyvp"
            if not src.is_file():
                raise FileNotFoundError(f"cached voiceprint missing: {src} (enroll {key} first)")
            digest = sha256_file(src)
            dst = target / f"{name}.pyvp"
            if dst.is_file():
                if sha256_file(dst) != digest:
                    raise ValueError(f"{dst} exists with different bytes than {src}")
            else:
                shutil.copyfile(src, dst)
            if sha256_file(dst) != digest:
                raise ValueError(f"copy verification failed for {dst}")
            side_src = src.with_suffix(".json")
            side_copied = False
            if side_src.is_file():
                side = json.loads(side_src.read_text(encoding="utf-8"))
                side["xcorpus_copy"] = {"from": f"{key}/{name}.pyvp", "sha256": digest,
                                        "note": "byte-identical copy for the cache key of the cross-corpus manifest rows; no new enrollment"}
                dst.with_suffix(".json").write_text(json.dumps(side, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
                side_copied = True
            if name in src_fb:
                fallbacks.append(dict(src_fb[name], copied_from=key))
            provenance.append({"name": name, "from": key, "sha256": digest, "sidecar": side_copied, "fallback": name in src_fb})
    (target / "_provenance.json").write_text(json.dumps({"target_key": target_key, "sources": {k: len(v) for k, v in sources.items()},
                                                        "n_files": len(provenance), "files": provenance,
                                                        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
                                                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if fallbacks:
        (target / "_fallbacks.json").write_text(json.dumps(fallbacks, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return provenance


# ----------------------------------------------------------------------------------------------- build
def build_and_write(data_root: Path, seed: int = DEFAULT_SEED, out_dir: Optional[Path] = None, clips: bool = True,
                    base_key: str = BASE_KEY, extras_key: str = EXTRAS_KEY, source_tag: str = SOURCE_TAG) -> dict[str, Any]:
    reg_dir = out_dir or (data_root / "_p10" / "registration")
    base_path = data_root / "_p10" / "registration" / f"{base_key}.jsonl"
    extras_path = data_root / "_p10" / "registration" / f"{extras_key}.jsonl"
    base_rows = read_manifest(base_path)      # frozen inputs: sha256 sidecars verified
    extras_rows = read_manifest(extras_path)
    corpus, subset = base_rows[0]["corpus"], base_rows[0]["subset"]
    rows, info = build_xcorpus_rows(base_rows, extras_rows, seed=seed, source_tag=source_tag, extras_source=extras_key)
    out = reg_dir / f"{corpus}_{subset}_{source_tag}.jsonl"
    digest = write_manifest(rows, out)
    base_names = sorted({n for r in base_rows for n in meeting_speakers(r)})
    provenance = populate_cache(data_root / "_p10", f"{corpus}_{subset}_{source_tag}", {base_key: base_names, extras_key: info["pool"]})
    meta = {
        "corpus": corpus, "subset": subset, "source": source_tag, "extras_source": extras_key,
        "manifest": out.name, "manifest_sha256": digest,
        "inputs": {"base": {"path": str(base_path), "sha256": sha256_file(base_path)},
                   "extras": {"path": str(extras_path), "sha256": sha256_file(extras_path)}},
        "params": {"seed": seed, "n_over_values": sorted({int(r["n_over"]) for r in rows})},
        "extras_rng": "pool = sorted AliMeeting-test speakers (60); numpy.random.default_rng(seed + int.from_bytes(sha256(uri.encode('utf-8'))"
                      ".digest()[:4], 'big')).permutation(len(pool)); first n_over (nested across n_over; B4 recipe with a cross-corpus pool)",
        "rules": {"rows": "identical to the base rows (same-meeting far-field enrollment, exclude_spans, n_over 0) except source, extras and the "
                          "extras' roster entries", "extras_paths": f"relative to <data_root>/{corpus}/: {EXTRAS_REL_PREFIX}<alimeeting path>",
                  "cache": f"rows key the voiceprint cache as {corpus}_{subset}_{source_tag}; that folder holds byte-identical copies of the "
                           f"{base_key} and {extras_key} voiceprints (see _provenance.json); no new enrollment"},
        "cache": {"dir": str(data_root / "_p10" / VOICEPRINT_DIRNAME / f"{corpus}_{subset}_{source_tag}"), "n_files": len(provenance),
                  "from": {k: sum(1 for p in provenance if p["from"] == k) for k in (base_key, extras_key)},
                  "fallback_voiceprints": [p["name"] for p in provenance if p["fallback"]]},
        "summary": info,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if clips:
        clip_meta = build_clip_manifest(corpus, subset, source_tag, data_root, out_dir)
        meta["clips"] = {"manifest": clip_meta["manifest"], "manifest_sha256": clip_meta["manifest_sha256"],
                         "summary": clip_meta["summary"], "n_skipped": len(clip_meta["skipped"])}
    with open(out.with_suffix(".meta.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    return meta


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wpf.eval.registration_xcorpus", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--data-root")
    b.add_argument("--seed", type=int, default=DEFAULT_SEED)
    b.add_argument("--no-clips", action="store_true")
    args = ap.parse_args(argv)
    data_root = Path(args.data_root).resolve() if args.data_root else default_data_root()
    meta = build_and_write(data_root, seed=args.seed, clips=not args.no_clips)
    print(json.dumps({"manifest": meta["manifest"], "sha256": meta["manifest_sha256"], "cache": meta["cache"], **meta["summary"],
                      "clips": {k: v for k, v in (meta.get("clips") or {}).items() if k != "summary"}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
