"""RTTM -> ``<uri>.spans.json`` (``[{start, end, speaker}]``, sorted by start) for the segment-ASR runners.

Default is the "segment = turn" cascade (FORMATS.md §6): every RTTM segment becomes one span, unchanged.
``--merge-gap G`` (> 0) merges consecutive segments of the same speaker separated by <= G s, as long as the
merged span stays <= ``--max-merged-s``. Pure stdlib; runs in either venv.

    python -m wpf.baselines.rttm_to_spans --rttm a.rttm [b.rttm ...] --out spans_dir [--merge-gap 0.0]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def read_rttm(path: str | Path) -> dict[str, list[dict]]:
    """-> {uri: [{start, end, speaker}]} (SPEAKER lines only)."""
    per_uri: dict[str, list[dict]] = defaultdict(list)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        f = line.split()
        if len(f) < 8 or f[0] != "SPEAKER":
            continue
        start, dur = float(f[3]), float(f[4])
        if dur > 0:
            per_uri[f[1]].append({"start": start, "end": start + dur, "speaker": f[7]})
    return dict(per_uri)


def to_spans(segments: list[dict], merge_gap: float = 0.0, max_merged_s: float = 30.0) -> list[dict]:
    segs = sorted(segments, key=lambda s: (s["start"], s["end"], s["speaker"]))
    if merge_gap > 0:
        merged: list[dict] = []
        last_by_spk: dict[str, dict] = {}
        for s in segs:
            prev = last_by_spk.get(s["speaker"])
            if prev is not None and s["start"] - prev["end"] <= merge_gap and s["end"] - prev["start"] <= max_merged_s:
                prev["end"] = max(prev["end"], s["end"])
                continue
            cur = dict(s)
            merged.append(cur)
            last_by_spk[s["speaker"]] = cur
        segs = sorted(merged, key=lambda s: (s["start"], s["end"], s["speaker"]))
    return [{"start": round(s["start"], 3), "end": round(s["end"], 3), "speaker": s["speaker"]} for s in segs]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rttm", nargs="+", required=True, help="RTTM file(s)")
    ap.add_argument("--out", required=True, help="output directory for <uri>.spans.json")
    ap.add_argument("--merge-gap", type=float, default=0.0, help="merge same-speaker gaps <= this (s); 0 = off")
    ap.add_argument("--max-merged-s", type=float, default=30.0, help="cap on merged span length (s)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for rttm in args.rttm:
        for uri, segs in read_rttm(rttm).items():
            spans = to_spans(segs, args.merge_gap, args.max_merged_s)
            (out / f"{uri}.spans.json").write_text(json.dumps(spans, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{uri}: {len(segs)} segments -> {len(spans)} spans, "
                  f"{len({s['speaker'] for s in spans})} speakers", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
