# Provenance: copied 2026-10-03 (release task E3) from the research harness
#   pyannote_work/eval/tools/prep_aishell4.py (sha256 08689a498d6b7c74...).
# Release changes: --data-dir help text, docstring paths; imports textgrid_to_rttm / to_mono16k from scripts/data/.
# Runs standalone: no import of the harness package `pyeval`; sibling imports only (scripts/data/).
"""Prepare AISHELL-4 (OpenSLR 111) sessions from an extracted archive into ``data/aishell4``.

Input layout (as extracted from ``test.tar.gz`` / ``train_S.tar.gz`` ...): ``<src>/wav/<uri>.flac`` (8-channel
microphone array, 16 kHz) and ``<src>/TextGrid/<uri>.TextGrid``; ``<src>/<subset>/wav`` and a recursive
search are also accepted.

For every session: channel 0 of the FLAC -> ``wav/<subset>/<uri>.wav`` (FFmpeg, 16 kHz mono PCM16),
TextGrid -> ``rttm/<subset>/<uri>.rttm`` with per-meeting speaker ids ``<uri>_<tier>``,
``uem/<subset>/<uri>.uem`` = ``[0, duration]``, check ``max(RTTM end) <= duration + 0.1``.
Writes ``lists/<subset>.lst`` (or ``--list-name``, e.g. ``train_subset`` for the tuning tier) and ``LICENSE.txt``
(CC BY-SA 4.0).  ``--sessions N`` keeps only the first N sessions in sorted order (or a seeded random pick
with ``--seed``).

Exit status 1 when a FLAC lacks its TextGrid (or vice versa), a conversion fails, or a check fails.

    python scripts/data/prep_aishell4.py --src D:/aishell4/test --subset test [--sessions 20] [--dry-run]
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textgrid_to_rttm import check_extent, load_segments, write_rttm, write_uem  # noqa: E402
from to_mono16k import to_mono16k, workspace, write_list, write_text_if_changed  # noqa: E402

LICENSE_TEXT = """AISHELL-4 (OpenSLR SLR111) -- Mandarin multi-speaker meeting corpus (Beijing Shell Shell Technology)
Fu, Y. et al.: "AISHELL-4: An Open Source Dataset for Speech Enhancement, Separation, Recognition and
Speaker Diarization in Conference Scenario", Interspeech 2021.  Source: https://www.openslr.org/111

License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
You are free to share (copy and redistribute the material in any medium or format) and adapt (remix,
transform, and build upon the material) for any purpose, even commercially, under the following terms:
  Attribution -- You must give appropriate credit, provide a link to the license, and indicate if
  changes were made.  ShareAlike -- If you remix, transform, or build upon the material, you must
  distribute your contributions under the same license as the original.  No additional restrictions --
  You may not apply legal terms or technological measures that legally restrict others from doing
  anything the license permits.
Full legal code: https://creativecommons.org/licenses/by-sa/4.0/legalcode

Local processing: channel 0 of the 8-channel array FLAC -> 16 kHz mono PCM16 wav; TextGrid -> RTTM with
per-meeting speaker ids "<uri>_<tier>"; UEM = [0, duration].  Used for research evaluation inside this
project only; derived artefacts (calibration tables etc.) that build on this data inherit CC BY-SA 4.0.
Not redistributed.
"""


def find_pairs(src: Path, subset: str) -> tuple[dict[str, Path], dict[str, Path]]:
    """Locate ``<uri>.flac`` and ``<uri>.TextGrid`` under ``src`` (``wav``/``TextGrid`` dirs, ``<subset>/``, or recursive)."""
    cands = [src, src / subset]
    flacs: dict[str, Path] = {}
    tgs: dict[str, Path] = {}
    for base in cands:
        if (base / "wav").is_dir():
            flacs.update({p.stem: p for p in sorted((base / "wav").glob("*.flac"))})
        if (base / "TextGrid").is_dir():
            tgs.update({p.stem: p for p in sorted((base / "TextGrid").glob("*.TextGrid"))})
    if not flacs:
        flacs = {p.stem: p for p in sorted(src.rglob("*.flac"))}
    if not tgs:
        tgs = {p.stem: p for p in sorted(src.rglob("*.TextGrid"))}
    return flacs, tgs


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point.  Returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="extracted AISHELL-4 folder (contains wav/ and TextGrid/)")
    ap.add_argument("--subset", default="test", help="output subset name (test, train, ...)")
    ap.add_argument("--list-name", default=None, help="name of lists/<name>.lst (default = subset; e.g. train_subset)")
    ap.add_argument("--sessions", type=int, default=None, help="keep only N sessions (first N sorted, or random with --seed)")
    ap.add_argument("--seed", type=int, default=None, help="random seed for --sessions selection (default: first N sorted)")
    ap.add_argument("--channel", type=int, default=0, help="array channel to keep (default 0)")
    ap.add_argument("--min-dur", type=float, default=0.0, help="drop reference segments shorter than this (s)")
    ap.add_argument("--merge-gap", type=float, default=0.0, help="merge same-speaker intervals with gap <= this (s)")
    ap.add_argument("--data-dir", type=Path, default=None, help="override data root (default: $WPF_DATA_ROOT, else pyannote_work/data, else ./data)")
    ap.add_argument("--overwrite", action="store_true", help="re-convert existing wavs")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    args = ap.parse_args(argv)

    ws = workspace()
    data_dir = args.data_dir or ws["data_dir"]
    ds = data_dir / "aishell4"
    subset, dry = args.subset, args.dry_run
    wav_dir, rttm_dir, uem_dir = ds / "wav" / subset, ds / "rttm" / subset, ds / "uem" / subset
    problems: list[str] = []

    if not args.src.exists():
        print(f"ERROR: --src {args.src} does not exist", file=sys.stderr)
        return 1
    flacs, tgs = find_pairs(args.src, subset)
    uris = sorted(set(flacs) & set(tgs))
    for u in sorted(set(flacs) - set(tgs)):
        problems.append(f"{u}: FLAC without TextGrid")
    for u in sorted(set(tgs) - set(flacs)):
        problems.append(f"{u}: TextGrid without FLAC")
    if not uris:
        print(f"ERROR: no <uri>.flac + <uri>.TextGrid pairs found under {args.src}", file=sys.stderr)
        return 1
    if args.sessions is not None and args.sessions < len(uris):
        if args.seed is not None:
            uris = sorted(random.Random(args.seed).sample(uris, args.sessions))
        else:
            uris = uris[: args.sessions]
    print(f"[find] {len(flacs)} flac, {len(tgs)} TextGrid, {len(uris)} sessions selected")

    n_conv = n_seg = 0
    hours = 0.0
    spk_counts: list[int] = []
    for uri in uris:
        try:
            r = to_mono16k(flacs[uri], wav_dir / f"{uri}.wav", channel=args.channel, dry_run=dry, overwrite=args.overwrite)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{uri}: conversion failed: {e}")
            continue
        n_conv += r["converted"]
        try:
            segs = load_segments(tgs[uri], fmt="textgrid", speaker_prefix=f"{uri}_", min_dur=args.min_dur, merge_gap=args.merge_gap)
        except Exception as e:  # noqa: BLE001
            problems.append(f"{uri}: TextGrid parse failed: {e}")
            continue
        if not segs:
            problems.append(f"{uri}: TextGrid yielded no speech segments")
            continue
        rttm_path = rttm_dir / f"{uri}.rttm"
        write_rttm(rttm_path, segs, uri, dry_run=dry)
        n_seg += len(segs)
        spk_counts.append(len({s for _, _, s in segs}))
        dur = r["duration"]
        if dur is not None:
            hours += dur / 3600
            write_uem(uem_dir / f"{uri}.uem", uri, 0.0, dur, dry_run=dry)
            ref_end = max(e for _, e, _ in segs)
            if ref_end > dur + 0.1:
                problems.append(f"{uri}: RTTM extends past audio: max end {ref_end:.3f} > duration {dur:.3f} + 0.1")
            elif rttm_path.exists() and not dry:
                for prob in check_extent(rttm_path, dur, uem_dir / f"{uri}.uem"):
                    problems.append(f"{uri}: {prob}")
        print(f"  {uri}: {len(segs)} segments, {spk_counts[-1]} speakers, "
              f"{'%.1f s' % dur if dur is not None else 'duration n/a'}{' (would convert)' if dry and r['converted'] else ''}")

    write_list(ds / "lists" / f"{args.list_name or subset}.lst", uris, dry_run=dry)
    write_text_if_changed(ds / "LICENSE.txt", LICENSE_TEXT, dry_run=dry)
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print(f"prep_aishell4[{subset}]: {len(uris)} sessions, {n_conv} converted, {n_seg} segments, "
          f"speakers/session {min(spk_counts) if spk_counts else 0}-{max(spk_counts) if spk_counts else 0}, "
          f"{hours:.2f} h, {len(problems)} problems{' [dry-run]' if dry else ''}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
