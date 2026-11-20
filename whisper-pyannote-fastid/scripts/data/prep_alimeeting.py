# Provenance: copied 2026-10-03 (release task E3) from the research harness
#   pyannote_work/eval/tools/prep_alimeeting.py (sha256 8dd13fa6dcadebf2...).
# Release changes: --data-dir help text, docstring paths; imports textgrid_to_rttm / to_mono16k from scripts/data/.
# Runs standalone: no import of the harness package `pyeval`; sibling imports only (scripts/data/).
"""Prepare AliMeeting Eval (OpenSLR 119, ``Eval_Ali``) into ``data/alimeeting``.

Input layout (extracted ``Eval_Ali.tar.gz``)::

    <src>/Eval_Ali_far/audio_dir/<uri>.wav            8-channel far-field array, 16 kHz
    <src>/Eval_Ali_far/textgrid_dir/<uri>.TextGrid    one IntervalTier per speaker
    <src>/Eval_Ali_near/audio_dir/<uri>_N_<SPK>.wav   per-participant headset (mono, 16 kHz)
    <src>/Eval_Ali_near/textgrid_dir/<uri>_N_<SPK>.TextGrid

(``Test_Ali`` has the same structure with ``Test_Ali_far`` / ``Test_Ali_near``.)

Far field: channels 0 AND 1 are extracted as separate subsets ``far_ch0`` / ``far_ch1``
(``wav/far_chK/<uri>.wav``, identical ``rttm/far_chK/<uri>.rttm`` and ``uem/far_chK/<uri>.uem``); speaker ids
are the TextGrid tier names (AliMeeting speaker ids are global, e.g. ``SPK8004``), optionally prefixed.
The research harness (and ``scripts/run_system.py``) addresses AliMeeting as subset ``eval``:
``--alias eval`` (default) mirrors the primary channel (first of ``--far-channels``) as ``wav|rttm|uem/eval/``
via NTFS hard links (copy fallback) and writes ``lists/eval.lst``; ``--alias ""`` disables it.
Near field: every headset wav goes to ``enroll/<uri>_<SPK>/<uri>_N_<SPK>.wav`` (16 kHz mono PCM16) with its
TextGrid as ``<uri>_N_<SPK>.rttm`` (speaker = ``<SPK>``) so enrollment cuts can be taken from speech only.
Lists: ``lists/far_ch0.lst``, ``lists/far_ch1.lst``, ``lists/enroll.tsv`` (enroll_id, uri, speaker, wav, duration_s,
speech_s).  ``LICENSE.txt`` (CC BY-SA 4.0).

Exit status 1 when a far wav lacks its TextGrid (or vice versa), a near file cannot be parsed, a
conversion fails, or ``max(RTTM end) > duration + 0.1``.

    python scripts/data/prep_alimeeting.py --src D:/AliMeeting/Eval_Ali [--far-channels 0 1] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from textgrid_to_rttm import check_extent, load_segments, write_rttm, write_uem  # noqa: E402
from to_mono16k import to_mono16k, workspace, write_list, write_text_if_changed  # noqa: E402

NEAR_RE = re.compile(r"^(?P<uri>.+?)_N_(?P<spk>[A-Za-z0-9]+)$")

LICENSE_TEXT = """AliMeeting (OpenSLR SLR119) -- Mandarin meeting corpus of the ICASSP 2022 M2MeT challenge (Alibaba)
Yu, F. et al.: "M2MeT: The ICASSP 2022 Multi-Channel Multi-Party Meeting Transcription Challenge",
ICASSP 2022.  Source: https://www.openslr.org/119  (Eval_Ali.tar.gz: far-field 8-ch array + near-field headsets)

License: Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)
You are free to share (copy and redistribute the material in any medium or format) and adapt (remix,
transform, and build upon the material) for any purpose, even commercially, under the following terms:
  Attribution -- You must give appropriate credit, provide a link to the license, and indicate if
  changes were made.  ShareAlike -- If you remix, transform, or build upon the material, you must
  distribute your contributions under the same license as the original.  No additional restrictions --
  You may not apply legal terms or technological measures that legally restrict others from doing
  anything the license permits.
Full legal code: https://creativecommons.org/licenses/by-sa/4.0/legalcode

Local processing: far-field array channels 0 and 1 -> 16 kHz mono PCM16 wav (subsets far_ch0 / far_ch1);
near-field headset wavs -> enroll/<uri>_<SPK>/; TextGrid -> RTTM (speaker = tier name); UEM = [0, duration].
Used for research evaluation inside this project only; derived artefacts that build on this data inherit
CC BY-SA 4.0.  Not redistributed.
"""


def link_or_copy(src: Path, dst: Path, dry_run: bool = False) -> bool:
    """Mirror ``src`` at ``dst`` (hard link, copy fallback); returns True if created/refreshed."""
    if dst.exists():
        try:
            if dst.samefile(src):
                return False
        except OSError:
            pass
        same_size = dst.stat().st_size == src.stat().st_size
        if same_size and (dst.suffix == ".wav" or dst.read_bytes() == src.read_bytes()):
            return False
        if not dry_run:
            dst.unlink()
    if dry_run:
        return True
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)
    return True


def find_dir(src: Path, suffix: str) -> Optional[Path]:
    """First sub-directory of ``src`` (or ``src`` itself) whose name ends with ``suffix`` (e.g. ``_far``)."""
    if src.name.endswith(suffix):
        return src
    for p in sorted(src.iterdir()):
        if p.is_dir() and p.name.endswith(suffix):
            return p
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point.  Returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="extracted Eval_Ali folder (contains *_far and *_near)")
    ap.add_argument("--far-channels", type=int, nargs="+", default=[0, 1], help="array channels to extract (default 0 1)")
    ap.add_argument("--subset-prefix", default="", help='prefix for subset names, e.g. "test_" -> test_far_ch0')
    ap.add_argument("--alias", default="eval", help='alias subset mirroring the primary channel (default "eval"; "" = none)')
    ap.add_argument("--speaker-prefix", default="", help='prefix for far-field speaker ids, e.g. "{uri}_"')
    ap.add_argument("--no-near", action="store_true", help="skip the near-field / enrollment part")
    ap.add_argument("--min-dur", type=float, default=0.0, help="drop reference segments shorter than this (s)")
    ap.add_argument("--merge-gap", type=float, default=0.0, help="merge same-speaker intervals with gap <= this (s)")
    ap.add_argument("--data-dir", type=Path, default=None, help="override data root (default: $WPF_DATA_ROOT, else pyannote_work/data, else ./data)")
    ap.add_argument("--overwrite", action="store_true", help="re-convert existing wavs")
    ap.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    args = ap.parse_args(argv)

    ws = workspace()
    data_dir = args.data_dir or ws["data_dir"]
    ds = data_dir / "alimeeting"
    dry = args.dry_run
    problems: list[str] = []

    if not args.src.exists():
        print(f"ERROR: --src {args.src} does not exist", file=sys.stderr)
        return 1
    far_dir, near_dir = find_dir(args.src, "_far"), find_dir(args.src, "_near")
    if far_dir is None:
        print(f"ERROR: no *_far directory under {args.src}", file=sys.stderr)
        return 1

    # ---- far field -------------------------------------------------------------------------------
    # Far-field wavs carry a device suffix (R8002_M8002_MS802.wav) that the TextGrids lack; strip a trailing
    # _MS<digits> so stems pair. (The Eval set had been renamed by hand before P1; Test is handled here.)
    far_wavs = {re.sub(r"_MS\d+$", "", p.stem): p for p in sorted((far_dir / "audio_dir").glob("*.wav"))}
    far_tgs = {p.stem: p for p in sorted((far_dir / "textgrid_dir").glob("*.TextGrid"))}
    uris = sorted(set(far_wavs) & set(far_tgs))
    for u in sorted(set(far_wavs) - set(far_tgs)):
        problems.append(f"far/{u}: wav without TextGrid")
    for u in sorted(set(far_tgs) - set(far_wavs)):
        problems.append(f"far/{u}: TextGrid without wav")
    if not uris:
        print(f"ERROR: no far-field wav + TextGrid pairs under {far_dir}", file=sys.stderr)
        return 1
    print(f"[far] {len(uris)} meetings, channels {args.far_channels}")

    n_far_conv = n_far_seg = 0
    far_hours = 0.0
    tier_names: set[str] = set()
    for uri in uris:
        try:
            segs = load_segments(far_tgs[uri], fmt="textgrid", speaker_prefix=args.speaker_prefix.replace("{uri}", uri),
                                 min_dur=args.min_dur, merge_gap=args.merge_gap)
        except Exception as e:  # noqa: BLE001
            problems.append(f"far/{uri}: TextGrid parse failed: {e}")
            continue
        if not segs:
            problems.append(f"far/{uri}: TextGrid yielded no speech segments")
            continue
        spk = sorted({s for _, _, s in segs})
        tier_names.update(spk)
        ref_end = max(e for _, e, _ in segs)
        dur_txt = []
        for ch in args.far_channels:
            subset = f"{args.subset_prefix}far_ch{ch}"
            try:
                r = to_mono16k(far_wavs[uri], ds / "wav" / subset / f"{uri}.wav", channel=ch, dry_run=dry, overwrite=args.overwrite)
            except Exception as e:  # noqa: BLE001
                problems.append(f"{subset}/{uri}: conversion failed: {e}")
                continue
            n_far_conv += r["converted"]
            rttm_path = ds / "rttm" / subset / f"{uri}.rttm"
            write_rttm(rttm_path, segs, uri, dry_run=dry)
            dur = r["duration"]
            if dur is not None:
                write_uem(ds / "uem" / subset / f"{uri}.uem", uri, 0.0, dur, dry_run=dry)
                if ch == args.far_channels[0]:
                    far_hours += dur / 3600
                if ref_end > dur + 0.1:
                    problems.append(f"{subset}/{uri}: RTTM extends past audio: max end {ref_end:.3f} > {dur:.3f} + 0.1")
                elif rttm_path.exists() and not dry:
                    problems.extend(f"{subset}/{uri}: {p}" for p in check_extent(rttm_path, dur, ds / "uem" / subset / f"{uri}.uem"))
                dur_txt.append(f"ch{ch} {dur:.1f} s")
        n_far_seg += len(segs)
        print(f"  {uri}: {len(segs)} segments, {len(spk)} speakers {spk}; {', '.join(dur_txt) or 'duration n/a'}")
    for ch in args.far_channels:
        write_list(ds / "lists" / f"{args.subset_prefix}far_ch{ch}.lst", uris, dry_run=dry)
    if args.alias:
        primary = f"{args.subset_prefix}far_ch{args.far_channels[0]}"
        n_alias = 0
        for uri in uris:
            for kind, ext in (("wav", ".wav"), ("rttm", ".rttm"), ("uem", ".uem")):
                src = ds / kind / primary / f"{uri}{ext}"
                if src.exists():
                    n_alias += link_or_copy(src, ds / kind / args.alias / f"{uri}{ext}", dry_run=dry)
                elif not dry:
                    problems.append(f"{args.alias}/{uri}: cannot mirror missing {src}")
        write_list(ds / "lists" / f"{args.alias}.lst", uris, dry_run=dry)
        print(f"[alias] subset '{args.alias}' mirrors {primary}: {n_alias} files linked/copied")

    # ---- near field / enrollment -----------------------------------------------------------------
    n_near = 0
    enroll_rows: list[str] = []
    if not args.no_near:
        if near_dir is None:
            problems.append(f"no *_near directory under {args.src} (use --no-near to skip)")
        else:
            near_wavs = sorted((near_dir / "audio_dir").glob("*.wav"))
            near_tgs = {p.stem: p for p in (near_dir / "textgrid_dir").glob("*.TextGrid")}
            for wav in near_wavs:
                m = NEAR_RE.match(wav.stem)
                if not m:
                    problems.append(f"near/{wav.name}: cannot parse <uri>_N_<SPK>")
                    continue
                uri, spk = m.group("uri"), m.group("spk")
                enroll_id = f"{uri}_{spk}"
                out_dir = ds / "enroll" / enroll_id
                try:
                    r = to_mono16k(wav, out_dir / f"{wav.stem}.wav", dry_run=dry, overwrite=args.overwrite)
                except Exception as e:  # noqa: BLE001
                    problems.append(f"near/{wav.name}: conversion failed: {e}")
                    continue
                speech_s = 0.0
                tg = near_tgs.get(wav.stem)
                if tg is not None:
                    try:
                        segs = load_segments(tg, fmt="textgrid", min_dur=args.min_dur, merge_gap=args.merge_gap)
                        segs = [(s, e, spk) for s, e, _ in segs]  # near tier -> the headset's participant
                        write_rttm(out_dir / f"{wav.stem}.rttm", segs, wav.stem, dry_run=dry)
                        speech_s = sum(e - s for s, e, _ in segs)
                    except Exception as e:  # noqa: BLE001
                        problems.append(f"near/{wav.name}: TextGrid parse failed: {e}")
                else:
                    problems.append(f"near/{wav.name}: no TextGrid")
                dur = r["duration"] if r["duration"] is not None else 0.0
                rel = (Path("enroll") / enroll_id / f"{wav.stem}.wav").as_posix()
                enroll_rows.append(f"{enroll_id}\t{uri}\t{spk}\t{rel}\t{dur:.3f}\t{speech_s:.3f}\n")
                n_near += 1
            write_text_if_changed(ds / "lists" / f"{args.subset_prefix}enroll.tsv",
                                  "enroll_id\turi\tspeaker\twav\tduration_s\tspeech_s\n" + "".join(sorted(enroll_rows)),
                                  dry_run=dry)
            print(f"[near] {n_near} headset wavs -> enroll/")

    write_text_if_changed(ds / "LICENSE.txt", LICENSE_TEXT, dry_run=dry)
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    print(f"prep_alimeeting: {len(uris)} far meetings x {len(args.far_channels)} channels ({n_far_conv} converted, "
          f"{n_far_seg} segments, {len(tier_names)} distinct speaker ids, {far_hours:.2f} h), {n_near} near wavs, "
          f"{len(problems)} problems{' [dry-run]' if dry else ''}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
