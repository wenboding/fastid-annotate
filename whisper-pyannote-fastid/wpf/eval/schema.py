"""Validator for ``<uri>.sdr.json`` (docs/FORMATS.md §2, contracts v1) for every system id of §6.

Generalised from ``schema_whisperx_check.py`` (C3), which now re-exports this module. Pure stdlib.

    from wpf.eval.schema import validate_sdr, validate_sdr_file
    errors = validate_sdr_file("out/R8001_M8004.sdr.json")   # [] == valid

Checks: top-level keys, system / mode ids, ``audio_s``, segments / words (sorted, finite, inside the audio),
relative ``diarization_rttm`` (+ RTTM syntax when ``base_dir`` is given), ``timing`` keys, ``meta``;
``identification`` must be null in ``no-regist`` and a ``{SPEAKER_XX: name|null}`` map in the registration
modes (``ours-*`` only; baselines have no identification). In registration modes the speaker labels of
segments / words must be consistent with the map: a ``SPEAKER_XX`` label must be unmatched (``null``) and any
other label (except ``UNKNOWN``) must be one of the matched names.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

SYSTEM_IDS = {
    "ours-wordassign", "ours-wordassign-vadfilter", "ours-segasr-para", "ours-segasr-whisper",
    "whisperx-pyannote31", "whisperx-community1",
    "diarizen-large-para", "diarizen-large-whisper",
}
OURS_IDS = {"ours-wordassign", "ours-wordassign-vadfilter", "ours-segasr-para", "ours-segasr-whisper"}
BASELINE_IDS = SYSTEM_IDS - OURS_IDS
MODES = {"no-regist", "match-regist", "over-regist"}
REGIST_MODES = MODES - {"no-regist"}
TOP_KEYS = ("uri", "system", "mode", "audio_s", "segments", "words", "diarization_rttm",
            "identification", "timing", "meta")
TIMING_KEYS = ("load_s", "asr_s", "diar_s", "assign_s", "ident_s", "total_s", "peak_vram_mb")
END_TOLERANCE_S = 1.0  # segment/word ends may overrun audio_s by rounding / padding
UNKNOWN_LABEL = "UNKNOWN"
DIAR_LABEL_RE = re.compile(r"^SPEAKER_\d+$")


def _num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _check_items(items: Any, name: str, text_key: str, audio_s: float | None, errors: list[str]) -> set[str]:
    """Validate a segments / words list; returns the set of speaker labels seen."""
    speakers: set[str] = set()
    if not isinstance(items, list):
        errors.append(f"{name}: must be a list")
        return speakers
    prev = -math.inf
    for i, it in enumerate(items):
        where = f"{name}[{i}]"
        if not isinstance(it, dict):
            errors.append(f"{where}: must be an object")
            continue
        for k in ("start", "end", "speaker", text_key):
            if k not in it:
                errors.append(f"{where}: missing '{k}'")
        s, e = it.get("start"), it.get("end")
        if not (_num(s) and _num(e)):
            errors.append(f"{where}: start/end must be finite numbers")
            continue
        if s < 0 or e < s:
            errors.append(f"{where}: need 0 <= start <= end (got {s}, {e})")
        if audio_s is not None and e > audio_s + END_TOLERANCE_S:
            errors.append(f"{where}: end {e} beyond audio_s {audio_s}")
        if s < prev:
            errors.append(f"{where}: not sorted by start")
        prev = s
        spk = it.get("speaker")
        if not isinstance(spk, str) or not spk:
            errors.append(f"{where}: speaker must be a non-empty string")
        else:
            speakers.add(spk)
        if not isinstance(it.get(text_key), str):
            errors.append(f"{where}: '{text_key}' must be a string")
    return speakers


def validate_rttm(path: Path, uri: str) -> list[str]:
    errors: list[str] = []
    if not path.is_file():
        return [f"rttm: file not found: {path}"]
    with open(path, "r", encoding="utf-8") as fp:
        lines = [ln for ln in fp.read().splitlines() if ln.strip()]
    for n, ln in enumerate(lines, 1):
        f = ln.split()
        if len(f) != 10 or f[0] != "SPEAKER":
            errors.append(f"rttm:{n}: expected 10 fields starting with SPEAKER")
            continue
        if f[1] != uri:
            errors.append(f"rttm:{n}: file id {f[1]!r} != uri {uri!r}")
        try:
            onset, dur = float(f[3]), float(f[4])
            if onset < 0 or dur < 0:
                errors.append(f"rttm:{n}: negative onset/duration")
        except ValueError:
            errors.append(f"rttm:{n}: onset/duration not numeric")
    return errors


def validate_identification(ident: Any, mode: Any, system: Any, speakers: set[str], errors: list[str]) -> None:
    """``identification`` rules of §2 (+ label consistency in registration modes)."""
    if ident is not None:
        if not isinstance(ident, dict) or not all(isinstance(k, str) and (v is None or isinstance(v, str))
                                                  for k, v in ident.items()):
            errors.append("identification must be null or {label: name|null}")
            return
    if mode == "no-regist" and ident is not None:
        errors.append("identification must be null in no-regist mode")
    if system in BASELINE_IDS and (mode != "no-regist" or ident is not None):
        errors.append("baselines have no identification (mode no-regist, identification null)")
    if mode in REGIST_MODES and system in OURS_IDS:
        if ident is None:
            errors.append(f"identification must be an object in {mode} mode")
            return
        for k, v in ident.items():
            if not DIAR_LABEL_RE.match(k):
                errors.append(f"identification key {k!r} is not a SPEAKER_XX diarization label")
            if v is not None and (DIAR_LABEL_RE.match(v) or v == UNKNOWN_LABEL):
                errors.append(f"identification[{k!r}] = {v!r} is not a registered name")
        names = {v for v in ident.values() if v is not None}
        if len(names) != sum(v is not None for v in ident.values()):
            errors.append("identification maps two diarization labels to the same name")
        for spk in sorted(speakers):
            if DIAR_LABEL_RE.match(spk):
                if ident.get(spk) is not None:
                    errors.append(f"speaker {spk!r} is identified as {ident[spk]!r} but not relabelled")
            elif spk != UNKNOWN_LABEL and spk not in names:
                errors.append(f"speaker {spk!r} is neither SPEAKER_XX, UNKNOWN nor an identified name")


def validate_sdr(obj: Any, base_dir: str | Path | None = None) -> list[str]:
    """Return a list of contract violations ([] == valid). ``base_dir`` enables the RTTM check."""
    if not isinstance(obj, dict):
        return ["top level must be an object"]
    errors = [f"missing key '{k}'" for k in TOP_KEYS if k not in obj]
    uri, system, mode = obj.get("uri"), obj.get("system"), obj.get("mode")
    if not isinstance(uri, str) or not uri:
        errors.append("uri must be a non-empty string")
    if system not in SYSTEM_IDS:
        errors.append(f"system {system!r} not in FORMATS.md §6")
    if mode not in MODES:
        errors.append(f"mode {mode!r} not in {sorted(MODES)}")
    audio_s = obj.get("audio_s")
    if not (_num(audio_s) and audio_s > 0):
        errors.append("audio_s must be a positive number")
        audio_s = None
    speakers = _check_items(obj.get("segments"), "segments", "text", audio_s, errors)
    if "words" in obj:
        speakers |= _check_items(obj.get("words"), "words", "word", audio_s, errors)

    rttm = obj.get("diarization_rttm")
    if not isinstance(rttm, str) or not rttm:
        errors.append("diarization_rttm must be a non-empty string")
    elif Path(rttm).is_absolute() or ".." in Path(rttm).parts:
        errors.append("diarization_rttm must be a relative path next to the sdr.json")
    elif base_dir is not None and isinstance(uri, str):
        errors.extend(validate_rttm(Path(base_dir) / rttm, uri))

    validate_identification(obj.get("identification"), mode, system, speakers, errors)

    timing = obj.get("timing")
    if not isinstance(timing, dict):
        errors.append("timing must be an object")
    else:
        for k in TIMING_KEYS:
            if not (_num(timing.get(k)) and timing.get(k) >= 0):
                errors.append(f"timing.{k} must be a non-negative number")
        if not isinstance(timing.get("warm"), bool):
            errors.append("timing.warm must be a boolean")
    if not isinstance(obj.get("meta"), dict):
        errors.append("meta must be an object")
    return errors


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-standard JSON constant {name}")


def load_sdr(path: str | Path) -> Any:
    """Strict parse (UTF-8, no NaN/Infinity)."""
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp, parse_constant=_reject_constant)


def validate_sdr_file(path: str | Path, check_rttm: bool = True) -> list[str]:
    """Parse strictly, check the file name, then :func:`validate_sdr`."""
    path = Path(path)
    try:
        obj = load_sdr(path)
    except (OSError, ValueError) as exc:
        return [f"cannot parse {path.name}: {exc}"]
    errors = validate_sdr(obj, base_dir=path.parent if check_rttm else None)
    if isinstance(obj, dict) and path.name != f"{obj.get('uri')}.sdr.json":
        errors.append(f"file name {path.name} != <uri>.sdr.json")
    return errors


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    ap = argparse.ArgumentParser(description="Validate <uri>.sdr.json files (FORMATS.md §2).")
    ap.add_argument("paths", nargs="+", help="sdr.json files or directories (searched for *.sdr.json)")
    ap.add_argument("--no-rttm", action="store_true", help="skip the RTTM file check")
    args = ap.parse_args(argv)
    files: list[Path] = []
    for p in args.paths:
        p = Path(p)
        files += sorted(p.glob("*.sdr.json")) if p.is_dir() else [p]
    bad = 0
    for f in files:
        errs = validate_sdr_file(f, check_rttm=not args.no_rttm)
        print(f"{f}: {'OK' if not errs else 'INVALID'}")
        for e in errs:
            print(f"  - {e}")
        bad += bool(errs)
    print(f"{len(files) - bad}/{len(files)} valid", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
