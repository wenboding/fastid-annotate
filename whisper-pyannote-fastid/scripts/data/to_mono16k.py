# Provenance: copied 2026-10-03 (release task E3) from the research harness
#   pyannote_work/eval/tools/to_mono16k.py (sha256 7d6ec585a1af99cd...).
# Release changes: workspace() resolves paths from $WPF_DATA_ROOT / $WPF_WORK_DIR / $PYANNOTE_FFMPEG_DLL_DIR instead of pyeval.env.setup(); docstring paths.
# Runs standalone: no import of the harness package `pyeval`; sibling imports only (scripts/data/).
"""Convert audio to 16 kHz mono PCM16 WAV with FFmpeg, and shared helpers for the data-prep tools.

Library
-------
``to_mono16k(src, dst, channel=None)`` runs ``ffmpeg -ac 1 -ar 16000 -sample_fmt s16`` (optionally
picking one input channel with ``pan``), verifies the result with ``soundfile.info`` and returns its
sha256.  The other helpers in this module (workspace path resolution, see :func:`workspace`,
sha256, resumable HTTP download, WAV verification, idempotent text writes, list files) are shared by
every tool in ``scripts/data`` so that the dataset scripts stay small and consistent.

CLI
---
    python scripts/data/to_mono16k.py INPUT [INPUT ...] --out-dir DIR [--channel K] [--dry-run]
    python scripts/data/to_mono16k.py in.flac out.wav

Prints ``<sha256>  <output>  converted|skipped`` per file and a final count.  Exits 1 if any input is
missing or any conversion failed.  Idempotent: an existing output that already verifies as 16 kHz
mono PCM16 is skipped unless ``--overwrite`` is given.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Optional, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import soundfile as sf

TARGET_SR = 16000
_REPO_ROOT = Path(__file__).resolve().parents[2]  # .../whisper-pyannote-fastid


# --------------------------------------------------------------------------------------------------
# workspace / environment
# --------------------------------------------------------------------------------------------------
def _find_work_dir() -> Optional[Path]:
    """The research workspace (``pyannote_work/``) if one is around: ``$WPF_WORK_DIR``, ``./pyannote_work``,
    ``<repo>/../../pyannote_work`` (same order as ``wpf.env.find_work_dir``, without importing ``wpf``)."""
    cands = []
    if os.environ.get("WPF_WORK_DIR"):
        cands.append(Path(os.environ["WPF_WORK_DIR"]).expanduser())
    cands += [Path.cwd() / "pyannote_work", _REPO_ROOT.parents[1] / "pyannote_work"]
    for c in cands:
        if c.is_dir():
            return c.resolve()
    return None


def workspace() -> dict:
    """Resolve workspace paths without the harness.

    ``data_dir``: ``$WPF_DATA_ROOT``, else ``<work_dir>/data`` when a ``pyannote_work/`` workspace is found
    (``$WPF_WORK_DIR``, ``./pyannote_work``, ``<repo>/../../pyannote_work``), else ``./data``.
    ``ffmpeg_dll_dir``: ``$PYANNOTE_FFMPEG_DLL_DIR``, else ``<work_dir>/ffmpeg71/bin`` (``ffmpeg_exe`` falls back to
    ``PATH``). Every tool also takes ``--data-dir``. Returns ``work_dir`` (may be None), ``data_dir``, ``dl_dir``,
    ``ffmpeg_dll_dir``, ``experiments_dir``.
    """
    work_dir = _find_work_dir()
    base = work_dir if work_dir is not None else Path.cwd()
    data_dir = Path(os.environ["WPF_DATA_ROOT"]) if os.environ.get("WPF_DATA_ROOT") else (
        work_dir / "data" if work_dir is not None else Path.cwd() / "data")
    dll = os.environ.get("PYANNOTE_FFMPEG_DLL_DIR")
    out = {
        "work_dir": work_dir,
        "data_dir": data_dir,
        "ffmpeg_dll_dir": Path(dll) if dll else base / "ffmpeg71" / "bin",
        "experiments_dir": base / "experiments",
    }
    out["dl_dir"] = out["data_dir"] / "_dl"
    return out


def ffmpeg_exe() -> Path:
    """Path to ``ffmpeg`` (the workspace copy in ``ffmpeg_dll_dir`` first, then ``PATH``)."""
    cand = workspace()["ffmpeg_dll_dir"] / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if cand.exists():
        return cand
    found = shutil.which("ffmpeg")
    if found:
        return Path(found)
    raise FileNotFoundError(f"ffmpeg not found at {cand} nor on PATH")


# --------------------------------------------------------------------------------------------------
# hashing, text, lists
# --------------------------------------------------------------------------------------------------
def sha256_file(path: os.PathLike | str, chunk: int = 1 << 20) -> str:
    """sha256 hex digest of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_text_if_changed(path: os.PathLike | str, text: str, dry_run: bool = False) -> bool:
    """Write ``text`` to ``path`` (UTF-8, LF) only if the content differs.  Returns True if written."""
    path = Path(path)
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    if not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    return True


def read_list(path: os.PathLike | str) -> list[str]:
    """Read a ``.lst``/``.txt`` list file: one entry per line, ``#`` comments and blanks ignored."""
    out: list[str] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line:
                out.append(line)
    return out


def write_list(path: os.PathLike | str, items: Iterable[str], dry_run: bool = False) -> bool:
    """Write a sorted, de-duplicated list file (one entry per line)."""
    text = "".join(f"{u}\n" for u in sorted(set(items)))
    return write_text_if_changed(path, text, dry_run=dry_run)


# --------------------------------------------------------------------------------------------------
# WAV verification
# --------------------------------------------------------------------------------------------------
def wav_info(path: os.PathLike | str) -> dict:
    """``soundfile.info`` as a plain dict (samplerate, channels, subtype, format, frames, duration)."""
    info = sf.info(str(path))
    return {
        "samplerate": info.samplerate,
        "channels": info.channels,
        "subtype": info.subtype,
        "format": info.format,
        "frames": info.frames,
        "duration": info.frames / float(info.samplerate) if info.samplerate else 0.0,
    }


def is_mono16k_pcm16(path: os.PathLike | str) -> bool:
    """True iff the file opens with soundfile as WAV, 16 kHz, 1 channel, PCM_16."""
    try:
        i = wav_info(path)
    except Exception:
        return False
    return i["format"] == "WAV" and i["samplerate"] == TARGET_SR and i["channels"] == 1 and i["subtype"] == "PCM_16"


def audio_duration(path: os.PathLike | str) -> float:
    """Duration in seconds via soundfile."""
    return wav_info(path)["duration"]


# --------------------------------------------------------------------------------------------------
# conversion
# --------------------------------------------------------------------------------------------------
def to_mono16k(
    src: os.PathLike | str,
    dst: os.PathLike | str,
    channel: Optional[int] = None,
    dry_run: bool = False,
    overwrite: bool = False,
) -> dict:
    """Convert ``src`` to 16 kHz mono PCM16 WAV at ``dst`` with FFmpeg.

    Parameters
    ----------
    channel : int, optional
        Pick a single input channel (0-based) instead of down-mixing all channels.
    dry_run : bool
        Only report what would be done.
    overwrite : bool
        Re-convert even when ``dst`` already verifies.

    Returns
    -------
    dict with keys ``src``, ``dst``, ``converted`` (bool), ``sha256`` (None in dry-run when nothing
    exists yet), ``duration``.
    """
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists() and not overwrite and is_mono16k_pcm16(dst):
        return {"src": src, "dst": dst, "converted": False, "sha256": sha256_file(dst), "duration": audio_duration(dst)}
    if dry_run:
        return {"src": src, "dst": dst, "converted": True, "sha256": None, "duration": None}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.wav")
    cmd = [str(ffmpeg_exe()), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-i", str(src)]
    if channel is not None:
        cmd += ["-af", f"pan=mono|c0=c{int(channel)}"]
    cmd += ["-ac", "1", "-ar", str(TARGET_SR), "-sample_fmt", "s16", "-c:a", "pcm_s16le",
            "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:a", "+bitexact", "-f", "wav", str(tmp)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed on {src}: {proc.stderr.strip()}")
    if not is_mono16k_pcm16(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg output for {src} did not verify as 16 kHz mono PCM16")
    os.replace(tmp, dst)
    return {"src": src, "dst": dst, "converted": True, "sha256": sha256_file(dst), "duration": audio_duration(dst)}


def rewrite_pcm16(src: os.PathLike | str, dst: os.PathLike | str, dry_run: bool = False, overwrite: bool = False) -> dict:
    """Re-write a WAV/FLAC through soundfile as clean 16 kHz mono PCM16 WAV (no resampling).

    Used for files that are already 16 kHz mono (AMI, LibriSpeech) to normalise headers and strip
    foreign chunks.  Falls back to :func:`to_mono16k` (FFmpeg) when the source is not 16 kHz mono.
    """
    src, dst = Path(src), Path(dst)
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists() and not overwrite and is_mono16k_pcm16(dst):
        return {"src": src, "dst": dst, "converted": False, "sha256": sha256_file(dst), "duration": audio_duration(dst)}
    info = wav_info(src)
    if info["samplerate"] != TARGET_SR or info["channels"] != 1:
        return to_mono16k(src, dst, dry_run=dry_run, overwrite=overwrite)
    if dry_run:
        return {"src": src, "dst": dst, "converted": True, "sha256": None, "duration": info["duration"]}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.wav")
    data, sr = sf.read(str(src), dtype="int16", always_2d=True)
    sf.write(str(tmp), data[:, 0], sr, subtype="PCM_16", format="WAV")
    if not is_mono16k_pcm16(tmp):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"rewrite of {src} did not verify as 16 kHz mono PCM16")
    os.replace(tmp, dst)
    return {"src": src, "dst": dst, "converted": True, "sha256": sha256_file(dst), "duration": audio_duration(dst)}


# --------------------------------------------------------------------------------------------------
# download
# --------------------------------------------------------------------------------------------------
def remote_size(url: str, timeout: float = 60.0) -> Optional[int]:
    """Content-Length of ``url`` via HEAD (follows redirects); None if unknown."""
    try:
        with urlopen(Request(url, method="HEAD"), timeout=timeout) as r:
            cl = r.headers.get("Content-Length")
            return int(cl) if cl else None
    except Exception:
        return None


def download_file(
    url: str,
    dst: os.PathLike | str,
    dry_run: bool = False,
    retries: int = 6,
    chunk: int = 1 << 20,
    timeout: float = 120.0,
    quiet: bool = False,
) -> Path:
    """Resumable HTTP(S) download of ``url`` to ``dst`` (via ``dst.part``).

    Idempotent: returns immediately when ``dst`` exists.  Uses ``Range`` requests to resume a partial
    ``.part`` file, verifies the final size against ``Content-Length`` when known, and raises
    ``RuntimeError`` after ``retries`` failed attempts (a 404 fails immediately).
    """
    dst = Path(dst)
    if dst.exists():
        return dst
    if dry_run:
        print(f"[dry-run] would download {url} -> {dst}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    total = remote_size(url)
    last_err: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if total is not None and have >= total:
            break
        headers = {"User-Agent": "pyeval-tools/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            with urlopen(Request(url, headers=headers), timeout=timeout) as r:
                if have and r.status == 200:  # server ignored Range: restart
                    have = 0
                    mode = "wb"
                else:
                    mode = "ab" if have else "wb"
                if total is None:
                    cr = r.headers.get("Content-Range")
                    if cr and "/" in cr and cr.rsplit("/", 1)[1].isdigit():
                        total = int(cr.rsplit("/", 1)[1])
                    elif r.headers.get("Content-Length"):
                        total = have + int(r.headers["Content-Length"])
                t0, done, next_report = time.time(), have, have
                with open(part, mode) as fh:
                    while True:
                        block = r.read(chunk)
                        if not block:
                            break
                        fh.write(block)
                        done += len(block)
                        if not quiet and done >= next_report:
                            next_report = done + (256 << 20)
                            pct = f"{100.0 * done / total:5.1f}%" if total else "   ?%"
                            rate = (done - have) / max(time.time() - t0, 1e-6) / (1 << 20)
                            print(f"  {dst.name}: {pct} {done / (1 << 20):.0f} MiB ({rate:.1f} MiB/s)", flush=True)
            if total is None or (part.exists() and part.stat().st_size >= total):
                break
        except HTTPError as e:
            if e.code == 416:  # requested range not satisfiable: already complete
                break
            if e.code in (401, 403, 404, 410):
                part.unlink(missing_ok=True)
                raise RuntimeError(f"download failed: {url} (HTTP {e.code})") from e
            last_err = e
        except (URLError, OSError, TimeoutError) as e:
            last_err = e
        wait = min(60, 5 * attempt)
        if not quiet:
            print(f"  retry {attempt}/{retries} for {dst.name} after error: {last_err} (sleep {wait}s)", flush=True)
        time.sleep(wait)
    if not part.exists():
        raise RuntimeError(f"download failed: {url} ({last_err})")
    size = part.stat().st_size
    if total is not None and size != total:
        raise RuntimeError(f"download incomplete: {url} ({size} of {total} bytes; last error {last_err})")
    os.replace(part, dst)
    return dst


def git_clone(url: str, dst: os.PathLike | str, dry_run: bool = False, depth: int = 1) -> Path:
    """Shallow-clone ``url`` into ``dst`` if it does not exist yet (idempotent)."""
    dst = Path(dst)
    if dst.exists():
        return dst
    if dry_run:
        print(f"[dry-run] would git clone {url} -> {dst}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "-q", "--depth", str(depth), url, str(dst)], check=True)
    return dst


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg", ".opus", ".wma", ".mp4", ".mkv", ".webm", ".mov", ".aif", ".aiff"}


def _iter_inputs(inputs: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    for s in inputs:
        p = Path(s)
        if p.is_dir():
            out.extend(sorted(q for q in p.rglob("*") if q.suffix.lower() in AUDIO_EXT))
        else:
            out.append(p)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point.  Returns the process exit code."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="input audio files or directories (recursed); with two positional "
                                             "arguments and no --out-dir the second one is the output file")
    ap.add_argument("--out-dir", type=Path, help="output directory (mirrors the input basename with .wav)")
    ap.add_argument("--channel", type=int, default=None, help="pick this 0-based input channel instead of down-mixing")
    ap.add_argument("--overwrite", action="store_true", help="re-convert even if the output already verifies")
    ap.add_argument("--write-sha256", action="store_true", help="also write <output>.sha256 sidecar files")
    ap.add_argument("--dry-run", action="store_true", help="report what would be converted, touch nothing")
    args = ap.parse_args(argv)

    pairs: list[tuple[Path, Path]] = []
    if args.out_dir is None and len(args.inputs) == 2 and not Path(args.inputs[0]).is_dir() \
            and Path(args.inputs[1]).suffix.lower() == ".wav" and not Path(args.inputs[1]).is_dir():
        pairs.append((Path(args.inputs[0]), Path(args.inputs[1])))
    else:
        if args.out_dir is None:
            ap.error("--out-dir is required unless called as 'SRC DST.wav'")
        for src in _iter_inputs(args.inputs):
            pairs.append((src, args.out_dir / (src.stem + ".wav")))

    missing = [s for s, _ in pairs if not s.exists()]
    for m in missing:
        print(f"MISSING: {m}", file=sys.stderr)
    n_conv = n_skip = n_fail = 0
    for src, dst in pairs:
        if not src.exists():
            n_fail += 1
            continue
        try:
            r = to_mono16k(src, dst, channel=args.channel, dry_run=args.dry_run, overwrite=args.overwrite)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED: {src}: {e}", file=sys.stderr)
            n_fail += 1
            continue
        n_conv += int(r["converted"])
        n_skip += int(not r["converted"])
        digest = r["sha256"] or ("<dry-run>" if args.dry_run else "?")
        print(f"{digest}  {dst}  {'converted' if r['converted'] else 'skipped'}")
        if args.write_sha256 and r["sha256"]:
            write_text_if_changed(str(dst) + ".sha256", f"{r['sha256']}  {dst.name}\n")
    print(f"to_mono16k: {len(pairs)} inputs, {n_conv} converted, {n_skip} skipped (already 16 kHz mono PCM16), "
          f"{n_fail} failed/missing{' [dry-run]' if args.dry_run else ''}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
