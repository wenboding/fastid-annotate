"""Run one FORMATS.md §6 system on one corpus / subset (whole meetings or clips), score it and record everything
in an experiment folder (FORMATS §3). The driver itself is stdlib-only; run it with the pinned venv::

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/run_system.py \\
        --system ours-segasr-para --corpus alimeeting --subset eval [--list eval] [--clips MANIFEST] \\
        [--mode no-regist|match-regist|over-regist --registration MANIFEST --n-over N] \\
        [--rttm-dir DIR] [--merge-gap G] [--refs DIR] [--data-root pyannote_work/data] [--language zh] [--no-der] [--dry-run]

Chain per system:
  whisperx-pyannote31 / whisperx-community1  python -m wpf.baselines.run_whisperx --diarization ...   (view: words)
  ours-segasr-* / diarizen-large-*            python -m wpf.segasr --rttm-dir ... --asr ...            (view: segments)
  ours-wordassign[-vadfilter]                 python -m wpf.cli run --list ... --out ... [--vad-mode filter] [--mode ...]  (view: words)
then ``python -m wpf.eval.score`` (``--view``, ``--clips``, ``--exclude-spans``/``--n-over``) -> ``<exp>/scores.json``
and, unless ``--no-der``, DER -> ``<exp>/der.json``: whole meetings with the harness DER scorer (``pyeval.score``) on the
system RTTMs copied to ``<exp>/rttm/<corpus>/``; clips with ``wpf.eval.der`` (same metric, validated equal to the harness
scorer) on ``<exp>/sdr/<clip_id>.rttm`` against ``data/_p10/clips/{rttm,uem}/<tag>/`` (D2). One summary line is printed (pooled CER / cpCER / dCP, saCER / dSA in
registration modes, DER c0) and appended to ``<exp>/log.txt``.

Inputs: ``data/<corpus>/lists/<list>.lst`` (default ``<subset>.lst``) with ``data/<corpus>/wav/<subset>/<uri>.wav``, or a
clip manifest (``--clips``: path, or a name/tag under ``data/_p10/clips/``) with ``data/_p10/clips/wav/<tag>/<clip_id>.wav``
(``.sha256`` sidecars are verified). References default to ``data/_p10/refs/<corpus>_<subset>/`` (clips:
``refs/clips/<tag>/``). ``--rttm-dir`` (cascades): a harness experiment's ``rttm/<corpus>/`` (ours) or a DiariZen
experiment's ``rttm/<corpus>/``; when omitted the newest ``experiments/*_p10_fork_<corpus>_<subset>*`` (ours) or
``*_p10_diarizen-v2_<corpus>-<subset>_diar*`` (diarizen) is used and recorded. Clips need an explicit ``--rttm-dir``.
Registration modes apply to ``ours-*`` only (whole meetings; per-clip rosters are not built).
``--merge-gap G`` (cascades only) is passed through to ``wpf.segasr --merge-gap`` (adjacent same-speaker RTTM turns with
a gap <= G s become one ASR span) and recorded as ``meta.merge_gap`` / ``config.merge_gap`` (TASKS.md lead decision:
1.0 s is the standard for every ``*-segasr-*`` / ``diarizen-large-*`` cell; the per-turn runs are a sensitivity note).

Clip protocol v2 (``--clips-version 2``, utterance-aligned clips; inferred when the manifest lives in ``_p10/clips_v2/``):
manifest / wavs / lists / clip RTTM + UEM under ``data/_p10/clips_v2/``, references ``refs/clips_v2/<tag>/``, experiment
folder suffix ``_clips2`` (``meta.clips_tag``), ``config.clips_version = 2``.  Version 1 (default) is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wpf.env import find_work_dir, sha256_file  # noqa: E402
from wpf.eval import experiment as ex  # noqa: E402
from wpf.eval.schema import MODES, SYSTEM_IDS  # noqa: E402
from wpf.segasr import SYSTEM_ASR, RunFn, default_pythons, run_logged, subprocess_env  # noqa: E402

WHISPERX = {"whisperx-pyannote31": "pyannote31", "whisperx-community1": "community1"}
WORDASSIGN = "ours-wordassign"
WORDASSIGN_VAD_MODE = {"ours-wordassign": "chunk", "ours-wordassign-vadfilter": "filter"}  # wpf.cli run --vad-mode
VIEW = {s: ("segments" if s in SYSTEM_ASR else "words") for s in SYSTEM_IDS}
CORPORA = ("alimeeting", "aishell4")
SUBSETS = ("eval", "test")
RTTM_GLOBS = {"ours": "*_p10_fork_{corpus}_{subset}*", "diarizen": "*_p10_diarizen-v2_{corpus}-{subset}_diar*"}
SOUND_PROCESS = REPO_ROOT.parents[1]
RUN_CWD = SOUND_PROCESS if (SOUND_PROCESS / "pyannote_work").is_dir() else REPO_ROOT
#: clip protocol version -> (folder under data/_p10/ and data/_p10/refs/, experiment-folder clip tag)
CLIP_PROTOCOLS = {1: ("clips", True), 2: ("clips_v2", "clips2")}


def clips_root(data_root: Path, clips_version: int = 1) -> Path:
    """``data/_p10/clips`` (v1) or ``data/_p10/clips_v2`` (v2): manifests, ``wav/``, ``lists/``, ``rttm/``, ``uem/``."""
    return data_root / "_p10" / CLIP_PROTOCOLS[clips_version][0]


def infer_clips_version(manifest: Path) -> int:
    """2 when the manifest sits in a ``clips_v2`` folder, else 1."""
    return 2 if manifest.parent.name == CLIP_PROTOCOLS[2][0] else 1


# ----------------------------------------------------------------------------------------- inputs
def read_uris(path: Path) -> list[str]:
    uris = [ln.strip().split()[0] for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    if not uris:
        raise ValueError(f"{path}: empty list")
    if len(set(uris)) != len(uris):
        raise ValueError(f"{path}: duplicate uris")
    return uris


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def sha256_lf(path: Path) -> str:
    """sha256 of the file with CRLF normalised to LF (the harness convention for ``lists/*.lst.sha256``)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def check_sha256(path: Path) -> str:
    """Raw sha256 of ``path`` (what the refs manifests and runner metas record), verified against a
    ``<name>.sha256`` sidecar (``<hex> *<name>``) when present: the sidecar may hold the raw digest (``_p10``
    manifests) or the LF-normalised digest (harness ``.lst`` files are CRLF on disk)."""
    digest = sha256_file(path) or ""
    side = path.with_name(path.name + ".sha256")
    if side.is_file():
        expected = side.read_text(encoding="utf-8").split()[0].lower()
        if expected not in (digest, sha256_lf(path)):
            raise ValueError(f"{path}: sha256 {digest} (LF-normalised {sha256_lf(path)}) != sidecar {expected}")
    return digest


def resolve_manifest(arg: str, folder: Path, suffix: str) -> Path:
    """An existing path, else ``<folder>/<arg>``, else ``<folder>/<arg><suffix>``."""
    for cand in (Path(arg), folder / arg, folder / f"{arg}{suffix}"):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"manifest {arg!r} not found (also looked under {folder})")


def build_wav_list(data_root: Path, corpus: str, subset: str, list_name: Optional[str] = None,
                   clips: Optional[Path] = None, clips_version: int = 1) -> tuple[list[tuple[str, Path]], dict[str, Any]]:
    """``([(uri, wav)], info)`` for whole meetings (``lists/<list>.lst`` + ``wav/<subset>/``) or a clip manifest
    (wavs / lists under ``clips_root(data_root, clips_version)``)."""
    info: dict[str, Any]
    if clips is None:
        name = list_name or subset
        list_path = data_root / corpus / "lists" / f"{name}.lst"
        if not list_path.is_file():
            raise FileNotFoundError(f"list not found: {list_path}")
        wav_dir = data_root / corpus / "wav" / subset
        items = [(u, wav_dir / f"{u}.wav") for u in read_uris(list_path)]
        info = {"list_name": name, "list_path": list_path, "list_sha256": check_sha256(list_path), "wav_dir": wav_dir,
                "clip_manifest": None, "clip_manifest_sha256": None}
    else:
        tag = clips.name[: -len(".clips.jsonl")] if clips.name.endswith(".clips.jsonl") else clips.stem
        if tag != f"{corpus}_{subset}":
            raise ValueError(f"clip manifest {clips.name} is for {tag!r}, not {corpus}_{subset}")
        rows = read_jsonl(clips)
        clip_ids = [str(r["clip_id"]) for r in rows]
        list_path = clips
        croot = clips_root(data_root, clips_version)
        if list_name:
            list_path = croot / "lists" / f"{list_name}.lst"
            keep = set(read_uris(list_path))
            clip_ids = [c for c in clip_ids if c in keep]
        wav_dir = croot / "wav" / tag
        items = [(c, wav_dir / f"{c}.wav") for c in clip_ids]
        sha = check_sha256(clips)
        info = {"list_name": list_name or tag, "list_path": list_path,
                "list_sha256": sha if list_path == clips else check_sha256(list_path), "wav_dir": wav_dir,
                "clip_manifest": clips, "clip_manifest_sha256": sha}
    if not items:
        raise ValueError("no files selected")
    missing = [str(w) for _, w in items if not w.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} wav(s) missing under {info['wav_dir']}, first: {missing[:3]}")
    info["n_files"] = len(items)
    return items, info


def write_wav_list(items: list[tuple[str, Path]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for uri, wav in items:
            fh.write(f"{uri}\t{wav.resolve()}\n")
    return path


def default_refs(data_root: Path, corpus: str, subset: str, clips: bool, clips_version: int = 1) -> Path:
    tag = f"{corpus}_{subset}"
    return data_root / "_p10" / "refs" / (CLIP_PROTOCOLS[clips_version][0] if clips else ".") / tag


def find_rttm_dir(experiments_root: Path, system: str, corpus: str, subset: str) -> Optional[Path]:
    """Newest diarization experiment for the system family (fork for ``ours-*``, DiariZen v2 otherwise)."""
    kind = "ours" if system.startswith("ours-") else "diarizen"
    pattern = RTTM_GLOBS[kind].format(corpus=corpus, subset=subset)
    for exp in sorted((p for p in experiments_root.glob(pattern) if p.is_dir()), reverse=True):
        for sub in (exp / "rttm" / corpus, exp / "rttm"):
            if sub.is_dir() and any(sub.glob("*.rttm")):
                return sub
    return None


# ----------------------------------------------------------------------------------------- commands
def runner_command(system: str, pythons: dict[str, Path], lst: Path, sdr: Path, exp_dir: Path, corpus: str,
                   language: str, mode: str, registration: Optional[Path], n_over: Optional[int],
                   rttm_dir: Optional[Path], data_root: Path, extra: list[str],
                   merge_gap: Optional[float] = None) -> list[str]:
    py = str(pythons["pinned"])
    if system in WHISPERX:
        cmd = [py, "-m", "wpf.baselines.run_whisperx", "--diarization", WHISPERX[system], "--list", str(lst),
               "--out", str(sdr), "--language", language]
    elif system in SYSTEM_ASR:
        cmd = [py, "-m", "wpf.segasr", "--rttm-dir", str(rttm_dir), "--wav-list", str(lst), "--asr", SYSTEM_ASR[system],
               "--system-id", system, "--out", str(sdr), "--language", language, "--corpus", corpus,
               "--work", str(exp_dir / "segasr"), "--python-pinned", str(pythons["pinned"]),
               "--python-baselines", str(pythons["baselines"])]
        if merge_gap is not None:
            cmd += ["--merge-gap", str(merge_gap)]
    elif system in WORDASSIGN_VAD_MODE:
        cmd = [py, "-m", "wpf.cli", "run", "--list", str(lst), "--out", str(sdr), "--language", language,
               "--data-root", str(data_root)]
        if WORDASSIGN_VAD_MODE[system] != "chunk":
            cmd += ["--vad-mode", WORDASSIGN_VAD_MODE[system]]
        if mode != "no-regist":
            cmd += ["--mode", mode, "--registration", str(registration), "--n-over", str(n_over or 0)]
    else:
        raise ValueError(f"no runner for system {system}")
    return cmd + list(extra)


def score_command(py: Path, exp_dir: Path, refs: Path, view: str, clips: Optional[Path],
                  registration: Optional[Path], n_over: Optional[int]) -> list[str]:
    cmd = [str(py), "-m", "wpf.eval.score", "--exp", str(exp_dir), "--refs", str(refs), "--view", view,
           "--out", str(exp_dir / "scores.json")]
    if clips is not None:
        cmd += ["--clips", str(clips)]
    if registration is not None:
        cmd += ["--exclude-spans", str(registration), "--n-over", str(n_over or 0)]
    return cmd


def der_command(py: Path, exp_dir: Path, corpus: str) -> list[str]:
    return [str(py), "-m", "pyeval.score", "--exp", str(exp_dir), "--datasets", corpus, "--out", "der.json"]


def clip_der_command(py: Path, exp_dir: Path, corpus: str, clips: Path, data_root: Path,
                     clips_version: int = 1) -> list[str]:
    """``wpf.eval.der`` on the clip RTTMs of ``<exp>/sdr`` vs the clip reference RTTM / UEM folders (D2)."""
    tag = clips.name[: -len(".clips.jsonl")] if clips.name.endswith(".clips.jsonl") else clips.stem
    base = clips_root(data_root, clips_version)
    return [str(py), "-m", "wpf.eval.der", "--hyp", str(exp_dir / "sdr"), "--ref-rttm", str(base / "rttm" / tag),
            "--uem", str(base / "uem" / tag), "--clips", str(clips), "--corpus", corpus,
            "--out", str(exp_dir / "der.json")]


def der_env(work: Path) -> dict[str, str]:
    env = subprocess_env("pinned")
    env["PYTHONPATH"] = str(work / "eval") + os.pathsep + env["PYTHONPATH"]
    return env


def stage_rttm(exp_dir: Path, corpus: str) -> int:
    """Copy ``sdr/<uri>.rttm`` to ``rttm/<corpus>/<uri>.rttm`` (the layout ``pyeval.score`` reads)."""
    dst = exp_dir / "rttm" / corpus
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for rttm in sorted((exp_dir / "sdr").glob("*.rttm")):
        shutil.copyfile(rttm, dst / rttm.name)
        n += 1
    return n


def pooled_der(exp_dir: Path, corpus: str) -> Optional[dict[str, Any]]:
    path = exp_dir / "der.json"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    pooled = ((m.get("per_dataset") or {}).get(corpus) or {}).get("pooled") or {}
    if not pooled:
        return None
    out = {k: pooled.get(k) for k in ("der_c0", "fa", "miss", "conf", "der_c05", "der_c05_skip", "jer", "n_files")}
    out["exact_count_rate"] = (pooled.get("count") or {}).get("exact_rate")
    return out


def _fmt(x: Any) -> str:
    return "n/a" if x is None else f"{float(x):.2f}"


def summary_line(exp_dir: Path, system: str, corpus: str, subset: str, mode: str, clips: bool | str, view: str,
                 scores: dict[str, Any], der: Optional[dict[str, Any]]) -> str:
    p = scores["pooled"]
    clip_txt = (" " + (clips if isinstance(clips, str) else "clips")) if clips else ""
    parts = [f"{system} {corpus}-{subset} {mode}{clip_txt} [{view}]",
             f"CER {_fmt(p.get('cer'))} cpCER {_fmt(p.get('cpcer'))} dCP {_fmt(p.get('delta_cp'))}"]
    if p.get("sacer") is not None:
        parts.append(f"saCER {_fmt(p.get('sacer'))} dSA {_fmt(p.get('delta_sa'))}")
    if der:
        parts.append(f"DER {_fmt(der.get('der_c0'))}")
    parts.append(f"{scores.get('n_scored')}/{scores.get('n_targets')} scored")
    parts.append(exp_dir.name)
    return " | ".join(parts)


# ----------------------------------------------------------------------------------------- plan / main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_system.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEM_IDS))
    ap.add_argument("--corpus", required=True, choices=CORPORA)
    ap.add_argument("--subset", required=True, choices=SUBSETS)
    ap.add_argument("--list", default=None, help="list name under data/<corpus>/lists/ (default <subset>); "
                                                 "with --clips: a clip list name under data/_p10/clips/lists/")
    ap.add_argument("--clips", default=None, help="clip manifest (path, or name / tag under data/_p10/clips[_v2]/)")
    ap.add_argument("--clips-version", type=int, choices=sorted(CLIP_PROTOCOLS), default=None,
                    help="clip protocol: 1 = fixed 40-50 s (data/_p10/clips), 2 = utterance-aligned (data/_p10/clips_v2, "
                         "folder suffix _clips2); default: inferred from the manifest location (1 for a bare tag)")
    ap.add_argument("--mode", default="no-regist", choices=sorted(MODES))
    ap.add_argument("--registration", default=None, help="registration manifest (path or name under data/_p10/registration/)")
    ap.add_argument("--n-over", type=int, default=None, help="over-regist extras (row selector)")
    ap.add_argument("--rttm-dir", default=None, help="diarization RTTM folder for the cascades (see module doc)")
    ap.add_argument("--merge-gap", type=float, default=None,
                    help="cascades only: merge adjacent same-speaker RTTM turns with gap <= G s before ASR "
                         "(wpf.segasr --merge-gap; recorded as meta.merge_gap)")
    ap.add_argument("--refs", default=None, help="reference folder (default data/_p10/refs/<corpus>_<subset>[/clips])")
    ap.add_argument("--data-root", default=None, help="default pyannote_work/data")
    ap.add_argument("--experiments-root", default=None, help="default pyannote_work/experiments")
    ap.add_argument("--language", default="zh")
    ap.add_argument("--view", choices=["words", "segments"], default=None,
                    help="scorer view (default: words for whisperx / ours-wordassign, segments for the cascades)")
    ap.add_argument("--no-der", action="store_true", help="skip the harness DER scorer")
    ap.add_argument("--purpose", default="")
    ap.add_argument("--runner-arg", action="append", default=[], help="extra argument appended to the runner command")
    ap.add_argument("--python-pinned", default=None)
    ap.add_argument("--python-baselines", default=None)
    ap.add_argument("--dry-run", action="store_true", help="print the plan; create nothing, run nothing")
    return ap


def plan(args: argparse.Namespace) -> dict[str, Any]:
    """Resolve every input (read-only); raises FileNotFoundError / ValueError with a clear message."""
    work = find_work_dir()
    data_root = Path(args.data_root).resolve() if args.data_root else (work / "data" if work else None)
    if data_root is None or not data_root.is_dir():
        raise FileNotFoundError(f"data root not found ({data_root}); pass --data-root")
    experiments_root = Path(args.experiments_root).resolve() if args.experiments_root else (
        work / "experiments" if work else None)
    if experiments_root is None:
        raise FileNotFoundError("experiments root unknown (no pyannote_work/); pass --experiments-root")
    pythons = default_pythons()
    if args.python_pinned:
        pythons["pinned"] = Path(args.python_pinned)
    if args.python_baselines:
        pythons["baselines"] = Path(args.python_baselines)

    system, mode = args.system, args.mode
    registration: Optional[Path] = None
    n_over: Optional[int] = None
    if mode != "no-regist":
        if not system.startswith("ours-"):
            raise ValueError("registration modes apply to ours-* only (FORMATS section 6)")
        if not args.registration:
            raise ValueError(f"--registration is required for mode {mode}")
        if args.clips:
            raise ValueError("registration modes on clips: per-clip rosters are not built (B4 open issue)")
        if mode == "over-regist" and args.n_over is None:
            raise ValueError("--n-over is required for over-regist")
        n_over = int(args.n_over) if mode == "over-regist" else 0
        registration = resolve_manifest(args.registration, data_root / "_p10" / "registration", ".jsonl")
    clips: Optional[Path] = None
    clips_version = 1
    if args.clips:
        want = getattr(args, "clips_version", None)
        clips = resolve_manifest(args.clips, clips_root(data_root, want or 1), ".clips.jsonl")
        inferred = infer_clips_version(clips)
        if want is not None and want != inferred:
            raise ValueError(f"--clips-version {want} but {clips} is a version-{inferred} manifest (folder {clips.parent.name!r})")
        clips_version = want or inferred
    elif getattr(args, "clips_version", None) is not None:
        raise ValueError("--clips-version needs --clips")
    items, info = build_wav_list(data_root, args.corpus, args.subset, args.list, clips, clips_version)
    refs = Path(args.refs).resolve() if args.refs else default_refs(data_root, args.corpus, args.subset, clips is not None,
                                                                    clips_version)
    rttm_dir: Optional[Path] = None
    rttm_source = None
    if system in SYSTEM_ASR:
        if args.rttm_dir:
            rttm_dir, rttm_source = Path(args.rttm_dir).resolve(), "--rttm-dir"
        elif clips is not None:
            raise ValueError("cascades on clips need --rttm-dir (a diarization run on the clip wavs)")
        else:
            rttm_dir = find_rttm_dir(experiments_root, system, args.corpus, args.subset)
            rttm_source = "auto (newest matching experiment)"
            if rttm_dir is None:
                raise FileNotFoundError(f"no diarization experiment matching {RTTM_GLOBS['ours' if system.startswith('ours-') else 'diarizen']} "
                                        f"under {experiments_root}; pass --rttm-dir")
        if not rttm_dir.is_dir():
            raise FileNotFoundError(f"--rttm-dir not found: {rttm_dir}")
    merge_gap: Optional[float] = None
    if args.merge_gap is not None:
        if system not in SYSTEM_ASR:
            raise ValueError("--merge-gap applies to the segment-ASR cascades only (ours-segasr-*, diarizen-large-*)")
        if args.merge_gap < 0:
            raise ValueError("--merge-gap must be >= 0")
        merge_gap = float(args.merge_gap)
    view = args.view or VIEW[system]
    config = {"system": system, "corpus": args.corpus, "subset": args.subset, "mode": mode, "n_over": n_over,
              "clips": clips is not None, "language": args.language, "view": view,
              "list_sha256": info["list_sha256"], "clip_manifest_sha256": info["clip_manifest_sha256"],
              "registration_sha256": sha256_file(registration) if registration else None,
              "rttm_dir": str(rttm_dir) if rttm_dir else None, "runner_extra_args": list(args.runner_arg),
              "der": not args.no_der}
    if merge_gap is not None:
        config["merge_gap"] = merge_gap  # only when given: keeps the config hash of every other cell unchanged
    if clips is not None and clips_version != 1:
        config["clips_version"] = clips_version  # likewise: v1 clip cells keep their config hash
    clip_tag = CLIP_PROTOCOLS[clips_version][1] if clips is not None else False
    return {"work": work, "data_root": data_root, "experiments_root": experiments_root, "pythons": pythons,
            "items": items, "info": info, "refs": refs, "rttm_dir": rttm_dir, "rttm_source": rttm_source,
            "registration": registration, "n_over": n_over, "clips": clips, "view": view, "config": config,
            "der": config["der"], "merge_gap": merge_gap, "clips_version": clips_version, "clip_tag": clip_tag}


def main(argv: Optional[list[str]] = None, run: RunFn = run_logged) -> int:
    args = build_parser().parse_args(argv)
    try:
        P = plan(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[run_system] ERROR: {exc}", file=sys.stderr, flush=True)
        return 2
    info = P["info"]
    files = [f"{args.corpus}/{args.subset}/{uri}" for uri, _ in P["items"]]
    placeholder = Path("<exp>")
    preview = runner_command(args.system, P["pythons"], placeholder / "files.lst", placeholder / "sdr", placeholder,
                             args.corpus, args.language, args.mode, P["registration"], P["n_over"], P["rttm_dir"],
                             P["data_root"], args.runner_arg, merge_gap=P["merge_gap"])
    preview_score = score_command(P["pythons"]["pinned"], placeholder, P["refs"], P["view"], P["clips"],
                                  P["registration"], P["n_over"])
    if args.dry_run:
        print(json.dumps({"experiment": ex.experiment_name(args.system, args.corpus, args.subset, args.mode,
                                                           P["clip_tag"], P["n_over"]),
                          "experiments_root": str(P["experiments_root"]), "n_files": len(files), "files": files[:5],
                          "list": str(info["list_path"]), "list_sha256": info["list_sha256"], "refs": str(P["refs"]),
                          "refs_exist": P["refs"].is_dir(), "rttm_dir": str(P["rttm_dir"]) if P["rttm_dir"] else None,
                          "rttm_source": P["rttm_source"], "view": P["view"], "der": P["der"],
                          "merge_gap": P["merge_gap"],
                          "runner": preview, "score": preview_score, "config_hash": ex.config_hash(P["config"])},
                         ensure_ascii=False, indent=1, default=str))
        return 0
    if not P["refs"].is_dir():
        print(f"[run_system] ERROR: references not found: {P['refs']} (AISHELL-4 refs need B1b)", file=sys.stderr)
        return 2

    exp_dir = ex.new_experiment(args.system, args.corpus, args.subset, args.mode, clips=P["clip_tag"],
                                root=P["experiments_root"], n_over=P["n_over"], list_name=info["list_name"],
                                list_path=info["list_path"], files=files, clip_manifest=P["clips"],
                                registration=P["registration"], runner_args=vars(args), config=P["config"],
                                pythons=P["pythons"], purpose=args.purpose,
                                extra={"refs": str(P["refs"]), "rttm_dir": str(P["rttm_dir"]) if P["rttm_dir"] else None,
                                       "rttm_source": P["rttm_source"], "view": P["view"], "data_root": str(P["data_root"]),
                                       "merge_gap": P["merge_gap"]})
    lst = write_wav_list(P["items"], exp_dir / "files.lst")
    log = exp_dir / "log.txt"
    print(f"[run_system] experiment {exp_dir}", flush=True)
    ex.log_line(exp_dir, f"{len(files)} files from {info['list_path']} (sha256 {info['list_sha256'][:12]}), refs {P['refs']}"
                         + (f", rttm_dir {P['rttm_dir']} ({P['rttm_source']})" if P["rttm_dir"] else ""))
    cmd = runner_command(args.system, P["pythons"], lst, exp_dir / "sdr", exp_dir, args.corpus, args.language,
                         args.mode, P["registration"], P["n_over"], P["rttm_dir"], P["data_root"], args.runner_arg,
                         merge_gap=P["merge_gap"])
    commands: dict[str, Any] = {"runner": cmd}
    ex.update_meta(exp_dir, status="running", commands=commands)
    rc = run(cmd, log, RUN_CWD, subprocess_env("pinned"))
    if rc != 0:
        ex.update_meta(exp_dir, status="failed", failed_step="runner", exit_code=rc)
        print(f"[run_system] runner failed (exit {rc}); see {log}", file=sys.stderr, flush=True)
        return 1

    cmd = score_command(P["pythons"]["pinned"], exp_dir, P["refs"], P["view"], P["clips"], P["registration"], P["n_over"])
    commands["score"] = cmd
    rc = run(cmd, log, RUN_CWD, subprocess_env("pinned"))
    if rc != 0 or not (exp_dir / "scores.json").is_file():
        ex.update_meta(exp_dir, status="failed", failed_step="score", exit_code=rc, commands=commands)
        print(f"[run_system] scorer failed (exit {rc}); see {log}", file=sys.stderr, flush=True)
        return 1
    with open(exp_dir / "scores.json", encoding="utf-8") as fh:
        scores = json.load(fh)

    der = None
    der_note = None
    if P["der"] and P["clips"] is not None:
        cmd = clip_der_command(P["pythons"]["pinned"], exp_dir, args.corpus, P["clips"], P["data_root"], P["clips_version"])
        commands["der"] = cmd
        rc = run(cmd, log, RUN_CWD, subprocess_env("pinned"))
        der = pooled_der(exp_dir, args.corpus) if rc == 0 else None
        if der is None:
            der_note = f"clip DER (wpf.eval.der) failed or produced no pooled numbers (exit {rc})"
    elif P["der"]:
        if P["work"] is None:
            der_note = "DER skipped: pyannote_work not found"
        else:
            n = stage_rttm(exp_dir, args.corpus)
            cmd = der_command(P["pythons"]["pinned"], exp_dir, args.corpus)
            commands["der"] = cmd
            rc = run(cmd, log, P["work"], der_env(P["work"]))
            der = pooled_der(exp_dir, args.corpus) if rc == 0 else None
            if der is None:
                der_note = f"DER scorer failed or produced no pooled numbers (exit {rc}, {n} RTTMs staged)"
    else:
        der_note = "DER not computed (--no-der)"
    if der_note:
        ex.log_line(exp_dir, der_note)
    ex.finalize(exp_dir, exp_dir / "scores.json", extra={"der": der, "der_note": der_note, "commands": commands})
    line = summary_line(exp_dir, args.system, args.corpus, args.subset, args.mode, P["clip_tag"], P["view"],
                        scores, der)
    ex.log_line(exp_dir, line)
    print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
