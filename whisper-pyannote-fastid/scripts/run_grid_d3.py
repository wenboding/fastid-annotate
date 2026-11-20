"""D3 registration queue (resumable): Match-Regist / Over-Regist cells of ``ours-wordassign`` that **reuse** the D1
``no-regist`` outputs (``wpf.cli run --reuse``: enrollment-cache lookup + fork matching + frozen operating point +
relabelling only; no GPU, no ASR / diarization).

    pyannote_work/venv/Scripts/python.exe release/whisper-pyannote-fastid/scripts/run_grid_d3.py \\
        [--grid scripts/grid_d3.json] [--data-root pyannote_work/data] [--experiments-root pyannote_work/experiments] \\
        [--status-out <experiments-root>/_grid_d3_status.json] [--only CELL ...] [--no-clips] [--plan] [--max-cells N] \\
        [--source-override DIR --uris-from-source] [--refs DIR]

Cells = ``grid_d3.json`` manifests (corpus, subset, enrollment source) x n_over x {whole meetings, clips} x assign rule
(``post-filter`` = primary, FORMATS section 5; ``eligible-first`` = C1d ablation twin, ``wpf.cli run --assign``); cell id
``<corpus>_<subset>_<source>:n<N>[:clips][:eligfirst]``; mode = ``match-regist`` for n_over 0, ``over-regist`` otherwise.

Per cell
  source   newest complete D1 folder ``<experiments-root>/*_p10_ours-wordassign_<corpus>-<subset>_no-regist[_clips]``
           (complete = has ``scores.json``; ``status: superseded`` folders ignored).  Absent -> ``waiting``.
  blocked  any roster of the cell has more than ``max_voiceprints`` (50) entries -> ``blocked: fork max_voiceprints
           (C1b not merged)`` (never truncated); a roster speaker without a cached voiceprint -> ``blocked`` too
           (the reuse run would otherwise enroll on the fly).
  done     an experiment folder ``*_p10_ours-wordassign_<corpus>-<subset>_<mode>-n<N>-<source>[-eligfirst][_clips]`` with
           ``scores.json`` exists -> skipped (resumable); folders without ``scores.json`` are reported as stale.
  run      ``wpf.eval.experiment.new_experiment`` (FORMATS section 3 folder; meta records the manifest sha256, the
           source folder, ``reused: true``, ``assign_rule``) -> ``wpf.cli run --reuse <source>/sdr --mode ... --registration
           <manifest> --n-over N --assign <rule> --device cpu`` (whole: meeting manifest; clips: the per-clip manifest of
           ``wpf.eval.registration_clips``) -> ``wpf.eval.score --view words --force-sa`` (+ ``--clips <clip manifest>``;
           + ``--exclude-spans <meeting manifest> --n-over N`` for far-field sources: whole meetings drop the enrollment
           spans, clips intersecting them are dropped = B4 rule) -> ``ident_stats.json`` (identified / truth speakers,
           false accepts = hypothesis names outside the meeting / clip truth, UNKNOWN-kept speakers, mean raw cosine of
           accepted vs rejected pairs, extra-voiceprint pairs above the threshold) -> ``finalize``.

Status file (``--status-out``): every cell with status / detail / folders / pooled scores / identification summary +
a per-(corpus, source, n_over, assign) summary table with a delta row (post-filter minus eligible-first: saCER / dSA
points, identified counts, false accepts) wherever both twins are done (also written as markdown next to the status
file).  DER is not recomputed (the RTTM is byte-identical to the source).  Never polls: re-launch the queue when more D1
folders exist.

Clip protocol v2 (``--clips-version 2``, or ``"clips_version": 2`` in the grid file; D2v2 utterance-aligned clips): clip
cells read the per-clip manifests ``data/_p10/registration/clips_v2/``, the clip manifest / wavs ``data/_p10/clips_v2/`` and
the references ``data/_p10/refs/clips_v2/``; their sources are the ``*_no-regist_clips2`` folders, their own folders end in
``_clips2`` and their ids in ``:clips2``; the status goes to ``<experiments-root>/_grid_d3_clips2_status.json`` (+ ``.md``)
unless ``--status-out`` is given.  Whole-meeting cells are unaffected by the clip protocol and are listed (done / blocked)
next to the v2 clip cells.  Version 1 stays the default (``_clips``, ``_grid_d3_status.json``).
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from wpf.env import find_work_dir, sha256_file  # noqa: E402
from wpf.eval import experiment as ex  # noqa: E402
from wpf.eval.clips import read_jsonl  # noqa: E402
from wpf.eval.registration_clips import meeting_speakers, missing_voiceprints  # noqa: E402
from wpf.segasr import RunFn, default_pythons, run_logged, subprocess_env  # noqa: E402

SOUND_PROCESS = REPO_ROOT.parents[1]
RUN_CWD = SOUND_PROCESS if (SOUND_PROCESS / "pyannote_work").is_dir() else REPO_ROOT
DEFAULT_GRID = REPO_ROOT / "scripts" / "grid_d3.json"
STATUS_NAME = "_grid_d3_status.json"
SUMMARY_NAME = "_grid_d3_summary.md"
#: clip protocol version -> (data folder under _p10/, _p10/refs/, _p10/registration/; folder / id label; default status file)
CLIP_PROTOCOLS = {1: ("clips", "clips", STATUS_NAME), 2: ("clips_v2", "clips2", "_grid_d3_clips2_status.json")}
ASSIGN_RULES = ("post-filter", "eligible-first")
PRIMARY_ASSIGN = "post-filter"
ASSIGN_SUFFIX = {"post-filter": "", "eligible-first": "-eligfirst"}  # experiment-folder mode-tag suffix
ASSIGN_ID_TAG = {"post-filter": "", "eligible-first": ":eligfirst"}  # cell-id suffix
DELTA_LABEL = "delta (post-filter - eligible-first)"
_ORIG_EXPERIMENT_NAME = ex.experiment_name


def folder_token(source: str) -> str:
    """Enrollment-source token inside the experiment-folder mode tag: hyphens only, so ``<mode>[_clips]`` keeps splitting on ``_``
    (``farfield_xcorpus`` -> ``farfield-xcorpus``)."""
    return source.replace("_", "-")


# ----------------------------------------------------------------------------------------- cells
@dataclass(frozen=True)
class Cell:
    corpus: str
    subset: str
    source: str
    n_over: int
    clips: bool
    system: str = "ours-wordassign"
    assign: str = PRIMARY_ASSIGN
    extras_source: str = "same_corpus"
    clips_version: int = 1

    @property
    def mode(self) -> str:
        return "match-regist" if self.n_over == 0 else "over-regist"

    @property
    def tag(self) -> str:
        return f"{self.corpus}_{self.subset}"

    @property
    def clip_label(self) -> str:
        """``clips`` (v1) / ``clips2`` (v2) for clip cells, ``""`` for whole meetings."""
        return CLIP_PROTOCOLS[self.clips_version][1] if self.clips else ""

    @property
    def clips_tag(self) -> bool | str:
        """What ``new_experiment(clips=...)`` gets: False (whole), True (v1 -> ``_clips``) or ``"clips2"`` (v2)."""
        if not self.clips:
            return False
        return True if self.clips_version == 1 else self.clip_label

    @property
    def suffix(self) -> str:
        return f"_{self.clip_label}" if self.clips else ""

    @property
    def assign_suffix(self) -> str:
        return ASSIGN_SUFFIX.get(self.assign, f"-{self.assign}")

    @property
    def id(self) -> str:
        return (f"{self.tag}_{self.source}:n{self.n_over}" + (f":{self.clip_label}" if self.clips else "")
                + ASSIGN_ID_TAG.get(self.assign, f":{self.assign}"))

    @property
    def folder_source(self) -> str:
        return folder_token(self.source)

    @property
    def mode_tag(self) -> str:
        return f"{self.mode}-n{self.n_over}-{self.folder_source}{self.assign_suffix}"

    @property
    def source_pattern(self) -> str:
        return f"*_p10_{self.system}_{self.corpus}-{self.subset}_no-regist{self.suffix}"

    @property
    def exp_pattern(self) -> str:
        return f"*_p10_{self.system}_{self.corpus}-{self.subset}_{self.mode_tag}{self.suffix}"


def load_grid(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def build_cells(grid: dict[str, Any], include_clips: bool = True, clips_version: Optional[int] = None) -> list[Cell]:
    """Cells of the grid; ``clips_version`` (default: the grid's ``clips_version``, else 1) applies to the clip cells."""
    variants = [v for v in grid.get("variants", ["whole", "clips"]) if include_clips or v != "clips"]
    assigns = list(grid.get("assign", [PRIMARY_ASSIGN]))
    for a in assigns:
        if a not in ASSIGN_RULES:
            raise ValueError(f"grid assign rule {a!r} not in {ASSIGN_RULES}")
    cv = int(clips_version or grid.get("clips_version") or 1)
    if cv not in CLIP_PROTOCOLS:
        raise ValueError(f"clips_version {cv!r} not in {sorted(CLIP_PROTOCOLS)}")
    cells = []
    for m in grid["manifests"]:
        for n in grid["n_over"]:
            for v in variants:
                for a in assigns:
                    cells.append(Cell(m["corpus"], m["subset"], m["source"], int(n), v == "clips",
                                      system=grid.get("system", "ours-wordassign"), assign=a,
                                      extras_source=m.get("extras_source", "same_corpus"),
                                      clips_version=cv if v == "clips" else 1))
    return cells


def _id_variants(cell_id: str) -> set[str]:
    """The id and every id obtained by dropping ``:clips`` / ``:clips2`` / ``:eligfirst`` (so ``--only <tag>_<source>:n<N>``
    selects all twins)."""
    out = {cell_id}
    clip = next((t for t in (":clips2", ":clips") if t in cell_id), ":clips")
    for drop in (":eligfirst",), (clip,), (":eligfirst", clip):
        v = cell_id
        for d in drop:
            v = v.replace(d, "")
        out.add(v)
    return out


def select_cells(cells: list[Cell], only: Optional[list[str]]) -> list[Cell]:
    if not only:
        return cells
    wanted = set(only)
    return [c for c in cells if _id_variants(c.id) & wanted]


# ----------------------------------------------------------------------------------------- naming
def d3_experiment_name(system: str, corpus: str, subset: str, mode: str, clips: bool | str, n_over: int, source: str,
                       when: Optional[_dt.datetime] = None, assign: str = PRIMARY_ASSIGN) -> str:
    """``<stamp>_p10_<system>_<corpus>-<subset>_<mode>-n<N>-<source>[-eligfirst][_clips|_clips2]`` (FORMATS section 3 + the
    D3 axes); ``clips`` = True (v1 suffix ``_clips``) or a clip tag string (``"clips2"`` -> ``_clips2``)."""
    base = _ORIG_EXPERIMENT_NAME(system, corpus, subset, mode, clips=False, n_over=None, when=when)
    clip = (f"_{clips}" if clips else "") if isinstance(clips, str) else ("_clips" if clips else "")
    return f"{base}-n{int(n_over)}-{folder_token(source)}{ASSIGN_SUFFIX.get(assign, '-' + assign)}" + clip


@contextlib.contextmanager
def d3_naming(source: str, assign: str = PRIMARY_ASSIGN):
    """Make ``wpf.eval.experiment.new_experiment`` use the D3 folder name (mode tag carries n_over, source, assign rule)."""

    def patched(system, corpus, subset, mode, clips=False, n_over=None, when=None):
        return d3_experiment_name(system, corpus, subset, mode, clips, n_over, source, when, assign)

    ex.experiment_name = patched
    try:
        yield
    finally:
        ex.experiment_name = _ORIG_EXPERIMENT_NAME


# ----------------------------------------------------------------------------------------- discovery
def _read_json(path: Path) -> Optional[dict]:
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def find_experiments(root: Path, cell: Cell) -> tuple[Optional[Path], list[Path]]:
    """``(newest done folder or None, stale folders without scores.json)`` for the cell."""
    cands = sorted(p for p in root.glob(cell.exp_pattern) if p.is_dir()) if root.is_dir() else []
    done = [p for p in cands if (p / "scores.json").is_file()]
    return (done[-1] if done else None), [p for p in cands if p not in done]


def find_source(root: Path, cell: Cell) -> tuple[Optional[Path], str]:
    """Newest complete (``scores.json``) D1 no-regist folder for the cell, or ``(None, waiting reason)``."""
    cands = sorted(p for p in root.glob(cell.source_pattern) if p.is_dir()) if root.is_dir() else []
    for p in reversed(cands):
        meta = _read_json(p / "meta.json") or {}
        if meta.get("status") == "superseded":
            continue
        if (p / "scores.json").is_file():
            return p, f"source {p.name}"
    if cands:
        return None, f"waiting: no-regist folder {cands[-1].name} has no scores.json yet (D1 still running or failed)"
    return None, f"waiting: no D1 folder matching {cell.source_pattern}"


def source_sdr_dir(source: Path) -> Path:
    return source / "sdr" if (source / "sdr").is_dir() else source


def manifest_paths(data_root: Path, cell: Cell) -> dict[str, Path]:
    p10 = data_root / "_p10"
    cdir = CLIP_PROTOCOLS[cell.clips_version][0]  # clips (v1) / clips_v2 (v2)
    return {"meeting": p10 / "registration" / f"{cell.tag}_{cell.source}.jsonl",
            "clip_registration": p10 / "registration" / cdir / f"{cell.tag}_{cell.source}.jsonl",
            "clip_manifest": p10 / cdir / f"{cell.tag}.clips.jsonl",
            "refs": p10 / "refs" / (cdir if cell.clips else ".") / cell.tag,
            "list": data_root / cell.corpus / "lists" / f"{cell.subset}.lst",
            "wav_dir": (p10 / cdir / "wav" / cell.tag) if cell.clips else (data_root / cell.corpus / "wav" / cell.subset)}


def cell_rows(cell: Cell, paths: dict[str, Path]) -> list[dict]:
    """Rows of the manifest the runner reads (meeting rows / per-clip rows) for this cell's n_over."""
    manifest = paths["clip_registration"] if cell.clips else paths["meeting"]
    if not manifest.is_file():
        raise FileNotFoundError(f"registration manifest not found: {manifest}")
    rows = [r for r in read_jsonl(manifest) if int(r["n_over"]) == cell.n_over and r["mode"] == cell.mode]
    if not rows:
        raise ValueError(f"{manifest}: no rows for mode {cell.mode} n_over {cell.n_over}")
    return rows


def read_uris(path: Path) -> list[str]:
    uris = [ln.strip().split()[0] for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#")]
    if len(set(uris)) != len(uris):
        raise ValueError(f"{path}: duplicate uris")
    return uris


def planned_uris(cell: Cell, paths: dict[str, Path], rows: list[dict], sdr_dir: Optional[Path],
                 uris_from_source: bool) -> tuple[list[str], list[dict]]:
    """``(uris, skipped)``: whole meetings = the corpus list; clips = clips with a present speaker (manifest rows).

    With ``uris_from_source`` (smoke): the source's ``*.sdr.json`` stems that have a registration row; stems without a
    row (e.g. a crop) are listed in ``skipped``."""
    manifest_uris = [r["uri"] for r in rows]
    if uris_from_source:
        if sdr_dir is None:
            raise ValueError("--uris-from-source needs a source folder")
        stems = sorted(p.name[: -len(".sdr.json")] for p in sdr_dir.glob("*.sdr.json"))
        have = set(manifest_uris)
        uris = [s for s in stems if s in have]
        skipped = [{"uri": s, "reason": "no registration row for this uri"} for s in stems if s not in have]
        return uris, skipped
    if cell.clips:
        return list(manifest_uris), []
    uris = read_uris(paths["list"])
    have = set(manifest_uris)
    missing = [u for u in uris if u not in have]
    if missing:
        raise ValueError(f"{paths['meeting']}: no row for {missing[:3]} (n_over {cell.n_over})")
    return uris, []


# ----------------------------------------------------------------------------------------- identification stats
def _mean(xs: list[float]) -> Optional[float]:
    return round(statistics.fmean(xs), 4) if xs else None


def truth_speakers(row: dict, clips: bool) -> list[str]:
    return list(row["present"]) if clips else meeting_speakers(row)


def _rejected_raw(d: dict) -> Optional[float]:
    """Raw cosine of the pair that did *not* become an identification: post-filter = the assigned pair rejected by the
    operating point; eligible-first = the best alternative recorded for an unmatched speaker (``best_raw_score``)."""
    if d.get("accepted"):
        return None
    if d.get("candidate") and d.get("raw_score") is not None:
        return float(d["raw_score"])
    if d.get("best_candidate") is not None and d.get("best_raw_score") is not None:
        return float(d["best_raw_score"])
    return None


def identification_stats(exp_dir: Path, scored_uris: Iterable[str], rows_by_uri: dict[str, dict], clips: bool) -> dict[str, Any]:
    """Per-file and pooled identification bookkeeping from the reused ``sdr.json`` files (scored files only).

    truth = speakers of the meeting (whole) / present in the clip (clips); identified_correct = hypothesis names in the
    truth; false_accepts = hypothesis names outside it (extras, or absent same-meeting speakers -- the latter are never
    registered for clips, so they cannot occur); unknown_kept = diarized speakers left as SPEAKER_XX (with the fork /
    threshold reason); mean raw cosine of accepted vs rejected pairs (post-filter: assigned pairs below the operating
    point; eligible-first: the best alternative of an unmatched speaker); extra pairs = (diarized speaker, extra
    voiceprint) cosines, how many are >= the operating point and the largest one.
    """
    per_file: dict[str, Any] = {}
    tot: Counter = Counter()
    acc: list[float] = []
    rej: list[float] = []
    best_extra: list[float] = []
    thr: Optional[float] = None
    assign_rule: Optional[str] = None
    for uri in scored_uris:
        sdr = _read_json(exp_dir / "sdr" / f"{uri}.sdr.json")
        if sdr is None or uri not in rows_by_uri:
            per_file[uri] = {"error": "sdr.json or registration row missing"}
            continue
        row = rows_by_uri[uri]
        truth = set(truth_speakers(row, clips))
        extras = set(row.get("extras") or [])
        ident = sdr.get("identification") or {}
        names = {v for v in ident.values() if v}
        correct, fa = names & truth, names - truth
        unknown = sorted(k for k, v in ident.items() if v is None)
        meta = sdr.get("meta") or {}
        details = meta.get("identification_details") or []
        policy = meta.get("identification_policy") or {}
        if thr is None:
            thr = policy.get("threshold_raw")
        if assign_rule is None:
            assign_rule = policy.get("assign_rule") or PRIMARY_ASSIGN
        reasons = Counter(str(d.get("reason")) for d in details if not d.get("accepted"))
        a = [float(d["raw_score"]) for d in details if d.get("accepted") and d.get("raw_score") is not None]
        r = [x for x in (_rejected_raw(d) for d in details) if x is not None]
        raw = meta.get("raw_scores") or {}
        cols = raw.get("cols") or []
        idx = [i for i, c in enumerate(cols) if c in extras]
        n_pairs = n_above = 0
        file_best: Optional[float] = None
        for vals_row in raw.get("cosine") or []:
            vals = [vals_row[i] for i in idx if i < len(vals_row) and vals_row[i] is not None]
            n_pairs += len(vals)
            if thr is not None:
                n_above += sum(1 for v in vals if v >= thr)
            if vals:
                file_best = max(vals) if file_best is None else max(file_best, max(vals))
        per_file[uri] = {"n_truth": len(truth), "n_diar": len(ident), "n_extras": len(extras),
                         "identified_correct": sorted(correct), "false_accepts": sorted(fa), "missed_truth": sorted(truth - names),
                         "unknown_kept": unknown, "unknown_reasons": dict(reasons),
                         "mean_raw_accepted": _mean(a), "mean_raw_rejected": _mean(r),
                         "extra_pairs": n_pairs, "extra_pairs_above_threshold": n_above, "max_extra_cosine": file_best}
        tot.update({"n_files": 1, "n_truth": len(truth), "n_diar": len(ident), "n_identified_correct": len(correct),
                    "n_false_accepts": len(fa), "n_false_accepts_extras": len(fa & extras), "n_missed_truth": len(truth - names),
                    "n_unknown_kept": len(unknown), "n_extra_pairs": n_pairs, "n_extra_pairs_above_threshold": n_above})
        for k, v in reasons.items():
            tot[f"unknown_{k}"] += v
        acc += a
        rej += r
        if file_best is not None:
            best_extra.append(file_best)
    summary: dict[str, Any] = dict(tot)
    summary.update({
        "assign_rule": assign_rule, "threshold_raw": thr, "mean_raw_accepted": _mean(acc), "mean_raw_rejected": _mean(rej),
        "n_accepted_pairs": len(acc), "n_rejected_pairs": len(rej),
        "max_extra_cosine": max(best_extra) if best_extra else None,
        "identified_fraction": round(tot["n_identified_correct"] / tot["n_truth"], 4) if tot["n_truth"] else None,
        "far_like_per_diar_speaker": round(tot["n_false_accepts"] / tot["n_diar"], 4) if tot["n_diar"] else None,
        "definitions": {"truth": "meeting speakers (whole) / speakers present in the clip (clips)",
                        "identified_correct": "hypothesis names in the truth", "false_accepts": "hypothesis names outside the truth",
                        "unknown_kept": "diarized speakers left as SPEAKER_XX", "extra_pairs": "(diarized speaker, extra voiceprint) cosines",
                        "mean_raw_rejected": "post-filter: assigned pairs rejected by the operating point; eligible-first: best "
                                             "alternative (best_raw_score) of speakers left unmatched",
                        "far_like_per_diar_speaker": "false accepts / diarized speakers"},
    })
    return {"summary": summary, "per_file": per_file}


# ----------------------------------------------------------------------------------------- planning / running
def plan_cell(cell: Cell, data_root: Path, experiments_root: Path, grid: dict[str, Any], source_override: Optional[Path],
              uris_from_source: bool, refs_override: Optional[Path]) -> dict[str, Any]:
    rec: dict[str, Any] = {"id": cell.id, "corpus": cell.corpus, "subset": cell.subset, "source": cell.source, "n_over": cell.n_over,
                           "mode": cell.mode, "clips": cell.clips, "assign": cell.assign, "extras_source": cell.extras_source,
                           "status": None, "detail": None,
                           "exp_dir": None, "source_dir": None, "stale_folders": []}
    if cell.clips and cell.clips_version != 1:
        rec["clips_version"] = cell.clips_version
    done, stale = find_experiments(experiments_root, cell)
    rec["stale_folders"] = [p.name for p in stale]
    if done is not None:
        rec.update(status="done", detail="scores.json present (skipped)", exp_dir=str(done))
        _fill_from_folder(rec, done)
        return rec
    paths = manifest_paths(data_root, cell)
    if refs_override is not None:
        paths["refs"] = refs_override
    try:
        rows = cell_rows(cell, paths)
    except (FileNotFoundError, ValueError) as exc:
        rec.update(status="blocked", detail=f"blocked: {exc}")
        return rec
    max_vp = int(grid.get("max_voiceprints", 50))
    too_big = [r for r in rows if len(r["roster"]) > max_vp]
    if too_big:
        sizes = sorted({len(r["roster"]) for r in too_big})
        rec.update(status="blocked", detail=f"{grid.get('blocked_reason', 'blocked: fork max_voiceprints')}: {len(too_big)}/{len(rows)} "
                                            f"rosters have {sizes[0]}-{sizes[-1]} > {max_vp} voiceprints")
        return rec
    if source_override is not None:
        source, why = source_override, f"source override {source_override}"
    else:
        source, why = find_source(experiments_root, cell)
    if source is None:
        rec.update(status="waiting", detail=why)
        return rec
    sdr_dir = source_sdr_dir(source)
    try:
        uris, skipped = planned_uris(cell, paths, rows, sdr_dir, uris_from_source)
    except (FileNotFoundError, ValueError) as exc:
        rec.update(status="blocked", detail=f"blocked: {exc}", source_dir=str(source))
        return rec
    rec.update(source_dir=str(source), skipped_uris=skipped, n_files=len(uris))
    if not uris:
        rec.update(status="blocked", detail="blocked: no uri to run")
        return rec
    missing_src = [u for u in uris if not ((sdr_dir / f"{u}.sdr.json").is_file() and (sdr_dir / f"{u}.centroids.npz").is_file())]
    if missing_src:
        rec.update(status="waiting", detail=f"waiting: source {source.name} lacks sdr.json/centroids.npz for {len(missing_src)} uri(s), "
                                            f"e.g. {missing_src[:3]}")
        return rec
    rows_by_uri = {r["uri"]: r for r in rows if r["uri"] in set(uris)}
    missing_vp = missing_voiceprints(rows_by_uri.values(), data_root / "_p10")
    if missing_vp:
        rec.update(status="blocked", detail=f"blocked: voiceprint cache incomplete {json.dumps(missing_vp)[:300]}")
        return rec
    if not paths["refs"].is_dir():
        rec.update(status="blocked", detail=f"blocked: references not found: {paths['refs']}")
        return rec
    rec.update(status="ready", detail=why, _paths=paths, _rows_by_uri=rows_by_uri, _uris=uris, _sdr_dir=sdr_dir)
    return rec


def _fill_from_folder(rec: dict[str, Any], exp_dir: Path) -> None:
    scores = _read_json(exp_dir / "scores.json") or {}
    pooled = scores.get("pooled") or {}
    rec["scores"] = {k: pooled.get(k) for k in ("cer", "cpcer", "delta_cp", "sacer", "delta_sa", "n_ref_tokens")}
    rec["scores"].update({"n_scored": scores.get("n_scored"), "n_targets": scores.get("n_targets"),
                          "excluded_counts": scores.get("excluded_counts"), "dropped_in_exclude_spans": scores.get("dropped_in_exclude_spans")})
    ident = _read_json(exp_dir / "ident_stats.json") or {}
    rec["ident"] = {k: v for k, v in (ident.get("summary") or {}).items() if k != "definitions"}
    meta = _read_json(exp_dir / "meta.json") or {}
    rec["wall_s"] = meta.get("wall_s")
    rec["source_dir"] = rec.get("source_dir") or meta.get("source_experiment")
    rec["assign_rule_meta"] = meta.get("assign_rule", PRIMARY_ASSIGN if meta else None)


def _new_experiment_retry(cell: Cell, **kwargs: Any) -> Path:
    when = _dt.datetime.now()
    for attempt in range(3):
        try:
            with d3_naming(cell.source, cell.assign):
                return ex.new_experiment(cell.system, cell.corpus, cell.subset, cell.mode, clips=cell.clips_tag,
                                         n_over=cell.n_over, when=when, **kwargs)
        except FileExistsError:
            when += _dt.timedelta(minutes=1)  # same-minute re-run after a failure: shift the stamp
    raise FileExistsError(f"could not create an experiment folder for {cell.id}")


def run_cell(cell: Cell, rec: dict[str, Any], data_root: Path, experiments_root: Path, grid: dict[str, Any], py: Path,
             run: RunFn) -> dict[str, Any]:
    paths, rows_by_uri, uris, sdr_dir = rec.pop("_paths"), rec.pop("_rows_by_uri"), rec.pop("_uris"), rec.pop("_sdr_dir")
    source = Path(rec["source_dir"])
    runner_manifest = paths["clip_registration"] if cell.clips else paths["meeting"]
    view = grid.get("view", "words")
    exclude = cell.source in set(grid.get("exclude_spans_sources", ["farfield"])) or cell.source.startswith("farfield")
    primary = grid.get("primary_assign", PRIMARY_ASSIGN)
    source_meta = _read_json(source / "meta.json") or {}
    config = {"system": cell.system, "corpus": cell.corpus, "subset": cell.subset, "mode": cell.mode, "n_over": cell.n_over,
              "enrollment_source": cell.source, "extras_source": cell.extras_source, "clips": cell.clips, "assign_rule": cell.assign,
              "reused": True,
              "source_experiment": source.name,
              "source_config_hash": source_meta.get("config_hash") or (source_meta.get("static") or {}).get("config_hash"),
              "registration_sha256": sha256_file(paths["meeting"]),
              "clip_registration_sha256": sha256_file(paths["clip_registration"]) if cell.clips else None,
              "clip_manifest_sha256": sha256_file(paths["clip_manifest"]) if cell.clips else None,
              "view": view, "exclude_spans": exclude,
              "runner": f"wpf.cli run --reuse --assign {cell.assign} (fork cosine + one-to-one assignment, thresholds_v1 e20:t5 raw cosine)"}
    if cell.clips and cell.clips_version != 1:
        config["clips_version"] = cell.clips_version  # only for v2: v1 cells keep their config hash
    role = "primary rule" if cell.assign == primary else f"ablation twin of the {primary} cell"
    t0 = time.perf_counter()
    exp_dir = _new_experiment_retry(
        cell, root=experiments_root, list_name=(cell.tag if cell.clips else cell.subset),
        list_path=(paths["clip_registration"] if cell.clips else paths["list"]),
        files=[u if cell.clips else f"{cell.corpus}/{cell.subset}/{u}" for u in uris],
        clip_manifest=paths["clip_manifest"] if cell.clips else None, registration=runner_manifest,
        runner_args={"cell": cell.id, "source": str(source), "n_uris": len(uris), "assign": cell.assign},
        config=config, pythons={"pinned": py},
        purpose=f"D3 registration grid cell {cell.id} (reuse of {source.name}; assign rule {cell.assign} = {role})",
        extra={"reused": True, "assign_rule": cell.assign, "assign_role": role, "extras_source": cell.extras_source,
               "source_experiment": str(source),
               "source_sdr_dir": str(sdr_dir), "enrollment_source": cell.source,
               "registration_meeting": {"path": str(paths["meeting"]), "sha256": config["registration_sha256"]},
               "registration_clips": ({"path": str(paths["clip_registration"]), "sha256": config["clip_registration_sha256"]}
                                      if cell.clips else None),
               "refs": str(paths["refs"]), "view": view, "data_root": str(data_root), "skipped_uris": rec.get("skipped_uris", [])})
    rec["exp_dir"] = str(exp_dir)
    lst = exp_dir / "files.lst"
    with open(lst, "w", encoding="utf-8", newline="\n") as fh:
        for u in uris:
            fh.write(f"{u}\t{(paths['wav_dir'] / f'{u}.wav').resolve().as_posix()}\n")
    log = exp_dir / "log.txt"
    ex.log_line(exp_dir, f"{len(uris)} files, reuse of {sdr_dir}, registration {runner_manifest.name}, refs {paths['refs']}, "
                         f"assign rule {cell.assign}")
    runner = [py.as_posix(), "-m", "wpf.cli", "run", "--list", lst.as_posix(), "--out", (exp_dir / "sdr").as_posix(),
              "--mode", cell.mode, "--registration", runner_manifest.as_posix(), "--n-over", str(cell.n_over),
              "--reuse", sdr_dir.as_posix(), "--data-root", data_root.as_posix(), "--assign", cell.assign, "--device", "cpu"]
    commands: dict[str, Any] = {"runner": runner}
    ex.update_meta(exp_dir, status="running", commands=commands)
    rc = run(runner, log, RUN_CWD, subprocess_env("pinned"))
    if rc != 0:
        ex.update_meta(exp_dir, status="failed", failed_step="runner", exit_code=rc, wall_s=round(time.perf_counter() - t0, 1))
        rec.update(status="failed", detail=f"runner exit {rc}; see {log}")
        return rec
    scorer = [py.as_posix(), "-m", "wpf.eval.score", "--exp", exp_dir.as_posix(), "--refs", paths["refs"].as_posix(), "--view", view,
              "--force-sa", "--out", (exp_dir / "scores.json").as_posix()]
    if cell.clips:
        scorer += ["--clips", paths["clip_manifest"].as_posix()]
    if exclude:
        scorer += ["--exclude-spans", paths["meeting"].as_posix(), "--n-over", str(cell.n_over)]
    commands["score"] = scorer
    rc = run(scorer, log, RUN_CWD, subprocess_env("pinned"))
    if rc != 0 or not (exp_dir / "scores.json").is_file():
        ex.update_meta(exp_dir, status="failed", failed_step="score", exit_code=rc, commands=commands, wall_s=round(time.perf_counter() - t0, 1))
        rec.update(status="failed", detail=f"scorer exit {rc}; see {log}")
        return rec
    scores = _read_json(exp_dir / "scores.json") or {}
    ident = identification_stats(exp_dir, list(scores.get("files") or {}), rows_by_uri, cell.clips)
    ex.write_json(exp_dir / "ident_stats.json", ident)
    wall = round(time.perf_counter() - t0, 1)
    ex.finalize(exp_dir, exp_dir / "scores.json",
                extra={"identification_summary": ident["summary"], "commands": commands, "der": None,
                       "der_note": "DER not recomputed: RTTM byte-identical to the no-regist source (reuse)", "wall_s": wall})
    rec.update(status="done", detail=f"ran now ({wall} s wall, no timing claim)")
    _fill_from_folder(rec, exp_dir)
    rec["wall_s"] = wall
    return rec


# ----------------------------------------------------------------------------------------- status / summary
def _f(x: Any, nd: int = 2, signed: bool = False) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):+.{nd}f}" if signed else f"{float(x):.{nd}f}"


def _variant_summary(r: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    if r is None:
        return None
    s, i = r.get("scores") or {}, r.get("ident") or {}
    return {"status": r["status"], "cer": s.get("cer"), "sacer": s.get("sacer"), "delta_sa": s.get("delta_sa"),
            "identified": (f"{i.get('n_identified_correct')}/{i.get('n_truth')}" if i else None),
            "n_identified": i.get("n_identified_correct"), "n_truth": i.get("n_truth"),
            "false_accepts": i.get("n_false_accepts"), "unknown_kept": i.get("n_unknown_kept"),
            "mean_raw_accepted": i.get("mean_raw_accepted"), "mean_raw_rejected": i.get("mean_raw_rejected"),
            "extra_pairs_above_threshold": i.get("n_extra_pairs_above_threshold"), "extra_pairs": i.get("n_extra_pairs"),
            "n_scored": s.get("n_scored"), "excluded": (s.get("excluded_counts") or {}).get("enroll_overlap"),
            "detail": r.get("detail")}


def _diff(a: Any, b: Any) -> Optional[float]:
    return None if a is None or b is None else round(float(a) - float(b), 4)


def _delta_variant(p: Optional[dict[str, Any]], e: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """post-filter minus eligible-first for one variant (whole / clips); None when neither twin exists."""
    if p is None and e is None:
        return None
    if not p or not e or p.get("status") != "done" or e.get("status") != "done":
        return {"status": "delta n/a", "detail": f"post-filter {p.get('status') if p else '-'}, eligible-first {e.get('status') if e else '-'}",
                "sacer": None, "delta_sa": None, "cer": None, "identified": None, "false_accepts": None, "unknown_kept": None,
                "mean_raw_accepted": None, "mean_raw_rejected": None, "n_scored": None, "excluded": None}
    return {"status": "delta", "sacer": _diff(p["sacer"], e["sacer"]), "delta_sa": _diff(p["delta_sa"], e["delta_sa"]),
            "cer": _diff(p["cer"], e["cer"]),
            "identified": f"{p['identified']} vs {e['identified']}", "n_identified_delta": _diff(p["n_identified"], e["n_identified"]),
            "false_accepts": f"{p['false_accepts']} vs {e['false_accepts']}", "false_accepts_delta": _diff(p["false_accepts"], e["false_accepts"]),
            "unknown_kept": f"{p['unknown_kept']} vs {e['unknown_kept']}",
            "mean_raw_accepted": None, "mean_raw_rejected": None, "n_scored": p["n_scored"], "excluded": p["excluded"],
            "detail": "post-filter minus eligible-first (saCER / dSA / CER points); counts shown as post vs elig"}


def summary_rows(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple, dict[str, Any]] = {}
    for r in records:
        key = (f"{r['corpus']}-{r['subset']}", r["source"], r["n_over"], r.get("assign", PRIMARY_ASSIGN))
        groups.setdefault(key, {})["clips" if r["clips"] else "whole"] = r
    assigns_seen = list(ASSIGN_RULES) + sorted({k[3] for k in groups} - set(ASSIGN_RULES))
    out = []
    for cs, source, n in sorted({k[:3] for k in groups}, key=lambda k: (k[0], k[1], k[2])):
        rows_here: dict[str, dict[str, Any]] = {}
        for a in assigns_seen:
            g = groups.get((cs, source, n, a))
            if g is None:
                continue
            extras_source = (g.get("whole") or g.get("clips") or {}).get("extras_source", "same_corpus")
            row = {"corpus_subset": cs, "source": source, "extras_source": extras_source, "n_over": n, "assign": a,
                   "whole": _variant_summary(g.get("whole")), "clips": _variant_summary(g.get("clips"))}
            out.append(row)
            rows_here[a] = row
        if PRIMARY_ASSIGN in rows_here and "eligible-first" in rows_here:
            p, e = rows_here[PRIMARY_ASSIGN], rows_here["eligible-first"]
            out.append({"corpus_subset": cs, "source": source, "extras_source": p["extras_source"], "n_over": n, "assign": DELTA_LABEL,
                        "whole": _delta_variant(p["whole"], e["whole"]), "clips": _delta_variant(p["clips"], e["clips"])})
    return out


def _extras_label(value: Any) -> str:
    """Compact ``extras`` column: ``same-corpus`` (+ ``(artefact)`` for the flagged AISHELL-4 rows) or the pool's manifest tag."""
    s = str(value or "same_corpus")
    if s.startswith("same_corpus"):
        return "same-corpus" + (" (artefact)" if "artefact" in s else "")
    return s


def summary_markdown(rows: list[dict[str, Any]]) -> str:
    head = ("| corpus | source | extras | n_over | assign | whole | saCER | dSA | CER | ident | FA | unk | cos acc/rej | clips | saCER | dSA | "
            "ident | FA | unk | excl |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    lines = [head]
    for r in rows:
        delta = r["assign"] == DELTA_LABEL
        w, c = r["whole"] or {}, r["clips"] or {}

        def st(v: dict) -> str:
            s = v.get("status") or "-"
            if s in ("done", "failed", "ready", "delta"):
                return s
            return s + (": " + v["detail"].split(":", 1)[-1].strip()[:28] if v.get("detail") else "")

        def num(v: dict, key: str, nd: int = 2) -> str:
            return _f(v.get(key), nd, signed=delta)

        label = "delta post-elig" if delta else r["assign"]
        lines.append(f"| {r['corpus_subset']} | {r['source']} | {_extras_label(r.get('extras_source'))} | {r['n_over']} | {label} | "
                     f"{st(w) if w else '-'} | {num(w, 'sacer')} | "
                     f"{num(w, 'delta_sa')} | {num(w, 'cer')} | {w.get('identified') or '-'} | {w.get('false_accepts', '-')} | "
                     f"{w.get('unknown_kept', '-')} | {_f(w.get('mean_raw_accepted'), 3)}/{_f(w.get('mean_raw_rejected'), 3)} | "
                     f"{st(c) if c else '-'} | {num(c, 'sacer')} | {num(c, 'delta_sa')} | {c.get('identified') or '-'} | "
                     f"{c.get('false_accepts', '-')} | {c.get('unknown_kept', '-')} | {c.get('excluded', '-')} |")
    return "\n".join(lines)


def write_status(path: Path, records: list[dict[str, Any]], grid_path: Path, experiments_root: Path, data_root: Path,
                 started: str, args: argparse.Namespace) -> dict[str, Any]:
    public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]
    counts = Counter(r["status"] for r in public)
    counts_by_assign = {a: dict(Counter(r["status"] for r in public if r.get("assign", PRIMARY_ASSIGN) == a))
                        for a in sorted({r.get("assign", PRIMARY_ASSIGN) for r in public})}
    table = summary_rows(public)
    status = {"created": _dt.datetime.now().isoformat(timespec="seconds"), "started": started, "grid": str(grid_path),
              "experiments_root": str(experiments_root), "data_root": str(data_root),
              "args": {k: v for k, v in vars(args).items()}, "counts": dict(counts), "counts_by_assign": counts_by_assign,
              "n_cells": len(public), "cells": public, "summary_table": table,
              "delta_definition": "delta rows: post-filter minus eligible-first (saCER, dSA, CER in points; identified / FA / unknown as post vs elig)"}
    ex.write_json(path, status)
    md = (f"# D3 registration grid status ({status['created']})\n\ncounts: {dict(counts)}\n\ncounts by assign rule: {counts_by_assign}\n\n"
          + summary_markdown(table) + "\n\n"
          "status legend: done = scores.json present; waiting = D1 no-regist folder missing/incomplete; blocked = roster > 50 "
          "(fork max_voiceprints) or missing voiceprints; failed = see the folder's log.txt. assign: post-filter = primary rule "
          "(FORMATS section 5), eligible-first = C1d ablation twin (folder suffix -eligfirst); 'delta post-elig' rows = post-filter "
          "minus eligible-first (saCER / dSA / CER points, counts as post vs elig). extras = where the Over-Regist extras come from: "
          "same-corpus (AISHELL-4 flagged '(artefact)': per-meeting ids, extras can be the same person) or alimeeting_test_farfield "
          "(global ids, manifest aishell4_test_farfield_xcorpus). Numbers: pooled words view, saCER/dSA/CER in %, "
          "ident = correctly identified / truth speakers, FA = false accepts, unk = SPEAKER_XX kept, excl = clips dropped by the B4 "
          "far-field rule. No timing claims (shared GPU; reuse is CPU-only).\n")
    default_names = {p[2] for p in CLIP_PROTOCOLS.values()}  # _grid_d3_status.json, _grid_d3_clips2_status.json
    (path.parent / (path.stem + ".md" if path.name in default_names else path.stem + "_summary.md")).write_text(md, encoding="utf-8")
    return status


# ----------------------------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="run_grid_d3.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grid", default=str(DEFAULT_GRID))
    ap.add_argument("--data-root", default=None, help="default pyannote_work/data")
    ap.add_argument("--experiments-root", default=None, help="default pyannote_work/experiments (smoke: outputs/smoke_d3)")
    ap.add_argument("--status-out", default=None, help=f"default <experiments-root>/{STATUS_NAME} "
                                                       f"(clips version 2: {CLIP_PROTOCOLS[2][2]})")
    ap.add_argument("--clips-version", type=int, choices=sorted(CLIP_PROTOCOLS), default=None,
                    help="clip protocol of the clip cells: 1 = fixed 40-50 s clips (default), 2 = utterance-aligned clips "
                         "(data/_p10/clips_v2, folders _clips2); default: the grid's clips_version, else 1")
    ap.add_argument("--only", nargs="*", default=None,
                    help="cell ids; ``<tag>_<source>:n<N>`` selects whole + clips and both assign rules, ``...:eligfirst`` / ``...:clips`` narrow")
    ap.add_argument("--no-clips", action="store_true")
    ap.add_argument("--plan", action="store_true", help="resolve statuses, run nothing")
    ap.add_argument("--max-cells", type=int, default=None, help="run at most N ready cells this pass")
    ap.add_argument("--source-override", default=None, help="use this no-regist folder (or its sdr/) as the source of every cell (smoke)")
    ap.add_argument("--uris-from-source", action="store_true", help="run the source's uris that have a registration row (smoke)")
    ap.add_argument("--refs", default=None, help="reference folder override (whole-meeting smoke)")
    ap.add_argument("--python-pinned", default=None)
    return ap


def main(argv: Optional[list[str]] = None, run: RunFn = run_logged) -> int:
    args = build_parser().parse_args(argv)
    grid_path = Path(args.grid)
    grid = load_grid(grid_path)
    work = find_work_dir()
    data_root = Path(args.data_root).resolve() if args.data_root else (work / "data" if work else None)
    if data_root is None or not data_root.is_dir():
        print(f"[grid_d3] ERROR: data root not found ({data_root}); pass --data-root", file=sys.stderr)
        return 2
    experiments_root = Path(args.experiments_root).resolve() if args.experiments_root else (work / "experiments" if work else None)
    if experiments_root is None:
        print("[grid_d3] ERROR: experiments root unknown; pass --experiments-root", file=sys.stderr)
        return 2
    clips_version = int(args.clips_version or grid.get("clips_version") or 1)
    status_out = (Path(args.status_out).resolve() if args.status_out
                  else experiments_root / CLIP_PROTOCOLS[clips_version][2])
    py = Path(args.python_pinned) if args.python_pinned else default_pythons()["pinned"]
    source_override = Path(args.source_override).resolve() if args.source_override else None
    refs_override = Path(args.refs).resolve() if args.refs else None
    cells = select_cells(build_cells(grid, include_clips=not args.no_clips, clips_version=clips_version), args.only)
    started = _dt.datetime.now().isoformat(timespec="seconds")
    print(f"[grid_d3] {len(cells)} cells, experiments root {experiments_root}, status -> {status_out}", flush=True)
    records: list[dict[str, Any]] = []
    n_run = 0
    try:
        for cell in cells:
            rec = plan_cell(cell, data_root, experiments_root, grid, source_override, args.uris_from_source, refs_override)
            if rec["status"] == "ready" and not args.plan and (args.max_cells is None or n_run < args.max_cells):
                print(f"[grid_d3] RUN {cell.id} ({rec['detail']}, {rec.get('n_files')} files, assign {cell.assign})", flush=True)
                rec = run_cell(cell, rec, data_root, experiments_root, grid, py, run)
                n_run += 1
            else:
                for k in ("_paths", "_rows_by_uri", "_uris", "_sdr_dir"):
                    rec.pop(k, None)
            records.append(rec)
            print(f"[grid_d3] {cell.id}: {rec['status']} - {rec['detail']}", flush=True)
            write_status(status_out, records, grid_path, experiments_root, data_root, started, args)
    except KeyboardInterrupt:
        print("[grid_d3] interrupted; status written for the cells processed so far", file=sys.stderr)
        write_status(status_out, records, grid_path, experiments_root, data_root, started, args)
        return 130
    status = write_status(status_out, records, grid_path, experiments_root, data_root, started, args)
    print(summary_markdown(status["summary_table"]))
    print(f"[grid_d3] counts {status['counts']} by assign {status['counts_by_assign']} -> {status_out}", flush=True)
    return 1 if status["counts"].get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
