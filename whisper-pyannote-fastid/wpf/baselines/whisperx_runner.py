"""whisperX 3.8.6 baselines for the P10 benchmark (tasks C3 / C4).

Two systems (docs/FORMATS.md §6):

* ``whisperx-pyannote31``  - whisperX + ``pyannote/speaker-diarization-3.1`` (production replica)
* ``whisperx-community1``  - whisperX + community-1 stock (fork with all flags off == 4.0.7)

Replicates ``backup/current_methods/whisperX_transcribe_audio_chinese.py`` (the production
script) for everything that decides the transcript and the diarization:

* ``whisperx.load_model("large-v3", device, compute_type="float16")`` (no language at load,
  exactly as production) and ``transcribe(audio, batch_size=16, language="zh",
  task="transcribe")`` with whisperX's default ASR/VAD options;
* production's language-aware zh+en wav2vec2 alignment (``language_aware_align``: script-based
  grouping, sanitising, retry without tokens, pseudo-alignment fallback) - see
  :func:`language_aware_align` and ``meta["alignment"]`` for the two (numerically neutral)
  differences;
* ``whisperx.diarize.DiarizationPipeline(model_name=...)`` on the same in-memory waveform.

Attribution follows FORMATS.md §6 (``whisperx.diarize.assign_word_speakers``), NOT production's
custom word->speaker mapping; that and the other deviations are listed in
``meta["production_deviations"]``.

Everything is loaded once in :class:`WhisperXBaseline` (whisper, both alignment models, the
diarization pipeline); :meth:`WhisperXBaseline.run` returns the ``<uri>.sdr.json`` dict of
FORMATS.md §2 and (with ``out_dir``) writes ``<uri>.sdr.json`` + ``<uri>.rttm``.

Environment: call :func:`prepare_environment` (done automatically by the constructor) BEFORE
anything imports ``pyannote.audio`` / ``whisperx``; it registers the FFmpeg DLL directory
(``PYANNOTE_FFMPEG_DLL_DIR``), and sets ``PYANNOTE_METRICS_ENABLED=false`` and
``HF_HUB_OFFLINE=1`` (setdefault). Models must be in the local caches
(``scripts/fetch_whisperx_baseline_models.py``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable, Optional

logger = logging.getLogger("wpf.baselines.whisperx")

# ----------------------------------------------------------------------------------------
# constants
# ----------------------------------------------------------------------------------------

SYSTEM_IDS = {"pyannote31": "whisperx-pyannote31", "community1": "whisperx-community1"}
MODE = "no-regist"
SAMPLE_RATE = 16000

WHISPER_ARCH = "large-v3"
WHISPER_REPO = "Systran/faster-whisper-large-v3"
DEFAULT_COMPUTE_TYPE = "float16"
PYANNOTE31_ID = "pyannote/speaker-diarization-3.1"
ALIGN_LANGUAGES = ("zh", "en")  # production aligns exactly these two groups
ALIGN_MODEL_IDS = {  # whisperX 3.8.6 defaults (alignment.DEFAULT_ALIGN_MODELS_*)
    "zh": "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn",
    "en": "torchaudio:WAV2VEC2_ASR_BASE_960H",
}
UNKNOWN_SPEAKER = "UNKNOWN"

REPO_ROOT = Path(__file__).resolve().parents[2]  # release/whisper-pyannote-fastid
WORKSPACE_ROOT = REPO_ROOT.parents[1]  # Sound_Process (development layout)
DEFAULT_FFMPEG_DLL_DIR = WORKSPACE_ROOT / "pyannote_work" / "ffmpeg71" / "bin"
DEFAULT_COMMUNITY1_CONFIG = (
    WORKSPACE_ROOT / "pyannote_work" / "models" / "speaker-diarization-community-1" / "config.yaml"
)

ALIGNMENT_METHOD = (
    "production language_aware_align replica: each whisperX ASR segment goes to the zh or en "
    "group by seg['language'] if present (whisperX 3.8.6 segments carry none) else by script "
    "majority (#CJK >= #Latin -> zh); each group is sanitised (empty / punctuation-only "
    "segments dropped, 'tokens' cast to int) and aligned with whisperx.align("
    "return_char_alignments=False, interpolate_method='nearest') using the whisperX default "
    "wav2vec2 model of that language; on an exception the group is retried once without "
    "'tokens', then pseudo-aligned (segment span split uniformly over CJK chars / Latin words) "
    "exactly as production; groups are concatenated and sorted by (start, end)."
)
ALIGNMENT_DIFFERENCES = [
    "alignment models are loaded once at construction (production reloads them per group and "
    "per file); weights and outputs are identical",
    "production's get_trellis/get_wildcard_emission LongTensor monkey-patch is not applied: in "
    "whisperX 3.8.6 get_trellis indexes the emission with a python list of ints, which selects "
    "the same values as a LongTensor, and get_wildcard_emission no longer exists",
]
TIMING_NOTES = (
    "wall times (time.perf_counter) with torch.cuda.synchronize() at every stage boundary. "
    "asr_s = whisperX transcribe (bundled pyannote VAD + batched faster-whisper decode); "
    "diar_s = DiarizationPipeline call (pyannote pipeline + DataFrame); assign_s = wav2vec2 "
    "alignment (align_s) + assign_word_speakers + output building (assign_only_s), see "
    "timing_breakdown; ident_s = 0 (no identification). total_s = whole run() incl. audio "
    "decode (whisperx.load_audio, ffmpeg CLI: decode_s), excl. model loading and file writing. "
    "load_s = one-time model loading, reported on the instance's first file only (warm=false), "
    "0 afterwards (warm=true). peak_vram_mb = torch.cuda.max_memory_allocated (reset at the "
    "start of run()): PyTorch allocator only (VAD, wav2vec2, pyannote); CTranslate2 whisper "
    "memory is NOT included."
)
ATTRIBUTION = (
    "whisperx.diarize.assign_word_speakers(diarize_df, aligned_result) with fill_nearest=False "
    "(whisperX default): segment/word speaker = the diarization label with the largest summed "
    "intersection; segments/words without any overlap get speaker 'UNKNOWN'."
)
PRODUCTION_DEVIATIONS = [
    "attribution uses whisperX assign_word_speakers (FORMATS.md §6) instead of production's "
    "map_words_to_speakers + merge_consecutive_speaker_segments(gap<=2 s) + "
    "build_transcript_entries (overlap-fraction thresholds, nearest-segment fill, '(...)' "
    "overlap marks, same-speaker line merging)",
    "min_speakers/max_speakers: production passes 1/5; this runner passes the constructor values "
    "(default None = unconstrained, see meta.config)",
    "no target-snippet prepend / 'Me' relabel, no denoise (production default DENOISE_METHOD=none)",
    "whisperX 3.8.6 on pyannote.audio 4.0.7 (production ran an older whisperX on pyannote.audio "
    "3.3.x); DiarizationPipeline gets no token (models come from the local HF cache, "
    "HF_HUB_OFFLINE=1)",
    "alignment models loaded once; dtype monkey-patch omitted (both numerically neutral, see "
    "meta.alignment.differences_from_production)",
]

# Production regexes (copied verbatim from whisperX_transcribe_audio_chinese.py; _PUNCT_ONLY is
# the *effective* pattern of the production source line after implicit string concatenation).
CJK_RE = re.compile(r"[㐀-䶿一-鿿豈-﫿]")
LATIN_RE = re.compile(r"[A-Za-z]")
_PUNCT_ONLY = re.compile("^[\\s\\.,;:!?…—\\-–（）()【】\\[\\]{}\"'·、，。？！—…·]+$")

# ----------------------------------------------------------------------------------------
# environment
# ----------------------------------------------------------------------------------------

_DLL_HANDLE: Any = None


def prepare_environment(ffmpeg_dll_dir: str | os.PathLike | None = None) -> dict[str, Any]:
    """Process hygiene; must run before ``pyannote.audio`` / ``whisperx`` are imported. Idempotent.

    DLL dir resolution: argument > ``PYANNOTE_FFMPEG_DLL_DIR`` > workspace default
    (``pyannote_work/ffmpeg71/bin``). Returns the effective settings (for meta).
    """
    global _DLL_HANDLE
    os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    candidates = [ffmpeg_dll_dir, os.environ.get("PYANNOTE_FFMPEG_DLL_DIR"), DEFAULT_FFMPEG_DLL_DIR]
    dll_dir = next((Path(c) for c in candidates if c and Path(c).is_dir()), None)
    if _DLL_HANDLE is None and dll_dir is not None:
        if "pyannote.audio" in sys.modules:
            warnings.warn(
                "prepare_environment() called after pyannote.audio was imported; torchcodec may "
                "not find the FFmpeg DLLs (in-memory waveforms are used, so this is harmless)",
                RuntimeWarning,
            )
        if hasattr(os, "add_dll_directory"):
            _DLL_HANDLE = os.add_dll_directory(str(dll_dir))
        else:
            _DLL_HANDLE = True
        os.environ["PYANNOTE_FFMPEG_DLL_DIR"] = str(dll_dir)
        os.environ["PATH"] = str(dll_dir) + os.pathsep + os.environ.get("PATH", "")
    return {
        "ffmpeg_dll_dir": str(dll_dir) if dll_dir else None,
        "ffmpeg_cli": shutil.which("ffmpeg"),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "PYANNOTE_METRICS_ENABLED": os.environ.get("PYANNOTE_METRICS_ENABLED"),
    }


# ----------------------------------------------------------------------------------------
# production alignment helpers (verbatim logic from the production script)
# ----------------------------------------------------------------------------------------


def predominant_lang_by_script(text: str) -> str:
    """Production ``_predominant_lang_by_script``: 'zh' if #CJK >= #Latin else 'en'."""
    if not text:
        return "zh"
    zh = len(CJK_RE.findall(text))
    en = len(LATIN_RE.findall(text))
    return "zh" if zh >= en else "en"


def split_by_language(segments: Iterable[dict]) -> tuple[list[dict], list[dict]]:
    """Production grouping of ASR segments into (zh_segments, en_segments)."""
    zh_segments: list[dict] = []
    en_segments: list[dict] = []
    for seg in segments:
        seg_lang = seg.get("language")
        if seg_lang in ("zh", "zh-CN", "zh-Hans", "zh-Hant"):
            zh_segments.append(seg)
        elif seg_lang in ("en", "en-US", "en-GB"):
            en_segments.append(seg)
        else:
            (zh_segments if predominant_lang_by_script(seg.get("text", "")) == "zh" else en_segments).append(seg)
    return zh_segments, en_segments


def sanitize_segments_for_align(segments: Iterable[dict]) -> list[dict]:
    """Production ``_sanitize_segments_for_align``."""
    cleaned = []
    for s in segments:
        seg = dict(s)
        txt = (seg.get("text") or "").strip()
        if not txt or _PUNCT_ONLY.fullmatch(txt):
            continue
        toks = seg.get("tokens", None)
        if toks is not None:
            try:
                seg["tokens"] = [int(t) for t in toks]
            except Exception:
                seg.pop("tokens", None)
        cleaned.append(seg)
    return cleaned


def pseudo_align_one_segment(seg: dict) -> dict:
    """Production ``_pseudo_align_one_segment`` (uniform split of the segment span)."""
    start, end = float(seg["start"]), float(seg["end"])
    dur = max(1e-6, end - start)
    text = (seg.get("text") or "").strip()
    has_more_zh = len(CJK_RE.findall(text)) >= len(LATIN_RE.findall(text))
    if has_more_zh:
        units = [ch for ch in text if CJK_RE.match(ch)]
        if not units:
            units = re.findall(r"[A-Za-z']+|[0-9]+|[^\s]", text)
    else:
        units = re.findall(r"[A-Za-z']+|[0-9]+|[^\s]", text)
    n = max(1, len(units))
    words = []
    for i, token in enumerate(units):
        words.append({"word": token, "start": start + i / n * dur, "end": start + (i + 1) / n * dur})
    out = dict(seg)
    out["words"] = words
    return out


def safe_align_group(
    align_fn, lang_code: str, segments: list[dict], model, metadata, audio, device: str
) -> tuple[list[dict], dict]:
    """Production ``_safe_align_group`` with a preloaded model; returns (segments, info)."""
    n_in = len(segments)
    segments = sanitize_segments_for_align(segments)
    info: dict[str, Any] = {"n_in": n_in, "n_sanitized_out": n_in - len(segments), "status": "ok"}
    if not segments:
        info["status"] = "empty"
        return [], info
    try:
        out = align_fn(segments, model, metadata, audio, device, return_char_alignments=False)
        return out["segments"], info
    except Exception as e:  # noqa: BLE001 - production behaviour
        logger.warning("Align retry for '%s' (%s: %s). Forcing retokenization...", lang_code, type(e).__name__, e)
        info["first_error"] = f"{type(e).__name__}: {e}"
        for s in segments:
            s.pop("tokens", None)
        try:
            out = align_fn(segments, model, metadata, audio, device, return_char_alignments=False)
            info["status"] = "retry"
            return out["segments"], info
        except Exception as e2:  # noqa: BLE001
            logger.warning("Align failed for '%s' again (%s: %s). Pseudo-alignment.", lang_code, type(e2).__name__, e2)
            info["status"] = "pseudo"
            info["second_error"] = f"{type(e2).__name__}: {e2}"
            return [pseudo_align_one_segment(s) for s in segments], info


def language_aware_align(
    align_fn, align_models: dict, segments: list[dict], audio, device: str
) -> tuple[dict, dict]:
    """Production ``language_aware_align`` (zh + en groups) with preloaded models.

    ``align_models`` maps 'zh'/'en' to ``(model, metadata)`` from ``whisperx.load_align_model``.
    Returns ``({"segments": [...]}, info)``.
    """
    zh_segments, en_segments = split_by_language(segments)
    aligned_all: list[dict] = []
    info: dict[str, Any] = {"n_zh_segments": len(zh_segments), "n_en_segments": len(en_segments)}
    for lang, group in (("zh", zh_segments), ("en", en_segments)):
        if not group:
            continue
        model, metadata = align_models[lang]
        out, ginfo = safe_align_group(align_fn, lang, group, model, metadata, audio, device)
        info[lang] = ginfo
        aligned_all.extend(out)
    aligned_all.sort(key=lambda s: (s["start"], s["end"]))
    return {"segments": aligned_all}, info


# ----------------------------------------------------------------------------------------
# output building (pure; unit-tested on CPU)
# ----------------------------------------------------------------------------------------


def _finite(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _speaker(x: Any) -> str:
    return str(x) if isinstance(x, str) and x else UNKNOWN_SPEAKER


def build_segments_and_words(attributed_segments: list[dict], with_words: bool) -> tuple[list, list, dict]:
    """Convert whisperX speaker-attributed segments into FORMATS.md §2 ``segments`` / ``words``.

    Segment text is kept raw. A segment with a non-finite time falls back to the extent of its
    timed words; if none exist it is dropped (counted). Words without finite start/end are
    dropped (counted). Both lists are sorted by (start, end).
    """
    segments, words = [], []
    stats = {"segments_dropped_no_time": 0, "segments_time_from_words": 0, "words_dropped_no_time": 0,
             "segments_unknown_speaker": 0, "words_unknown_speaker": 0}
    for seg in attributed_segments:
        seg_words = []
        for w in seg.get("words") or []:
            ws, we = _finite(w.get("start")), _finite(w.get("end"))
            if ws is None or we is None:
                stats["words_dropped_no_time"] += 1
                continue
            spk = _speaker(w.get("speaker"))
            stats["words_unknown_speaker"] += spk == UNKNOWN_SPEAKER
            seg_words.append({"start": ws, "end": max(ws, we), "word": str(w.get("word", "")), "speaker": spk})
        start, end = _finite(seg.get("start")), _finite(seg.get("end"))
        if start is None or end is None:
            if not seg_words:
                stats["segments_dropped_no_time"] += 1
                continue
            start = min(w["start"] for w in seg_words) if start is None else start
            end = max(w["end"] for w in seg_words) if end is None else end
            stats["segments_time_from_words"] += 1
        spk = _speaker(seg.get("speaker"))
        stats["segments_unknown_speaker"] += spk == UNKNOWN_SPEAKER
        segments.append({"start": start, "end": max(start, end), "speaker": spk, "text": str(seg.get("text", ""))})
        if with_words:
            words.extend(seg_words)
    segments.sort(key=lambda s: (s["start"], s["end"]))
    words.sort(key=lambda w: (w["start"], w["end"]))
    return segments, words, stats


def annotation_from_diarize_df(diarize_df, uri: str):
    """Rebuild the pyannote ``speaker_diarization`` Annotation from whisperX's DataFrame.

    whisperX builds the DataFrame from ``output.speaker_diarization.itertracks(yield_label=True)``
    (columns segment/label/speaker), so this is lossless.
    """
    from pyannote.core import Annotation

    ann = Annotation(uri=uri)
    if diarize_df is not None and len(diarize_df):
        for seg, track, spk in zip(diarize_df["segment"], diarize_df["label"], diarize_df["speaker"]):
            ann[seg, track] = spk
    return ann


def rttm_text(annotation) -> str:
    """Standard RTTM (``Annotation.write_rttm``: SPEAKER <uri> 1 <start> <dur> <NA> <NA> <spk> <NA> <NA>)."""
    import io

    buf = io.StringIO()
    annotation.write_rttm(buf)
    return buf.getvalue()


def write_outputs(result: dict, rttm: str, out_dir: str | os.PathLike) -> tuple[Path, Path]:
    """Write ``<uri>.sdr.json`` and ``<uri>.rttm`` (UTF-8, LF, strict JSON without NaN)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rttm_path = out_dir / result["diarization_rttm"]
    with open(rttm_path, "w", encoding="utf-8", newline="\n") as fp:
        fp.write(rttm)
    sdr_path = out_dir / f"{result['uri']}.sdr.json"
    with open(sdr_path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(result, fp, ensure_ascii=False, indent=1, allow_nan=False)
        fp.write("\n")
    return sdr_path, rttm_path


# ----------------------------------------------------------------------------------------
# provenance helpers
# ----------------------------------------------------------------------------------------


def _pkg_version(name: str) -> Optional[str]:
    try:
        from importlib.metadata import version

        return version(name)
    except Exception:  # noqa: BLE001
        return None


def _hf_revision(repo_id: str, filename: str) -> Optional[str]:
    """Snapshot revision of a cached HF file (None if not cached)."""
    try:
        from huggingface_hub import try_to_load_from_cache

        p = try_to_load_from_cache(repo_id=repo_id, filename=filename)
        if isinstance(p, str):
            parts = Path(p).parts
            if "snapshots" in parts:
                return parts[parts.index("snapshots") + 1]
    except Exception:  # noqa: BLE001
        pass
    return None


def _git_state(path: Path) -> dict[str, Any]:
    try:
        head = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10, check=True).stdout.strip()
        return {"commit": head, "dirty": bool(dirty)}
    except Exception:  # noqa: BLE001
        return {"commit": None, "dirty": None}


def _sha256_file(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


# ----------------------------------------------------------------------------------------
# the baseline
# ----------------------------------------------------------------------------------------


class WhisperXBaseline:
    """whisperX 3.8.6 speaker-attributed transcription baseline (loads all models once).

    Parameters
    ----------
    diarization : "pyannote31" | "community1"
        ``pyannote/speaker-diarization-3.1`` (HF cache) or the local community-1 config
        (``diarization_model`` / ``WPF_COMMUNITY1_CONFIG`` / workspace default).
    device : str
        "cuda" (production) or "cpu".
    batch_size : int
        whisperX transcribe batch size (production 16).
    language : str
        Whisper decoding language (production "zh"); alignment groups are always zh + en.
    align : bool
        Run production's language-aware wav2vec2 alignment (``words`` empty when False).
    compute_type : str
        CTranslate2 compute type (production "float16").
    min_speakers, max_speakers : int, optional
        Passed to the diarization pipeline (production uses 1 / 5; default None = unconstrained).
    diarization_model : str, optional
        Override of the pipeline id / local config.yaml path.
    ffmpeg_dll_dir : str, optional
        FFmpeg shared-library directory for torchcodec (see :func:`prepare_environment`).
    """

    def __init__(
        self,
        diarization: str,
        device: str = "cuda",
        batch_size: int = 16,
        language: str = "zh",
        align: bool = True,
        compute_type: str = DEFAULT_COMPUTE_TYPE,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        diarization_model: Optional[str] = None,
        ffmpeg_dll_dir: Optional[str] = None,
    ) -> None:
        if diarization not in SYSTEM_IDS:
            raise ValueError(f"diarization must be one of {sorted(SYSTEM_IDS)}, got {diarization!r}")
        self.diarization = diarization
        self.system = SYSTEM_IDS[diarization]
        self.device = device
        self.batch_size = int(batch_size)
        self.language = language
        self.align = bool(align)
        self.compute_type = compute_type
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.env_info = prepare_environment(ffmpeg_dll_dir)

        if diarization_model is None:
            if diarization == "pyannote31":
                diarization_model = PYANNOTE31_ID
            else:
                diarization_model = os.environ.get("WPF_COMMUNITY1_CONFIG") or str(DEFAULT_COMMUNITY1_CONFIG)
                if not Path(diarization_model).is_file():
                    raise FileNotFoundError(
                        f"community-1 config.yaml not found: {diarization_model} "
                        "(pass diarization_model= or set WPF_COMMUNITY1_CONFIG)"
                    )
        self.diarization_model = str(diarization_model)

        import torch
        import whisperx
        from whisperx.diarize import DiarizationPipeline, assign_word_speakers

        self._torch = torch
        self._whisperx = whisperx
        self._assign_word_speakers = assign_word_speakers
        self._cuda = str(device).startswith("cuda") and torch.cuda.is_available()

        self._sync()
        t0 = time.perf_counter()
        # production: whisperx.load_model("large-v3", device, compute_type="float16") - no language
        # at load time; the language is given to transcribe() (identical tokenizer at decode).
        self.asr_model = whisperx.load_model(WHISPER_ARCH, device, compute_type=compute_type)
        self._sync()
        t1 = time.perf_counter()
        self.align_models: dict[str, tuple[Any, dict]] = {}
        if self.align:
            for lang in ALIGN_LANGUAGES:
                self.align_models[lang] = whisperx.load_align_model(language_code=lang, device=device)
        self._sync()
        t2 = time.perf_counter()
        self.diar = DiarizationPipeline(model_name=self.diarization_model, token=None, device=device)
        self._sync()
        t3 = time.perf_counter()
        self.load_s = t3 - t0
        self.load_breakdown = {"whisper_s": t1 - t0, "align_models_s": t2 - t1, "diarization_s": t3 - t2}
        self._n_runs = 0
        self.last_diarization = None  # pyannote Annotation of the last run()
        self._static_meta = self._build_static_meta()
        logger.info("%s loaded in %.1f s (%s)", self.system, self.load_s,
                    ", ".join(f"{k}={v:.1f}" for k, v in self.load_breakdown.items()))

    # ------------------------------------------------------------------------------------
    def _sync(self) -> None:
        if getattr(self, "_cuda", False):
            self._torch.cuda.synchronize()

    def config(self) -> dict[str, Any]:
        """Everything that determines the output (hashed into ``meta.config_hash``)."""
        return {
            "system": self.system,
            "whisper": {"arch": WHISPER_ARCH, "repo": WHISPER_REPO, "compute_type": self.compute_type,
                        "batch_size": self.batch_size, "language": self.language, "task": "transcribe",
                        "asr_options": "whisperX 3.8.6 defaults", "vad": "whisperX bundled pyannote VAD, "
                        "onset 0.500 offset 0.363 chunk_size 30"},
            "alignment": {"enabled": self.align, "languages": list(ALIGN_LANGUAGES) if self.align else [],
                          "models": {k: ALIGN_MODEL_IDS[k] for k in ALIGN_LANGUAGES} if self.align else {},
                          "return_char_alignments": False, "interpolate_method": "nearest"},
            "diarization": {"model": self.diarization_model if self.diarization == "pyannote31"
                            else "community-1 local config.yaml",
                            "min_speakers": self.min_speakers, "max_speakers": self.max_speakers},
            "attribution": "assign_word_speakers fill_nearest=False",
        }

    def _build_static_meta(self) -> dict[str, Any]:
        torch = self._torch
        cfg = self.config()
        config_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:16]
        try:
            import pyannote.audio as pa

            pa_file = Path(pa.__file__).resolve()
            fork_repo = pa_file.parents[3]  # <repo>/src/pyannote/audio/__init__.py
            fork = {"path": str(fork_repo), **_git_state(fork_repo)}
        except Exception:  # noqa: BLE001
            fork = {"path": None, "commit": None, "dirty": None}

        if self.diarization == "pyannote31":
            diar_models = {
                "pipeline": f"{PYANNOTE31_ID}@{_hf_revision(PYANNOTE31_ID, 'config.yaml')}",
                "segmentation": f"pyannote/segmentation-3.0@{_hf_revision('pyannote/segmentation-3.0', 'pytorch_model.bin')}",
                "embedding": "pyannote/wespeaker-voxceleb-resnet34-LM@"
                f"{_hf_revision('pyannote/wespeaker-voxceleb-resnet34-LM', 'pytorch_model.bin')}",
            }
            diar_desc = (f"{PYANNOTE31_ID} via whisperx DiarizationPipeline on pyannote.audio "
                         f"{_pkg_version('pyannote.audio')} (fork {fork.get('commit')}, all flags default)")
        else:
            diar_models = {"pipeline": "pyannote/speaker-diarization-community-1 (local copy)",
                           "config_path": self.diarization_model,
                           "config_sha256": _sha256_file(Path(self.diarization_model))}
            diar_desc = (f"community-1 stock via whisperx DiarizationPipeline on pyannote.audio "
                         f"{_pkg_version('pyannote.audio')} (fork {fork.get('commit')}, all flags off == 4.0.7)")

        device_desc = self.device
        if self._cuda:
            device_desc = f"cuda:{torch.cuda.current_device()} {torch.cuda.get_device_name(torch.cuda.current_device())}"
        return {
            "asr": f"whisperX {_pkg_version('whisperx')} faster-whisper {WHISPER_ARCH} {self.compute_type} "
                   f"batched{self.batch_size} language={self.language}",
            "diarization": diar_desc,
            "device": device_desc,
            "config_hash": config_hash,
            "config": cfg,
            "versions": {k: _pkg_version(k) for k in (
                "whisperx", "faster-whisper", "ctranslate2", "pyannote.audio", "pyannote.core",
                "torch", "torchaudio", "transformers", "nltk")} | {"python": sys.version.split()[0]},
            "pyannote_fork": fork,
            "models": {
                "whisper": f"{WHISPER_REPO}@{_hf_revision(WHISPER_REPO, 'model.bin')}",
                "vad": "whisperx/assets/pytorch_model.bin (bundled pyannote segmentation VAD)",
                "align": ({"zh": f"{ALIGN_MODEL_IDS['zh']}@{_hf_revision(ALIGN_MODEL_IDS['zh'], 'config.json')}",
                           "en": ALIGN_MODEL_IDS["en"]} if self.align else {}),
                "diarization": diar_models,
            },
            "batch_size": self.batch_size,
            "compute_type": self.compute_type,
            "language": self.language,
            "attribution": ATTRIBUTION,
            "timing_notes": TIMING_NOTES,
            "production_reference": "backup/current_methods/whisperX_transcribe_audio_chinese.py",
            "production_deviations": PRODUCTION_DEVIATIONS,
            "environment": self.env_info,
            "load_s_once": self.load_s,
            "load_breakdown": self.load_breakdown,
        }

    # ------------------------------------------------------------------------------------
    def run(self, wav_path: str | os.PathLike, uri: str, out_dir: str | os.PathLike | None = None) -> dict:
        """Process one file; returns the FORMATS.md §2 dict (and writes it + the RTTM if ``out_dir``)."""
        torch, whisperx = self._torch, self._whisperx
        warm = self._n_runs > 0
        self._sync()
        if self._cuda:
            torch.cuda.reset_peak_memory_stats()
        t_start = time.perf_counter()

        audio = whisperx.load_audio(str(wav_path))
        audio_s = len(audio) / SAMPLE_RATE
        t_dec = time.perf_counter()

        # 1. ASR (production: transcribe(audio, batch_size=16, language="zh", task="transcribe"))
        asr = self.asr_model.transcribe(audio, batch_size=self.batch_size, language=self.language, task="transcribe")
        self._sync()
        t_asr = time.perf_counter()

        # 2. alignment (production order: ASR -> alignment -> diarization)
        if self.align:
            aligned, align_info = language_aware_align(whisperx.align, self.align_models, asr["segments"],
                                                       audio, self.device)
        else:
            aligned, align_info = {"segments": [dict(s) for s in asr["segments"]]}, {"status": "disabled"}
        self._sync()
        t_align = time.perf_counter()

        # 3. diarization (same in-memory waveform, like production)
        diarize_df = self.diar(audio, min_speakers=self.min_speakers, max_speakers=self.max_speakers)
        self._sync()
        t_diar = time.perf_counter()

        # 4. attribution + output building
        attributed = self._assign_word_speakers(diarize_df, aligned)
        segments, words, build_stats = build_segments_and_words(attributed.get("segments", []), self.align)
        annotation = annotation_from_diarize_df(diarize_df, uri)
        rttm = rttm_text(annotation)
        self._sync()
        t_end = time.perf_counter()

        peak_mb = torch.cuda.max_memory_allocated() / 2**20 if self._cuda else 0.0
        align_s = t_align - t_asr
        assign_only_s = t_end - t_diar
        timing = {
            "load_s": 0.0 if warm else self.load_s,
            "asr_s": t_asr - t_dec,
            "diar_s": t_diar - t_align,
            "assign_s": align_s + assign_only_s,
            "ident_s": 0.0,
            "total_s": t_end - t_start,
            "peak_vram_mb": peak_mb,
            "warm": warm,
        }
        n_speakers = len(annotation.labels())
        meta = dict(self._static_meta)
        meta["alignment"] = {
            "enabled": self.align,
            "method": ALIGNMENT_METHOD if self.align else "disabled (--no-align): whisperX ASR segments, no words",
            "languages": list(ALIGN_LANGUAGES) if self.align else [],
            "models": meta["models"]["align"],
            "differences_from_production": ALIGNMENT_DIFFERENCES if self.align else [],
            "per_file": align_info,
        }
        meta["timing_breakdown"] = {"decode_s": t_dec - t_start, "align_s": align_s, "assign_only_s": assign_only_s}
        meta["stats"] = {"n_asr_segments": len(asr["segments"]), "n_segments": len(segments), "n_words": len(words),
                         "n_diar_turns": int(len(diarize_df)) if diarize_df is not None else 0,
                         "n_diar_speakers": n_speakers, **build_stats}
        result = {
            "uri": uri,
            "system": self.system,
            "mode": MODE,
            "audio_s": audio_s,
            "segments": segments,
            "words": words,
            "diarization_rttm": f"{uri}.rttm",
            "identification": None,
            "timing": timing,
            "meta": meta,
        }
        self._n_runs += 1
        self.last_diarization = annotation
        self.last_rttm = rttm
        if out_dir is not None:
            write_outputs(result, rttm, out_dir)
        return result
