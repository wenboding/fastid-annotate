"""Fetch (once) every model the whisperX baselines need into the local HF / torch caches.

Cache-first: a model already present in the cache is reported as ``cached`` and not touched.
Only the gated pyannote repos need a token (accept their conditions on huggingface.co first).

Token lookup order (the value is never printed, logged or written anywhere):
  1. ``--env-file PATH`` (dotenv-style line ``<VAR>=<token>``, VAR from ``--env-var``,
     default ``PYANNOTE_AUTH_TOKEN``) - same parsing rule as the P10 harness;
  2. environment variables ``<--env-var>``, ``HF_TOKEN``, ``HUGGINGFACE_HUB_TOKEN``,
     ``HUGGING_FACE_TOKEN``.

``HF_HUB_OFFLINE`` is removed from *this process's* environment only; the runners keep
``HF_HUB_OFFLINE=1``.

Usage::

    python scripts/fetch_whisperx_baseline_models.py --env-file /path/to/.env
    python scripts/fetch_whisperx_baseline_models.py --check      # report cache state only
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.pop("HF_HUB_OFFLINE", None)
os.environ.setdefault("PYANNOTE_METRICS_ENABLED", "false")

#: (repo_id, filename) pairs loaded by pyannote.audio for pyannote/speaker-diarization-3.1
PYANNOTE31_FILES = [
    ("pyannote/speaker-diarization-3.1", "config.yaml"),
    ("pyannote/segmentation-3.0", "pytorch_model.bin"),
    ("pyannote/wespeaker-voxceleb-resnet34-LM", "pytorch_model.bin"),
]
WHISPER_REPO = "Systran/faster-whisper-large-v3"
ALIGN_ZH_REPO = "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn"  # whisperX default for zh
ALIGN_EN_BUNDLE = "WAV2VEC2_ASR_BASE_960H"  # whisperX default for en (torchaudio bundle)


def read_token(env_file: str | None, env_var: str) -> str | None:
    pattern = re.compile(r"^\s*(?:export\s+)?" + re.escape(env_var) + r"\s*=\s*['\"]?([^'\"\s#]+)")
    if env_file and Path(env_file).is_file():
        with open(env_file, "r", encoding="utf-8") as fp:
            for line in fp:
                m = pattern.match(line)
                if m:
                    return m.group(1)
    for name in (env_var, "HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "HUGGING_FACE_TOKEN"):
        if os.environ.get(name):
            return os.environ[name]
    return None


def _cached(repo_id: str, filename: str) -> bool:
    from huggingface_hub import try_to_load_from_cache

    hit = try_to_load_from_cache(repo_id=repo_id, filename=filename)
    return isinstance(hit, str) and os.path.isfile(hit)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-file", default=None, help="dotenv file holding the HF token")
    ap.add_argument("--env-var", default="PYANNOTE_AUTH_TOKEN", help="variable name inside --env-file")
    ap.add_argument("--check", action="store_true", help="only report the cache state")
    args = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download

    status: list[tuple[str, str]] = []
    token = None if args.check else read_token(args.env_file, args.env_var)

    # 1. gated pyannote 3.1 pipeline + its two models
    for repo_id, filename in PYANNOTE31_FILES:
        if _cached(repo_id, filename):
            status.append((f"{repo_id}/{filename}", "cached"))
        elif args.check:
            status.append((f"{repo_id}/{filename}", "MISSING"))
        else:
            if token is None:
                status.append((f"{repo_id}/{filename}", "MISSING (no token found)"))
                continue
            hf_hub_download(repo_id=repo_id, filename=filename, token=token)
            status.append((f"{repo_id}/{filename}", "downloaded"))

    # 2. faster-whisper large-v3 (CTranslate2)
    if _cached(WHISPER_REPO, "model.bin"):
        status.append((WHISPER_REPO, "cached"))
    elif args.check:
        status.append((WHISPER_REPO, "MISSING"))
    else:
        from faster_whisper.utils import download_model

        download_model("large-v3")
        status.append((WHISPER_REPO, "downloaded"))

    # 3. zh alignment model (HF transformers)
    if _cached(ALIGN_ZH_REPO, "vocab.json") and (
        _cached(ALIGN_ZH_REPO, "pytorch_model.bin") or _cached(ALIGN_ZH_REPO, "model.safetensors")
    ):
        status.append((ALIGN_ZH_REPO, "cached"))
    elif args.check:
        status.append((ALIGN_ZH_REPO, "MISSING"))
    else:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        Wav2Vec2Processor.from_pretrained(ALIGN_ZH_REPO)
        Wav2Vec2ForCTC.from_pretrained(ALIGN_ZH_REPO)
        status.append((ALIGN_ZH_REPO, "downloaded"))

    # 4. en alignment model (torchaudio bundle -> torch hub checkpoints)
    import torch
    import torchaudio

    bundle = getattr(torchaudio.pipelines, ALIGN_EN_BUNDLE)
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / Path(bundle._path).name
    if ckpt.is_file():
        status.append((f"torchaudio {ALIGN_EN_BUNDLE}", "cached"))
    elif args.check:
        status.append((f"torchaudio {ALIGN_EN_BUNDLE}", "MISSING"))
    else:
        bundle.get_model()
        status.append((f"torchaudio {ALIGN_EN_BUNDLE}", "downloaded"))

    # 5. nltk punkt_tab (whisperX sentence splitter)
    import nltk

    try:
        nltk.data.find("tokenizers/punkt_tab")
        status.append(("nltk punkt_tab", "cached"))
    except LookupError:
        if args.check:
            status.append(("nltk punkt_tab", "MISSING"))
        else:
            nltk.download("punkt_tab", quiet=True)
            status.append(("nltk punkt_tab", "downloaded"))

    for name, state in status:
        print(f"{state:>26}  {name}")
    return 0 if all(not s.startswith("MISSING") for _, s in status) else 1


if __name__ == "__main__":
    sys.exit(main())
