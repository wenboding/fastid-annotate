#!/usr/bin/env bash
# Reproducible install of venv_baselines: DiariZen-large (pyannote.audio 3.1.1 vendored by DiariZen)
# + FunASR Paraformer-large. Separate from the pinned harness venv (pyannote.audio 4.x) on purpose.
#
# Target: Windows 11 + Git Bash, RTX 5090 (sm_120 -> needs torch cu128), base Python 3.11.2
# (the same interpreter as pyannote_work/venv, see its pyvenv.cfg `home`).
#
# Usage:  bash scripts/setup_venv_baselines.sh [all|venv|torch|diarizen|funasr|models|freeze]...
#         (steps run in the order given; `all` = venv torch diarizen funasr models freeze)
# No tokens are needed: every model used here is public and ungated.
#
# Deviations from the DiariZen README (documented in docs/AGENT_REPORTS.md):
#   * torch/torchaudio 2.8.0+cu128 instead of the README/constraints.txt 2.1.1+cu121: 2.1.1 has no sm_120
#     kernels and cannot run on the RTX 5090. The pin exists only in constraints.txt/README; the package
#     metadata of the vendored pyannote.audio 3.1.1 requires just torch>=2.0.0, torchaudio>=2.1.1.
#     We keep constraints.txt's numpy==1.26.4.
#   * Python 3.11 venv instead of conda python 3.10; torchvision not installed (unused at inference).
#   * requirements.txt minus training/dev-only tools (jupyterlab, pesq [no Windows wheel], pre-commit,
#     onnxruntime-gpu); pyannote-audio installed without the `[dev,testing]` extras (its setup.py
#     defines no extras). dscore submodule not initialised (the harness has its own scorer).
set -euo pipefail

# ROOT = the folder holding release/ (research layout Sound_Process/); derived from this script's location.
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
# Base interpreter for `venv` (validated: CPython 3.11.2, Windows). Override with PY_BASE=/path/to/python3.11.
PY_BASE="${PY_BASE:-python}"
VENV="${VENV:-$ROOT/venv_baselines}"
RELEASE="${RELEASE:-$ROOT/release/whisper-pyannote-fastid}"
PY="$VENV/Scripts/python.exe"

PIP_VERSION=26.2.1                                            # same as pyannote_work/venv
TORCH_INDEX=https://download.pytorch.org/whl/cu128
DIARIZEN_REPO=https://github.com/BUTSpeechFIT/DiariZen.git
DIARIZEN_COMMIT=844f5555b0a98acd0931511fc641a8c5b8ba92c7      # main @ 2026-08-04
# Benchmark checkpoint (decision D9, 2026-09-30): v2. The legacy s80-md stays cached and selectable
# (`diarizen_runner.py --model s80-md`). Both are CC BY-NC 4.0 weights (plda/*.npz CC BY 4.0), 278 MB each.
DIARIZEN_V2_HF_ID=BUT-FIT/diarizen-wavlm-large-s80-md-v2
DIARIZEN_V2_HF_REV=027b3e221b9d81dce2be794084f1dbd3ba2da403     # main @ 2026-08-31; pytorch_model.bin sha256 689a10f0...
DIARIZEN_HF_ID=BUT-FIT/diarizen-wavlm-large-s80-md
DIARIZEN_HF_REV=6285693ddd5b38e8229acb93f864f3d04a82bee1        # legacy; pytorch_model.bin sha256 0252b5d9...
WESPEAKER_HF_ID=pyannote/wespeaker-voxceleb-resnet34-LM       # DiariZen's embedding model
WESPEAKER_HF_REV=837717ddb9ff5507820346191109dc79c958d614
PARAFORMER_MS_ID=iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch
FUNASR_VERSION=1.4.16
MODELSCOPE_VERSION=1.40.1

export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
CONSTRAINTS="$VENV/constraints_baselines.txt"

check_disk() {  # stop if < 20 GB free on C:
    local free; free=$(df -BG --output=avail /c | tail -1 | tr -dc '0-9')
    echo "[disk] C: free = ${free} GB"
    if [ "$free" -lt 20 ]; then echo "STOP: less than 20 GB free on C:" >&2; exit 3; fi
}

step_venv() {
    check_disk
    "$PY_BASE" -m venv "$VENV"
    "$PY" -m pip install --upgrade "pip==$PIP_VERSION"
    # torch cu128 builds carry the +cu128 local label; the constraints keep every later install from
    # swapping torch for a PyPI (CPU) build or moving numpy off DiariZen's pin.
    printf '%s\n' "torch==2.8.0+cu128" "torchaudio==2.8.0+cu128" "numpy==1.26.4" > "$CONSTRAINTS"
}

step_torch() {
    check_disk
    "$PY" -m pip install "torch==2.8.0+cu128" "torchaudio==2.8.0+cu128" --index-url "$TORCH_INDEX"
    "$PY" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)"
}

step_diarizen() {
    check_disk
    local src="$VENV/src/DiariZen"
    if [ ! -d "$src/.git" ]; then
        mkdir -p "$VENV/src"
        GIT_LFS_SKIP_SMUDGE=1 git clone "$DIARIZEN_REPO" "$src"
    fi
    git -C "$src" fetch --quiet origin
    git -C "$src" checkout --quiet "$DIARIZEN_COMMIT"
    # DiariZen requirements.txt minus training/dev-only tools (see header); strip inline comments.
    sed -e 's/#.*//' -e 's/[[:space:]]*$//' "$src/requirements.txt" \
        | grep -vE '^(jupyterlab|pesq|pre-commit|onnxruntime-gpu)$' | grep -v '^$' | sort -u \
        > "$VENV/diarizen_requirements_inference.txt"
    "$PY" -m pip install -r "$VENV/diarizen_requirements_inference.txt" -c "$CONSTRAINTS"
    "$PY" -m pip install -e "$src" -c "$CONSTRAINTS"                    # diarizen 0.0.1 (flit)
    "$PY" -m pip install -e "$src/pyannote-audio" -c "$CONSTRAINTS"     # vendored pyannote.audio 3.1.1
    check_disk
}

step_funasr() {
    check_disk
    "$PY" -m pip install "funasr==$FUNASR_VERSION" "modelscope==$MODELSCOPE_VERSION" -c "$CONSTRAINTS"
    "$PY" -m pip check || true
    check_disk
}

step_models() {  # one-time download into the default HF / ModelScope caches (~/.cache/...)
    check_disk
    env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE "$PY" - <<PYEOF
from huggingface_hub import snapshot_download, hf_hub_download
# The runner (wpf/baselines/diarizen_runner.py) loads exactly these pinned commits (MODEL_ALIASES).
print(snapshot_download("$DIARIZEN_V2_HF_ID", revision="$DIARIZEN_V2_HF_REV"))
print(snapshot_download("$DIARIZEN_HF_ID", revision="$DIARIZEN_HF_REV"))
print(hf_hub_download("$WESPEAKER_HF_ID", "pytorch_model.bin", revision="$WESPEAKER_HF_REV"))
# DiariZenPipeline.from_pretrained() (upstream usage) resolves the `main` ref; cache it too so that path works.
print(snapshot_download("$DIARIZEN_V2_HF_ID"))
print(snapshot_download("$DIARIZEN_HF_ID"))
print(hf_hub_download("$WESPEAKER_HF_ID", "pytorch_model.bin"))
PYEOF
    env -u MODELSCOPE_OFFLINE "$PY" - <<PYEOF
from modelscope import snapshot_download
print(snapshot_download("$PARAFORMER_MS_ID"))
PYEOF
    check_disk
}

step_freeze() {
    "$PY" -m pip freeze --all > "$RELEASE/docs/venv_baselines_freeze.txt"
    echo "wrote $RELEASE/docs/venv_baselines_freeze.txt"
    du -sh "$VENV" || true
}

[ "$#" -eq 0 ] && set -- all
for s in "$@"; do
    case "$s" in
        all) step_venv; step_torch; step_diarizen; step_funasr; step_models; step_freeze ;;
        venv|torch|diarizen|funasr|models|freeze) "step_$s" ;;
        *) echo "unknown step: $s" >&2; exit 2 ;;
    esac
done
