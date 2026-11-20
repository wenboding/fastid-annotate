# pyannote-audio-fastid

A fork of [pyannote.audio](https://github.com/pyannote/pyannote-audio) **4.0.7** for the
`pyannote/speaker-diarization-community-1` pipeline that adds, behind explicit flags:

| Feature | What it does | Output class | Status |
|---|---|---|---|
| **Fast embedding path** (`fast_embeddings`) | One trunk forward per 10 s chunk, masked pooling for the 3 speaker slots, inactive chunks skipped, one device-to-host copy. Plus decode/resample **once** per file (`_ensure_waveform`). | *diarization-output-preserving*: RTTMs, exclusive RTTMs, hard clusters and speaker counts identical to 4.0.7 on 510/510 files across six corpora; embeddings drift ≤ 5e-6 (cuDNN batch-position effect) | **default ON in this release branch** (`fast_embeddings=False` reproduces 4.0.7 bit-for-bit) |
| **`segmentation_batch_size: 128`** | Larger segmentation batches | bit-exact (`array_equal`) | config-only; set it in your `config.yaml` or constructor |
| **Speaker identification** (`Voiceprint`, `Identify`) | Enrol a voiceprint from a ≤ 30 s single-speaker clip; diarize, then match diarized speakers against a roster with exclusive (Hungarian) one-to-one assignment; unknown speakers keep `SPEAKER_XX` | overlay only: the diarization is byte-identical with and without a roster | shipped (cosine backend, uncalibrated placeholder confidence); calibrated confidence / `operating_point="far1"` exist on the research branch `feat/ident-calib` (task C1b) but are **not merged** into this branch |
| **Speaker-count guards** (`VBxClusteringV2`) | `min_cluster_mass`, `min_cluster_duration`, orphan re-assignment on top of VBx | output-changing; byte-identical to stock at the default (zero) guards | opt-in via `clustering: VBxClusteringV2` |
| Plumbing | `ClusteringArtifacts` on `DiarizeOutput` (hard/soft clusters, raw centroids, clean-frame counts), `clustering`/`reconstruction` hook steps, `TimingHook(cuda_sync=True)`, `PYANNOTE_FFMPEG_DLL_DIR` guard for torchcodec on Windows | output-preserving | shipped |

Headline numbers (RTX 5090, Windows 11, torch 2.8.0+cu128; full evidence in the companion repo
[`whisper-pyannote-fastid`](../whisper-pyannote-fastid) and its `docs/`):

| Claim | Result |
|---|---|
| Warm in-memory diarization speed, outputs preserved | **2.60×** (stock 23.42 → fork 9.03 s per audio hour) on the public speed tier (6 public files, AMI test + VoxConverse dev, 2.52 h; equal-footing run R1, the value the paper quotes); paired same-session benchmark 2.65× median (24.53 → 9.25 s/h), bootstrap CI95 [2.60, 2.67], measured on the original 7-file tier (one private file) |
| Diarization accuracy (DER, collar 0) on VoxConverse test / AMI test / AISHELL-4 test / AliMeeting eval | unchanged: 11.14 / 17.05 / 11.73 / 20.43 (stock 4.0.7 reproduces the model card) |
| Counting guards (`mass=2, duration=3.0`) | VoxConverse dev exact-count 63.89 → 64.81 %, DER −0.005; byte-neutral on AMI / AISHELL-4 / AliMeeting |
| Identification, primary cell (20 s enrolment, 5 s test) | EER 0.33–0.48 % on VoxConverse / AMI; ≈ 1 % watchlist false-accept operating point at raw cosine 0.6228 |

Everything else in pyannote.audio is untouched. The stock pipeline classes keep their names, so
`Pipeline.from_pretrained("pyannote/speaker-diarization-community-1")` keeps working.

---

## Install

Tested with Python 3.11, CUDA 12.8 wheels. The model weights are **not** included: they are gated on
Hugging Face and need a token that has accepted the `pyannote/speaker-diarization-community-1` terms.

```bash
# 1. PyTorch stack (CUDA 12.8 build)
pip install torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0 --index-url https://download.pytorch.org/whl/cu128
# 2. pinned dependencies, then the fork itself without re-resolving deps
pip install -r requirements.txt
pip install --no-deps -e .
# 3. token for the gated model
export HF_TOKEN=hf_...            # or pass token=... to from_pretrained
```

**Windows + torchcodec:** torchcodec needs FFmpeg 7.x *shared* DLLs. Point the fork at them before importing
pyannote.audio (the fork calls `os.add_dll_directory` for you):

```bash
set PYANNOTE_FFMPEG_DLL_DIR=C:\path\to\ffmpeg-7.1-shared\bin
```

Optional: `PYANNOTE_METRICS_ENABLED=false` disables OpenTelemetry, `HF_HUB_OFFLINE=1` after the first download.

---

## Quickstart

### Diarization (fast path is the default on this branch)

```python
from pyannote.audio import Pipeline
import torch

pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-community-1", token="hf_...")
pipeline.to(torch.device("cuda"))

out = pipeline("meeting.wav")                        # DiarizeOutput
out.speaker_diarization                              # pyannote.core.Annotation (overlap-aware)
out.exclusive_speaker_diarization                    # one speaker at a time
out.clustering.hard_clusters, out.clustering.centroids_raw   # new: ClusteringArtifacts
```

Recommended settings for a 5090-class GPU (same outputs, ~2.6× faster than 4.0.7 warm in memory: 2.60× on the public 6-file tier, 2.65× in the paired benchmark on the original 7-file tier):

```python
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization-community-1", token="hf_...",
)
pipeline.segmentation_batch_size = 128       # bit-exact; or put `segmentation_batch_size: 128` in config.yaml
pipeline.embedding_chunk_batch_size = 32     # chunks per batch on the fast path (default)
```

Exact 4.0.7 behaviour: `pipeline.fast_embeddings = False` (or `fast_embeddings: false` in `config.yaml`).
`embedding_batch_size` keeps its 4.0.7 meaning and only drives the legacy path.

Already-loaded audio is the fastest input (decoded once, normalised once to mono 16 kHz float32):

```python
out = pipeline({"waveform": waveform_1xT_float32, "sample_rate": 16000})
```

### Speaker-count guards

```yaml
# config.yaml (copy the model's config.yaml and change these lines)
pipeline:
  params:
    clustering: VBxClusteringV2
params:
  clustering:
    threshold: 0.6
    Fa: 0.07
    Fb: 0.8
    min_cluster_mass: 2         # posterior mass (in training embeddings) below which a VBx speaker is pruned
    min_cluster_duration: 3.0   # owned seconds below which a cluster merges into its nearest centroid
    min_active_ratio: 0.2       # required when V2 is selected (it is a tunable Parameter on V2)
```

At `min_cluster_mass: 0, min_cluster_duration: 0.0` V2 is byte-identical to stock `VBxClustering`.
Diagnostics land in `out.clustering.info["v2"]`.

### Speaker identification

```python
from pyannote.audio.pipelines import Voiceprint, Identify
import torch

# 1. enrol (≤ 30 s, one speaker, little overlap). Same segmentation + embedding models as diarization.
enroll = Voiceprint(token="hf_...")                  # strict=False truncates long clips instead of raising
alice = enroll("alice_20s.wav")                      # VoiceprintOutput: 256-d embedding + PLDA stats + quality
blob = alice.serialize()["voiceprint"]               # base64 "PYVP" transport form (or alice.to_bytes())

# 2. diarize + match. Mirrors the shipped config.yaml settings.
ident = Identify(
    embedding_exclude_overlap=True, segmentation_batch_size=128, embedding_batch_size=32, token="hf_...",
).instantiate({"segmentation": {"min_duration_off": 0.0},
               "clustering": {"threshold": 0.6, "Fa": 0.07, "Fb": 0.8}})
ident.to(torch.device("cuda"))

out = ident("meeting.wav", voiceprints={"alice": blob, "bob": bob_blob}, exclusive_matching=True)
out.speaker_diarization              # unchanged by the roster (overlay only)
out.voiceprints                      # per diarized speaker: match (name or None), raw_score (cosine), reason
out.identification                   # per turn: start, end, speaker (name or SPEAKER_XX), match, diarization_speaker
out.serialize()                      # camelCase JSON: diarization, exclusiveDiarization, identification, voiceprints,
                                     #   confidenceMatrix, rawScores, clusteringInfo
```

Rules: at most 50 voiceprints; labels must not start with `SPEAKER_`; a roster smaller than the number of
diarized speakers leaves the extra speakers unmatched (`match=None`, canonical `SPEAKER_XX`); distinct unknown
speakers are never collapsed. `Identify` refuses voiceprints whose model tag (weights hash, PLDA hash,
precision) differs from the running models.

**Open-set threshold.** `matching_threshold` is on the 0–100 placeholder confidence `100·(cos+1)/2`
(assignment and thresholding use the unrounded value; the reported `confidence` is rounded). The validated
operating point (≈ 1 % watchlist false-accept rate at watchlist size ≤ 10, 20 s enrolment) is **raw cosine
0.6228** on the assigned pair, i.e. `matching_threshold = 81.14`; the calibrated log-likelihood-ratio map
`llr = 18.0196·cos − 6.1517` and the per-cell thresholds live in the companion repo (`calib/calib_v1.json`,
`calib/thresholds_v1.json`, CC-BY-SA-4.0). On **this branch** `Identify` does not read them: the constructor
rejects `calibration=` (`ValueError`) and `apply` raises `NotImplementedError` for `operating_point` /
`confidence` / `turn_level_confidence` / `exclusive`. The wiring (`Identify(calibration=, thresholds=,
max_voiceprints=)`, `apply(operating_point="far1", confidence=True)`) exists on the research branch
`feat/ident-calib` (task C1b, reviewed, not merged); until it is merged, apply the raw threshold to
`out.voiceprints[i]["raw_score"]` (or pass `matching_threshold=81.14`) as the companion `wpf` package does.

---

## Constructor reference (`SpeakerDiarization` / `Identify`)

| kwarg | default | meaning |
|---|---|---|
| `fast_embeddings` | `True` (this branch) / `False` (research branch `work/main`) | per-chunk shared-trunk embedding path (levers B/C/D) |
| `embedding_chunk_batch_size` | 32 | chunks per batch on the fast path (32 chunks = 96 pooled embeddings) |
| `embedding_batch_size` | 32 (config) | legacy per-(chunk, speaker) path only, unchanged 4.0.7 meaning |
| `segmentation_batch_size` | 32 (config) | 128 recommended, bit-exact |
| `clustering` | `VBxClustering` | `VBxClusteringV2` enables the guards |
| `Identify(*, scoring="cosine", calibration=None, asnorm_cohort=None, unknown_label=None, duplicates="keep", prior=0.5, **diarization_kwargs)` | | keyword-only; `calibration` / `asnorm_cohort` must be None on this branch (`ValueError`); `unknown_label="UNKNOWN"` relabels unmatched speakers `UNKNOWN_00, UNKNOWN_01, …` in `identification` only; `prior` is stored, unused |
| `Identify.apply(file, voiceprints=None, exclusive_matching=True, matching_threshold=0.0, num_speakers=None, min_speakers=None, max_speakers=None, operating_point=None, confidence=False, turn_level_confidence=False, exclusive=False, hook=None)` | | `operating_point`, `confidence`, `turn_level_confidence`, `exclusive` are reserved and raise `NotImplementedError` on this branch (C1b, unmerged) |

Hook steps emitted by `apply` (for `TimingHook`/progress): `segmentation`, `speaker_counting`, `embeddings`,
`clustering` (with `ClusteringArtifacts`), `reconstruction`, and the unchanged 4.0.7 steps.

---

## Equivalence guarantees and how they were verified

- **Legacy path (`fast_embeddings=False`)**: bit-exact with pyannote.audio 4.0.7 (embeddings, centroids,
  RTTMs), re-verified after every merge on a 5-file smoke tier.
- **Fast path**: RTTM / exclusive RTTM / hard-cluster / speaker-count identity on VoxConverse dev+test, AMI dev+test,
  AISHELL-4 test, AliMeeting eval (510 files, 99.5 h); 0 NaN/Inf over 1.06 M embedding rows; max cosine error
  3.6e-7; centroids within 5.6e-7. The residual embedding drift (≤ ~5e-6) is a cuDNN batch-position effect and is
  present in stock 4.0.7 whenever the batch composition changes.
- **Lever A (decode once)**: bit-exact on 16 kHz PCM input; for other sample rates the whole-file resample differs
  from per-chunk resampling only at chunk edges (documented, not gated).
- **Counting guards**: byte-identical to stock at zero guards (216/216 VoxConverse dev files); the chosen guards
  change exactly 4 of 216 dev files.
- **Identification**: diarization byte-identical with and without a roster (test `test_alimeeting_enroll_identify_overlay`).

Gates were fixed in advance and never widened; the one reclassification (bit-exact → diarization-output-preserving
for the fast path) was an explicit decision with stricter corpus-level criteria.

---

## Tests

```bash
PYTHONPATH=src python -m pytest -q tests/test_fast_embeddings.py tests/test_preload.py tests/test_plumbing.py \
                                   tests/test_counting_v2.py tests/test_identification.py
```

Synthetic tests run on CPU without weights. Tests marked `needs_assets`/`gpu` need the local model snapshot and the
corpora used during development (they skip otherwise); they look for them at `Path(__file__).parents[3]` =
`pyannote_work/` of the research layout (`pyannote_work/upstream/pyannote-audio/tests/`), so from a standalone clone
they skip. From this clone on CPU (2026-10-03, `CUDA_VISIBLE_DEVICES=""`, `-m "not gpu"`): **31 passed, 23 skipped,
2 deselected (gpu), 0 failed**. The 4.0.7 suite has 4 failures + 7 errors that are
pre-existing network/fixture issues, identical before and after the fork.

---

## Relationship to upstream

Levers B/C/D overlap in intent with upstream PRs [#1996](https://github.com/pyannote/pyannote-audio/pull/1996),
[#2048](https://github.com/pyannote/pyannote-audio/pull/2048) and [#1992](https://github.com/pyannote/pyannote-audio/pull/1992)
(all open at the time of writing). This fork differs in: fp32 fbank before any autocast, a zero-copy `unfold` view
instead of materialising chunks, inactive-chunk skipping, and corpus-scale output-identity verification.
The branch is kept self-contained and rebasable (13 commits on top of 4.0.7 = 8 feature/fix commits + 5 merges, 7 source files; `release/v1` adds this README, `requirements.txt` and the `fast_embeddings=True` default).

Branches: `work/base-4.0.7` = pristine tag; `work/main` = research branch (`fast_embeddings` default off, every
experiment recorded its flags explicitly); `release/v1` = this README, `fast_embeddings` default on.

---

## Provenance and licensing

- Code: MIT, as upstream (see `LICENSE`; CNRS copyright notices retained).
- Model weights: `pyannote/speaker-diarization-community-1` (gated, not redistributed). Voiceprints embed a model tag
  (weights sha256, PLDA sha256, precision) so they cannot be mixed across model versions.
- Calibration and thresholds (companion repo): fitted only on VoxConverse dev (CC-BY-4.0), LibriSpeech test-clean
  (CC-BY-4.0) and AISHELL-4 train (CC-BY-SA-4.0) → the JSON artefacts are CC-BY-SA-4.0.
- Evaluation corpora used for verification only: VoxConverse, AMI, AISHELL-4, AliMeeting, LibriSpeech (licences in
  the companion repo).

## For agents

- Never widen an equivalence gate; report failures verbatim.
- Any change to `pipelines/speaker_diarization.py`, `speaker_verification.py` or `clustering.py` must re-run the
  smoke identity check with `fast_embeddings=False` (bit-exact vs 4.0.7) and with the fast path (RTTM identity).
- Env: `PYANNOTE_FFMPEG_DLL_DIR`, `HF_HUB_OFFLINE=1`, `PYANNOTE_METRICS_ENABLED=false`; on Windows always
  `encoding="utf-8"`.
- The full experiment trail (plans, gates, every number above) is in the companion repo's `docs/` and the
  research harness it points to.

## Citation

A paper describing the fork, the identification layer and the end-to-end speaker-attributed transcription benchmark
is in preparation; until then cite this repository and pyannote.audio (Plaquet & Bredin, Interspeech 2023;
Bredin, Interspeech 2023).
