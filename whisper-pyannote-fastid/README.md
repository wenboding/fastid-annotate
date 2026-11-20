# whisper-pyannote-fastid

Speaker-attributed transcription ("who said what") with **speaker identification**, built from
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) (Whisper large-v3, batched) and our fork of
pyannote.audio's `speaker-diarization-community-1` pipeline
([`pyannote-audio-fastid`](../pyannote-audio-fastid)), plus the evaluation protocol, scorer and baselines used to
benchmark it against whisperX + pyannote, DiariZen and Paraformer.

What you get for one audio file:

1. a transcript with word timestamps (faster-whisper large-v3, batched, **full-coverage chunking**);
2. a speaker diarization (community-1 fork: same outputs as stock pyannote 4.0.7, about 2.6× faster warm in memory);
3. every word attributed to a speaker, merged into turns;
4. optionally, speakers **named** against a roster of enrolled voiceprints, with a validated open-set threshold
   (unknown speakers stay `SPEAKER_XX`, never collapsed).

Results: `docs/REPORT_FULL.md` (benchmark on AliMeeting Eval/Test and AISHELL-4 test; diarization-only results
summarised from the research report). Every number there points to an experiment folder.

---

## Repository layout

```
wpf/                      the pipeline (importable package)
  audio.py                decode once → float32 mono 16 kHz
  asr.py                  faster-whisper BatchedInferencePipeline wrapper (word timestamps)
  chunking.py             silero-guided cut points, ≤ 30 s clips covering 100 % of the audio
  diarize.py              community-1 fork loader (fast path, seg batch 128; optional count guards)
  assign.py               word → speaker (max overlap with the exclusive diarization, nearest fill, previous-speaker fallback) → turns
  enroll.py               voiceprints from a registration manifest (headset or far-field cuts), cached as PYVP
  identify.py             Identify overlay + raw-cosine threshold (far1 operating point) + calibrated confidence
  pipeline.py, cli.py     `python -m wpf.cli run | enroll`
  reuse.py                `run --reuse`: registration modes from a finished no-regist run (no ASR / diarization)
  segasr.py               cascades: RTTM → spans → per-segment ASR (in the owning venv) → sdr.json
  env.py                  workspace discovery (`$WPF_WORK_DIR`, `./pyannote_work`) + FFmpeg DLL / offline env vars
  eval/                   refs.py (TextGrid → references), textnorm.py, sdr_metrics.py (CER/cpCER/saCER), score.py,
                          clips.py (clip protocols: v1 40–50 s, v2 utterance-aligned), registration.py (Match-/Over-Regist),
                          registration_clips.py, registration_xcorpus.py, schema.py, experiment.py (experiment folders)
  baselines/              run_whisperx.py + whisperx_runner.py (whisperX + pyannote 3.1 / community-1), diarizen_runner.py,
                          paraformer_runner.py, whisper_segments_runner.py, rttm_to_spans.py, compose_segasr.py
scripts/                  run_system.py (one driver for every system → experiment folder + scores), run_grid.py +
                          grid_d1.json (whole-meeting queue), run_grid_d3.py + grid_d3.json (registration queue),
                          speed_protocol.py, smoke_ours.py, check_assign_rule.py, enroll_registration.py,
                          setup_venv_baselines.sh, fetch_whisperx_baseline_models.py
scripts/data/             corpus preparation (standalone copies of the research harness tools): prep_alimeeting.py,
                          prep_aishell4.py, textgrid_to_rttm.py, to_mono16k.py, make_lists.py
calib/                    calib_v1.json, thresholds_v1.json (frozen calibration + thresholds, CC-BY-SA-4.0)
docs/                     FORMATS.md (data contracts — binding), REPORT_FULL.md, venv_baselines_freeze.txt
paper/make_tables.py      turns the records in ../experiments into the tables and numbers of the paper
tests/                    CPU tests (pytest; no weights needed)
```

---

## Install

Two environments are needed only if you run the DiariZen / Paraformer baselines; the pipeline itself needs one.

**Environment A — pipeline + whisperX baselines** (Python 3.11, CUDA 12.8):

```bash
pip install torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt                      # faster-whisper, ctranslate2, soundfile, kaldialign, opencc, …
# the diarization fork (sibling folder; a snapshot without git metadata, so its version is given by hand):
pip install -r ../pyannote-audio-fastid/requirements.txt
SETUPTOOLS_SCM_PRETEND_VERSION=4.0.7 pip install --no-deps -e ../pyannote-audio-fastid
# whisperX only if you run the whisperX baselines:
pip install whisperx==3.8.6
```

**Environment B — DiariZen + Paraformer baselines**: `scripts/setup_venv_baselines.sh` (pyannote.audio 3.1.1 as
vendored by DiariZen, funasr 1.4.16; freeze in `docs/venv_baselines_freeze.txt`). Never install DiariZen into
environment A: it needs pyannote.audio 3.x.

**Models.** `wpf` sets `HF_HUB_OFFLINE=1` by default (only if unset), so the first run needs network access
explicitly: `HF_HUB_OFFLINE=0` (`Systran/faster-whisper-large-v3`, MIT, is then fetched into the HF cache).
`pyannote/speaker-diarization-community-1` (gated — accept the terms on Hugging Face) is **not** fetched by `wpf`:
it loads a *local snapshot* (`config.yaml` + `segmentation/ embedding/ plda/`), by default
`$WPF_WORK_DIR/models/speaker-diarization-community-1/config.yaml` (`WPF_WORK_DIR` defaults to `./pyannote_work`),
or `--model-config PATH`:

```bash
HF_TOKEN=hf_... huggingface-cli download pyannote/speaker-diarization-community-1 \
    --local-dir pyannote_work/models/speaker-diarization-community-1
```

For baselines `pyannote/speaker-diarization-3.1`, `BUT-FIT/diarizen-wavlm-large-s80-md-v2` (CC BY-NC 4.0, research
only), ModelScope `iic/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch`, whisperX's wav2vec2
alignment models. Nothing is redistributed here.

**Windows:** torchcodec needs FFmpeg 7.x *shared* DLLs: `set PYANNOTE_FFMPEG_DLL_DIR=C:\path\to\ffmpeg-7.1-shared\bin`.
Always run with `PYTHONIOENCODING=utf-8` (the default console code page is GBK).

---

## Quickstart

Paths below assume the research layout (`Sound_Process/{release/whisper-pyannote-fastid, pyannote_work}`); every
default can be overridden (`--model-config`, `--thresholds`, `--calib`, `--data-root`, `--cache-root`, or
`WPF_WORK_DIR`). Without `pyannote_work/eval/calib/` the frozen operating point embedded in `wpf/identify.py`
(identical to `calib/`) is used; pass `--thresholds release/whisper-pyannote-fastid/calib/thresholds_v1.json
--calib release/whisper-pyannote-fastid/calib/calib_v1.json` to have it cross-checked against the shipped files.

```bash
cd Sound_Process
export PYTHONPATH=release/whisper-pyannote-fastid PYANNOTE_METRICS_ENABLED=false HF_HUB_OFFLINE=1
printf 'meeting1\t/path/to/meeting1.wav\n' > files.tsv          # uri<TAB>wav per line

# 1. transcript + diarization + word-level attribution
python -m wpf.cli run --list files.tsv --out outputs/demo --language zh
#   → outputs/demo/meeting1.sdr.json (segments, words, timing, meta; docs/FORMATS.md §2), meeting1.rttm,
#     meeting1.centroids.npz (speaker centroids, for --reuse), run.log, meta.json; exit code 1 if any file failed

# 2. with a roster: enrol once (≤ 30 s of clean single-speaker speech per person), then identify
python -m wpf.cli enroll --registration my_roster.jsonl --data-root mydata
python -m wpf.cli run --list files.tsv --out outputs/demo-named --mode match-regist \
       --registration my_roster.jsonl --n-over 0 --data-root mydata
#   segments[].speaker is the enrolled name when matched (raw cosine ≥ 0.6228 on the assigned pair), else SPEAKER_XX
```

`my_roster.jsonl` — one row per (file, mode, n_over); FORMATS.md §8 plus three keys `wpf` requires (`corpus`,
`subset`, `source` name the voiceprint cache `<cache-root>/voiceprints/<corpus>_<subset>_<source>/<name>.pyvp`;
`--cache-root` defaults to `<data-root>/_p10`). Roster wavs are resolved as `<data-root>/<corpus>/<path>` (absolute
paths also work); `enroll_spans` (seconds in that wav, ≤ 30 s used) is required — `[[0, 20.0]]` for a clean clip:

```json
{"uri": "meeting1", "mode": "match-regist", "n_over": 0, "corpus": "demo", "subset": "office", "source": "headset",
 "roster": {"alice": "enroll/alice.wav", "bob": "enroll/bob.wav"}, "enroll_spans": {"alice": [[0, 20.0]], "bob": [[3.5, 23.5]]}}
```

Useful options: `--counting-v2` (speaker-count guards, off by default), `--vad-mode filter` (plain faster-whisper VAD;
the default `chunk` transcribes the whole file), `--asr-batch 16`, `--fill-nearest-s 1.0`, `--turn-gap-s 1.0`,
`--device cuda`; registration modes: `--assign eligible-first` (ablation; default `post-filter`), `--reuse
NO_REGIST_DIR` (identify from a finished no-regist output without re-running ASR/diarization). `enroll`:
`--min-clean-ratio-fallback 0.25` (flagged retry for heavily overlapped enrollment audio), `--force`, `--uri`.

### Score your own data

```bash
# references: one JSON line per utterance {uri, speaker, start, end, text}  (FORMATS.md §1), or build them from
# AliMeeting / AISHELL-4 TextGrids (needs the prepared corpus -- see Benchmark reproduction -- and the registration
# manifests, whose speaker labels it cross-checks; --lenient writes despite failed checks):
python -m wpf.eval.refs build --corpus alimeeting --subset eval --data-root pyannote_work/data \
       --dl-root pyannote_work/data/_dl --out-root pyannote_work/data/_p10/refs
#   TextGrids: <dl-root>/Eval_Ali/Eval_Ali_far/textgrid_dir/ (Test: Test_Ali/...), AISHELL-4 <dl-root>/test/TextGrid/,
#   or --textgrid-dir; output <out-root>/<corpus>_<subset>/<uri>.ref.jsonl + manifest.json
# score an output folder (words view for word-level systems, segments view for segment-level cascades)
python -m wpf.eval.score --exp outputs/demo --refs refs/ --view words --out outputs/demo/scores.json
#   --exp: a folder of *.sdr.json or an experiment's sdr/; also --clips MANIFEST, --exclude-spans REG.jsonl --n-over N
```

Metrics: CER, cpCER (exact minimum over speaker permutations), saCER (name-aligned, for registration modes),
Δcp = cpCER − CER, Δsa = saCER − CER; per file and pooled. Normalisation (`wpf/eval/textnorm.py`) is applied
identically to references and every system: Traditional → Simplified, width folding, lowercase, punctuation removed,
one token per CJK character, Latin/digit runs as tokens.

---

## Benchmark reproduction

1. **Data**: AliMeeting Eval/Test (OpenSLR 119, CC-BY-SA-4.0) and AISHELL-4 test (OpenSLR 111, CC-BY-SA-4.0) →
   16 kHz mono channel-0 wavs + RTTM/UEM + frozen lists with `scripts/data/` (standalone copies of the harness tools;
   data root = `--data-dir`, else `$WPF_DATA_ROOT`, else `pyannote_work/data`, else `./data`; FFmpeg from
   `$PYANNOTE_FFMPEG_DLL_DIR`, `pyannote_work/ffmpeg71/bin` or `PATH`):
   `python scripts/data/prep_alimeeting.py --src <extracted>/Eval_Ali` (subset `eval`, + headset `enroll/`),
   `python scripts/data/prep_alimeeting.py --src <extracted>/Test_Ali --subset-prefix test_ --alias test`,
   `python scripts/data/prep_aishell4.py --src <extracted>/test --subset test`; `make_lists.py` builds other lists.
2. **Protocol artefacts** (frozen, sha256-pinned), in this order: registration manifests `python -m
   wpf.eval.registration build --corpus C --subset S --list S.lst --source headset|farfield --out-root
   <data>/_p10/registration` (Match-Regist; Over-Regist with 1/5/10/25/50 extras), then references `wpf.eval.refs
   build` (above), clip manifests `python -m wpf.eval.clips build --corpus C --subset S --list S.lst --out-root
   <data>/_p10/clips` and clip references `python -m wpf.eval.clips refs --manifest … --ref-dir … --out-dir …`.
   **Clip protocol v2** (utterance-aligned, used for every reported clip result; `docs/FORMATS.md` §7): `python -m
   wpf.eval.clips build --align utterance … --out-root <data>/_p10/clips_v2`, references `… refs --require-whole
   --out-dir <data>/_p10/refs/clips_v2/<corpus>_<subset>`, per-clip rosters `python -m wpf.eval.registration_clips
   build-all --clips-version 2 --include-xcorpus`.
3. **Runs**: `python scripts/run_system.py --system <id> --corpus alimeeting --subset eval [--clips MANIFEST
   [--clips-version 2]] [--mode match-regist --registration MANIFEST --n-over 10] [--dry-run]` for every system id in
   `docs/FORMATS.md` §6
   (`ours-wordassign`, `ours-segasr-para`, `ours-segasr-whisper`, `whisperx-pyannote31`, `whisperx-community1`,
   `diarizen-large-para`, `diarizen-large-whisper`, ablation `ours-wordassign-vadfilter`). Each run creates
   `experiments/<stamp>_p10_<system>_<corpus>-<subset>_<mode>[-n<N>][_clips|_clips2]/` (default root
   `pyannote_work/experiments`, `--experiments-root`) with `meta.json` (git commits, list and manifest hashes,
   pip-freeze hash, GPU), `sdr/`, `scores.json`. Cascades (`*-segasr-*`, `diarizen-large-*`) were run with
   `--merge-gap 1.0` (the benchmark standard) on a diarization RTTM folder: `--rttm-dir DIR`, or by default the newest
   `experiments/*_p10_fork_<corpus>_<subset>*` / `*_p10_diarizen-v2_<corpus>-<subset>_diar*` folder.
   **Research harness required** for two parts: the DER column (`pyeval.score`, run with
   `PYTHONPATH=pyannote_work/eval`; pass `--no-der` without the harness) and the fork RTTM folders the `ours-segasr-*`
   cascades pick up by default (written by the harness `pyeval.run`). Without the harness use
   `--rttm-dir <an ours-wordassign experiment>/sdr` (its RTTMs are the fork diarization, byte-identical to the harness
   runs). DiariZen RTTMs come from `wpf.baselines.diarizen_runner --dataset C --subset S` (environment B).
   Queues: `scripts/run_grid.py` (`--dry-run`) and `scripts/run_grid_d3.py` (`--plan`) re-run or resume the
   whole-meeting and registration grids (clip protocol v2: `run_grid.py --cells scripts/grid_d2v2.json`,
   `run_grid_d3.py --clips-version 2`); `scripts/speed_protocol.py` the speed protocol.
4. **Baselines directly**: `python -m wpf.baselines.run_whisperx --diarization pyannote31|community1 --list files.tsv
   --out DIR [--language zh] [--batch-size 16]`; DiariZen and Paraformer runners (`--help`) run in environment B;
   `wpf.segasr` chains RTTM → spans → per-segment ASR → `sdr.json`.

Speed claims follow the protocol in `docs/REPORT_FULL.md` §4.5 (warm, in-memory, CUDA-synchronised, median of ≥ 3
runs with bootstrap CI). Runs on a shared GPU carry no timing claims.

---

## Design notes

- **Pipeline order**: ASR → diarization → word assignment → identification. The diarization is byte-identical whether
  or not a roster is given (identification is an overlay).
- **Chunking**: silero VAD probabilities choose cut points; ≤ 30 s clips cover 100 % of the audio. faster-whisper's
  built-in `vad_filter` dropped 42 % of the reference speech on a quiet far-field meeting.
- **Word → speaker**: maximum temporal overlap with the *exclusive* diarization; words without overlap take the
  nearest segment within 1 s, then the previous word's speaker; `UNKNOWN` only when there is no diarization at all.
- **Turns**: consecutive same-speaker words; a new turn when the gap exceeds 1 s. Turn boundaries do not affect
  cpCER/saCER (text is concatenated per speaker).
- **Identification**: Hungarian one-to-one assignment on cluster-centroid cosines; the assigned pair is rejected
  below raw cosine 0.6228 (≈ 1 % watchlist false-accept rate at watchlist size ≤ 10 with 20 s enrollment);
  confidence = `round(100·σ(18.0196·cos − 6.1517))` (`calib/`). Rosters up to 50 by default.
- **No speaker-count constraints** in any benchmarked system.

## Tests

```bash
cd release/whisper-pyannote-fastid && python -m pytest -q tests/     # CPU only, no weights (233 tests, 2026-10-03)
```

## Licences

Code in this repository: MIT (`LICENSE`). The pyannote fork: MIT (upstream licence retained). `calib/*.json`:
CC-BY-SA-4.0 (derived from CC-BY-SA-4.0 AISHELL-4 data). Model weights and corpora: see their own licences above;
DiariZen weights are CC BY-NC 4.0 and are used here only as a research baseline.

## Citation

A paper is in preparation (see `docs/REPORT_FULL.md`). Until then please cite this repository, pyannote.audio
(Bredin, Interspeech 2023; Plaquet & Bredin, Interspeech 2023), faster-whisper/CTranslate2 and Whisper
(Radford et al., 2022).
