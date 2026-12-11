# Fast speaker-attributed transcription: pipeline and pyannote community-1 fork

> Code and experiment records for the paper **"Speeding Up the whisperX and pyannote Stack: Faster Speaker-Attributed
> Transcription Without Retraining"** by Ningjia Duan, Hengyue Li, Hengrui Li and Wenbo Ding, accepted at the Second
> Workshop on Audio-Centric AI at AAAI-27. User names and local folders were removed from the experiment records; the
> paths that remain in them are relative to the research workspace.

## The paper

The paper is in this repository: [`paper.pdf`](paper.pdf).

whisperX with pyannote is a widely used open-source stack for transcripts with speaker labels. The paper makes that
stack faster without retraining any model:

- **The diarizer** is a fork of pyannote `speaker-diarization-community-1` that reorganises inference and keeps the
  output. It is 2.60× faster on audio in memory and 11.8× faster on file-path input, with identical output on
  510 of 510 files from six corpora.
- **The pipeline** runs batched faster-whisper on clips that cover the whole file and uses Whisper's own word
  timestamps, so it needs no wav2vec2 alignment pass. On one RTX 5090 it needs 33.7 seconds of compute per audio
  hour, against 61.2 for whisperX with pyannote community-1 (1.82× faster) and 61.1 with pyannote 3.1.
- **Accuracy** on far-field Mandarin meetings (AliMeeting, AISHELL-4): cpCER within one point of whisperX, and a
  speaker-attribution cost that is 21 to 38 % lower.
- **Speaker identification** is an optional overlay that names enrolled speakers from 20 s of enrolment audio, with
  no false accept in the tests.
- A second machine with an RTX PRO 6000 reproduces the speed-ups and the same diarization output.

```bibtex
@inproceedings{duan2027speeding,
  title     = {Speeding Up the whisperX and pyannote Stack: Faster Speaker-Attributed Transcription Without Retraining},
  author    = {Duan, Ningjia and Li, Hengyue and Li, Hengrui and Ding, Wenbo},
  booktitle = {The Second Workshop on Audio-Centric AI at AAAI-27},
  year      = {2027}
}
```

## The code

Three folders, side by side:

| folder | content |
|---|---|
| [`whisper-pyannote-fastid/`](whisper-pyannote-fastid) | **The pipeline** (`wpf` package): batched faster-whisper over cut points that cover the whole file, diarization, word-to-speaker assignment and optional speaker identification, with the evaluation protocol, scorer, baselines and tests. Start with its [README](whisper-pyannote-fastid/README.md). |
| [`pyannote-audio-fastid/`](pyannote-audio-fastid) | **The diarizer**: our fork of pyannote.audio 4.0.7 with a faster inference path for `speaker-diarization-community-1` and the same output. It can be used on its own; see [README_FASTID.md](pyannote-audio-fastid/README_FASTID.md). This is a source snapshot without git history. |
| [`experiments/`](experiments) | **The experiment records** that the tables of the paper are generated from. |

## Install

The pipeline needs the fork. From the repository root (Python 3.11, CUDA 12.8):

```bash
pip install torch==2.8.0 torchaudio==2.8.0 torchcodec==0.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r whisper-pyannote-fastid/requirements.txt
pip install -r pyannote-audio-fastid/requirements.txt
# the fork is a snapshot without git metadata, so its version is given by hand
SETUPTOOLS_SCM_PRETEND_VERSION=4.0.7 pip install --no-deps -e pyannote-audio-fastid
```

Models, data preparation, the command line and the benchmark protocol are described in
[`whisper-pyannote-fastid/README.md`](whisper-pyannote-fastid/README.md).

## Rebuild the tables of the paper from the records

```bash
cd whisper-pyannote-fastid
python paper/make_tables.py --style aaai --experiments ../experiments --out outputs/tables
```

## Tests

```bash
cd whisper-pyannote-fastid && python -m pytest -q tests/     # CPU only, no model weights needed
```

## Licences

The pipeline and the fork are MIT-licensed (`whisper-pyannote-fastid/LICENSE`, `pyannote-audio-fastid/LICENSE`; the
fork keeps the upstream notice). The calibration files in `whisper-pyannote-fastid/calib/` are CC-BY-SA-4.0, as stated
in the pipeline README.
