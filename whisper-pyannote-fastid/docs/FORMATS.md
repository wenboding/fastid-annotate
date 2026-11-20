# Data contracts (v1) — every module and every baseline reads/writes exactly these

All files UTF-8. Times in seconds (float). Speaker labels are strings. `uri` = file id without extension.

## 1. Reference transcript — `<uri>.ref.jsonl`
One utterance per line (from the far-field TextGrid tiers; AliMeeting/AISHELL-4 speaker ids are global within a corpus, e.g. `SPK8013`):
```json
{"uri": "R8001_M8004", "speaker": "SPK8013", "start": 12.34, "end": 15.02, "text": "今天我们讨论一下"}
```
`text` is the **normalised** form (see §5) — the raw TextGrid text is kept in `raw_text` for audit.
Utterances are sorted by `start`. Overlapping utterances (different speakers) are allowed.

## 2. System output — `<uri>.sdr.json`
```json
{
  "uri": "R8001_M8004",
  "system": "ours-wordassign",            // one of the ids in §6
  "mode": "no-regist" | "match-regist" | "over-regist",
  "audio_s": 2101.4,
  "segments": [ {"start": 0.52, "end": 3.10, "speaker": "SPEAKER_00", "text": "..."} ],   // speaker-attributed turns, sorted by start
  "words":    [ {"start": 0.52, "end": 0.80, "word": "今", "speaker": "SPEAKER_00"} ],    // optional; empty list if the system has none
  "diarization_rttm": "R8001_M8004.rttm",  // relative path of the diarization RTTM written next to this file (for DER)
  "identification": null | {"SPEAKER_00": "SPK8013", "SPEAKER_01": null},  // registration modes only: diarization label -> registered name or null (unknown)
  "timing": {"load_s": 0, "asr_s": 0, "diar_s": 0, "assign_s": 0, "ident_s": 0, "total_s": 0, "peak_vram_mb": 0, "warm": true},
  "meta": {"asr": "faster-whisper large-v3 fp16 batched16", "diarization": "community-1 fork afddccf fast+E", "device": "cuda:0 RTX 5090", "config_hash": "..."}
}
```
Rules: `text` in segments is **raw** system output (the scorer normalises; never pre-normalise in the runner).
In registration modes, `segments[].speaker` is the **registered name** when identified and the canonical `SPEAKER_XX` otherwise (unknown speakers are never collapsed).

## 3. Experiment folder — `experiments/<YYYYMMDD-HHMM>_p10_<system>_<corpus>_<mode>[_clips]/`
```
meta.json          system id, corpus/subset/list (+sha256), mode, clip manifest sha, git commits (harness, release repos, fork), pip freeze sha256, GPU, config hash
sdr/<uri>.sdr.json + sdr/<uri>.rttm
scores.json        per-file + pooled metrics (§4)
log.txt
```

## 4. Metrics (`wpf/eval/sdr_metrics.py`)
Character-level, after normalisation (§5). Tokens: one token per CJK character; Latin/digit runs are one token.
- **CER**: all reference tokens in `start` order vs all hypothesis tokens in `start` order, speakers ignored.
- **cpCER** (no registration): concatenate each speaker's tokens in `start` order → one token sequence per speaker on each side; total cost = Σ over matched (ref, hyp) speaker pairs of the token edit distance + full length of every unmatched reference speaker (deletions) + full length of every unmatched hypothesis speaker (insertions); minimise over one-to-one matchings. Because the cost is additive over pairs, the exact minimum is the linear assignment (scipy `linear_sum_assignment`) on the padded K×N cost matrix — the same construction meeteval's `cpwer` uses (meeteval itself is not installable here: no C compiler). Tests cross-check against an exhaustive permutation search for ≤ 6 speakers and against meeteval's published toy examples. Edit distance = Levenshtein on tokens (`rapidfuzz`/`editdistance` if present in the venv, else a numpy DP).
- **saCER** (registration): align by **name**, no permutation. Hypothesis speakers not in the reference (unknown `SPEAKER_XX` or wrong names) contribute all their tokens as insertions; reference speakers with no hypothesis text contribute all tokens as deletions.
- **Δcp = cpCER − CER**, **Δsa = saCER − CER** (SpeakerLM definitions).
- Pooled = sum of edits / sum of reference tokens over files; per-file also reported. DER from the RTTM via the harness scorer (collar 0, overlap scored).

## 5. Text normalisation (`wpf/eval/textnorm.py`) — applied identically to references and every system
1. Traditional → Simplified (OpenCC `t2s`).
2. Full-width ASCII → half-width; lowercase Latin.
3. Remove punctuation and symbols (Unicode categories P*, S*), remove all whitespace between CJK; keep single spaces between Latin tokens.
4. Remove filler marks used in AliMeeting TextGrids (`<sil>`, `<$>`, `<%>`, `<#>`, `<->`, `<_>`, `<noise>`, `<unk>`; document the exact list found in the data).
5. Digits: keep as written (no numeral conversion) — reported as a known limitation.
Tokenise: each CJK char is a token; each maximal run of `[a-z0-9']+` is a token.

**Registration-mode thresholding (ours):** the fork's `Identify` runs closed-set Hungarian matching (`matching_threshold=0`); `wpf` then rejects any assigned pair whose **raw cosine** is below the frozen operating point in `pyannote_work/eval/calib/thresholds_v1.json` (far1, primary cell e20:t5 → 0.6228) and reports confidence `round(100·σ(18.0196·cos − 6.1517))` from `calib_v1.json`. Rejected/unassigned speakers keep `SPEAKER_XX`.

## 6. System ids
| id | ASR | diarization | attribution | venv |
|---|---|---|---|---|
| `ours-wordassign` | faster-whisper large-v3 fp16 batched (16), word timestamps | community-1 fork fast+E (V2 off) | word-level assignment → turns | pinned |
| `ours-segasr-para` | Paraformer-large per diarized segment | community-1 fork fast+E | segment = turn | venv_baselines (diarization RTTM produced in pinned venv first) |
| `ours-segasr-whisper` | faster-whisper per diarized segment | community-1 fork fast+E | segment = turn | pinned |
| `whisperx-pyannote31` | whisperX 3.8.6 large-v3 fp16 batch 16 + wav2vec2 alignment | pyannote/speaker-diarization-3.1 | whisperX `assign_word_speakers` | pinned |
| `whisperx-community1` | same | community-1 stock (fork, all flags off == 4.0.7) | same | pinned |
| `diarizen-large-para` | Paraformer-large per segment | DiariZen-large | segment = turn | venv_baselines |
| `diarizen-large-whisper` | faster-whisper per segment | DiariZen-large | segment = turn | mixed (RTTM from venv_baselines) |
| `ours-wordassign-vadfilter` | same as `ours-wordassign` but faster-whisper's built-in `vad_filter=True` (`--vad-mode filter`) | same | same | pinned |

`ours-wordassign` default chunking = `--vad-mode chunk`: silero frame probabilities choose cut points only and ≤ 30 s clips cover 100 % of the audio (`wpf/chunking.py`); the `-vadfilter` row is an ablation (plain faster-whisper behaviour, which dropped 42 % of reference speech on a quiet far-field file).
Registration modes apply to `ours-*` only (Identify overlay); baselines have no identification.

## 7. Clip manifest — `clips/<corpus>_<subset>.clips.jsonl` (+ `.sha256`)
```json
{"clip_id": "R8001_M8004_c0007", "uri": "R8001_M8004", "start": 312.0, "end": 357.8}
```
Contiguous, non-overlapping, lengths ~ U(40, 50) s from a fixed seed (documented); the final remainder < 40 s is dropped. A reference utterance belongs to the clip containing its midpoint. Clip wavs are cut from the 16 kHz mono file; clip-level `.ref.jsonl` uses clip-relative times.

**Clip protocol v2 (utterance-aligned; lead decision 2026-10-04; `data/_p10/clips_v2/`, `refs/clips_v2/`, `registration/clips_v2/`, experiment folders `_clips2`)** — supersedes v1 for every clip result (v1 split 12.8 / 13.2 / 15.6 % of the reference tokens of AliMeeting Eval / Test / AISHELL-4 across boundaries). Same seed and the same U(40, 50) s target draw per clip, but each boundary is the 10 ms point **nearest to start + target within [start + 35, start + 55] s at which no reference utterance of any speaker is active** (`start < t < end` for none; file start / end always allowed; ties → earlier). A window without such a point extends the clip to the first free point after start + 55 s (`"extended": true`); a remainder < 35 s is dropped. Every reference utterance lies entirely inside one clip or in the dropped tail (asserted; the midpoint rule then needs no clamping). Rows: `{"clip_id", "uri", "start", "end", "target_end", "extended"}` (`python -m wpf.eval.clips build --align utterance`; `.meta.json` records counts, extended clips, dropped-tail tokens, `straddling_utterances: 0` and the v1 comparison).

## 8. Registration manifest — `registration/<corpus>_<subset>_<source>.jsonl`
```json
{"uri": "R8001_M8004", "mode": "over-regist", "n_over": 10, "roster": {"SPK8013": "enroll/R8001_M8004_SPK8013/....wav", "...": "..."}, "enroll_spans": {"SPK8013": [[12.3, 32.3]]}}
```
`source` ∈ {`headset` (near-field wav cut by the wearer RTTM, 20 s), `farfield` (same-meeting far-field reference-cut, time-disjoint from the scored span, 20 s)}. Over-Regist extras come from other meetings of the same corpus, deterministic seed.
