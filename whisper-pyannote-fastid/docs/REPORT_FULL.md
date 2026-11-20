# Fast, identity-aware speaker-attributed transcription with pyannote community-1 and faster-whisper

**Status: DRAFT with results (2026-10-04).** Diarization-only (§5.0), whole-meeting grid (§5.1), clip grid (§5.2),
registration on whole meetings and clips (§5.3) and speed (§5.4) are final. Since 2026-10-28 (E9) every speed number is
the **public 6-file tier** (§4.5); the private recordings are outside every benchmark and outside the paper (§5.6). Still
pending: N_ov = 50 on AliMeeting Test and AISHELL-4 (roster-cap merge); the public-only long-file run is done (§3.1, §5.4). Every number comes from an
`experiments/` folder named next to it. Task ids refer to
the research task tracker, which is not part of this release. The frozen
diarization-only report (P8, 2026-09-02) is `pyannote_work/REPORT.md` and is summarised, not superseded, in §3.

## 1. Summary of claims

| # | Claim | Evidence | Status |
|---|---|---|---|
| C1 | The community-1 diarization pipeline runs **about 2.6× faster** (warm, in-memory, RTX 5090) with diarization outputs preserved on 510/510 files of six corpora: **2.60×** on the public 6-file speed tier (R1, stock 23.42 → fork 9.03 s per audio hour, 2.52 h; the value the paper quotes); 2.65× [2.60, 2.67] in the P8 paired same-session benchmark, which was measured on the original 7-file tier (one private recording) | `20261021-0033_p10_upstream_pr_comparison_public/`; `pyannote_work/experiments/paired_speed_benchmark.json`; §3.1 | final (P8, R1) |
| C2 | Open-set speaker identification as an overlay on the diarization, with a calibrated operating point at ≈ 1 % watchlist false-accept rate that transfers to held-out corpora | §3.3; `pyannote_work/experiments/trials/p44_heldout_assessment.json` | final (P8) |
| C3 | Speaker-count guards improve exact-count rate on VoxConverse without DER regression and are byte-neutral elsewhere | §3.4 | final (P8) |
| C4 | End to end with the same Whisper large-v3 model, our word-assignment pipeline is **1.81× faster** than whisperX + pyannote 3.1 (33.7 vs 61.1 s per audio hour on the public 6-file speed tier) and attributes speech better on AliMeeting and level on AISHELL-4: cpCER 43.6 / 43.3 / 30.3 vs 47.3 / 46.1 / 30.2 on AliMeeting Eval / Test / AISHELL-4 test, with about half the attribution cost on AliMeeting (Δcp +4.5 / +4.8 vs +10.2 / +9.3; AISHELL-4 +3.2 vs +4.1). Running Whisper on merged diarized turns instead (our cascade) is better still on AliMeeting (cpCER 39.4 / 41.2) and level on AISHELL-4 (30.6). On 40–50 s clips the ranking holds: cpCER 47.2 / 47.5 / 32.5 vs 51.8 / 51.7 / 34.1 | §5.1, §5.2, §5.4 | **supported** (whole meetings and clips) |
| C5 | With speaker registration the identification overlay costs about one point over anonymous attribution (Δsa − Δcp ≈ +0.8 / +1.1 / 0 to +0.5 on AliMeeting Eval / Test / AISHELL-4), identifies 24/25, 58/60 and 110/116 speakers from 20 s headset or far-field enrollment, and produces **zero false accepts** with up to 25 extra enrolled strangers (1 of 4,866 impostor pairs above the operating point when speaker identities are global, and that one was not assigned) | §5.3 | **supported on whole meetings**; on 40–50 s clips the overlay stays free of false accepts but costs much more (Δsa +16 to +21 vs Δcp +8 to +9), because a short clip yields weak speaker centroids; N_ov = 50 pending the roster-cap merge |
| C6 | On the 40–50 s clip protocol of SpeakerLM, our cascade's Δcp is competitive with the strongest cascaded baseline they report (DiariZen-large + Paraformer, Δcp 1.90 on AliMeeting-Eval) | §5.2, §5.5 | **not supported**: with the fork's diarization the Paraformer cascade's clip Δcp is +8.8 / +8.7 / +5.4, against +1.3 / +1.7 / +2.0 for our own DiariZen-large run and the reported +1.90 / +2.76. community-1 clusters poorly on 40–50 s of audio (clip DER 23.7 vs 14.4, exact count 47 % vs 77 % on Eval); on whole meetings its Δcp is +1.0 / +1.0 / +1.9 |

## 2. Systems under test

All systems run on one machine (RTX 5090 32 GB, Windows 11, Python 3.11.2, CUDA 12.8 wheels, torch 2.8.0).
Two virtual environments: *pinned* (whisperX 3.8.6, faster-whisper 1.2.1, ctranslate2 4.8.1, pyannote.audio fork
= 4.0.7 + our changes) and *baselines* (pyannote.audio 3.1.1 as shipped by DiariZen, diarizen @844f5555,
funasr 1.4.16). Freezes: `docs/venv_baselines_freeze.txt`, `pyannote_work/backup/venv_wx38_freeze.txt`.

| id | ASR | diarization | attribution | registration | venv |
|---|---|---|---|---|---|
| `ours-wordassign` | faster-whisper large-v3 fp16, `BatchedInferencePipeline` batch 16, word timestamps | community-1 fork (fast path, seg batch 128; V2 guards off) | word → speaker by max overlap with the exclusive diarization, nearest-segment fill ≤ 1 s, previous-speaker fallback; turns split at same-speaker gaps > 1 s | `Identify` overlay: Hungarian exclusive matching on cluster centroids, raw-cosine threshold 0.6228 (far1 operating point), confidence from `calib_v1` | pinned |
| `ours-wordassign-vadfilter` (ablation) | as above but faster-whisper's built-in `vad_filter` | same | same | same | pinned |
| `ours-segasr-para` | Paraformer-large (FunASR, batch 32) per diarized span | same | adjacent same-speaker turns with gap ≤ 1 s merged into one span; span = turn | same | mixed |
| `ours-segasr-whisper` | faster-whisper large-v3 fp16, sequential per span | same | same spans | same | pinned |
| `whisperx-pyannote31` | whisperX 3.8.6: large-v3 fp16 batch 16 + wav2vec2 alignment (zh + en models) | `pyannote/speaker-diarization-3.1` | whisperX `assign_word_speakers` (no nearest fill) | none | pinned |
| `whisperx-community1` | same | community-1 stock (fork with all flags off ≡ 4.0.7, byte-verified) | same | none | pinned |
| `diarizen-large-para` | Paraformer-large per span | DiariZen `wavlm-large-s80-md-v2` (decision D9) | same merged spans | none | baselines |
| `diarizen-large-whisper` | faster-whisper per span | same | same merged spans | none | mixed |

**Cascade segmentation.** Per-turn ASR was tried first: the fork emits many sub-0.3 s turns (32 / 31 / 21 % of spans on the
three corpora, left empty) and per-span Whisper collapses on short far-field cuts (CER 52.9 on one meeting), so every
cascade merges adjacent same-speaker turns with a gap ≤ 1 s before ASR. The per-turn Paraformer runs are kept as a
sensitivity note in §5.1. Whisper cascades were run on AliMeeting Eval only (plus the two whole-meeting addenda queued
in D2) because sequential per-span Whisper is slow.

**pyannote 3.1 vs community-1.** community-1's segmentation weights are tensor-identical to `pyannote/segmentation-3.0`
(54/54 tensors) and its embedding weights to `wespeaker-voxceleb-resnet34-LM` (218/218); the two pipelines differ only in
clustering (agglomerative on centroids vs VBx with PLDA). The whisperX runs confirm it: per-frame speech activity differs
by 0–41 frames per file, so the DER gap between the two baselines (§5.0) is clustering-only. The production replica is
therefore the same acoustic front end as our fork with a weaker clustering and a 2.6× slower embedding path.

`whisperx-pyannote31` replicates the production Chinese endpoint (`backup/current_methods/whisperX_transcribe_audio_chinese.py`)
except: stock word–speaker assignment instead of the production 2 s merge rule, no min/max-speaker cap (production
uses 1/5), no target-snippet prepend or relabelling, alignment models loaded once.
All systems run **unconstrained** in speaker count (lead decision).

**Chunking in `ours-wordassign`.** faster-whisper's batched pipeline normally transcribes only the regions its silero VAD keeps;
on a quiet far-field meeting (R8001_M8004, −35 dBFS, 95 % speech) that kept 57.8 % of the reference speech at the default
threshold. Our runner instead uses the VAD frame probabilities only to choose cut points and transcribes ≤ 30 s clips that
cover the whole file (`wpf/chunking.py`); the plain behaviour is kept as the `-vadfilter` ablation.

Software versions still current at the time of writing: pyannote.audio 4.0.7 (latest release), whisperX 3.8.6
(latest release), faster-whisper 1.2.1.

## 3. The fork: what changed and what was verified (summary of `pyannote_work/REPORT.md`)

### 3.1 Speed
Levers: decode/downmix/resample once per file; one ResNet-trunk forward per 10 s chunk with masked statistics
pooling for the three speaker slots; inactive chunks skipped; one device-to-host copy; segmentation batch 128.
Paired same-session benchmark (P8, `pyannote_work/experiments/paired_speed_benchmark.json`; interleaved A/B, 1 warm-up + 5
measured runs each, CUDA-synchronised; measured on the **original 7-file tier, 2.95 h, which included one private
recording**): 24.53 → 9.25 s per audio hour, **2.65× median, bootstrap CI95 [2.60, 2.67]**. The paper quotes the
public-tier value from the equal-footing R1 run below instead: stock 23.42 → fork 9.03 s per audio hour, **2.60×** on the 6
public files (2.52 h). Output class:
diarization-output-preserving — RTTM, exclusive RTTM, hard clusters and counts identical on 510/510 files
(VoxConverse dev+test, AMI dev+test, AISHELL-4 test, AliMeeting eval); embedding drift ≤ 5e-6 is a cuDNN
batch-position effect also present in stock 4.0.7; `fast_embeddings=False` is bit-exact with 4.0.7.
**Long-file check (E9, 2026-10-28, `20261028-1035_p10_longfile_public/rttm/`, a 2.52 h single file made by
concatenating the 6 public speed-tier files, 14 speakers, 2,616 RTTM lines; it replaces the 2.95 h file of R4,
2026-10-27, which contained the private recording and gave the same result, 1 of 3,061 lines).** The fast embedding
path at segmentation batch 32 is byte-identical to stock on this file, as are PR #2048 and PR #1996. Lever E is not: at
segmentation batch 128 one segment boundary moves by 17 ms (one segmentation frame; 1 of 2,616 lines, same speaker,
start +17 ms, end unchanged), with the legacy embedding path at batch 128 reproducing the same single difference and
the legacy path at batch 32 byte-identical (`rttm/lead_diag/diag.json`, `experiments/_e9_longfile_diag.py`). E was
"bit-exact" on the probe files and on all 510 corpus files (≤ 50 min); on very long inputs it is output-preserving up
to one frame of boundary jitter, and the identity claim for the embedding levers (B–D) stands at 2.5–3 h as well.

**Relationship to upstream work (disclosure).** The core of lever B — one WeSpeaker trunk forward per chunk with the
speaker masks applied only at statistics pooling — is not our idea alone. It appears in three open pyannote-audio
contributions that were neither merged nor released as of 2026-10-20 (latest release 4.0.7, 2026-06-30): PR #1996
(leochiodi, 2026-03-25: fast path for in-memory input, inactive-pair skipping, optional fp16 autocast; reported on an
H100 for one 57-min file: embedding stage 52 → 20 s in fp32, ≈ 10 s with fp16; marked stale by the bot on 2026-09-22),
PR #2048 (YUNGC0DE, 2026-08-14: stacked masks with a capability probe; reported on Apple M3: whole pipeline 2.4–2.7× on
MPS, 3.1–4.1× on CPU, outputs identical) and Issue #2050 / PR #2051 (happyarts, 2026-08-26: independent rediscovery,
VoxConverse dev 216 files on M1 Max, DER 7.18 % identical on every file, 47.1 → 21.4 min ≈ 2.2×, max embedding
difference 2.3e-6). Our plan recorded #1996, #2048 and #1992 before implementation (PLAN §4.2, 2026-08-30) and reused
their dispatch structure and active-pair filtering; Issue #2050 was not known to us. What our fork adds on top of the
shared idea: decode/resample once per file (lever A; stock re-decodes per chunk, so file-path input gains ≈ 11×, which
#1996 does not address because its fast path requires in-memory input), a zero-copy `unfold` view instead of #1996's
pre-sliced waveform tensor (≈ 9 GB for 4 h of audio), skipping whole chunks with no active speaker, GPU-resident masks
with a single device-to-host copy, an fp32 filterbank guard (fp16 on the filterbank produced NaN on our hardware),
segmentation batch 128, and output-identity verification on 510 files across six corpora with a characterisation of the
cuDNN batch-position effect. The speed contribution of this work should be read as an independent implementation with
stronger verification and two extra levers, not as a new idea.

**Equal-footing measurement (R1, `pyannote_work/experiments/20261021-0033_p10_upstream_pr_comparison_public/`, the
public-tier re-derivation of `20261021-0033_p10_upstream_pr_comparison/`, §4.5).** Both PR
patches apply cleanly to the 4.0.7 tag (their preimage blobs are the 4.0.7 blobs; 0 hunks adapted). Same protocol as
§5.4 (public speed tier, 6 files / 2.52 h, warm in-memory, 5 passes, quiet GPU, outputs identical across passes), plus one
instrumented pass per variant whose forward-call counters prove which code path ran:

| variant | in-memory s/h [CI95] | speed-up | stage split seg / emb / clustering | file-path s/h | torch peak / nvidia-smi over idle | RTTM identical to stock (10 files: 6 tier + 4 smoke) |
|---|---|---|---|---|---|---|
| stock 4.0.7 | 23.42 [22.97, 23.93] | 1.00× | 1.68 / 19.70 / 1.22 | 109.8 | 1.6 GB / +3.1 GB | reference |
| PR #2048 | 12.93 [12.46, 13.26] | 1.81× | 1.69 / 9.30 / 1.19 | 99.0 | 0.5 GB / +1.3 GB | 10 / 10, ΔDER 0 |
| PR #1996 fp32 | 10.76 [10.19, 11.23] | 2.18× | 1.67 / 6.82 / 1.26 | 110.1 (fast path needs in-memory input) | 7.3 GB / +10.3 GB | 10 / 10, ΔDER 0 |
| PR #1996 fp16 | 6.05 [6.00, 6.32] | – | 1.69 / 3.48 / 0.32 | 109.6 | 7.3 GB / +9.7 GB | **0 / 10**: all embeddings NaN, DER 56.4 vs 16.6 |
| fork, segmentation batch 32 | 9.87 [9.14, 10.43] | 2.37× | 1.72 / 6.17 / 1.27 | 10.2 | 1.7 GB / +2.9 GB | 10 / 10, ΔDER 0 |
| **fork, segmentation batch 128** | **9.03** [8.35, 9.51] | **2.60×** | 0.96 / 6.19 / 1.25 | **9.3** | 1.7 GB / +3.2 GB | 10 / 10, ΔDER 0 |

Reading: on the embedding stage alone, at equal segmentation batch, the three exact implementations rank stock 19.7 →
#2048 9.3 (one trunk forward per 10 chunks, but still one `Audio.crop` per chunk and no inactive skipping) → #1996 6.8
(pre-sliced tensor, per-pair pooling loop) → fork 6.2 (272 trunk forwards for 8,577 active chunks, 447 of the tier's
9,024 chunks skipped as inactive, stacked-mask pooling). All three exact variants are byte-identical to stock on every file; their
embeddings differ from stock by ≤ 7.4e-6 (1 − cos ≤ 5.2e-11), the cuDNN batch-position effect, which is therefore
inherent to every shared-trunk implementation and not specific to ours. The decisive differences are elsewhere:
(i) **file-path input**, the default API: #1996 falls back to the legacy path (110.1 s/h, same as stock at 109.8) and #2048 still
decodes per chunk (99.0), while the fork's decode-once lever gives 9.3 s/h, an 11.8× gain that neither PR has;
(ii) **memory**: #1996 keeps every chunk's trunk output on the GPU until pooling, so its peak grows with file length
(1.9 GB at 4 min, 7.3 GB at 50 min); the fork stays at 1.7 GB and #2048 at 0.5 GB; (iii) **fp16**: #1996's optional
autocast wraps the filterbank, which produces non-finite features on this hardware (torch 2.8.0+cu128): every embedding
is NaN, speaker counts collapse to 1–2 and DER rises from 16.6 to 56.4, so its 6.05 s/h is the speed of a broken
pipeline. The fork has no fp16 option at all (verified in R4: no precision parameter or autocast in the pipeline or the
embedding wrapper); R1's diagnostic shows that the trunk under autocast on an fp32 filterbank stays finite
(1 − cos 2.1e-6), so a future option would have to place the boundary there, which is exactly the lesson of #1996's
failure. Stock and fork numbers reproduce §5.4 within 0.16 s/h (23.42 vs 23.58; 9.03 vs 9.17).
Speed-ups are computed from unrounded medians.

**Reproduction (three full runs on an idle GPU: `20261021-0033_…`, `20261021-1839_…`, `20261021-1941_…`, each with
its `_public` re-derivation; the third
run's two fork blocks were completed by a resume at 00:01 on 2026-10-22 after the GPU had become busy at the end of
the run; every block passed the quiet-gate).** Every qualitative finding reproduces in all three runs: all exact
variants identical to stock on 10 / 10 files with ΔDER 0; PR #1996 fp16 0 / 10 with DER 56.39 vs 16.58 to the same
decimals; ranking and file-path gap unchanged (fork 9.3–9.9 s/h on file-path input vs 99–124 for the PRs and 108–110
for stock). Medians over the three runs (public tier): stock 23.20–23.53, #2048 12.76–13.03, #1996 fp32 10.74–11.44, fork seg 128
9.03–9.42, fork seg 32 9.87–10.46, #1996 fp16 6.05–6.67 s/h. Speed-up factors: #2048 1.81–1.82×, #1996 fp32
2.06–2.18×, fork seg 128 2.48–2.60×, fork seg 32 2.25–2.37×. Run-to-run spread is 1.4 % for stock, 2.1 % for #2048 and
≤ 7 % for the trunk-bound variants, whose embedding stage is most sensitive to residual GPU activity from resident
desktop applications (4.0–4.8 GB of device memory held by other processes in every run). The tables above quote the
first run; the ranges are the honest precision. A daytime attempt (`20261021-1440_…`) is kept as a negative control:
with interactive desktop load the gate skipped three blocks and the PR variants measured 10–14 % slower, so only
idle-GPU runs are cited.

### 3.2 Baseline reproduction and scorer validation
Stock 4.0.7 reproduces the model card within tolerance: VoxConverse test DER 11.14 (card 11.2), AMI test 17.05
(17.0), AISHELL-4 test 11.73 (11.7), AliMeeting eval 20.43 (20.3). The harness scorer matches NIST
`md-eval-22.pl` exactly in both overlap modes on 10 files.

### 3.3 Speaker identification
Enrollment (`Voiceprint`): 3 s / 1.5 s windows through the same embedding wrapper as diarization, clean-frame
masking from the segmentation model, outlier rejection, centroid + PLDA statistics, versioned `PYVP` transport.
Backend selection on frozen trial lists (~1.6 M trials): raw cosine beat chunk-aggregated cosine, LDA-cosine and a
two-covariance PLDA LLR on minDCF(0.05) and min-Cllr on both within-file tuning lists (VoxConverse dev, AISHELL-4
train). Calibration `llr = 18.0196·cos − 6.1517`, fit on those two lists plus the LibriSpeech test-clean anchor list
(10,000 trials; deployable provenance: CC-BY-4.0 / CC-BY-SA-4.0 sources); actual Cllr
within 0.05 of min-Cllr on tuning and within 0.013 on held-out AMI, AliMeeting eval and AISHELL-4 test.
Operating point ≈ 1 % watchlist-level FAR at N ≤ 10, 20 s enrollment: raw cosine 0.6228 (achieved FAR 0.99 %,
FRR 21.2 % on tuning; FAR ≤ 0.10 % on every held-out list including N = 25/50 stress).

### 3.4 Speaker-count guards
`VBxClusteringV2` (`min_cluster_mass=2`, `min_cluster_duration=3.0 s`, orphan re-assignment): VoxConverse dev
exact-count 63.89 → 64.81 %, DER −0.005 (CI [−0.018, −0.001]); byte-neutral on AMI, AISHELL-4 and AliMeeting;
VoxConverse test exact-count 46.98 → 47.41 %. Not enabled by default in the end-to-end systems (§2) because the
guards do not address the target-domain failure mode (§6).

## 4. End-to-end benchmark protocol

### 4.1 Corpora
| corpus | files | hours | speakers/file | language | audio | licence | use |
|---|---|---|---|---|---|---|---|
| AliMeeting Eval | 8 | 4.0 | 2–4 | zh | far-field 8-mic array, channel 0 | CC-BY-SA-4.0 | SpeakerLM comparison point |
| AliMeeting Test | 20 | 10.78 | 2–4 | zh | same | CC-BY-SA-4.0 | larger held-out |
| AISHELL-4 test | 20 | 12.7 | 5–7 | zh | far-field array, channel 0 | CC-BY-SA-4.0 | SpeakerLM "AISHELL4-Eval" |
| private (2 consumer recordings, 1.4 h, zh + en) | – | – | – | – | – | private | **outside every benchmark and the paper** since 2026-10-28 (E9): removed from the speed tier (§4.5), no accuracy labels (§5.6) |

References: far-field TextGrids (utterance text + speaker tier) → normalised per-utterance JSONL (§4.4): AliMeeting Eval
8 files / 6,457 utterances / 81,005 tokens; AliMeeting Test 20 / 16,358 / 209,075; AISHELL-4 test 20 / 10,541 / 180,659
(31 utterances containing only non-speech marks dropped). Per file, the TextGrid speaker set equals the RTTM speaker set
and the registration roster.
AliMeeting speaker ids are corpus-global (`SPKxxxx`); AISHELL-4 ids are per meeting (limitation, §6).
Enrollment audio: AliMeeting headset recordings cut by the wearer's own RTTM (independent channel, same session)
and, for all corpora, same-meeting far-field reference cuts (first 20 s of that speaker's speech, excluded from
scoring). Data preparation: `wpf/eval/refs.py`, `pyannote_work/eval/tools/prep_{alimeeting,aishell4}.py`.

### 4.2 Conditions
- **Whole meeting** (primary, realistic): each file processed end to end.
- **Clips** (SpeakerLM-comparable, protocol v2): contiguous non-overlapping clips whose target length is drawn from
  U(40, 50) s with a fixed seed; each boundary is then moved to the nearest point where no reference utterance of any
  speaker is active, within 35–55 s, so **no utterance is ever split** (`wpf/eval/clips.py build --align utterance`;
  manifests with sha256 under `pyannote_work/data/_p10/clips_v2/`). AliMeeting Eval 315 clips / 4.17 h, AliMeeting Test
  804 / 10.68 h, AISHELL-4 test 1011 / 12.64 h; 4 AISHELL-4 clips without reference speech are excluded and counted.
  Where no silence exists inside the window, the clip runs to the first silence after 55 s: 34 / 77 / 1 clips, of which
  21 / 52 / 0 exceed 60 s (longest 134 / 199 / 56 s), because AliMeeting has stretches of more than 20 s of continuous
  overlapped speech. Systems process each clip independently.
  *Protocol v1*, cut at fixed lengths regardless of speech, split 12.8 / 13.2 / 15.6 % of the reference tokens across a
  boundary: the whole utterance text was credited to one clip while its audio was split, which charged every system
  spurious deletions and insertions (clip CER 3.6–6.3 points above whole-meeting CER at identical ASR). v1 results are
  kept, marked superseded, and appear only in §5.2 as the illustration of that artefact.
- **No-Regist**: no speaker prior; scored by cpCER.
- **Match-Regist**: every reference speaker enrolled; scored by saCER.
- **Over-Regist**: Match-Regist plus N_ov ∈ {1, 5, 10, 25, 50} extra enrolled speakers who do not speak in the
  audio (deterministic nested draws; AliMeeting Eval caps at 21–23 available extras); scored by saCER. For
  AliMeeting the extras come from other meetings of the same corpus (speaker ids are corpus-global). For AISHELL-4,
  whose ids are per meeting, same-corpus extras turned out to re-enrol the same people under another meeting's label
  (§5.3), so the primary AISHELL-4 extras are AliMeeting Test speakers (far-field enrollment, 60 available); the
  same-corpus variant is reported only as an illustration of that artefact. Manifests (sha256-pinned):
  `pyannote_work/data/_p10/registration/`.
- **Assignment rule** (registration modes): primary = the pre-registered rule of the plan — one-to-one Hungarian
  assignment on all cluster × voiceprint cosines, then reject any assigned pair whose raw cosine is below the operating
  point (0.6228). Ablation = *eligibility-first*: pairs below the operating point are excluded before the assignment.
  The ablation was added after observing, on AliMeeting Eval, that extra voiceprints can act as assignment sinks and
  re-route a genuine match to a lower-scoring cluster; it is labelled post hoc.

### 4.3 Metrics (`wpf/eval/sdr_metrics.py`)
Tokens: one per CJK character, one per Latin/digit run. **CER**: reference vs hypothesis tokens in time order,
speakers ignored. **cpCER**: per-speaker concatenation, exact minimum over one-to-one speaker matchings (linear
assignment on the padded pairwise edit-distance matrix; unmatched speakers count in full). **saCER**: per-speaker
concatenation aligned by registered name, no permutation; hypothesis speakers not in the reference (unknown
`SPEAKER_XX` or wrong names) count as insertions. **Δcp = cpCER − CER**, **Δsa = saCER − CER** isolate the
attribution cost from the ASR error (SpeakerLM definitions). Pooled = Σ edits / Σ reference tokens; per-file also
reported. DER (collar 0, overlap scored) from the diarization RTTM with the NIST-validated harness scorer.
whisperX baselines are scored on their word-level speaker labels (primary; their VAD-chunk "segments" carry only
a dominant speaker because Chinese output has no sentence punctuation) and on raw segments (secondary).

### 4.4 Text normalisation (`wpf/eval/textnorm.py`), identical for references and all systems
Traditional → Simplified (OpenCC t2s); full-width → half-width; lowercase; Unicode punctuation/symbols removed;
whitespace removed between CJK characters, single spaces between Latin tokens; TextGrid non-speech marks removed
(`<sil> <$> <%> <#> <-> <_> <noise> <unk>`; AISHELL-4 test contains 2,371 such marks, AliMeeting none); digits kept as written (known limitation: numeral spelling differences count as errors).

### 4.5 Speed protocol (C7)
Warm, in-memory (decoded once), CUDA-synchronised, 1 warm-up + 5 measured passes per system on the speed tier
(**6 public files, 2.52 h, English**: AMI test EN2002c, TS3003d, TS3003c — 49.5, 43.6, 42.8 min — and VoxConverse dev
hycgx, qvtia, crixb — 4.2, 6.1, 5.0 min); pooled seconds per audio hour per pass, median over
passes, bootstrap CI95 over files × passes; file-path and cold-start timings reported separately; peak VRAM as PyTorch
`max_memory_allocated` and as `nvidia-smi` device memory over the idle baseline sampled at 1 Hz (CTranslate2 memory is
outside the torch counter). The GPU was verified idle (utilisation ≤ 5 %, no other compute process) before every block
and monitored during every pass; outputs of all passes were checked identical. Runs used for accuracy tables were
executed on a shared GPU and carry no timing claims. Driver: `scripts/speed_protocol.py`.

**Public-only tier (E9, 2026-10-28).** The original C7 / R1 / R3 / R4 runs used 7 files (2.95 h): the 6 public files
above plus one private 25.8-min Mandarin recording (`private_rec_r1`, last file of every pass). Every speed number in this
report and in the paper is now the 6-file public tier. Nothing was re-measured for it: every record stores per-file,
per-pass measurements and each file is processed independently, so the private file was dropped and every statistic
(pooled s/h, medians, bootstrap CI95 with the same scheme and seed, stage splits, per-file medians, torch peaks, RTTM
identity and DER) was recomputed from the same raw measurements by the drivers' own `summarize` / `analyze` functions
(`scripts/public_tier_records.py`; derived records `<original folder>_public/` under `pyannote_work/experiments/`, same
schema plus `derived_from` / `excluded_uris` / `derivation`, each with a re-rendered `summary.md` and a `DERIVATION.md`
whose headline table lists public vs original values). The nvidia-smi device-memory peaks were re-read from the 1 Hz
samples restricted to the public part of every pass. The R4 long file (one concatenated 2.95-h wav) cannot be derived
and was re-run on the 6-file concatenation (2.52 h, `20261028-1035_p10_longfile_public/`, merged into the public R4
record; §3.1 and §5.4). The original 7-file records are
kept as provenance; the public values differ from them by less than 3 % for every headline median — ours-wordassign
33.71 vs 34.54 s/h, whisperX + pyannote 3.1 61.07 vs 61.97, fork diarization 9.17 vs 9.13 and stock 23.58 vs 23.55
(C7); stock 23.42 vs 23.45 and fork 9.03 vs 9.02 (R1); best-patched whisperX / ours 1.449 vs 1.436 (R3); sequential
faster-whisper 250.0 vs 256.3 (R4) — and by at most 4.8 % anywhere (R1 file-path pass of PR #2048, 99.0 vs 94.5 s/h;
R4 DiariZen + Whisper cascade 236.5 vs 247.4). The zh warm-up of the original runs decoded the first 60 s of the
excluded file (hycgx + 60 s of `private_rec_r1`); that is procedure, not a measurement, and is left as recorded.

## 5. Results

### 5.0 Diarization alone (DER, collar 0, overlap scored, channel 0, full-file UEM)

| corpus | community-1 stock 4.0.7 = fork fast path (RTTM-identical) | pyannote 3.1 (whisperX run) | DiariZen-large v2 | published |
|---|---|---|---|---|
| AliMeeting Eval (8 files, 4.2 h) | **20.43** (card 20.3) | 23.42 | **11.44** (fa 3.90 / miss 5.23 / conf 2.31) | DiariZen README has no Eval number |
| AliMeeting Test (20 files, 10.8 h) | **21.15** | 22.15 | **10.74** (3.39 / 5.42 / 1.93) | DiariZen README 10.8, same split/channel/collar → Δ −0.06 (validation PASS) |
| AISHELL-4 test (20 files, 12.7 h) | **11.73** (card 11.7) | 11.81 | **11.96** (3.15 / 6.56 / 2.25) | DiariZen README 10.1 was measured on an 8-channel mixdown, not channel 0 |

Exact speaker-count rate: community-1 75 / 90 / 70 %, pyannote 3.1 62 % on Eval, DiariZen v2 50 / 60 / 70 % (every
AliMeeting miss of DiariZen is a +1 over-count). Folders: `20260930-1002_p10_fork_alimeeting_eval`,
`20260930-1004_p10_fork_alimeeting_test`, `20260930-1008_p10_fork_aishell4_test`,
`20260930-0945/0951/1002_p10_diarizen-v2_*_diar`; pyannote 3.1 from the `whisperx-pyannote31` runs. On AliMeeting the
nine-point DER gap between community-1 and DiariZen is the dominant factor behind every attribution difference below;
on AISHELL-4 the three diarizers are within 0.3 points.

### 5.1 Whole-meeting, no registration (D1; 20 cells, 0 failures)

Pooled over each corpus; CER / cpCER / Δcp in percent, DER from the system's own RTTM. Words view for the word-level
systems, segments view for the cascades. Folders `pyannote_work/experiments/20261001-<HHMM>_p10_<system>_<corpus>-<subset>_no-regist/`
(`_grid_d1_summary.md` has the per-file tables).

| system | ASR engine | AliMeeting Eval CER / cpCER / Δcp | AliMeeting Test | AISHELL-4 test |
|---|---|---|---|---|
| **ours-wordassign** | Whisper | 39.09 / **43.60** / +4.51 | 38.45 / **43.27** / +4.82 | 27.08 / **30.30** / +3.22 |
| whisperx-pyannote31 (production replica) | Whisper | 37.13 / 47.31 / +10.18 | 36.79 / 46.08 / +9.29 | 26.06 / 30.16 / +4.11 |
| whisperx-community1 | Whisper | 37.13 / 44.36 / +7.23 | 36.79 / 44.20 / +7.40 | 26.06 / 30.12 / +4.06 |
| ours-wordassign-vadfilter (ablation) | Whisper | 45.71 / 49.65 / +3.95 | 44.37 / 48.74 / +4.37 | 27.03 / 30.40 / +3.37 |
| **ours-segasr-whisper** (cascade) | Whisper | 37.85 / **39.43** / +1.58 | 38.62 / **41.16** / +2.53 | 28.74 / 30.57 / +1.83 |
| diarizen-large-whisper (cascade) | Whisper | 37.69 / 36.55 / −1.14 | not run | not run |
| **ours-segasr-para** (cascade) | Paraformer | 28.40 / **29.44** / +1.05 | 30.23 / **31.21** / +0.97 | 19.94 / **21.81** / +1.87 |
| diarizen-large-para (cascade) | Paraformer | 28.50 / 24.77 / −3.73 | 28.86 / 25.30 / −3.56 | 19.73 / 20.31 / +0.58 |

Reading the table:
- **Same engine, same diarizer, different attribution** (`ours-wordassign` vs `whisperx-community1`, both community-1
  diarization): our word assignment cuts the attribution cost from +7.2 / +7.4 / +4.1 to +4.5 / +4.8 / +3.2. Against the
  production replica (pyannote 3.1 clustering) the gap doubles on AliMeeting.
- **whisperX transcribes 2 CER points better** than our chunking on AliMeeting (37.1 vs 39.1) at identical Whisper
  weights and batch size; its chunks come from a pyannote-segmentation VAD, ours from silero cut points with full coverage.
  Both are deletion-dominated on far-field Mandarin (ours: 54.0 k hypothesis tokens for 81.0 k reference tokens,
  27.5 k deletions / 3.7 k substitutions / 0.5 k insertions). The chunking difference is an open ablation (§6).
- **The VAD-filter ablation** costs +6.6 / +5.9 CER points on AliMeeting (quiet far-field audio; the built-in VAD keeps
  72–98 % of the audio) and nothing on AISHELL-4.
- **Cascades beat word assignment with the same engine on AliMeeting**: Whisper on merged diarized spans reaches cpCER
  39.4 / 41.2 on Eval / Test (Δcp +1.6 / +2.5) against 43.6 / 43.3 for word assignment, because each span is
  single-speaker by construction and the ASR never sees overlapped neighbours. On AISHELL-4, where overlap is lower,
  the two are level (30.6 vs 30.3; the cascade's CER is 1.7 points worse, its Δcp 1.4 points better). The cascade is the
  better Whisper-based configuration for overlap-heavy meetings; word assignment keeps word timestamps and uses the
  batched ASR path (the sequential per-span Whisper cascade was not part of the speed protocol, so no speed comparison
  is made). Folders `20261001-0422_…_alimeeting-eval`, `20261004-0224_…_alimeeting-test`,
  `20261004-0317_…_aishell4-test` (`*_p10_ours-segasr-whisper_*_no-regist`).
- **With Paraformer** the ASR error drops by ten points and community-1's attribution cost is about one point. The DiariZen
  cascade's negative Δcp is legitimate: CER concatenates in start order, which interleaves overlapping speakers, so cpCER
  (per-speaker concatenation) can be lower than CER. Attribution cost is read from cpCER differences between systems
  sharing an engine: DiariZen's cascade is 4.7 / 5.9 / 1.5 cpCER points better than ours, tracking its DER advantage.
- Sensitivity (per-turn spans instead of merged, Paraformer, Eval): ours 27.36 / 29.25 / +1.89, DiariZen 26.60 / 24.18 /
  −2.42 (`20260930-19*_p10_*`, status superseded). whisperX "UNKNOWN" words: 140 / 419 / 357 (≤ 0.28 %); whisperX
  segments view (dominant speaker per VAD chunk): cpCER 65.3 / 65.3 / 37.9 for pyannote 3.1.

### 5.2 Clips (protocol v2, utterance-aligned), no registration (D2v2; 21 cells, 0 failures)

Each clip is processed independently; pooled over all clips of a corpus. DER (collar 0, overlap scored) from
`wpf/eval/der.py`, validated against the harness scorer to 0.00 on three whole-meeting runs. Folders
`pyannote_work/experiments/20261004-*_p10_<system>_<corpus>-<subset>_no-regist_clips2/`; summary
`_grid_d2v2_summary.md`.

| system | ASR | AliMeeting Eval CER / cpCER / Δcp | AliMeeting Test | AISHELL-4 test |
|---|---|---|---|---|
| **ours-wordassign** | Whisper | 38.90 / **47.24** / +8.34 | 38.16 / **47.52** / +9.36 | 26.89 / **32.55** / +5.66 |
| whisperx-pyannote31 (production replica) | Whisper | 37.25 / 51.82 / +14.57 | 37.45 / 51.70 / +14.25 | 26.30 / 34.06 / +7.76 |
| whisperx-community1 | Whisper | 37.25 / 48.40 / +11.15 | 37.45 / 49.17 / +11.72 | 26.30 / 32.69 / +6.39 |
| ours-segasr-whisper (cascade) | Whisper | 37.78 / 46.00 / +8.22 | not run | not run |
| ours-segasr-para (cascade) | Paraformer | 29.16 / 37.93 / +8.77 | 30.95 / 39.68 / +8.73 | 19.58 / 24.93 / +5.35 |
| **diarizen-large-para** (cascade) | Paraformer | 28.83 / **30.12** / +1.29 | 29.04 / **30.73** / +1.69 | 19.35 / **21.31** / +1.96 |

Clip diarization, DER / exact speaker-count rate: community-1 fork 23.72 / 47 %, 24.48 / 53 %, 12.89 / 58 %;
pyannote 3.1 27.71 / 41 %, 27.91 / 48 %, 14.45 / 57 %; DiariZen v2 14.42 / 77 %, 14.26 / 78 %, 12.36 / 67 %. The
reference counts every speaker with at least one token in the clip, so short backchannels make exact counts harder.

Reading the table:
- **The boundary fix worked**: clip CER is within 0.8 points of whole-meeting CER for every system (v1: 3.6–6.3 points
  higher). Under v1 every cpCER was 2.6–7.0 points higher and the ranking was the same.
- **Clips are harder to attribute than whole meetings for every system**, not easier: Δcp roughly doubles (ours +8.3 /
  +9.4 / +5.7 vs +4.5 / +4.8 / +3.2 whole). Each clip gives the diarizer 40–50 s of audio, so short-speaking participants
  get no cluster of their own and clusters merge (community-1 under-counts on 50 % of AliMeeting clips).
- **The Whisper-system ranking holds**: our word assignment beats both whisperX baselines on AliMeeting (47.2 / 47.5 vs
  48.4 / 49.2 for whisperX + community-1 and 51.8 / 51.7 for production) and ties whisperX + community-1 on AISHELL-4
  (32.55 vs 32.69). The cascade gain over word assignment shrinks on clips (46.0 vs 47.2 on Eval).
- **DiariZen dominates on clips with Paraformer**: its cascade's attribution cost stays at +1.3 / +1.7 / +2.0 while the
  fork's rises from about +1 on whole meetings to +8.8 / +8.7 / +5.4. On short audio the diarizer decides the result;
  the fork's VBx clustering needs more audio per speaker than 40–50 s provides. This is the main weakness the
  benchmark exposes, and it does not appear at the whole-meeting level.

### 5.3 Registration (ours-wordassign + Identify overlay) — whole meetings (64 cells) and clips (128 cells)

Reuse protocol: identification is an overlay on an unchanged diarization, so every registration cell re-scores the
no-registration run's saved cluster centroids (`<uri>.centroids.npz`) against the enrolled roster; the RTTM is copied
byte for byte and the equivalence with direct runs was verified bit-exactly. Enrollment:
20 s per speaker, headset = the wearer's own channel cut by their RTTM; far-field = the first 20 s of that speaker's
reference speech in the far-field mix, excluded from scoring. Primary assignment rule = post-filter (§4.2).

| corpus | enrollment | N_ov | CER | cpCER | saCER | Δsa | identified | false accepts | impostor pairs ≥ 0.6228 |
|---|---|---|---|---|---|---|---|---|---|
| AliMeeting Eval | headset | 0, 1 | 39.09 | 43.60 | **43.60** | +4.51 | 24 / 25 | 0 | 0 / 0, 0 / 24 |
| AliMeeting Eval | headset | 5, 10, 25, 50* | 39.09 | 43.60 | 44.42 | +5.32 | 24 / 25 | 0 | 0 / 541 (max cosine 0.57) |
| AliMeeting Eval | far-field | 0 … 50* | 39.55 | 44.04 | **44.97** | +5.42 | 24 / 25 | 0 | 0 (max 0.55) |
| AliMeeting Test | headset | 0 … 25 | 38.45 | 43.27 | **44.32** | +5.87 | 58 / 60 | 0 | 0 / 1,500 |
| AliMeeting Test | far-field | 0 … 25 | 38.54 | 43.35 | **49.76** | +11.22 | 55 / 60 | 0 | 1 / 1,500 (0.6475, not assigned) |
| AISHELL-4 test | far-field, extras from AliMeeting Test | 0, 1, 25 | 27.32 | 30.17 | **30.17** | +2.86 | 110 / 116 | 0 | 0 / 2,825 (max 0.58) |
| AISHELL-4 test | far-field, extras from AliMeeting Test | 5, 10 | 27.32 | 30.17 | 30.70 | +3.38 | 110 / 116 | 0 | 0 |
| AISHELL-4 test | far-field, same-corpus extras (artefact) | 5 / 10 / 25 | 27.32 | 30.17 | 40.58 / 41.49 / 63.74 | +13.3 / +14.2 / +36.4 | 105 / 104 / 95 of 116 | 5 / 6 / 15 | 33 / 565, 58 / 1,130, 149 / 2,825 |

\* AliMeeting Eval has only 21–23 other speakers, so N_ov = 25 and 50 enrol all of them. N_ov = 50 on AliMeeting Test and
AISHELL-4 (rosters of 51–57) is blocked by the fork's 50-voiceprint cap until the configurable cap (C1b) is merged.

Reading the table:
- The overlay costs about one point: Δsa − Δcp = +0.0 to +0.8 (Eval headset), +1.1 (Test headset), 0 to +0.5
  (AISHELL-4 with global-id extras). Identification is flat in N_ov: the same speakers are identified at N_ov = 0 and 25.
- **Zero false accepts** in every condition whose extras are genuinely other people. Over 541 AliMeeting Eval, 1,500
  AliMeeting Test and 2,825 AISHELL-4 impostor pairs, one pair reaches the operating point (AliMeeting Test far-field,
  0.6475) and it is not assigned; the largest impostor cosine elsewhere is 0.58.
- Misses are below-threshold rejections, not confusions: on AliMeeting Test far-field, four of the five unidentified
  speakers have enrollment audio that is 91–95 % overlapped by other speakers (candidates score 0.35–0.52); one speaker
  (SPK8032) enrols only with a flagged fallback (clean-frame ratio 0.25, quality 0.34). The headset condition has no
  such case (58 / 60; the two misses are an over-counted meeting where 5 clusters cover 4 speakers).
- **AISHELL-4 same-corpus extras are a label artefact**: the "false accepts" score 0.79–0.93 — the range of genuine
  matches — and 12 of 15 come from the same recording room in another session. AISHELL-4 has no global speaker ids, so
  these are the same people enrolled under another meeting's label. With extras from AliMeeting the identical files
  give 0 false accepts and 0 of 2,825 impostor pairs above threshold.
- **Eligibility-first ablation**: identical identification counts in all 32 whole-meeting pairs; 7 cells improve
  (AliMeeting Eval headset N_ov 5–50: 44.42 → 43.60; AISHELL-4 with AliMeeting extras N_ov 5 / 10: 30.70 → 30.17;
  same-corpus N_ov 5: 40.58 → 40.05), none worsens, largest effect 0.81 points. The affected files are exactly the
  cases where an extra voiceprint acted as an assignment sink for an over-counted cluster.

**Registration on clips** (protocol v2; every clip identified independently against the same 20 s voiceprints; the
roster of a clip = the speakers present in it plus N_ov extras; far-field clips that overlap an enrollment span are
dropped; folders `20261004-*_p10_ours-wordassign_<corpus>-<subset>_<mode>-n<N>-<source>[-eligfirst]_clips2`,
status `_grid_d3_clips2_status.{json,md}`). "Identified" counts speaker-in-clip instances, so every short backchannel
speaker in a clip is a target.

| corpus | enrollment | N_ov | CER | cpCER | saCER | Δsa | identified instances | false accepts | impostor pairs ≥ 0.6228 |
|---|---|---|---|---|---|---|---|---|---|
| AliMeeting Eval | headset | 0 … 50* | 38.90 | 47.24 | 58.73 | +19.83 | 538 / 944 (57 %) | 0 | 0 / 14,838 (max 0.61) |
| AliMeeting Eval | far-field | 0 … 50* | 39.87 | 48.08 | 55.92 | +16.04 | 525 / 865 (61 %) | 0 | 1 / 13,610 (0.63, not assigned) |
| AliMeeting Test | headset | 0 … 25 | 38.16 | 47.52 | 58.82–58.88 | +20.7 | 1,414–1,416 / 2,313 (61 %) | 0 | 1 / 42,800 (0.65, not assigned) |
| AliMeeting Test | far-field | 0 … 25 | 38.03 | 47.46 | 59.16–59.22 | +21.1 | 1,312–1,314 / 2,154 (61 %) | 0 | 6 / 39,750 (max 0.68, none assigned) |
| AISHELL-4 test | far-field, extras from AliMeeting Test | 0 … 25 | 26.88 | 31.80 | 38.14–38.17 | +11.3 | 1,091 / 1,733 (63 %) | 0 | 0 / 29,925 (max 0.59) |
| AISHELL-4 test | far-field, same-corpus extras (artefact) | 25 | 26.88 | 31.80 | 77.21 | +50.3 | 803 / 1,733 | 330 | 1,862 / 29,925 |

Reading the table:
- **Identification remains safe on clips**: zero false accepts in every condition with genuinely foreign extras; 8 of
  140,923 impostor pairs (counted at each condition's largest N_ov) reach the operating point and none is assigned.
  Identification is nearly flat in N_ov (at most two speaker instances change).
- **But it is expensive on clips**: Δsa is +16 to +21 against Δcp +8 to +9 for the same outputs, about 11 points of extra
  cost where whole meetings cost about 1. Three causes, all counted in `ident_stats.json`: 30 / 111 / 176 diarized
  speakers have too little clean speech in their clip for any centroid (`no_embedding`); 96–297 clusters score below the
  operating point (mean rejected cosine 0.50 against 0.77 accepted, and 0.83 accepted on whole meetings) because a
  40–50 s clip yields a noisy centroid; and clusters that merge two people can carry only one name. saCER charges every
  unknown or merged speaker in full, while cpCER can re-pair them.
- The practical reading: identification is reliable when the system sees a whole conversation; for short independent
  clips, centroids should be accumulated across clips of the same session before matching (future work).
- Eligibility-first on clips: never worse; 25 of 32 pairs differ, 23 improve by at least 0.005 points, at most 0.24.

### 5.4 Speed, end to end (C7; `20261001-0949_p10_speed_protocol_public/`, the public-tier re-derivation of `20261001-0949_p10_speed_protocol/`)

Warm, in-memory, CUDA-synchronised; 1 warm-up then 5 measured passes over the public speed tier (6 files, 2.52 h; English
AMI test / VoxConverse dev, §4.5; language set per file for every system); pooled seconds per audio hour,
median over passes, bootstrap CI95 over files × passes; GPU verified idle before every block and outputs identical
across all passes for every system. VRAM: torch `max_memory_allocated` and `nvidia-smi` device memory over the idle
baseline (the latter includes CTranslate2's beam-search caches, invisible to torch).

| system | ASR | diar. | align./attrib. | **total s/h** | CI95 | torch peak | nvidia-smi over idle |
|---|---|---|---|---|---|---|---|
| **ours-wordassign** | 24.6 | 9.1 | 0.03 | **33.7** | [30.8, 38.3] | 1.7 GB | +12.4 GB |
| ours-wordassign-vadfilter | 20.4 | 9.1 | 0.03 | 29.5 | [25.6, 35.6] | 1.7 GB | +13.0 GB |
| whisperx-pyannote31 (production) | 18.9 | 23.1 | 19.0 (wav2vec2) + 0.06 | **61.1** | [55.9, 69.1] | 3.2 GB | +14.5 GB |
| whisperx-community1 | 18.8 | 23.3 | 19.1 + 0.06 | 61.2 | [55.8, 69.4] | 3.2 GB | +14.0 GB |
| ours-segasr-para (sum of two runs) | 2.4 | 9.2 | – | **11.6** | [10.5, 12.5] | 1.7 / 1.6 GB | +3.2 / +2.5 GB |
| diarizen-large-para (sum of two runs) | 2.8 | 56.2 | – | 59.0 | [58.1, 59.6] | 11.2 / 1.6 GB | +17.0 / +2.8 GB |

Diarization alone: fork fast path **9.17** [8.46, 9.67]; community-1 stock 23.58 (2.57×); pyannote 3.1 23.33 (2.54×);
DiariZen v2 56.15 (6.12×, 11.2 GB). File-path input adds 0.07 s/h (ours, soundfile) and 0.6 s/h (whisperX, ffmpeg
subprocess). Cold start to first result on a 49.5-min meeting: ours 43.4 s (model load 9.9 s), whisperX 70.0 s
(load 11.3 s); whole tier cold including load 38.5 vs 67.2 s/h. Our ASR stage is slower than whisperX's (24.6 vs
18.9 s/h, of which 4.5 s/h is silero chunk planning) because full-coverage chunking transcribes the whole file while
whisperX's VAD skips 2–28 % of it; the end-to-end advantage (1.81×) comes from the diarization (2.6×) and from needing
no wav2vec2 alignment pass (19.0 s/h) for word timestamps. Paraformer cascades are the fastest configuration measured:
our diarization plus Paraformer at 11.6 s/h is 5.3× faster than production and 5.1× faster than the DiariZen cascade.

**Would the upstream PRs close the gap? (R3, `20261023-1249_p10_whisperx_with_prs_public/`, same protocol, quiet GPU
before every block, 5 passes, outputs identical across passes and byte-identical to the unpatched stacks on 6 / 6
files, ΔDER exactly 0).** whisperX hands pyannote in-memory audio, so both PR fast paths engage inside whisperX (proved
by the same forward-call counters as R1):

| stack | ASR | diarization | wav2vec2 alignment + assignment | total s/h [CI95] | vs ours | torch peak |
|---|---|---|---|---|---|---|
| whisperX + pyannote 3.1, stock 4.0.7 | 18.60 | 23.07 | 19.67 | 61.34 [56.18, 69.24] | 1.83× slower | 3.2 GB |
| whisperX + pyannote 3.1 + PR #2048 | 18.59 | 12.69 | 19.81 | 51.03 [45.74, 59.04] | 1.52× slower | 2.1 GB |
| whisperX + pyannote 3.1 + PR #1996 (fp32) | 18.55 | 10.36 | 19.64 | 48.51 [43.27, 56.52] | 1.45× slower | 8.9 GB |
| whisperX + community-1 + PR #1996 (fp32) | 18.58 | 10.58 | 19.54 | 48.64 [43.18, 56.79] | 1.45× slower | 8.9 GB |
| **ours-wordassign** | 24.24 | 9.15 | 0.03 | **33.47** [30.57, 37.88] | – | 1.7 GB |

The PRs remove 10–13 s/h, all of it in the diarization stage (23.1 → 12.7 / 10.4; ours 9.2). The stages the PRs do
not touch, whisperX's ASR (18.6) and its wav2vec2 alignment pass (19.5–19.8), already add up to 38.2 s/h, more than
our whole pipeline, so even a zero-cost diarizer would leave whisperX 1.14× slower than ours. Inside whisperX, PR
#1996's diarization is 1.13× slower than our fork's, matching R1 (10.76 vs 9.03 diarization-only). PR #1996 also
raises whisperX's torch peak to 8.9 GB on the 49.5-min meeting (device memory +21.2 GB over idle), which would not fit a
24 GB card; ours stays at 1.7 GB. Stock and ours reproduce §5.4 within 0.7 % (61.34 vs 61.07; 33.47 vs 33.71).

**Last RTX 5090 measurements (R4, `20261027-0054_p10_last_5090_timings_public/`, NVIDIA driver 610.88 after a system
restart; earlier runs 610.74; same protocol, idle GPU; every block's outputs identical across passes except where
stated).** Sanity: ours 34.75 s/h [31.65, 39.30] (+3.1 % vs C7; the earlier runs gave 33.71 in C7 and 33.47 in R3) and the
fork diarization 9.24 (+0.7 %); the small upward drift coincides with the driver change and is within the reported
precision.

- **Sequential faster-whisper** (`WhisperModel.transcribe`, large-v3 fp16, beam 5, word timestamps): **250 s/h
  [216, 276]** on the speed tier, against 18.9 for whisperX's batched stage and 24.6 for ours. Its outputs differ
  slightly between passes (temperature fallback resamples a few segments), the only non-deterministic stage we
  measured. This replaces the earlier single-run figure measured on two private recordings (dropped).
- **Per-span Whisper cascades** (sequential Whisper on merged diarized spans, sum of separate runs): ours-segasr-whisper
  **175 s/h** [128, 233] = diarization 9.2 + ASR 166; diarizen-large-whisper **237 s/h** [189, 292] = 55.7 + 181. The
  most accurate Whisper-based configuration on AliMeeting (§5.1) therefore costs 5.2× the word-assignment pipeline
  and 2.9× the production stack; it is the configuration for accuracy, not speed. Paraformer cascades do not pay this
  (2.4–2.8 s/h for the ASR stage) because Paraformer batches spans.
- **Long-file scaling** (E9, 2026-10-28, `20261028-1035_p10_longfile_public/`, merged into the public R4 record: one
  2.52 h file = the 6 public tier files concatenated, 14 speakers; 3 measured passes + 1 file-path pass, diarization
  only, driver 610.88, a 5-min quiet window before every block). The R4 run of 2026-10-27 on the 2.95 h concatenation
  that included the private recording gave the same picture (stock 27.6 / #2048 17.0 / #1996 16.4 at 26.0 GB / fork
  13.5 s/h; file path 370–383 vs 13.6) and is kept as provenance only.

| variant | in-memory s/h (3 passes, min–max) | file-path s/h | torch peak / device over idle | identical to stock |
|---|---|---|---|---|
| stock 4.0.7 | 26.6 (26.5–27.0) | 307 | 1.6 GB / +2.9 GB | reference |
| PR #2048 | 15.9 (15.9–15.9) | 297 | 0.5 GB / +1.4 GB | yes |
| PR #1996 fp32 | 14.3 (14.0–14.3) | 307 | **22.2 GB / +26.2 GB (29.0 GB absolute of 32.6)** | yes |
| fork fast path, seg 128 | **12.1** (12.1–12.1) | **12.3** | 1.8 GB / +3.2 GB | one boundary, 17 ms (lever E, see §3.1) |

  Every variant is slower per audio hour on the 2.5 h file than on the 6-file tier (stock 23.4 → 26.6, fork 9.0 → 12.1):
  the CPU agglomerative-clustering step grows super-linearly with the number of embeddings and is untouched by any
  variant. PR #1996 did not run out of memory but came within 3.6 GB of the card's capacity (within 1.5 GB on the
  2.95 h file), confirming that its trunk-output cache grows with file length; the fork stays below 2 GB. On file-path
  input the PRs and stock take 297–307 s/h on the long file while the fork takes 12.3.
- **fp16**: the fork exposes no fp16 or precision option (block skipped), see §3.1.

### 5.5 Comparison with published numbers
SpeakerLM (Yin et al., arXiv 2508.06372 v3, AAAI 2026) reports the following **cascaded baselines** on AliMeeting-Eval,
first far-field channel, **40–50 s clips**, Paraformer-large ASR (CER 21.30 for every cascade). SpeakerLM's own
end-to-end model is not quoted in this report: its code and model weights have not been made available to the public
or to us, so only the cascade baselines it reports are compared, and only on Δcp.

| system (as reported) | cpCER | Δcp |
|---|---|---|
| 3D-Speaker + Paraformer | 24.94 | 3.64 |
| Pyannote 3.1 + Paraformer | 24.45 | 3.15 |
| DiariZen-base + Paraformer | 23.97 | 2.67 |
| DiariZen-large + Paraformer | 23.20 | 1.90 |

AISHELL4-Eval (their name for the test split), same protocol: Pyannote 3.1 + Paraformer cpCER 28.22 (Δcp 5.20),
DiariZen-large + Paraformer 25.78 (Δcp 2.76). Our `*-para` rows in §5.2 use the same ASR and clip protocol and
are the like-for-like comparison; whole-meeting rows are harder (permutation over a 35-minute meeting) and are
the realistic operating condition.

Like-for-like rows (clips, Paraformer-large in every cascade; ours from §5.2):

| system | source | AliMeeting Eval CER / cpCER / Δcp | AISHELL-4 test CER / cpCER / Δcp |
|---|---|---|---|
| Pyannote 3.1 + Paraformer | reported | 21.30 / 24.45 / +3.15 | 23.02 / 28.22 / +5.20 |
| DiariZen-large + Paraformer | reported | 21.30 / 23.20 / +1.90 | 23.02 / 25.78 / +2.76 |
| DiariZen-large v2 + Paraformer | our run | 28.83 / 30.12 / **+1.29** | 19.35 / 21.31 / **+1.96** |
| community-1 fork + Paraformer | our run | 29.16 / 37.93 / +8.77 | 19.58 / 24.93 / +5.35 |

- **The attribution side reproduces**: our DiariZen-large run's Δcp (+1.29 / +1.96) is close to, and slightly below, the
  reported +1.90 / +2.76.
- **CER does not reproduce, and the gap points in opposite directions**: with the same Paraformer-large model our CER is
  7.5 points higher on AliMeeting and 3.7 points lower on AISHELL-4. Differences that would do this include reference
  text preparation and normalisation (fillers, punctuation, Traditional/Simplified), how clips are cut and which
  speech counts, and our per-span segmentation. SpeakerLM's scripts, code and weights are not available (to the public
  or to us), so absolute CER and cpCER are not compared across the two papers; Δcp of the reported cascades is.
- **Our fork does not match the reported pyannote 3.1 cascade on clips** (Δcp +8.8 vs +3.15 on Eval). On our own
  protocol pyannote 3.1 is worse than the fork on clips (whisperX runs, §5.2: Δcp +14.6 vs +11.1 at identical words), so
  the difference is likely protocol rather than clustering, but we did not run pyannote 3.1 + Paraformer to confirm it.

Whole-meeting context (§5.1): with whole meetings the fork's Paraformer cascade has Δcp +1.05 / +0.97 / +1.87, as low as
DiariZen's reported clip figure; the fork's weakness is specifically short audio.

### 5.6 Private target domain — out of scope (E9, 2026-10-28)
Two private consumer recordings (a 56-min Mandarin parent/child recording and the 25.8-min `private_rec_r1`) were used in
early probes and `private_rec_r1` was the seventh file of the original speed tier. They are now **outside every benchmark
in this report and outside the paper**: the speed tier is the 6 public files (§4.5), the sequential faster-whisper
figure is the R4 tier measurement (§5.4), and no accuracy result on them exists or is planned here (no reference
labels). The unscored over-count probe on the parent/child recording (`pyannote_work/experiments/20260930-09*_p10_pc_*`:
stock and fork find the same 9 speakers, three micro-clusters of 15–35 s survive every AHC threshold) remains in the
experiment folders as an engineering note and is not a claim of this report.

## 6. Limitations and threats to validity
- **Clip vs whole-meeting**: SpeakerLM scores 40–50 s clips. In our measurements clips are *harder* to attribute
  than whole meetings for every system (§5.2), and much harder to identify (§5.3). We report both and compare with
  SpeakerLM only on clips, and only on Δcp.
- **Clip construction**: our v2 clips never split an utterance; where no silence falls in the 35–55 s window a clip is
  extended (34 / 77 / 1 clips, up to 199 s on AliMeeting Test). This departs from strict 40–50 s clips. The earlier
  fixed-length clips (v1) split 13–16 % of reference tokens across boundaries and inflated every error rate; they are
  kept only as an illustration.
- **ASR mismatch**: Whisper and Paraformer have different CER on Mandarin meetings; only Δcp/Δsa and the `*-para`
  rows are comparable across ASR engines.
- **whisperX Chinese output has no sentence punctuation**, so its segment view is a dominant-speaker-per-VAD-chunk
  view; we score its word-level labels as the primary view.
- **AISHELL-4 speaker ids are per meeting**: same-corpus Over-Regist extras re-enrol the same people under another
  label (demonstrated in §5.3: impostor cosines 0.79–0.93, same room, other session). AISHELL-4 Over-Regist is
  therefore reported with extras from AliMeeting; the same-corpus rows are an artefact illustration, not a FAR.
- **Far-field enrollment** is same-session audio (SpeakerLM-like), excluded from scoring by span; headset
  enrollment uses the same utterances on an independent channel. Speakers whose first 20 s are > 90 % overlapped
  enrol poorly or need a flagged fallback (one of 201); this is a property of the condition, reported as such.
- **Whisper is deletion-dominated on far-field Mandarin meetings** (CER 37–39 vs Paraformer 28–30); all Whisper-based
  rows inherit this. whisperX's VAD chunking transcribes 2 CER points better than our silero cut points at identical
  weights; replacing the chunker is future work and would benefit every Whisper row equally.
- **The eligibility-first assignment rule is post hoc** (observed on AliMeeting Eval); it is reported as an ablation and
  the pre-registered rule stays primary.
- **DiariZen on torch 2.8** is not a combination its authors validated; its AliMeeting Test DER (10.74) matches the
  published 10.8 under the same conditions, so the baseline is accepted; its AISHELL-4 number is not comparable to the
  README's mixdown result.
- **VRAM**: PyTorch's counter excludes CTranslate2 (Whisper) memory; the nvidia-smi figures are device memory over an
  idle baseline (WDDM gives no per-process numbers).
- **One machine, one GPU**; timings are medians with bootstrap CIs on the speed tier only (2.52 h, 6 public files;
  derived from the original 7-file runs by dropping the private file, §4.5).
- **Paraformer is Mandarin-only**, so its speed rows on the English speed tier are timing-only.
- Digits are not normalised; Traditional/Simplified conversion is dictionary-based.

## 7. Reproducibility
Every number in §5 maps to one experiment folder (`meta.json` with system id, list sha256, clip/registration
manifest sha256, git commits of harness/release repos/fork, pip-freeze sha256, GPU, config hash). Commands:
`README.md` of this repository (systems) and `pyannote_work/eval/README.md` (harness). Frozen artefacts: lists
(`data/*/lists/*.lst` + `.sha256`), clip and registration manifests, trial lists, `calib_v1.json`,
`thresholds_v1.json`.

## 8. Licences and provenance
Code: MIT (fork, following pyannote.audio) and this repository's `LICENSE`. Weights: pyannote community-1
(gated), Whisper large-v3 (MIT, via Systran's CTranslate2 conversion), Paraformer-large (ModelScope), DiariZen
(CC BY-NC 4.0 — research only; baseline use only), wav2vec2 alignment models (per model card). Corpora:
AliMeeting and AISHELL-4 CC-BY-SA-4.0 (derived calibration artefacts inherit CC-BY-SA-4.0), VoxConverse,
AMI, LibriSpeech CC-BY-4.0. Nothing gated or non-commercial is redistributed.

## 9. References
- Plaquet & Bredin, "Powerset multi-class cross entropy loss for neural speaker diarization", Interspeech 2023.
- Bredin, "pyannote.audio 2.1 speaker diarization pipeline", Interspeech 2023.
- Yin et al., "SpeakerLM: End-to-End Versatile Speaker Diarization and Recognition with Multimodal Large Language Models", arXiv 2508.06372 (AAAI 2026).
- Han et al., DiariZen (2025); Bain et al., WhisperX (Interspeech 2023); Radford et al., Whisper (2022);
  Gao et al., Paraformer (Interspeech 2022); Yu et al., M2MeT / AliMeeting (ICASSP 2022); Fu et al., AISHELL-4 (Interspeech 2021).
- von Neumann et al., MeetEval (2023) for the cpWER definition.
