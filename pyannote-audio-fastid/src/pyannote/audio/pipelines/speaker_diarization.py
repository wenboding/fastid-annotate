# The MIT License (MIT)
#
# Copyright (c) 2021-2025 CNRS
# Copyright (c) 2025- pyannoteAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Speaker diarization pipelines"""

import functools
import itertools
import math
import textwrap
import warnings
from pathlib import Path
from typing import Callable, Mapping, Optional, Text, Union, Any
from dataclasses import dataclass, field

import numpy as np
import torch
from einops import rearrange
from pyannote.audio import Audio, Inference, Model, Pipeline
from pyannote.audio.core.io import AudioFile
from pyannote.audio.pipelines.clustering import Clustering, VBxClustering
from pyannote.audio.pipelines.speaker_verification import PretrainedSpeakerEmbedding
from pyannote.audio.pipelines.utils import (
    PipelineModel,
    PipelinePLDA,
    SpeakerDiarizationMixin,
    get_model,
    get_plda,
)
from pyannote.audio.pipelines.utils.diarization import set_num_speakers
from pyannote.audio.utils.signal import binarize
from pyannote.core import Annotation, SlidingWindowFeature
from pyannote.metrics.diarization import GreedyDiarizationErrorRate
from pyannote.pipeline.parameter import ParamDict, Uniform


def batchify(iterable, batch_size: int = 32, fillvalue=None):
    """Batchify iterable"""
    # batchify('ABCDEFG', 3) --> ['A', 'B', 'C']  ['D', 'E', 'F']  [G, ]
    args = [iter(iterable)] * batch_size
    return itertools.zip_longest(*args, fillvalue=fillvalue)


@dataclass
class ClusteringArtifacts:
    """Raw output of the clustering step (before any relabeling)

    Cluster indices are the internal 0-based cluster ids: they are aligned with
    `centroids_raw` rows, NOT with `DiarizeOutput.speaker_diarization.labels()`
    (which are renamed to SPEAKER_XX -- or to reference labels when an
    `annotation` is available -- and re-ordered).
    """

    # hard cluster assignment, as returned by the clustering step
    # (num_chunks, local_num_speakers) int array (-2 = throw-away cluster)
    hard_clusters: np.ndarray

    # soft cluster assignment (the higher, the more likely)
    # (num_chunks, local_num_speakers, num_clusters) array
    soft_clusters: np.ndarray

    # cluster centroids as returned by the clustering step, before the
    # re-ordering / zero-padding applied to `DiarizeOutput.speaker_embeddings`
    # (num_clusters, dimension) array, or None (e.g. OracleClustering without embeddings)
    centroids_raw: np.ndarray | None

    # number of "clean" frames (only this speaker is active) per (chunk, speaker),
    # i.e. the quantity `filter_embeddings` uses to select training embeddings
    # (num_chunks, local_num_speakers) int array
    num_clean_frames: np.ndarray

    # diagnostics: at least "num_train_embeddings", "K" (number of clusters)
    # and "min_active_ratio"
    info: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiarizeOutput:
    # speaker diarization
    speaker_diarization: Annotation

    # speaker diarization adapted to downstream transcription
    # (does not contain overlapping speech turns)
    exclusive_speaker_diarization: Annotation

    # one speaker embedding per speaker
    # as (num_speakers, dimension) array
    # sorted in speaker_diarization.labels() order
    speaker_embeddings: np.ndarray | None = None

    # raw clustering artifacts (None when clustering was skipped,
    # e.g. because no speaker is ever active)
    clustering: ClusteringArtifacts | None = None

    # one embedding per (chunk, local speaker) as (num_chunks, local_num_speakers, dimension)
    # array (None when embedding extraction was skipped)
    chunk_embeddings: np.ndarray | None = None


    def serialize(self) -> dict[str, Any]:
        """Serialize diarization output

        Example
        -------
        {
            'diarization': [{
                'start': 6.665,
                'end': 7.165,
                'speaker': 'SPEAKER_00'},
                ...],
            'exclusive_diarization': [{
                'start': 6.665,
                'end': 7.165,
                'speaker': 'SPEAKER_00'},
                ...],
        }
        """

        diarization = []
        for speech_turn, _, speaker in self.speaker_diarization.itertracks(
            yield_label=True
        ):
            diarization.append(
                {
                    "start": round(speech_turn.start, 3),
                    "end": round(speech_turn.end, 3),
                    "speaker": speaker,
                }
            )

        exclusive_diarization = []
        for speech_turn, _, speaker in self.exclusive_speaker_diarization.itertracks(
            yield_label=True
        ):
            exclusive_diarization.append(
                {
                    "start": round(speech_turn.start, 3),
                    "end": round(speech_turn.end, 3),
                    "speaker": speaker,
                }
            )

        return {
            "diarization": diarization,
            "exclusive_diarization": exclusive_diarization,
        }


class SpeakerDiarization(SpeakerDiarizationMixin, Pipeline):
    """Speaker diarization pipeline

    Parameters
    ----------
    legacy : bool, optional
        Return only the diarization output. Defaults to return the full output
        with diarization, exclusive diarization, and speaker embeddings.
    segmentation : Model, str, or dict, optional
        Pretrained segmentation model. 
        See pyannote.audio.pipelines.utils.get_model for supported format.
    segmentation_step: float, optional
        The segmentation model is applied on a window sliding over the whole audio file.
        `segmentation_step` controls the step of this window, provided as a ratio of its
        duration. Defaults to 0.1 (i.e. 90% overlap between two consecuive windows).
    embedding : Model, str, or dict, optional
        Pretrained embedding model. 
        See pyannote.audio.pipelines.utils.get_model for supported format.
    embedding_exclude_overlap : bool, optional
        Exclude overlapping speech regions when extracting embeddings.
        Defaults (False) to use the whole speech.
    plda : PLDA, str, or dict, optional
        Pretrained PLDA.
        See pyannote.audio.pipelines.utils.get_plda for supported format.
    clustering : str, optional
        Clustering algorithm. See pyannote.audio.pipelines.clustering.Clustering
        for available options. 
    segmentation_batch_size : int, optional
        Batch size used for speaker segmentation. Defaults to 1.
    embedding_batch_size : int, optional
        Batch size used for speaker embedding. Defaults to 1.
    der_variant : dict, optional
        Optimize for a variant of diarization error rate.
        Defaults to {"collar": 0.0, "skip_overlap": False}. This is used in `get_metric`
        when instantiating the metric: GreedyDiarizationErrorRate(**der_variant).
    token : str or bool, optional
        Huggingface token to be used for downloading from Huggingface hub.
    cache_dir: Path or str, optional
        Path to the folder where files downloaded from Huggingface hub are stored.
        
    Usage
    -----
    # process audio file
    >>> output = pipeline("/path/to/audio.wav")

    # print diarization
    >>> assert isinstance(output.speaker_diarization, pyannote.core.Annotation)
    >>> for turn, speaker in output.speaker_diarization:
    ...     print(f"start={turn.start:.1f}s stop={turn.end:.1f}s speaker_{speaker}")
    
    # get one speaker embedding per speaker
    >>> assert isinstance(output.speaker_embeddings, np.ndarray)
    >>> for s, speaker in enumerate(output.speaker_diarization.labels()):
    ...     # output.speaker_embeddings[s] is the embedding of speaker `speaker`

    # exclusive diarization is the same as diarization except 
    # that it does not contain overlapping speech segments
    >>> assert isinstance(output.exclusive_speaker_diarization, pyannote.core.Annotation)

    # force exactly 4 speakers
    >>> output = pipeline("/path/to/audio.wav", num_speakers=4)

    # force between 2 and 10 speakers
    >>> output = pipeline("/path/to/audio.wav", min_speakers=2, max_speakers=10)
    """

    def __init__(
        self,
        legacy: bool = False,
        segmentation: PipelineModel = {
            "checkpoint": "pyannote/speaker-diarization-community-1",
            "subfolder": "segmentation",
        },
        segmentation_step: float = 0.1,
        embedding: PipelineModel = {
            "checkpoint": "pyannote/speaker-diarization-community-1",
            "subfolder": "embedding",
        },
        embedding_exclude_overlap: bool = False,
        plda: PipelinePLDA = {
            "checkpoint": "pyannote/speaker-diarization-community-1",
            "subfolder": "plda",
        },
        clustering: str = "VBxClustering",
        embedding_batch_size: int = 1,
        segmentation_batch_size: int = 1,
        der_variant: Optional[dict] = None,
        token: Union[Text, None] = None,
        cache_dir: Union[Path, Text, None] = None,
        fast_embeddings: bool = True,
        embedding_chunk_batch_size: int = 32,
    ):
        super().__init__()

        self.legacy = legacy

        self.segmentation_model = segmentation
        model: Model = get_model(segmentation, token=token, cache_dir=cache_dir)

        self.segmentation_step = segmentation_step

        self.embedding = embedding
        self.embedding_batch_size = embedding_batch_size
        self.embedding_exclude_overlap = embedding_exclude_overlap

        # fast per-chunk embedding path (levers B/C/D) -- default ON on the release branch
        # (diarization-output-preserving, verified on 510/510 files); False keeps the exact
        # pyannote.audio 4.0.7 per-(chunk, speaker) behaviour. `embedding_batch_size`
        # keeps its 4.0.7 meaning and drives only the legacy path; the fast path
        # batches whole chunks with `embedding_chunk_batch_size` (decision 14).
        self.fast_embeddings = fast_embeddings
        self.embedding_chunk_batch_size = embedding_chunk_batch_size

        self.plda = plda
        self._plda = get_plda(plda, token=token, cache_dir=cache_dir)

        self.klustering = clustering

        self.der_variant = der_variant or {"collar": 0.0, "skip_overlap": False}

        segmentation_duration = model.specifications.duration
        self._segmentation = Inference(
            model,
            duration=segmentation_duration,
            step=self.segmentation_step * segmentation_duration,
            skip_aggregation=True,
            batch_size=segmentation_batch_size,
        )

        if self._segmentation.model.specifications.powerset:
            self.segmentation = ParamDict(
                min_duration_off=Uniform(0.0, 1.0),
            )

        else:
            self.segmentation = ParamDict(
                threshold=Uniform(0.1, 0.9),
                min_duration_off=Uniform(0.0, 1.0),
            )

        if self.klustering == "OracleClustering":
            metric = "not_applicable"

        else:
            self._embedding = PretrainedSpeakerEmbedding(
                self.embedding, token=token, cache_dir=cache_dir
            )
            self._audio = Audio(sample_rate=self._embedding.sample_rate, mono="downmix")
            metric = self._embedding.metric

        try:
            Klustering = Clustering[clustering]
        except KeyError:
            raise ValueError(
                f"clustering must be one of [{', '.join(list(Clustering.__members__))}]"
            )

        if issubclass(Klustering.value, VBxClustering):
            # PLAN §6: subclasses of VBxClustering (e.g. VBxClusteringV2) also
            # need the PLDA -- test the class, not the string
            self.clustering = Klustering.value(self._plda, metric=metric)
        else:
            self.clustering = Klustering.value(metric=metric)

        self._expects_num_speakers = self.clustering.expects_num_clusters

    @property
    def segmentation_batch_size(self) -> int:
        return self._segmentation.batch_size

    @segmentation_batch_size.setter
    def segmentation_batch_size(self, batch_size: int):
        self._segmentation.batch_size = batch_size

    def default_parameters(self):
        return {
            "segmentation": {"min_duration_off": 0.0},
            "clustering": {"threshold": 0.6, "Fa": 0.07, "Fb": 0.8},
        }

    def classes(self):
        speaker = 0
        while True:
            yield f"SPEAKER_{speaker:02d}"
            speaker += 1

    @property
    def CACHED_SEGMENTATION(self):
        return "training_cache/segmentation"

    def _ensure_waveform(self, file: AudioFile) -> AudioFile:
        """Normalize `file` to an in-memory mono 16 kHz float32 waveform, once

        Decoding, channel selection, downmixing and resampling happen exactly
        once here (lever A), so that every subsequent `Audio.crop` call (one
        per chunk) hits the fast in-memory branch instead of building a new
        decoder and resampling per chunk. With an already-normalized in-memory
        input this is a no-op.

        The `channel` key is consumed here and popped afterwards in both
        branches: the in-memory branches of `Audio.crop` and `Audio.__call__`
        (core/io.py) re-apply `channel` to the stored waveform, and a stale key
        on the now-mono tensor would yield an empty slice (channel >= 1).

        Accepts `file["waveform"]` as a CPU or GPU torch tensor or a numpy
        array (converted to torch); float64 (or any other dtype) is cast to
        float32; shape is normalized to (1, num_samples).

        Parameters
        ----------
        file : AudioFile
            Processed file.

        Returns
        -------
        file : AudioFile
            Validated file mapping with `file["waveform"]` (1, num_samples)
            mono float32 at the embedding sample rate and `file["sample_rate"]`
            set accordingly; the `channel` key removed.
        """

        # OracleClustering has no embedding model and hence no `_audio` instance
        audio: Optional[Audio] = getattr(self, "_audio", None)
        if audio is None:
            return file

        if isinstance(file, Mapping) and "waveform" in file:
            waveform = file["waveform"]

            # numpy -> torch (before validate_file, which expects a torch tensor)
            if isinstance(waveform, np.ndarray):
                waveform = torch.from_numpy(np.ascontiguousarray(waveform))

            # (num_samples,) -> (1, num_samples)
            if waveform.ndim == 1:
                waveform = waveform[None, :]

            # float64 (or any other dtype) -> float32
            if waveform.dtype != torch.float32:
                waveform = waveform.to(torch.float32)

            file["waveform"] = waveform

        file = Audio.validate_file(file)

        if "waveform" not in file:
            # decode + downmix + resample once
            # (`channel` is honored inside `Audio.__call__`)
            file["waveform"], file["sample_rate"] = audio(file)

        else:
            waveform = file["waveform"]
            sample_rate = file["sample_rate"]
            if (
                waveform.shape[0] != 1
                or sample_rate != audio.sample_rate
                or file.get("channel", None) is not None
            ):
                # select channel + downmix + resample once
                file["waveform"], file["sample_rate"] = audio.downmix_and_resample(
                    waveform, sample_rate, channel=file.get("channel", None)
                )

        # `channel` was consumed above (see docstring)
        file.pop("channel", None)

        return file

    def get_segmentations(self, file, hook=None) -> SlidingWindowFeature:
        """Apply segmentation model

        Parameter
        ---------
        file : AudioFile
        hook : Optional[Callable]

        Returns
        -------
        segmentations : (num_chunks, num_frames, num_speakers) SlidingWindowFeature
        """

        if hook is not None:
            hook = functools.partial(hook, "segmentation", None)

        if self.training:
            if self.CACHED_SEGMENTATION in file:
                segmentations = file[self.CACHED_SEGMENTATION]
            else:
                segmentations = self._segmentation(file, hook=hook)
                file[self.CACHED_SEGMENTATION] = segmentations
        else:
            segmentations: SlidingWindowFeature = self._segmentation(file, hook=hook)

        return segmentations

    def get_embeddings(
        self,
        file,
        binary_segmentations: SlidingWindowFeature,
        exclude_overlap: bool = False,
        hook: Optional[Callable] = None,
    ):
        """Extract embeddings for each (chunk, speaker) pair

        Parameters
        ----------
        file : AudioFile
        binary_segmentations : (num_chunks, num_frames, num_speakers) SlidingWindowFeature
            Binarized segmentation.
        exclude_overlap : bool, optional
            Exclude overlapping speech regions when extracting embeddings.
            In case non-overlapping speech is too short, use the whole speech.
        hook: Optional[Callable]
            Called during embeddings after every batch to report the progress

        Returns
        -------
        embeddings : (num_chunks, num_speakers, dimension) array
        """

        # when optimizing the hyper-parameters of this pipeline with frozen
        # "segmentation.threshold", one can reuse the embeddings from the first trial,
        # bringing a massive speed up to the optimization process (and hence allowing to use
        # a larger search space).
        if self.training:
            # we only re-use embeddings if they were extracted based on the same value of the
            # "segmentation.threshold" hyperparameter or if the segmentation model relies on
            # `powerset` mode
            cache = file.get("training_cache/embeddings", dict())
            if ("embeddings" in cache) and (
                self._segmentation.model.specifications.powerset
                or (cache["segmentation.threshold"] == self.segmentation.threshold)
            ):
                return cache["embeddings"]

        duration = binary_segmentations.sliding_window.duration
        num_chunks, num_frames, num_speakers = binary_segmentations.data.shape

        if exclude_overlap:
            # minimum number of samples needed to extract an embedding
            # (a lower number of samples would result in an error)
            min_num_samples = self._embedding.min_num_samples

            # corresponding minimum number of frames
            num_samples = duration * self._embedding.sample_rate
            min_num_frames = math.ceil(num_frames * min_num_samples / num_samples)

            # zero-out frames with overlapping speech
            clean_frames = 1.0 * (
                np.sum(binary_segmentations.data, axis=2, keepdims=True) < 2
            )
            clean_segmentations = SlidingWindowFeature(
                binary_segmentations.data * clean_frames,
                binary_segmentations.sliding_window,
            )

        else:
            min_num_frames = -1
            clean_segmentations = SlidingWindowFeature(
                binary_segmentations.data, binary_segmentations.sliding_window
            )

        # fast per-chunk path (levers B/C/D, opt-in via `fast_embeddings`): requires
        # split-forward support on the embedding wrapper and an in-memory 16 kHz
        # mono float32 waveform; anything else (e.g. file-path input) falls back to
        # the exact 4.0.7 per-(chunk, speaker) path.
        fast_waveform = self._fast_embeddings_waveform(file)
        if fast_waveform is not None:
            embeddings = self._get_embeddings_per_chunk(
                fast_waveform,
                binary_segmentations,
                clean_segmentations,
                min_num_frames,
                hook=hook,
            )
        else:
            embeddings = self._get_embeddings_per_pair(
                file,
                binary_segmentations,
                clean_segmentations,
                min_num_frames,
                hook=hook,
            )

        # caching embeddings for subsequent trials
        # (see comments at the top of this method for more details)
        if self.training:
            if self._segmentation.model.specifications.powerset:
                file["training_cache/embeddings"] = {
                    "embeddings": embeddings,
                }
            else:
                file["training_cache/embeddings"] = {
                    "segmentation.threshold": self.segmentation.threshold,
                    "embeddings": embeddings,
                }

        return embeddings

    def _fast_embeddings_waveform(self, file) -> Optional[torch.Tensor]:
        """Return the waveform usable by the fast per-chunk path, or None

        The fast path requires: `fast_embeddings` enabled, an embedding wrapper
        with split-forward support, and an already-normalised in-memory waveform:
        `file["waveform"]` present (torch tensor or numpy array), mono shaped
        (1, num_samples), float32 (float64 is cast), sampled at 16 kHz (the
        embedding model sample rate). Anything else -- notably file-path inputs --
        falls back to the legacy per-pair path.
        """
        if not getattr(self, "fast_embeddings", False):
            return None

        if not getattr(self._embedding, "supports_split_forward", False):
            return None

        if not isinstance(file, Mapping) or "waveform" not in file:
            return None

        sample_rate = file.get("sample_rate", None)
        if sample_rate != 16000 or sample_rate != self._embedding.sample_rate:
            return None

        waveform = file["waveform"]
        if isinstance(waveform, np.ndarray):
            waveform = torch.as_tensor(waveform)
        if not torch.is_tensor(waveform):
            return None
        if waveform.ndim != 2 or waveform.shape[0] != 1:
            return None
        if waveform.dtype == torch.float64:
            waveform = waveform.to(torch.float32)
        if waveform.dtype != torch.float32:
            return None

        return waveform

    def _get_embeddings_per_pair(
        self,
        file,
        binary_segmentations: SlidingWindowFeature,
        clean_segmentations: SlidingWindowFeature,
        min_num_frames: int,
        hook: Optional[Callable] = None,
    ):
        """Legacy embedding extraction: one forward per (chunk, speaker) pair

        Behaviour -- including the `hook("embeddings", ...)` totals
        `ceil(num_chunks * num_speakers / embedding_batch_size)` -- is identical
        to pyannote.audio 4.0.7 `get_embeddings`.

        Returns
        -------
        embeddings : (num_chunks, num_speakers, dimension) array
        """
        num_chunks, num_frames, num_speakers = binary_segmentations.data.shape

        def iter_waveform_and_mask():
            for (chunk, masks), (_, clean_masks) in zip(
                binary_segmentations, clean_segmentations
            ):
                # chunk: Segment(t, t + duration)
                # masks: (num_frames, local_num_speakers) np.ndarray

                waveform, _ = self._audio.crop(
                    file,
                    chunk,
                    mode="pad",
                )
                # waveform: (1, num_samples) torch.Tensor

                # mask may contain NaN (in case of partial stitching)
                masks = np.nan_to_num(masks, nan=0.0).astype(np.float32)
                clean_masks = np.nan_to_num(clean_masks, nan=0.0).astype(np.float32)

                for mask, clean_mask in zip(masks.T, clean_masks.T):
                    # mask: (num_frames, ) np.ndarray

                    if np.sum(clean_mask) > min_num_frames:
                        used_mask = clean_mask
                    else:
                        used_mask = mask

                    yield waveform[None], torch.from_numpy(used_mask)[None]
                    # w: (1, 1, num_samples) torch.Tensor
                    # m: (1, num_frames) torch.Tensor

        batches = batchify(
            iter_waveform_and_mask(),
            batch_size=self.embedding_batch_size,
            fillvalue=(None, None),
        )

        batch_count = math.ceil(num_chunks * num_speakers / self.embedding_batch_size)

        embedding_batches = []

        if hook is not None:
            hook("embeddings", None, total=batch_count, completed=0)

        for i, batch in enumerate(batches, 1):
            waveforms, masks = zip(*filter(lambda b: b[0] is not None, batch))

            waveform_batch = torch.vstack(waveforms)
            # (batch_size, 1, num_samples) torch.Tensor

            mask_batch = torch.vstack(masks)
            # (batch_size, num_frames) torch.Tensor

            embedding_batch: np.ndarray = self._embedding(
                waveform_batch, masks=mask_batch
            )
            # (batch_size, dimension) np.ndarray

            embedding_batches.append(embedding_batch)

            if hook is not None:
                hook("embeddings", embedding_batch, total=batch_count, completed=i)

        embedding_batches = np.vstack(embedding_batches)

        embeddings = rearrange(embedding_batches, "(c s) d -> c s d", c=num_chunks)
        return embeddings

    def _get_embeddings_per_chunk(
        self,
        waveform: torch.Tensor,
        binary_segmentations: SlidingWindowFeature,
        clean_segmentations: SlidingWindowFeature,
        min_num_frames: int,
        hook: Optional[Callable] = None,
    ):
        """Fast embedding extraction: one trunk forward per active chunk (levers B/C/D)

        Bit-exact replacement for `_get_embeddings_per_pair` on in-memory 16 kHz
        mono float32 input:

        * lever B: the fbank + ResNet trunk runs once per chunk
          (`forward_frames`); pooling runs with stacked
          (batch, num_speakers, frames) masks in a single `forward_embedding`
          call. Inactive speaker slots of *active* chunks go through pooling with
          their all-zero mask inside that same call, exactly like the legacy path
          (they are deliberately NOT special-cased: that is the configuration
          measured bit-exact).
        * lever C: chunks with no active speaker slot are never forwarded; their
          rows are filled with the input-independent `inactive_embedding`
          constant (what an all-zero pooling mask produces).
        * lever D: masks are moved to the device once, embeddings accumulate on
          the device, and a single device-to-host transfer happens at the end.

        Chunks are zero-copy `unfold` views of the (tail-padded) waveform; the
        `hook("embeddings", ...)` totals are
        `ceil(num_active_chunks / embedding_chunk_batch_size)`.

        Parameters
        ----------
        waveform : (1, num_samples) torch.Tensor
            Validated output of `_fast_embeddings_waveform`.

        Returns
        -------
        embeddings : (num_chunks, num_speakers, dimension) array
        """
        num_chunks, num_frames, num_speakers = binary_segmentations.data.shape
        window = binary_segmentations.sliding_window
        sample_rate = self._embedding.sample_rate

        # sample-exact chunk boundaries: `Audio.crop` slices chunk c at
        # round(c * step * sample_rate), which equals c * step_size as long as
        # window and step are integral numbers of samples
        window_size = window.duration * sample_rate
        step_size = window.step * sample_rate
        assert (
            abs(window_size - round(window_size)) < 1e-6
            and abs(step_size - round(step_size)) < 1e-6
        ), f"chunk window/step must be integer samples, got {window_size}/{step_size}"
        window_size, step_size = round(window_size), round(step_size)

        device = self._embedding.device
        dimension = self._embedding.dimension

        # zero-pad the tail so the last chunk is complete (as Audio.crop
        # mode="pad" does), then build a zero-copy view of all chunks
        # (chunks are never materialised at once)
        waveform = waveform.detach()
        num_samples = waveform.shape[1]
        target_num_samples = (num_chunks - 1) * step_size + window_size
        if num_samples < target_num_samples:
            waveform = torch.nn.functional.pad(
                waveform, (0, target_num_samples - num_samples)
            )
        chunks = waveform.unfold(1, window_size, step_size)[0]
        #   shape: (num_chunks, window_size) zero-copy view

        # (chunk, speaker) pooling masks, exactly as the per-pair path builds
        # them: use the "clean" (overlap-free) mask when it has more than
        # `min_num_frames` frames, the full mask otherwise; NaN (partial
        # stitching) becomes 0
        masks = np.nan_to_num(binary_segmentations.data, nan=0.0).astype(np.float32)
        clean_masks = np.nan_to_num(clean_segmentations.data, nan=0.0).astype(
            np.float32
        )
        #   shape: (num_chunks, num_frames, num_speakers)
        used_masks = np.where(
            np.sum(clean_masks, axis=1, keepdims=True) > min_num_frames,
            clean_masks,
            masks,
        )
        used_masks = torch.from_numpy(
            np.ascontiguousarray(used_masks.transpose(0, 2, 1))
        ).to(device)
        #   shape: (num_chunks, num_speakers, num_frames), on device once (lever D)

        active_slots = used_masks.sum(dim=2) > 0
        #   shape: (num_chunks, num_speakers)
        active_chunks = active_slots.any(dim=1)
        #   shape: (num_chunks, )
        active_indices = torch.nonzero(active_chunks, as_tuple=False).flatten()
        active_indices_cpu = active_indices.cpu()

        chunk_batch_size = self.embedding_chunk_batch_size
        batch_count = math.ceil(int(active_indices_cpu.numel()) / chunk_batch_size)

        if hook is not None and batch_count > 0:
            hook("embeddings", None, total=batch_count, completed=0)

        with torch.inference_mode():
            # preallocate on device, filled with the constant embedding an
            # all-zero mask produces: fully-inactive chunks are skipped (lever C)
            embeddings = self._embedding.inactive_embedding.reshape(
                1, 1, dimension
            ).repeat(num_chunks, num_speakers, 1)

            for b in range(batch_count):
                sel = slice(b * chunk_batch_size, (b + 1) * chunk_batch_size)
                idx = active_indices[sel]
                idx_gather = idx if chunks.is_cuda else active_indices_cpu[sel]

                waveform_batch = (
                    chunks[idx_gather].unsqueeze(1).contiguous().to(device)
                )
                #   shape: (batch, 1, window_size)

                frames = self._embedding.forward_frames(waveform_batch)
                embeddings[idx] = self._embedding.forward_embedding(
                    frames, used_masks[idx]
                )
                #   shape: (batch, num_speakers, dimension), stays on device

                if hook is not None:
                    hook("embeddings", None, total=batch_count, completed=b + 1)

        # single device-to-host transfer (lever D)
        return embeddings.cpu().numpy()

    def reconstruct(
        self,
        segmentations: SlidingWindowFeature,
        hard_clusters: np.ndarray,
        count: SlidingWindowFeature,
    ) -> SlidingWindowFeature:
        """Build final discrete diarization out of clustered segmentation

        Parameters
        ----------
        segmentations : (num_chunks, num_frames, num_speakers) SlidingWindowFeature
            Raw speaker segmentation.
        hard_clusters : (num_chunks, num_speakers) array
            Output of clustering step.
        count : (total_num_frames, 1) SlidingWindowFeature
            Instantaneous number of active speakers.

        Returns
        -------
        discrete_diarization : SlidingWindowFeature
            Discrete (0s and 1s) diarization.
        """

        num_chunks, num_frames, local_num_speakers = segmentations.data.shape

        num_clusters = np.max(hard_clusters) + 1
        clustered_segmentations = np.nan * np.zeros(
            (num_chunks, num_frames, num_clusters)
        )

        for c, (cluster, (chunk, segmentation)) in enumerate(
            zip(hard_clusters, segmentations)
        ):
            # cluster is (local_num_speakers, )-shaped
            # segmentation is (num_frames, local_num_speakers)-shaped
            for k in np.unique(cluster):
                if k == -2:
                    continue

                # TODO: can we do better than this max here?
                clustered_segmentations[c, :, k] = np.max(
                    segmentation[:, cluster == k], axis=1
                )

        clustered_segmentations = SlidingWindowFeature(
            clustered_segmentations, segmentations.sliding_window
        )

        return self.to_diarization(clustered_segmentations, count)

    def apply(
        self,
        file: AudioFile,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
        hook: Optional[Callable] = None,
        **kwargs,
    ) -> DiarizeOutput | Annotation:
        """Apply speaker diarization

        Parameters
        ----------
        file : AudioFile
            Processed file.
        num_speakers : int, optional
            Number of speakers, when known.
        min_speakers : int, optional
            Minimum number of speakers. Has no effect when `num_speakers` is provided.
        max_speakers : int, optional
            Maximum number of speakers. Has no effect when `num_speakers` is provided.
        hook : callable, optional
            Callback called after each major steps of the pipeline as follows:
                hook(step_name,      # human-readable name of current step
                     step_artefact,  # artifact generated by current step
                     file=file)      # file being processed
            Time-consuming steps call `hook` multiple times with the same `step_name`
            and additional `completed` and `total` keyword arguments usable to track
            progress of current step. Steps are "segmentation", "speaker_counting",
            "embeddings", "clustering" (whose final artefact is a `ClusteringArtifacts`
            instance), "reconstruction" and "discrete_diarization".

        Returns
        -------
        output : DiarizeOutput (or Annotation if `self.legacy` is True)
        """

        # warn about unsupported kwargs
        if len(kwargs) > 0:
            warnings.warn(
                f"Ignoring unexpected keyword arguments: {', '.join(list(kwargs.keys()))}"
            )

        # normalize audio to an in-memory mono 16 kHz float32 waveform, once
        # (lever A): all later `Audio.crop` calls hit the in-memory branch
        file = self._ensure_waveform(file)

        # setup hook (e.g. for debugging purposes)
        hook = self.setup_hook(file, hook=hook)

        num_speakers, min_speakers, max_speakers = set_num_speakers(
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        # when using KMeans clustering (or equivalent), the number of speakers must
        # be provided alongside the audio file. also, during pipeline training, we
        # infer the number of speakers from the reference annotation to avoid the
        # pipeline complaining about missing number of speakers.
        if self._expects_num_speakers and num_speakers is None:
            if isinstance(file, Mapping) and "annotation" in file:
                num_speakers = len(file["annotation"].labels())

            else:
                raise ValueError(
                    f"num_speakers must be provided when using {self.klustering} clustering"
                )

        segmentations = self.get_segmentations(file, hook=hook)
        hook("segmentation", segmentations)
        #   shape: (num_chunks, num_frames, local_num_speakers)
        num_chunks, num_frames, local_num_speakers = segmentations.data.shape

        # binarize segmentation
        if self._segmentation.model.specifications.powerset:
            binarized_segmentations = segmentations
        else:
            binarized_segmentations: SlidingWindowFeature = binarize(
                segmentations,
                onset=self.segmentation.threshold,
                initial_state=False,
            )

        # estimate frame-level number of instantaneous speakers
        count = self.speaker_count(
            binarized_segmentations,
            self._segmentation.model.receptive_field,
            warm_up=(0.0, 0.0),
        )
        hook("speaker_counting", count)
        #   shape: (num_frames, 1)
        #   dtype: int

        # exit early when no speaker is ever active
        if np.nanmax(count.data) == 0.0:
            output = DiarizeOutput(
                speaker_diarization=Annotation(uri=file["uri"]),
                exclusive_speaker_diarization=Annotation(uri=file["uri"]),
                speaker_embeddings=np.zeros((0, self._embedding.dimension)),
                clustering=None,
                chunk_embeddings=None,
            )

            if self.legacy:
                return output.speaker_diarization

            return output

        embeddings = self.get_embeddings(
            file,
            binarized_segmentations,
            exclude_overlap=self.embedding_exclude_overlap,
            hook=hook,
        )
        hook("embeddings", embeddings)
        #   shape: (num_chunks, local_num_speakers, dimension)

        hook("clustering", None, total=1, completed=0)
        hard_clusters, soft_clusters, centroids = self.clustering(
            embeddings=embeddings,
            segmentations=binarized_segmentations,
            num_clusters=num_speakers,
            min_clusters=min_speakers,
            max_clusters=max_speakers,
            file=file,  # <== for oracle clustering
            frames=self._segmentation.model.receptive_field,  # <== for oracle clustering
        )
        # hard_clusters: (num_chunks, num_speakers)
        # soft_clusters: (num_chunks, num_speakers, num_clusters)
        # centroids: (num_clusters, dimension)

        # keep raw clustering artifacts (copies: `hard_clusters` and `centroids`
        # are modified below) and expose them through the hook and the output
        clustering_artifacts = self._clustering_artifacts(
            embeddings,
            binarized_segmentations,
            hard_clusters,
            soft_clusters,
            centroids,
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )
        hook("clustering", clustering_artifacts, total=1, completed=1)

        # number of detected clusters is the number of different speakers
        num_different_speakers = np.max(hard_clusters) + 1

        # detected number of speakers can still be out of bounds
        # (specifically, lower than `min_speakers`), since there could be too few embeddings
        # to make enough clusters with a given minimum cluster size.
        if (
            num_different_speakers < min_speakers
            or num_different_speakers > max_speakers
        ):
            warnings.warn(
                textwrap.dedent(
                    f"""
                The detected number of speakers ({num_different_speakers}) for {file["uri"]} is outside
                the given bounds [{min_speakers}, {max_speakers}]. This can happen if the
                given audio file is too short to contain {min_speakers} or more speakers.
                Try to lower the desired minimal number of speakers.
                """
                )
            )

        # during counting, we could possibly overcount the number of instantaneous
        # speakers due to segmentation errors, so we cap the maximum instantaneous number
        # of speakers by the `max_speakers` value
        count.data = np.minimum(count.data, max_speakers).astype(np.int8)

        # reconstruct discrete diarization from raw hard clusters

        # keep track of inactive speakers
        inactive_speakers = np.sum(binarized_segmentations.data, axis=1) == 0
        #   shape: (num_chunks, num_speakers)

        # force-assign them to throw-away cluster
        hard_clusters[inactive_speakers] = -2

        # convert to continuous diarization
        hook("reconstruction", None, total=1, completed=0)
        discrete_diarization = self.reconstruct(
            segmentations,
            hard_clusters,
            count,
        )
        hook("discrete_diarization", discrete_diarization)
        diarization = self.to_annotation(
            discrete_diarization,
            min_duration_on=0.0,
            min_duration_off=self.segmentation.min_duration_off,
        )
        diarization.uri = file["uri"]

        # convert to continuous exclusive diarization
        count.data = np.minimum(count.data, 1).astype(np.int8)
        exclusive_discrete_diarization = self.reconstruct(
            segmentations,
            hard_clusters,
            count,
        )
        hook("reconstruction", None, total=1, completed=1)
        exclusive_diarization = self.to_annotation(
            exclusive_discrete_diarization,
            min_duration_on=0.0,
            min_duration_off=self.segmentation.min_duration_off,
        )
        exclusive_diarization.uri = file["uri"]

        # at this point, `diarization` speaker labels are integers
        # from 0 to `num_speakers - 1`, aligned with `centroids` rows.

        if "annotation" in file and file["annotation"]:
            # when reference is available, use it to map hypothesized speakers
            # to reference speakers (this makes later error analysis easier
            # but does not modify the actual output of the diarization pipeline)
            _, mapping = self.optimal_mapping(
                file["annotation"], diarization, return_mapping=True
            )

            # in case there are more speakers in the hypothesis than in
            # the reference, those extra speakers are missing from `mapping`.
            # we add them back here
            mapping = {key: mapping.get(key, key) for key in diarization.labels()}

        else:
            # when reference is not available, rename hypothesized speakers
            # to human-readable SPEAKER_00, SPEAKER_01, ...
            mapping = {
                label: expected_label
                for label, expected_label in zip(diarization.labels(), self.classes())
            }

        diarization = diarization.rename_labels(mapping=mapping)
        exclusive_diarization = exclusive_diarization.rename_labels(mapping=mapping)

        # at this point, `diarization` speaker labels are strings (or mix of
        # strings and integers when reference is available and some hypothesis
        # speakers are not present in the reference)

        # centroids may be None when we use OracleClustering
        if centroids is None:
            output = DiarizeOutput(
                speaker_diarization=diarization,
                exclusive_speaker_diarization=exclusive_diarization,
                speaker_embeddings=centroids,
                clustering=clustering_artifacts,
                chunk_embeddings=embeddings,
            )
            if self.legacy:
                return output.speaker_diarization

            return output

        # The number of centroids may be smaller than the number of speakers
        # in the annotation. This can happen if the number of active speakers
        # obtained from `speaker_count` for some frames is larger than the number
        # of clusters obtained from `clustering`. In this case, we append zero embeddings
        # for extra speakers
        if len(diarization.labels()) > centroids.shape[0]:
            centroids = np.pad(
                centroids, ((0, len(diarization.labels()) - centroids.shape[0]), (0, 0))
            )

        # re-order centroids so that they match
        # the order given by diarization.labels()
        inverse_mapping = {label: index for index, label in mapping.items()}
        centroids = centroids[
            [inverse_mapping[label] for label in diarization.labels()]
        ]

        output = DiarizeOutput(
            speaker_diarization=diarization,
            exclusive_speaker_diarization=exclusive_diarization,
            speaker_embeddings=centroids,
            clustering=clustering_artifacts,
            chunk_embeddings=embeddings,
        )

        if self.legacy:
            return output.speaker_diarization

        return output

    def _clustering_artifacts(
        self,
        embeddings: np.ndarray,
        binarized_segmentations: SlidingWindowFeature,
        hard_clusters: np.ndarray,
        soft_clusters: np.ndarray,
        centroids: np.ndarray | None,
        num_speakers: Optional[int] = None,
        min_speakers: Optional[int] = None,
        max_speakers: Optional[int] = None,
    ) -> ClusteringArtifacts:
        """Gather raw clustering artifacts (copies) and cheap diagnostics

        Parameters
        ----------
        embeddings : (num_chunks, local_num_speakers, dimension) array
        binarized_segmentations : (num_chunks, num_frames, local_num_speakers) SlidingWindowFeature
        hard_clusters, soft_clusters, centroids
            Output of the clustering step.
        num_speakers, min_speakers, max_speakers : int, optional
            Requested number of speakers (recorded in `info`).

        Returns
        -------
        artifacts : ClusteringArtifacts
        """

        num_chunks, num_frames, local_num_speakers = binarized_segmentations.data.shape

        num_clean_frames = self.clustering.clean_frame_counts(binarized_segmentations)
        #   shape: (num_chunks, local_num_speakers)

        min_active_ratio = getattr(self.clustering, "min_active_ratio", 0.2)
        train_embeddings, _, _ = self.clustering.filter_embeddings(
            embeddings,
            segmentations=binarized_segmentations,
            min_active_ratio=min_active_ratio,
        )

        if centroids is None:
            num_clusters = int(max(np.max(hard_clusters) + 1, 0))
        else:
            num_clusters = int(centroids.shape[0])

        info = {
            "num_train_embeddings": int(train_embeddings.shape[0]),
            "K": num_clusters,
            "min_active_ratio": float(min_active_ratio),
            "num_chunks": int(num_chunks),
            "num_frames": int(num_frames),
            "local_num_speakers": int(local_num_speakers),
            "num_speakers": num_speakers,
            "min_speakers": min_speakers,
            "max_speakers": max_speakers,
            "clustering": self.klustering,
        }

        # V2 diagnostics (PLAN §6.7): purely additive "v2" key; stock
        # clustering pipelines have no `last_info` attribute
        extra = getattr(self.clustering, "last_info", None)
        if extra:
            info["v2"] = dict(extra)

        return ClusteringArtifacts(
            hard_clusters=np.array(hard_clusters, copy=True),
            soft_clusters=np.array(soft_clusters, copy=True),
            centroids_raw=None if centroids is None else np.array(centroids, copy=True),
            num_clean_frames=num_clean_frames,
            info=info,
        )

    def get_metric(self) -> GreedyDiarizationErrorRate:
        return GreedyDiarizationErrorRate(**self.der_variant)
