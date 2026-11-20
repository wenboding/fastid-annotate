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

"""Clustering pipelines"""

from enum import Enum

import numpy as np
from einops import rearrange
from pyannote.audio.core.io import AudioFile
from pyannote.audio.core.plda import PLDA
from pyannote.audio.pipelines.utils import oracle_segmentation
from pyannote.audio.utils.permutation import permutate
from pyannote.audio.utils.vbx import cluster_vbx
from pyannote.core import SlidingWindow, SlidingWindowFeature
from pyannote.pipeline import Pipeline
from pyannote.pipeline.parameter import Categorical, Integer, Uniform
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


class BaseClustering(Pipeline):
    def __init__(
        self,
        metric: str = "cosine",
        constrained_assignment: bool = False,
    ):
        super().__init__()
        self.metric = metric
        self.constrained_assignment = constrained_assignment

        # minimum active ratio used by `filter_embeddings` (plain attribute,
        # NOT a hyper-parameter: the stock value is passed explicitly at every
        # `filter_embeddings` call site so that default behaviour is unchanged)
        self.min_active_ratio: float = 0.2

    def set_num_clusters(
        self,
        num_embeddings: int,
        num_clusters: int | None = None,
        min_clusters: int | None = None,
        max_clusters: int | None = None,
    ):
        min_clusters = num_clusters or min_clusters or 1
        min_clusters = max(1, min(num_embeddings, min_clusters))
        max_clusters = num_clusters or max_clusters or num_embeddings
        max_clusters = max(1, min(num_embeddings, max_clusters))

        if min_clusters > max_clusters:
            raise ValueError(
                f"min_clusters must be smaller than (or equal to) max_clusters "
                f"(here: min_clusters={min_clusters:g} and max_clusters={max_clusters:g})."
            )

        if min_clusters == max_clusters:
            num_clusters = min_clusters

        return num_clusters, min_clusters, max_clusters

    @staticmethod
    def _clean_frame_counts(
        segmentations: SlidingWindowFeature | np.ndarray,
    ) -> np.ndarray:
        """Number of clean frames per (chunk, speaker), as used by `filter_embeddings`

        A frame is "clean" for a speaker when this speaker is the only active one.

        Parameters
        ----------
        segmentations : (num_chunks, num_frames, num_speakers) SlidingWindowFeature or array
            Binary segmentations.

        Returns
        -------
        num_clean_frames : (num_chunks, num_speakers) array
            Same dtype as the segmentation data (float for float segmentations).
            May contain NaN when the segmentation does.
        """

        data = (
            segmentations.data
            if isinstance(segmentations, SlidingWindowFeature)
            else np.asarray(segmentations)
        )

        # frames where only one speaker is active
        single_active_mask = np.sum(data, axis=2, keepdims=True) == 1

        # count number of clean frames per chunk and speaker
        return np.sum(data * single_active_mask, axis=1)
        # num_chunks, num_speakers

    def clean_frame_counts(
        self,
        segmentations: SlidingWindowFeature | np.ndarray,
    ) -> np.ndarray:
        """Number of clean frames per (chunk, speaker)

        This is exactly the `num_clean_frames` quantity that `filter_embeddings`
        compares against `min_active_ratio * num_frames` (same implementation),
        returned as integers (NaN counts, which `filter_embeddings` treats as
        inactive, are reported as 0).

        Parameters
        ----------
        segmentations : (num_chunks, num_frames, num_speakers) SlidingWindowFeature
            Binary segmentations.

        Returns
        -------
        num_clean_frames : (num_chunks, num_speakers) int array
        """

        num_clean_frames = self._clean_frame_counts(segmentations)
        num_clean_frames = np.where(np.isnan(num_clean_frames), 0, num_clean_frames)
        return np.rint(num_clean_frames).astype(np.int64)

    def filter_embeddings(
        self,
        embeddings: np.ndarray,
        segmentations: SlidingWindowFeature | None = None,
        min_active_ratio: float = 0.2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Filter embeddings before clustering

        Embeddings that are removed:
        * NaN embeddings
        * embeddings speaking less than `min_active_ratio` times the chunk duration

        Parameters
        ----------
        embeddings : (num_chunks, num_speakers, dimension) array
            Sequence of embeddings.
        segmentations : (num_chunks, num_frames, num_speakers) array
            Binary segmentations.
        min_active_ratio : float, optional
            Minimum active ratio for a speaker to be considered active
            during clustering.

        Returns
        -------
        filtered_embeddings : (num_embeddings, dimension) array
        chunk_idx : (num_embeddings, ) array
        speaker_idx : (num_embeddings, ) array
        """

        _, num_frames, _ = segmentations.data.shape

        # count number of clean frames per chunk and speaker
        # (frames where only this speaker is active)
        num_clean_frames = self._clean_frame_counts(segmentations)
        # num_chunks, num_speakers

        # whether speaker is active enough on their own
        active = num_clean_frames >= min_active_ratio * num_frames
        # num_chunks, num_speakers

        # whether speaker embedding extraction went fine
        valid = ~np.any(np.isnan(embeddings), axis=2)

        # indices of embeddings that are both active enough and valid
        chunk_idx, speaker_idx = np.where(active * valid)

        return embeddings[chunk_idx, speaker_idx], chunk_idx, speaker_idx

    def constrained_argmax(self, soft_clusters: np.ndarray) -> np.ndarray:
        
        soft_clusters = np.nan_to_num(soft_clusters, nan=np.nanmin(soft_clusters))
        num_chunks, num_speakers, num_clusters = soft_clusters.shape
        # num_chunks, num_speakers, num_clusters

        hard_clusters = -2 * np.ones((num_chunks, num_speakers), dtype=np.int8)

        for c, cost in enumerate(soft_clusters):
            speakers, clusters = linear_sum_assignment(cost, maximize=True)
            for s, k in zip(speakers, clusters):
                hard_clusters[c, s] = k

        return hard_clusters

    def assign_embeddings(
        self,
        embeddings: np.ndarray,
        train_chunk_idx: np.ndarray,
        train_speaker_idx: np.ndarray,
        train_clusters: np.ndarray,
        constrained: bool = False,
    ):
        """Assign embeddings to the closest centroid

        Cluster centroids are computed as the average of the train embeddings
        previously assigned to them.

        Parameters
        ----------
        embeddings : (num_chunks, num_speakers, dimension)-shaped array
            Complete set of embeddings.
        train_chunk_idx : (num_embeddings,)-shaped array
        train_speaker_idx : (num_embeddings,)-shaped array
            Indices of subset of embeddings used for "training".
        train_clusters : (num_embedding,)-shaped array
            Clusters of the above subset
        constrained : bool, optional
            Use constrained_argmax, instead of (default) argmax.

        Returns
        -------
        soft_clusters : (num_chunks, num_speakers, num_clusters)-shaped array
        hard_clusters : (num_chunks, num_speakers)-shaped array
        centroids : (num_clusters, dimension)-shaped array
            Clusters centroids
        """

        # TODO: option to add a new (dummy) cluster in case num_clusters < max(frame_speaker_count)

        num_clusters = np.max(train_clusters) + 1
        num_chunks, num_speakers, dimension = embeddings.shape

        train_embeddings = embeddings[train_chunk_idx, train_speaker_idx]

        centroids = np.vstack(
            [
                np.mean(train_embeddings[train_clusters == k], axis=0)
                for k in range(num_clusters)
            ]
        )

        # compute distance between embeddings and clusters
        e2k_distance = rearrange(
            cdist(
                rearrange(embeddings, "c s d -> (c s) d"),
                centroids,
                metric=self.metric,
            ),
            "(c s) k -> c s k",
            c=num_chunks,
            s=num_speakers,
        )
        soft_clusters = 2 - e2k_distance

        # assign each embedding to the cluster with the most similar centroid
        if constrained:
            hard_clusters = self.constrained_argmax(soft_clusters)
        else:
            hard_clusters = np.argmax(soft_clusters, axis=2)

        # NOTE: train_embeddings might be reassigned to a different cluster
        # in the process. based on experiments, this seems to lead to better
        # results than sticking to the original assignment.

        return hard_clusters, soft_clusters, centroids

    def __call__(
        self,
        embeddings: np.ndarray,
        segmentations: SlidingWindowFeature | None = None,
        num_clusters: int | None = None,
        min_clusters: int | None = None,
        max_clusters: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Apply clustering

        Parameters
        ----------
        embeddings : (num_chunks, num_speakers, dimension) array
            Sequence of embeddings.
        segmentations : (num_chunks, num_frames, num_speakers) array
            Binary segmentations.
        num_clusters : int, optional
            Number of clusters, when known. Default behavior is to use
            internal threshold hyper-parameter to decide on the number
            of clusters.
        min_clusters : int, optional
            Minimum number of clusters. Has no effect when `num_clusters` is provided.
        max_clusters : int, optional
            Maximum number of clusters. Has no effect when `num_clusters` is provided.

        Returns
        -------
        hard_clusters : (num_chunks, num_speakers) array
            Hard cluster assignment (hard_clusters[c, s] = k means that sth speaker
            of cth chunk is assigned to kth cluster)
        soft_clusters : (num_chunks, num_speakers, num_clusters) array
            Soft cluster assignment (the higher soft_clusters[c, s, k], the most likely
            the sth speaker of cth chunk belongs to kth cluster)
        centroids : (num_clusters, dimension) array
            Centroid vectors of each cluster
        """

        train_embeddings, train_chunk_idx, train_speaker_idx = self.filter_embeddings(
            embeddings,
            segmentations=segmentations,
            min_active_ratio=self.min_active_ratio,
        )

        num_embeddings, _ = train_embeddings.shape

        num_clusters, min_clusters, max_clusters = self.set_num_clusters(
            num_embeddings,
            num_clusters=num_clusters,
            min_clusters=min_clusters,
            max_clusters=max_clusters,
        )

        if max_clusters < 2:
            # do NOT apply clustering when min_clusters = max_clusters = 1
            num_chunks, num_speakers, _ = embeddings.shape
            hard_clusters = np.zeros((num_chunks, num_speakers), dtype=np.int8)
            soft_clusters = np.ones((num_chunks, num_speakers, 1))
            centroids = np.mean(train_embeddings, axis=0, keepdims=True)
            return hard_clusters, soft_clusters, centroids

        train_clusters = self.cluster(
            train_embeddings,
            min_clusters=min_clusters,
            max_clusters=max_clusters,
            num_clusters=num_clusters,
        )

        hard_clusters, soft_clusters, centroids = self.assign_embeddings(
            embeddings,
            train_chunk_idx,
            train_speaker_idx,
            train_clusters,
            constrained=self.constrained_assignment,
        )

        return hard_clusters, soft_clusters, centroids


class AgglomerativeClustering(BaseClustering):
    """Agglomerative clustering

    Parameters
    ----------
    metric : {"cosine", "euclidean", ...}, optional
        Distance metric to use. Defaults to "cosine".

    Hyper-parameters
    ----------------
    method : {"average", "centroid", "complete", "median", "single", "ward"}
        Linkage method.
    threshold : float in range [0.0, 2.0]
        Clustering threshold.
    min_cluster_size : int in range [1, 20]
        Minimum cluster size
    """

    expects_num_clusters: bool = False

    def __init__(
        self,
        metric: str = "cosine",
        constrained_assignment: bool = False,
    ):
        super().__init__(
            metric=metric,
            constrained_assignment=constrained_assignment,
        )

        self.threshold = Uniform(0.0, 2.0)  # assume unit-normalized embeddings
        self.method = Categorical(
            ["average", "centroid", "complete", "median", "single", "ward", "weighted"]
        )

        # minimum cluster size
        self.min_cluster_size = Integer(1, 20)

    def cluster(
        self,
        embeddings: np.ndarray,
        min_clusters: int | None = None,
        max_clusters: int | None = None,
        num_clusters: int | None = None,
    ):
        """

        Parameters
        ----------
        embeddings : (num_embeddings, dimension) array
            Embeddings
        min_clusters : int
            Minimum number of clusters
        max_clusters : int
            Maximum number of clusters
        num_clusters : int, optional
            Actual number of clusters. Default behavior is to estimate it based
            on values provided for `min_clusters`,  `max_clusters`, and `threshold`.

        Returns
        -------
        clusters : (num_embeddings, ) array
            0-indexed cluster indices.
        """

        num_embeddings, _ = embeddings.shape

        # heuristic to reduce self.min_cluster_size when num_embeddings is very small
        # (0.1 value is kind of arbitrary, though)
        min_cluster_size = min(
            self.min_cluster_size, max(1, round(0.1 * num_embeddings))
        )

        # linkage function will complain when there is just one embedding to cluster
        if num_embeddings == 1:
            return np.zeros((1,), dtype=np.uint8)

        # centroid, median, and Ward method only support "euclidean" metric
        # therefore we unit-normalize embeddings to somehow make them "euclidean"
        if self.metric == "cosine" and self.method in ["centroid", "median", "ward"]:
            with np.errstate(divide="ignore", invalid="ignore"):
                embeddings /= np.linalg.norm(embeddings, axis=-1, keepdims=True)
            dendrogram: np.ndarray = linkage(
                embeddings, method=self.method, metric="euclidean"
            )

        # other methods work just fine with any metric
        else:
            dendrogram: np.ndarray = linkage(
                embeddings, method=self.method, metric=self.metric
            )

        # apply the predefined threshold
        clusters = fcluster(dendrogram, self.threshold, criterion="distance") - 1

        # split clusters into two categories based on their number of items:
        # large clusters vs. small clusters
        cluster_unique, cluster_counts = np.unique(
            clusters,
            return_counts=True,
        )
        large_clusters = cluster_unique[cluster_counts >= min_cluster_size]
        num_large_clusters = len(large_clusters)

        # force num_clusters to min_clusters in case the actual number is too small
        if num_large_clusters < min_clusters:
            num_clusters = min_clusters

        # force num_clusters to max_clusters in case the actual number is too large
        elif num_large_clusters > max_clusters:
            num_clusters = max_clusters

        # look for perfect candidate if necessary
        if num_clusters is not None and num_large_clusters != num_clusters:
            # switch stopping criterion from "inter-cluster distance" stopping to "iteration index"
            _dendrogram = np.copy(dendrogram)
            _dendrogram[:, 2] = np.arange(num_embeddings - 1)

            best_iteration = num_embeddings - 1
            best_num_large_clusters = 1

            # traverse the dendrogram by going further and further away
            # from the "optimal" threshold

            for iteration in np.argsort(np.abs(dendrogram[:, 2] - self.threshold)):
                # only consider iterations that might have resulted
                # in changing the number of (large) clusters
                new_cluster_size = _dendrogram[iteration, 3]
                if new_cluster_size < min_cluster_size:
                    continue

                # estimate number of large clusters at considered iteration
                clusters = fcluster(_dendrogram, iteration, criterion="distance") - 1
                cluster_unique, cluster_counts = np.unique(clusters, return_counts=True)
                large_clusters = cluster_unique[cluster_counts >= min_cluster_size]
                num_large_clusters = len(large_clusters)

                # keep track of iteration that leads to the number of large clusters
                # as close as possible to the target number of clusters.
                if abs(num_large_clusters - num_clusters) < abs(
                    best_num_large_clusters - num_clusters
                ):
                    best_iteration = iteration
                    best_num_large_clusters = num_large_clusters

                # stop traversing the dendrogram as soon as we found a good candidate
                if num_large_clusters == num_clusters:
                    break

            # re-apply best iteration in case we did not find a perfect candidate
            if best_num_large_clusters != num_clusters:
                clusters = (
                    fcluster(_dendrogram, best_iteration, criterion="distance") - 1
                )
                cluster_unique, cluster_counts = np.unique(clusters, return_counts=True)
                large_clusters = cluster_unique[cluster_counts >= min_cluster_size]
                num_large_clusters = len(large_clusters)
                print(
                    f"Found only {num_large_clusters} clusters. Using a smaller value than {min_cluster_size} for `min_cluster_size` might help."
                )

        if num_large_clusters == 0:
            clusters[:] = 0
            return clusters

        small_clusters = cluster_unique[cluster_counts < min_cluster_size]
        if len(small_clusters) == 0:
            return clusters

        # re-assign each small cluster to the most similar large cluster based on their respective centroids
        large_centroids = np.vstack(
            [
                np.mean(embeddings[clusters == large_k], axis=0)
                for large_k in large_clusters
            ]
        )
        small_centroids = np.vstack(
            [
                np.mean(embeddings[clusters == small_k], axis=0)
                for small_k in small_clusters
            ]
        )
        centroids_cdist = cdist(large_centroids, small_centroids, metric=self.metric)
        for small_k, large_k in enumerate(np.argmin(centroids_cdist, axis=0)):
            clusters[clusters == small_clusters[small_k]] = large_clusters[large_k]

        # re-number clusters from 0 to num_large_clusters
        _, clusters = np.unique(clusters, return_inverse=True)
        return clusters


class KMeansClustering(BaseClustering):
    """KMeans clustering

    Parameters
    ----------
    metric : {"cosine", "euclidean"}, optional
        Distance metric to use. Defaults to "cosine".

    Hyper-parameters
    ----------------
    None
    """

    expects_num_clusters: bool = True

    def __init__(
        self,
        metric: str = "cosine",
    ):
        if metric not in ["cosine", "euclidean"]:
            raise ValueError(
                f"Unsupported metric: {metric}. Must be 'cosine' or 'euclidean'."
            )

        super().__init__(metric=metric)

    def cluster(
        self,
        embeddings: np.ndarray,
        min_clusters: int | None = None,
        max_clusters: int | None = None,
        num_clusters: int | None = None,
    ):
        """Perform KMeans clustering

        Parameters
        ----------
        embeddings : (num_embeddings, dimension) array
            Embeddings
        num_clusters : int, optional
            Expected number of clusters.

        Returns
        -------
        clusters : (num_embeddings, ) array
            0-indexed cluster indices.
        """

        if num_clusters is None:
            raise ValueError("`num_clusters` must be provided.")

        num_embeddings, _ = embeddings.shape
        if num_embeddings < num_clusters:
            # one cluster per embedding as int
            return np.arange(num_embeddings, dtype=np.int32)

        # unit-normalize embeddings to use 'euclidean' distance
        if self.metric == "cosine":
            with np.errstate(divide="ignore", invalid="ignore"):
                embeddings /= np.linalg.norm(embeddings, axis=-1, keepdims=True)

        # perform Kmeans clustering
        return KMeans(
            n_clusters=num_clusters, n_init=3, random_state=42, copy_x=False
        ).fit_predict(embeddings)


class VBxClustering(BaseClustering):

    expects_num_clusters: bool = False


    def __init__(
        self,
        plda: PLDA,
        metric: str = "cosine",
        constrained_assignment: bool = True,
    ):
        super().__init__(
            metric=metric,
            constrained_assignment=constrained_assignment,
        )

        self.plda = plda

        self.threshold = Uniform(0.5, 0.8)  # assume unit-normalized embeddings
        self.Fa = Uniform(0.01, 0.5)
        self.Fb = Uniform(0.01, 15.0)

    def __call__(
        self,
        embeddings: np.ndarray,
        segmentations: SlidingWindowFeature | None = None,
        num_clusters: int | None = None,
        min_clusters: int | None = None,
        max_clusters: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        
        constrained_assignment = self.constrained_assignment

        train_embeddings, _, _ = self.filter_embeddings(
            embeddings,
            segmentations=segmentations,
            min_active_ratio=self.min_active_ratio,
        )

        if train_embeddings.shape[0] < 2:
            # do NOT apply clustering when the number of training embeddings is less than 2
            num_chunks, num_speakers, _ = embeddings.shape
            hard_clusters = np.zeros((num_chunks, num_speakers), dtype=np.int8)
            soft_clusters = np.ones((num_chunks, num_speakers, 1))
            centroids = np.mean(train_embeddings, axis=0, keepdims=True)
            return hard_clusters, soft_clusters, centroids

        # AHC
        train_embeddings_normed = train_embeddings / np.linalg.norm(
            train_embeddings, axis=1, keepdims=True
        )
        dendrogram = linkage(
            train_embeddings_normed, method="centroid", metric="euclidean"
        )
        ahc_clusters = fcluster(dendrogram, self.threshold, criterion="distance") - 1
        _, ahc_clusters = np.unique(ahc_clusters, return_inverse=True)

        # VBx

        fea = self.plda(train_embeddings)
        q, sp = cluster_vbx(
            ahc_clusters,
            fea,
            self.plda.phi,
            Fa=self.Fa,
            Fb=self.Fb,
            maxIters=20,
        )

        num_chunks, num_speakers, dimension = embeddings.shape
        W = q[:, sp > 1e-7] # responsibilities of speakers that VBx kept
        centroids = W.T @ train_embeddings.reshape(-1, dimension) / W.sum(0, keepdims=True).T

        # (optional) K-Means
        # re-cluster with Kmeans only in case the automatically determined
        # number of clusters does not match the requested number of speakers
        # (either too low, or too high, or different from the requested number)
        auto_num_clusters, _ = centroids.shape
        if auto_num_clusters < min_clusters:
            num_clusters = min_clusters
        elif auto_num_clusters > max_clusters:
            num_clusters = max_clusters
        if num_clusters and num_clusters != auto_num_clusters:
            # disable constrained assignment when forcing number of clusters
            # as it might results in artificially increasing the number of clusters
            constrained_assignment = False
            kmeans_clusters = KMeans(
                n_clusters=num_clusters, n_init=3, random_state=42, copy_x=False
            ).fit_predict(train_embeddings_normed)
            centroids = np.vstack(
                [
                    np.mean(train_embeddings[kmeans_clusters == k], axis=0)
                    for k in range(num_clusters)
                ])

        # calculate distance
        e2k_distance = rearrange(
            cdist(
                rearrange(embeddings, "c s d -> (c s) d"),
                centroids,
                metric=self.metric,
            ),
            "(c s) k -> c s k",
            c=num_chunks,
            s=num_speakers,
        )
        soft_clusters = 2 - e2k_distance

        # assign each embedding to the cluster with the most similar centroid
        if constrained_assignment:
            const = soft_clusters.min() - 1.   # const < any_valid_score
            soft_clusters[segmentations.data.sum(1) == 0] = const
            hard_clusters = self.constrained_argmax(
                soft_clusters,
            )
        else:
            hard_clusters = np.argmax(soft_clusters, axis=2)

        hard_clusters = hard_clusters.reshape(num_chunks, num_speakers)
        
        return hard_clusters, soft_clusters, centroids


class VBxClusteringV2(VBxClustering):
    """VBx clustering with speaker-counting guards (PLAN §6)

    Selectable sibling of `VBxClustering` (``clustering: VBxClusteringV2``).
    All guards are inactive at their default values, in which case the output
    is byte-identical to stock `VBxClustering` (same operations, same order).

    Hyper-parameters (in addition to the inherited `threshold`, `Fa`, `Fb`)
    ----------------------------------------------------------------------
    min_cluster_mass : Integer(0, 30), default 0 (off)
        A cluster returned by VBx survives only when its posterior mass in
        training embeddings (``sp[k] * num_train_embeddings``) reaches this
        threshold, on top of the stock ``sp > 1e-7`` counting rule (PLAN
        §6.1).  The pruned mass is re-scored against the surviving centroids
        by the existing cdist pass.
    min_cluster_duration : Uniform(0.0, 10.0) seconds, default 0.0 (off)
        Post-assignment guard (PLAN §6.2): a cluster must own at least this
        many seconds of speech to survive.  Owned speech is measured on the
        aggregated frame-level grid (logical OR across overlapping chunks,
        the same aggregation principle as `speaker_count`) -- NOT as a sum of
        per-chunk counts, which over-counts by ~1/step.  Dissolved clusters
        are merged into the nearest surviving centroid.
    min_active_ratio : Uniform(0.05, 0.5), default 0.2
        The stock plain attribute promoted to a tunable hyper-parameter
        (PLAN §7, clustering.py row).

    No frame is ever dropped by a guard: when a guard dissolves a cluster,
    orphaned slots (active, valid embedding, but left at -2 by the one-to-one
    constrained assignment) are re-assigned to the nearest surviving centroid
    without the one-to-one constraint (PLAN §6.1 caveat).  When no guard
    fires on a file, the stock assignment (including its -2 slots) is kept
    unchanged, so per-file behaviour equals stock whenever guards are no-ops.

    Diagnostics of the last call are exposed as ``self.last_info`` and merged
    into ``ClusteringArtifacts.info["v2"]`` by the pipeline.
    """

    expects_num_clusters: bool = False

    def __init__(
        self,
        plda: PLDA,
        metric: str = "cosine",
        constrained_assignment: bool = True,
    ):
        super().__init__(
            plda,
            metric=metric,
            constrained_assignment=constrained_assignment,
        )

        # counting guards (PLAN §6.1 / §6.2); defaults reproduce stock output
        self.min_cluster_mass = Integer(0, 30)
        self.min_cluster_duration = Uniform(0.0, 10.0)
        # promoted from the plain attribute set by BaseClustering.__init__
        # to a tunable hyper-parameter (V2 only, PLAN §7)
        self.min_active_ratio = Uniform(0.05, 0.5)

    @staticmethod
    def _owned_seconds(
        segmentations: SlidingWindowFeature,
        hard_clusters: np.ndarray,
        num_clusters: int,
    ) -> np.ndarray:
        """Aggregated (overlap-free) seconds of speech owned by each cluster

        A cluster owns a global frame when at least one (chunk, local speaker)
        slot assigned to it is active there; overlapping chunks are combined
        with a logical OR on a global frame grid (the same aggregation
        principle as `speaker_count`), so a 2 s utterance covered by ~10
        overlapping chunks counts ~2 s, not ~20 s.
        """
        data = segmentations.data
        num_chunks, num_frames, local_num_speakers = data.shape
        window = segmentations.sliding_window
        frame_step = window.duration / num_frames
        starts = np.rint(
            np.array([window[c].start for c in range(num_chunks)]) / frame_step
        ).astype(int)
        total = (int(starts.max()) if num_chunks else 0) + num_frames
        owned = np.zeros((num_clusters, total), dtype=bool)
        for c in range(num_chunks):
            for s in range(local_num_speakers):
                k = int(hard_clusters[c, s])
                if k < 0 or k >= num_clusters:
                    continue
                active = data[c, :, s] > 0
                if np.any(active):
                    owned[k, starts[c] : starts[c] + num_frames] |= active
        return owned.sum(axis=1) * frame_step

    def __call__(
        self,
        embeddings: np.ndarray,
        segmentations: SlidingWindowFeature | None = None,
        num_clusters: int | None = None,
        min_clusters: int | None = None,
        max_clusters: int | None = None,
        **kwargs,
    ) -> np.ndarray:

        constrained_assignment = self.constrained_assignment
        min_cluster_mass = float(self.min_cluster_mass)
        min_cluster_duration = float(self.min_cluster_duration)
        min_active_ratio = float(self.min_active_ratio)

        info: dict = {
            "min_cluster_mass": min_cluster_mass,
            "min_cluster_duration": min_cluster_duration,
            "min_active_ratio": min_active_ratio,
            "kmeans_fallback": False,
            "dissolved_mass": [],
            "dissolved_duration": [],
            "reassigned_slots": 0,
            "dropped_active_slots": 0,
        }
        self.last_info = info

        train_embeddings, _, _ = self.filter_embeddings(
            embeddings,
            segmentations=segmentations,
            min_active_ratio=min_active_ratio,
        )
        num_train = int(train_embeddings.shape[0])
        info["num_train_embeddings"] = num_train

        if num_train < 2:
            # stock early exit (byte-identical to VBxClustering)
            num_chunks, num_speakers, _ = embeddings.shape
            hard_clusters = np.zeros((num_chunks, num_speakers), dtype=np.int8)
            soft_clusters = np.ones((num_chunks, num_speakers, 1))
            centroids = np.mean(train_embeddings, axis=0, keepdims=True)
            info.update(K_ahc=None, K_vbx=None, K_mass=None, K_final=1, early_exit=True)
            return hard_clusters, soft_clusters, centroids

        # AHC -- identical to stock
        train_embeddings_normed = train_embeddings / np.linalg.norm(
            train_embeddings, axis=1, keepdims=True
        )
        dendrogram = linkage(
            train_embeddings_normed, method="centroid", metric="euclidean"
        )
        ahc_clusters = fcluster(dendrogram, self.threshold, criterion="distance") - 1
        _, ahc_clusters = np.unique(ahc_clusters, return_inverse=True)
        info["K_ahc"] = int(np.max(ahc_clusters) + 1)

        # VBx -- identical to stock
        fea = self.plda(train_embeddings)
        q, sp = cluster_vbx(
            ahc_clusters,
            fea,
            self.plda.phi,
            Fa=self.Fa,
            Fb=self.Fb,
            maxIters=20,
        )

        num_chunks, num_speakers, dimension = embeddings.shape

        # the counting rule stays `sp > eps` (stock); the mass guard only
        # removes clusters below the extra posterior-mass threshold (PLAN §6.1)
        keep = sp > 1e-7
        info["K_vbx"] = int(np.count_nonzero(keep))
        info["pi"] = [float(v) for v in sp]
        info["mass"] = [float(v * num_train) for v in sp]

        if min_cluster_mass > 0:
            mass_keep = keep & (sp * num_train >= min_cluster_mass)
            if not np.any(mass_keep):
                # never dissolve every cluster: keep the most massive one
                mass_keep = np.zeros_like(keep)
                mass_keep[int(np.argmax(sp))] = True
            info["dissolved_mass"] = [int(k) for k in np.where(keep & ~mass_keep)[0]]
            keep = mass_keep
        info["K_mass"] = int(np.count_nonzero(keep))

        # centroids of surviving clusters (stock formula; at defaults
        # `keep == (sp > 1e-7)`, i.e. byte-identical to stock)
        W = q[:, keep]
        centroids = W.T @ train_embeddings.reshape(-1, dimension) / W.sum(0, keepdims=True).T

        # (optional) K-Means -- identical to stock: forcing/bounding the number
        # of clusters overrides the guards (expected_num_speakers wins)
        auto_num_clusters, _ = centroids.shape
        if auto_num_clusters < min_clusters:
            num_clusters = min_clusters
        elif auto_num_clusters > max_clusters:
            num_clusters = max_clusters
        if num_clusters and num_clusters != auto_num_clusters:
            # disable constrained assignment when forcing number of clusters
            # as it might results in artificially increasing the number of clusters
            constrained_assignment = False
            info["kmeans_fallback"] = True
            kmeans_clusters = KMeans(
                n_clusters=num_clusters, n_init=3, random_state=42, copy_x=False
            ).fit_predict(train_embeddings_normed)
            centroids = np.vstack(
                [
                    np.mean(train_embeddings[kmeans_clusters == k], axis=0)
                    for k in range(num_clusters)
                ])
        forced = bool(num_clusters)

        def _assign(centroids_: np.ndarray, constrained: bool):
            # existing cdist pass (stock), factored out so the duration guard
            # can re-run it against the surviving centroids
            e2k_distance = rearrange(
                cdist(
                    rearrange(embeddings, "c s d -> (c s) d"),
                    centroids_,
                    metric=self.metric,
                ),
                "(c s) k -> c s k",
                c=num_chunks,
                s=num_speakers,
            )
            soft = 2 - e2k_distance
            if constrained:
                const = soft.min() - 1.0  # const < any_valid_score
                soft[segmentations.data.sum(1) == 0] = const
                hard = self.constrained_argmax(soft)
            else:
                hard = np.argmax(soft, axis=2)
            return hard.reshape(num_chunks, num_speakers), soft

        hard_clusters, soft_clusters = _assign(centroids, constrained_assignment)
        dissolved_any = bool(info["dissolved_mass"])

        # post-assignment duration guard (PLAN §6.2); never fights a forced /
        # bounded number of clusters and never goes below `min_clusters`
        if min_cluster_duration > 0 and not forced:
            num_current = int(centroids.shape[0])
            owned = self._owned_seconds(segmentations, hard_clusters, num_current)
            info["owned_seconds"] = [round(float(v), 3) for v in owned]
            below = np.where(owned < min_cluster_duration)[0]
            floor = 1
            if min_clusters is not None and np.isfinite(min_clusters):
                floor = max(1, int(min_clusters))
            if len(below) and num_current - len(below) < floor:
                # dissolve the shortest-owning clusters only, keep >= floor
                order = np.argsort(owned[below], kind="stable")
                allowed = max(0, num_current - floor)
                below = below[order[:allowed]]
            if len(below):
                surviving = np.setdiff1d(np.arange(num_current), below)
                info["dissolved_duration"] = [int(k) for k in below]
                centroids = centroids[surviving]
                dissolved_any = True
                # merge dissolved clusters into the nearest surviving centroid:
                # every embedding is re-scored against the surviving centroids
                hard_clusters, soft_clusters = _assign(
                    centroids, constrained_assignment
                )

        # orphan re-assignment (PLAN §6.1 caveat): only when a guard actually
        # dissolved a cluster, re-assign active valid slots left at -2 to the
        # nearest surviving centroid without the one-to-one constraint
        if dissolved_any:
            active_slots = np.sum(segmentations.data, axis=1) > 0
            valid = ~np.any(np.isnan(embeddings), axis=2)
            orphans = (hard_clusters == -2) & active_slots & valid
            if np.any(orphans):
                hard_clusters[orphans] = np.argmax(
                    soft_clusters[orphans], axis=-1
                ).astype(hard_clusters.dtype)
                info["reassigned_slots"] = int(np.count_nonzero(orphans))

        # diagnostics: active slots still thrown away (missed-speech tracker)
        active_slots = np.sum(segmentations.data, axis=1) > 0
        info["dropped_active_slots"] = int(
            np.count_nonzero((hard_clusters == -2) & active_slots)
        )
        info["K_final"] = int(centroids.shape[0])

        return hard_clusters, soft_clusters, centroids


class OracleClustering(BaseClustering):
    """Oracle clustering"""

    expects_num_clusters: bool = True

    def __call__(
        self,
        embeddings: np.ndarray | None = None,
        segmentations: SlidingWindowFeature | None = None,
        file: AudioFile | None = None,
        frames: SlidingWindow | None = None,
        **kwargs,
    ) -> np.ndarray:
        """Apply oracle clustering

        Parameters
        ----------
        embeddings : (num_chunks, num_speakers, dimension) array, optional
            Sequence of embeddings. When provided, compute speaker centroids
            based on these embeddings.
        segmentations : (num_chunks, num_frames, num_speakers) array
            Binary segmentations.
        file : AudioFile
        frames : SlidingWindow

        Returns
        -------
        hard_clusters : (num_chunks, num_speakers) array
            Hard cluster assignment (hard_clusters[c, s] = k means that sth speaker
            of cth chunk is assigned to kth cluster)
        soft_clusters : (num_chunks, num_speakers, num_clusters) array
            Soft cluster assignment (the higher soft_clusters[c, s, k], the most likely
            the sth speaker of cth chunk belongs to kth cluster)
        centroids : (num_clusters, dimension), optional
            Clusters centroids if `embeddings` is provided, None otherwise.
        """

        num_chunks, num_frames, num_speakers = segmentations.data.shape
        window = segmentations.sliding_window

        oracle_segmentations = oracle_segmentation(file, window, frames=frames)
        #   shape: (num_chunks, num_frames, true_num_speakers)

        file["oracle_segmentations"] = oracle_segmentations

        _, oracle_num_frames, num_clusters = oracle_segmentations.data.shape

        segmentations = segmentations.data[:, : min(num_frames, oracle_num_frames)]
        oracle_segmentations = oracle_segmentations.data[
            :, : min(num_frames, oracle_num_frames)
        ]

        hard_clusters = -2 * np.ones((num_chunks, num_speakers), dtype=np.int8)
        soft_clusters = np.zeros((num_chunks, num_speakers, num_clusters))
        for c, (segmentation, oracle) in enumerate(
            zip(segmentations, oracle_segmentations)
        ):
            _, (permutation, *_) = permutate(oracle[np.newaxis], segmentation)
            for j, i in enumerate(permutation):
                if i is None:
                    continue
                hard_clusters[c, i] = j
                soft_clusters[c, i, j] = 1.0

        if embeddings is None:
            return hard_clusters, soft_clusters, None

        (
            train_embeddings,
            train_chunk_idx,
            train_speaker_idx,
        ) = self.filter_embeddings(
            embeddings,
            segmentations=segmentations,
            min_active_ratio=self.min_active_ratio,
        )

        train_clusters = hard_clusters[train_chunk_idx, train_speaker_idx]
        centroids = np.vstack(
            [
                np.mean(train_embeddings[train_clusters == k], axis=0)
                for k in range(num_clusters)
            ]
        )

        return hard_clusters, soft_clusters, centroids


class Clustering(Enum):
    AgglomerativeClustering = AgglomerativeClustering
    KMeansClustering = KMeansClustering
    VBxClustering = VBxClustering
    VBxClusteringV2 = VBxClusteringV2
    OracleClustering = OracleClustering
