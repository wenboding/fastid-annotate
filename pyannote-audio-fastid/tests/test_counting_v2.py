# -*- coding: utf-8 -*-
"""Synthetic tests for VBxClusteringV2 counting guards (PLAN section 6, phase P5).

No GPU, no model download: a dummy identity PLDA drives `cluster_vbx` on
synthetic Gaussian clusters that satisfy the PLDA model assumptions
(speaker means ~ N(0, phi*I) with large phi, within-speaker ~ N(mean, I)),
as in PLAN section 6.1 ("3 well-separated Gaussian clusters + 1 micro-cluster").
With these constants VBx keeps every true cluster as its own component
(the micro-cluster's posterior mass ~= its number of training embeddings),
so the guards -- not VBx itself -- decide survival.
"""
from __future__ import annotations

import numpy as np
from pyannote.core import SlidingWindow, SlidingWindowFeature

from pyannote.audio.pipelines.clustering import (
    Clustering,
    VBxClustering,
    VBxClusteringV2,
)

DIM = 16
NUM_FRAMES = 50  # per chunk
CHUNK_DURATION = 5.0
CHUNK_STEP = 5.0  # non-overlapping chunks: owned seconds are easy to reason about
SCALE = 10.0  # |speaker mean|; between-class variance >> within-class (std 1)
PHI = 100.0  # between-class covariance handed to VBx

STOCK_PARAMS = {"threshold": 0.6, "Fa": 0.07, "Fb": 0.8}
V2_DEFAULTS = {
    **STOCK_PARAMS,
    "min_cluster_mass": 0,
    "min_cluster_duration": 0.0,
    "min_active_ratio": 0.2,
}


class IdentityPLDA:
    """Dummy PLDA: identity transform, constant between-class covariance."""

    def __init__(self, dim: int = DIM, phi_value: float = PHI):
        self._phi = np.full(dim, phi_value)

    @property
    def phi(self):
        return self._phi

    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        return np.asarray(embeddings, dtype=np.float64)


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def make_scene(
    big_sizes=(20, 20, 20),
    micro_size=3,
    seed: int = 0,
    active_frames: int = 40,
):
    """Synthetic (embeddings, segmentations) with len(big_sizes) well-separated
    clusters plus one micro-cluster of `micro_size` members.

    One chunk per cluster member; each chunk has exactly one active local
    speaker (slot 0) with `active_frames` frames of solo speech, so every
    active slot is a training embedding and owns active_frames * 0.1 s.
    Returns (embeddings, segmentations, slot_cluster) where slot_cluster[c]
    is the true cluster of chunk c (micro == len(big_sizes)).
    """
    rng = np.random.default_rng(seed)
    means = [SCALE * np.eye(DIM)[i] for i in range(len(big_sizes) + 1)]

    rows = []
    slot_cluster = []
    for k, size in enumerate(list(big_sizes) + [micro_size]):
        for _ in range(size):
            rows.append(means[k] + rng.standard_normal(DIM))
            slot_cluster.append(k)
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    slot_cluster = [slot_cluster[i] for i in order]

    num_chunks = len(rows)
    embeddings = np.full((num_chunks, 3, DIM), np.nan)
    seg = np.zeros((num_chunks, NUM_FRAMES, 3), dtype=np.float32)
    for c, e in enumerate(rows):
        embeddings[c, 0] = e
        seg[c, :active_frames, 0] = 1.0

    window = SlidingWindow(duration=CHUNK_DURATION, step=CHUNK_STEP, start=0.0)
    segmentations = SlidingWindowFeature(seg, window)
    return embeddings, segmentations, np.array(slot_cluster)


def instantiate_v2(**overrides) -> VBxClusteringV2:
    params = {**V2_DEFAULTS, **overrides}
    return VBxClusteringV2(IdentityPLDA()).instantiate(params)


def call(clustering, embeddings, segmentations, **kwargs):
    return clustering(
        embeddings,
        segmentations=segmentations,
        num_clusters=kwargs.pop("num_clusters", None),
        min_clusters=kwargs.pop("min_clusters", 1),
        max_clusters=kwargs.pop("max_clusters", np.inf),
        **kwargs,
    )


# ----------------------------------------------------------------------------
# registration / selectability
# ----------------------------------------------------------------------------


def test_registered_in_enum():
    assert Clustering["VBxClusteringV2"].value is VBxClusteringV2
    assert issubclass(VBxClusteringV2, VBxClustering)
    assert VBxClusteringV2.expects_num_clusters is False


def test_parameters_declared():
    v2 = VBxClusteringV2(IdentityPLDA())
    names = set(v2.parameters())
    assert {"threshold", "Fa", "Fb", "min_cluster_mass",
            "min_cluster_duration", "min_active_ratio"} <= names


# ----------------------------------------------------------------------------
# flag-off equivalence (PLAN section 6: default values reproduce stock exactly)
# ----------------------------------------------------------------------------


def test_defaults_reproduce_stock_byte_identical():
    embeddings, segmentations, _ = make_scene()
    stock = VBxClustering(IdentityPLDA()).instantiate(STOCK_PARAMS)
    v2 = instantiate_v2()

    h1, s1, c1 = call(stock, embeddings.copy(), segmentations)
    h2, s2, c2 = call(v2, embeddings.copy(), segmentations)

    assert h1.dtype == h2.dtype and h1.tobytes() == h2.tobytes()
    assert s1.tobytes() == s2.tobytes()
    assert c1.tobytes() == c2.tobytes()
    # stock keeps all 4 clusters (micro mass ~3 > eps) at defaults
    assert c2.shape[0] == 4
    assert v2.last_info["K_vbx"] == 4
    assert v2.last_info["K_final"] == 4
    assert v2.last_info["dissolved_mass"] == []
    assert v2.last_info["dissolved_duration"] == []
    assert v2.last_info["reassigned_slots"] == 0


def test_defaults_reproduce_stock_early_exit():
    # < 2 training embeddings branch (single ~5 s utterance)
    embeddings, segmentations, _ = make_scene(big_sizes=(1,), micro_size=0)
    stock = VBxClustering(IdentityPLDA()).instantiate(STOCK_PARAMS)
    v2 = instantiate_v2()
    h1, s1, c1 = call(stock, embeddings.copy(), segmentations)
    h2, s2, c2 = call(v2, embeddings.copy(), segmentations)
    assert h1.tobytes() == h2.tobytes()
    assert s1.tobytes() == s2.tobytes()
    assert c1.tobytes() == c2.tobytes()
    assert v2.last_info.get("early_exit") is True


# ----------------------------------------------------------------------------
# minimum cluster mass (PLAN section 6.1)
# ----------------------------------------------------------------------------


def test_min_cluster_mass_dissolves_micro_cluster_no_frame_lost():
    embeddings, segmentations, slot_cluster = make_scene(micro_size=3)
    v2 = instantiate_v2(min_cluster_mass=5)
    hard, soft, centroids = call(v2, embeddings.copy(), segmentations)

    # micro-cluster (3 embeddings => posterior mass ~3 < 5) dissolved
    assert v2.last_info["K_vbx"] == 4
    assert centroids.shape[0] == 3
    assert v2.last_info["K_final"] == 3
    assert len(v2.last_info["dissolved_mass"]) == 1

    # no frame lost: every active slot (all are valid) is assigned >= 0
    active = segmentations.data.sum(axis=1) > 0
    assert np.all(hard[active] >= 0)
    assert v2.last_info["dropped_active_slots"] == 0

    # pruned members were re-scored by the cdist pass onto surviving centroids:
    # each former micro slot goes to its geometrically nearest centroid
    micro_chunks = np.where(slot_cluster == 3)[0]
    for c in micro_chunks:
        e = embeddings[c, 0]
        d = [1 - np.dot(_unit(e), _unit(k)) for k in centroids]
        assert hard[c, 0] == int(np.argmin(d))


def test_min_cluster_mass_zero_keeps_eps_rule():
    # counting rule stays sp > 1e-7 at mass == 0 (stock survivors kept)
    embeddings, segmentations, _ = make_scene()
    v2 = instantiate_v2(min_cluster_mass=0)
    _, _, centroids = call(v2, embeddings.copy(), segmentations)
    assert centroids.shape[0] == v2.last_info["K_vbx"] == 4


def test_min_cluster_mass_never_dissolves_all():
    embeddings, segmentations, _ = make_scene(big_sizes=(8, 8), micro_size=2)
    v2 = instantiate_v2(min_cluster_mass=30)  # above every cluster's mass
    hard, _, centroids = call(v2, embeddings.copy(), segmentations)
    assert centroids.shape[0] == 1  # most massive cluster kept
    active = segmentations.data.sum(axis=1) > 0
    assert np.all(hard[active] >= 0)  # everything re-assigned to it


# ----------------------------------------------------------------------------
# duration guard (PLAN section 6.2)
# ----------------------------------------------------------------------------


def test_duration_guard_dissolves_short_cluster():
    # micro cluster (3 members, 3 s active each) owns 9 s; big ones own 60 s
    # (a 2-member micro-cluster is absorbed by VBx itself at defaults, so use 3)
    embeddings, segmentations, slot_cluster = make_scene(
        micro_size=3, active_frames=30
    )
    sanity = instantiate_v2()
    _, _, c_before = call(sanity, embeddings.copy(), segmentations)
    assert c_before.shape[0] == 4  # survives without the guard

    v2 = instantiate_v2(min_cluster_duration=9.5)
    hard, soft, centroids = call(v2, embeddings.copy(), segmentations)
    assert centroids.shape[0] == 3
    assert v2.last_info["dissolved_duration"] != []
    assert "owned_seconds" in v2.last_info

    # dissolved members merged into the nearest surviving centroid; no loss
    active = segmentations.data.sum(axis=1) > 0
    assert np.all(hard[active] >= 0)
    assert v2.last_info["dropped_active_slots"] == 0
    micro_chunks = np.where(slot_cluster == 3)[0]
    for c in micro_chunks:
        e = embeddings[c, 0]
        d = [1 - np.dot(_unit(e), _unit(k)) for k in centroids]
        assert hard[c, 0] == int(np.argmin(d))


def test_duration_guard_measures_aggregated_not_summed_frames():
    # overlapping chunks: the same ~7 s of speech seen by 4 chunks each must
    # count ~7 s once (aggregated), not 16 s (summed per-chunk)
    rng = np.random.default_rng(1)
    num_chunks = 8
    embeddings = np.full((num_chunks, 3, DIM), np.nan)
    seg = np.zeros((num_chunks, NUM_FRAMES, 3), dtype=np.float32)
    for c in range(num_chunks):
        mean = SCALE * np.eye(DIM)[0 if c < 4 else 1]
        embeddings[c, 0] = mean + rng.standard_normal(DIM)
        seg[c, :40, 0] = 1.0
    window = SlidingWindow(duration=CHUNK_DURATION, step=1.0, start=0.0)  # 80 % overlap
    segmentations = SlidingWindowFeature(seg, window)

    v2 = instantiate_v2(min_cluster_duration=0.5)
    hard, _, centroids = call(v2, embeddings.copy(), segmentations)
    assert centroids.shape[0] == 2
    owned = v2.last_info.get("owned_seconds")
    assert owned is not None
    # chunks 0..3 cover [0,4],[1,5],[2,6],[3,7] s -> ~7 s aggregated, not 16 s
    assert all(4.0 < o < 10.0 for o in owned)


def test_duration_guard_respects_min_clusters_floor():
    # every cluster below the duration threshold: the floor (min_clusters)
    # must win and nothing may be dissolved past it
    embeddings, segmentations, _ = make_scene(
        big_sizes=(3, 3), micro_size=0, active_frames=20  # 6 s owned each
    )
    v2 = instantiate_v2(min_cluster_duration=10.0)
    hard, _, centroids = call(
        v2, embeddings.copy(), segmentations, min_clusters=2, max_clusters=np.inf
    )
    assert centroids.shape[0] >= 2


# ----------------------------------------------------------------------------
# orphan re-assignment (PLAN section 6.1 caveat)
# ----------------------------------------------------------------------------


def test_orphan_slots_reassigned_without_one_to_one_constraint():
    # chunks with TWO active slots; after the mass guard removes the micro
    # cluster, K_final == 1 < 2 active slots: the one-to-one constrained
    # assignment can only place one slot; the orphan must be re-assigned
    rng = np.random.default_rng(2)
    num_chunks = 12
    embeddings = np.full((num_chunks, 3, DIM), np.nan)
    seg = np.zeros((num_chunks, NUM_FRAMES, 3), dtype=np.float32)
    for c in range(num_chunks):
        embeddings[c, 0] = SCALE * np.eye(DIM)[0] + rng.standard_normal(DIM)
        seg[c, :40, 0] = 1.0
    # 2 chunks carry a second, micro-cluster slot with exclusive frames 35..50
    for c in (0, 1):
        embeddings[c, 1] = SCALE * np.eye(DIM)[1] + rng.standard_normal(DIM)
        seg[c, 35:50, 1] = 1.0
    window = SlidingWindow(duration=CHUNK_DURATION, step=CHUNK_STEP, start=0.0)
    segmentations = SlidingWindowFeature(seg, window)

    # sanity: without guards the micro slots form their own cluster (K == 2)
    v2_off = instantiate_v2(min_active_ratio=0.05)
    _, _, c0 = call(v2_off, embeddings.copy(), segmentations)
    assert c0.shape[0] == 2

    v2 = instantiate_v2(min_active_ratio=0.05, min_cluster_mass=6)
    hard, soft, centroids = call(v2, embeddings.copy(), segmentations)
    assert centroids.shape[0] == 1
    # both slots of chunks 0 and 1 are active; with K == 1 the constrained
    # assignment orphans one of them; V2 re-assigns it to the single centroid
    active = segmentations.data.sum(axis=1) > 0
    valid = ~np.any(np.isnan(embeddings), axis=2)
    assert np.all(hard[active & valid] == 0)
    assert v2.last_info["reassigned_slots"] == 2
    assert v2.last_info["dropped_active_slots"] == 0


def test_no_reassignment_when_no_guard_fires():
    # guards enabled but harmless on this file: output equals stock
    embeddings, segmentations, _ = make_scene()
    stock = VBxClustering(IdentityPLDA()).instantiate(STOCK_PARAMS)
    v2 = instantiate_v2(min_cluster_mass=2, min_cluster_duration=1.0)
    h1, s1, c1 = call(stock, embeddings.copy(), segmentations)
    h2, s2, c2 = call(v2, embeddings.copy(), segmentations)
    assert h1.tobytes() == h2.tobytes()
    assert s1.tobytes() == s2.tobytes()
    assert c1.tobytes() == c2.tobytes()
    assert v2.last_info["dissolved_mass"] == []
    assert v2.last_info["dissolved_duration"] == []
    assert v2.last_info["reassigned_slots"] == 0


# ----------------------------------------------------------------------------
# forced number of speakers / determinism
# ----------------------------------------------------------------------------


def test_forced_num_clusters_wins_over_guards():
    embeddings, segmentations, _ = make_scene()
    v2 = instantiate_v2(min_cluster_mass=5, min_cluster_duration=9.0)
    hard, _, centroids = call(
        v2, embeddings.copy(), segmentations, num_clusters=4, min_clusters=4,
        max_clusters=4,
    )
    assert centroids.shape[0] == 4  # guards must not fight expected_num_speakers
    assert v2.last_info["dissolved_duration"] == []


def test_determinism_byte_identical_across_reruns():
    embeddings, segmentations, _ = make_scene(micro_size=2)
    for params in (
        {},
        {"min_cluster_mass": 5},
        {"min_cluster_duration": 9.0},
        {"min_cluster_mass": 5, "min_cluster_duration": 9.0},
    ):
        v2a = instantiate_v2(**params)
        v2b = instantiate_v2(**params)
        h1, s1, c1 = call(v2a, embeddings.copy(), segmentations)
        h2, s2, c2 = call(v2b, embeddings.copy(), segmentations)
        assert h1.tobytes() == h2.tobytes(), params
        assert s1.tobytes() == s2.tobytes(), params
        assert c1.tobytes() == c2.tobytes(), params


def test_min_active_ratio_is_tunable():
    embeddings, segmentations, _ = make_scene(active_frames=12)  # 24 % of frames
    v2_strict = instantiate_v2(min_active_ratio=0.3)
    v2_loose = instantiate_v2(min_active_ratio=0.2)
    call(v2_strict, embeddings.copy(), segmentations)
    n_strict = v2_strict.last_info["num_train_embeddings"]
    call(v2_loose, embeddings.copy(), segmentations)
    n_loose = v2_loose.last_info["num_train_embeddings"]
    assert n_strict == 0 or n_strict < n_loose
    assert n_loose == embeddings.shape[0]
