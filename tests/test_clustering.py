"""CPU tests of the soft same-window cannot-link clustering: synthetic embeddings, no checkpoints."""

import numpy as np
import pytest
from pyannote.audio.pipelines.clustering import AgglomerativeClustering
from pyannote.core import SlidingWindow, SlidingWindowFeature

from suplime.clustering import SoftCannotLinkClustering

F = 1000  # segmentation frames per 10 s window
FRAMES = SlidingWindow(start=0.0, duration=0.01, step=0.01)  # 10 ms per frame
PARAMS = {"method": "centroid", "min_cluster_size": 1, "threshold": 0.75}


def _unit(angle_deg):
    a = np.deg2rad(angle_deg)
    return np.array([np.cos(a), np.sin(a)])


def _angle_for_distance(d):
    """Angle (degrees) between two unit vectors at Euclidean distance d."""
    return np.rad2deg(2 * np.arcsin(d / 2))


def _segmentations(activity, n_slots):
    """activity[c][s] = (first_frame, last_frame) of slot s in window c, or None."""
    seg = np.zeros((len(activity), F, n_slots))
    for c, window in enumerate(activity):
        for s, span in enumerate(window):
            if span is not None:
                seg[c, span[0] : span[1], s] = 1.0
    return SlidingWindowFeature(seg, SlidingWindow(start=0.0, duration=10.0, step=1.0))


def _cluster(embeddings, activity, penalty=0.2, num_clusters=None, **params):
    clustering = SoftCannotLinkClustering(penalty=penalty)
    clustering.instantiate({**PARAMS, **params})
    segmentations = _segmentations(activity, embeddings.shape[1])
    return clustering(
        embeddings, segmentations=segmentations, frames=FRAMES, num_clusters=num_clusters
    )


def _two_speaker_windows(distance, overlap_frames, n=6):
    """n windows with the same two speakers, talking together for overlap_frames."""
    emb = np.tile(np.stack([_unit(0), _unit(_angle_for_distance(distance))]), (n, 1, 1))
    first = 500 + overlap_frames // 2
    return emb, [[(0, first), (first - overlap_frames, F)]] * n


def _n_speakers(hard):
    return len(np.unique(hard[hard >= 0]))


@pytest.mark.parametrize(
    "distance, overlap_frames, expected", [(0.60, 100, 2), (0.50, 100, 1), (0.60, 0, 1)]
)
def test_penalty_blocks_a_merge_only_when_the_evidence_is_weak(distance, overlap_frames, expected):
    # cost = distance + 0.2 when conflicting: 0.8 > 0.75 (no merge), 0.7 <= 0.75 (merge)
    emb, activity = _two_speaker_windows(distance, overlap_frames)
    assert _n_speakers(_cluster(emb, activity)[0]) == expected


@pytest.mark.parametrize("overlap_frames, expected", [(9, 1), (10, 2)])
def test_overlap_cutoff_is_0_1_seconds(overlap_frames, expected):
    emb, activity = _two_speaker_windows(0.60, overlap_frames)
    assert _n_speakers(_cluster(emb, activity)[0]) == expected


def test_conflict_survives_a_merge():
    # A and B talk together (distance 0.6, cost 0.8 > threshold). C is exactly on A and never talks
    # with B: after A and C merge, B must still pay the penalty to join them.
    a, b = _unit(0), _unit(_angle_for_distance(0.6))
    emb = np.full((8, 2, 2), np.nan)
    activity = [[None, None] for _ in range(8)]
    for c in range(4):
        emb[c] = np.stack([a, b])
        activity[c] = [(0, 600), (500, F)]
    for c in range(4, 8):
        emb[c, 0], activity[c][0] = a, (0, F)
    hard, _, _ = _cluster(emb, activity)
    assert _n_speakers(hard) == 2
    assert hard[0, 0] == hard[4, 0] != hard[0, 1]


@pytest.mark.parametrize("penalty, joint", [(0.2, True), (0.05, False)])
def test_window_assignment_is_joint_and_soft(penalty, joint):
    # clusters X (0 deg) and Y (90 deg) from single-slot windows; one window has two fully
    # overlapping slots at 0 and 40 deg. Both are closest to X, but giving the second one to Y
    # costs only 0.123 in similarity: worth it for a 0.2 penalty, not for 0.05.
    emb = np.full((9, 2, 2), np.nan)
    activity = [[None, None] for _ in range(9)]
    for c in range(8):
        emb[c, 0], activity[c][0] = _unit(0 if c < 4 else 90), (0, F)
    emb[8] = np.stack([_unit(0), _unit(40)])
    activity[8] = [(0, F), (0, F)]
    hard, _, _ = _cluster(emb, activity, penalty=penalty)
    assert hard[8, 0] == hard[0, 0]
    assert (hard[8, 1] == hard[4, 0]) == joint


def _no_overlap_case(rng, n_windows, n_slots=3, dim=16):
    """Embeddings with very different norms and segmentations in which slots never overlap, so the
    penalty can never apply and the result has to be pyannote's."""
    centers = rng.normal(size=(4, dim))
    labels = rng.integers(0, 4, size=(n_windows, n_slots))
    emb = centers[labels] + 0.8 * rng.normal(size=(n_windows, n_slots, dim))
    emb *= rng.lognormal(0.0, 1.0, size=(n_windows, n_slots, 1))
    seg = np.zeros((n_windows, F, n_slots))
    for s in range(n_slots):
        seg[:, 300 * s : 300 * (s + 1), s] = 1.0
    return emb, SlidingWindowFeature(seg, SlidingWindow(start=0.0, duration=10.0, step=1.0))


def _both(emb, segmentations, params, penalty=0.2, **call):
    """(soft mode, pyannote) results on the same input."""
    out = []
    for clustering in (SoftCannotLinkClustering(penalty=penalty), AgglomerativeClustering()):
        clustering.instantiate(params)
        out.append(clustering(emb.copy(), segmentations=segmentations, frames=FRAMES, **call))
    return out


def test_zero_penalty_is_pyannote_agglomerative_clustering():
    rng = np.random.default_rng(0)
    centers = rng.normal(size=(3, 16))
    emb = centers[rng.integers(0, 3, size=(40, 3))] + 0.35 * rng.normal(size=(40, 3, 16))
    emb /= np.linalg.norm(emb, axis=-1, keepdims=True)
    # every slot has 300 frames to itself, plus a random shared stretch
    seg = np.zeros((40, F, 3))
    for s in range(3):
        seg[:, 300 * s : 300 * (s + 1), s] = 1.0
    seg[:, 900:, :] = rng.integers(0, 2, size=(40, 100, 3))
    segmentations = SlidingWindowFeature(seg, SlidingWindow(start=0.0, duration=10.0, step=1.0))

    ours = SoftCannotLinkClustering(penalty=0.0)
    stock = AgglomerativeClustering()
    for clustering in (ours, stock):
        clustering.instantiate({**PARAMS, "threshold": 0.9})
    a, _, _ = ours(emb.copy(), segmentations=segmentations, frames=FRAMES)
    b, _, _ = stock(emb.copy(), segmentations=segmentations)
    assert len(np.unique(b)) > 1
    np.testing.assert_array_equal(a[:, :, None] == a[:, None, :], b[:, :, None] == b[:, None, :])


@pytest.mark.parametrize("seed", range(40))
def test_small_clusters_are_attached_like_pyannote_on_unnormalised_embeddings(seed):
    # no overlap anywhere, so the result must be pyannote's: small clusters go to the large cluster whose
    # mean of the L2-normalised embeddings is closest, not the mean of the raw ones
    emb, seg = _no_overlap_case(np.random.default_rng(seed), n_windows=20)
    params = {"method": "centroid", "min_cluster_size": 12, "threshold": 0.72}
    ours, stock = _both(emb, seg, params)
    np.testing.assert_array_equal(ours[0][:, :, None] == ours[0][:, None, :], stock[0][:, :, None] == stock[0][:, None, :])


@pytest.mark.parametrize("call", [{"num_clusters": 1}, {"max_clusters": 1}])
def test_a_single_speaker_skips_the_clustering_like_pyannote(call):
    emb, seg = _no_overlap_case(np.random.default_rng(1), n_windows=20)
    params = {"method": "centroid", "min_cluster_size": 12, "threshold": 0.72}
    (hard, soft, centroids), (hard0, soft0, centroids0) = _both(emb, seg, params, **call)
    np.testing.assert_array_equal(hard, hard0)
    np.testing.assert_array_equal(soft, soft0)
    np.testing.assert_allclose(centroids, centroids0, rtol=1e-5)


def test_fewer_than_two_training_embeddings_is_a_single_speaker_like_pyannote():
    # only one slot has enough speech on its own to train on; the others are valid but too short.
    # pyannote then does no clustering, and there is no fallback that clusters the short ones
    emb, seg = _no_overlap_case(np.random.default_rng(2), n_windows=10)
    data = seg.data.copy()
    data[:, :, :] = 0.0
    data[:, 0:300, 0] = 1.0
    data[1:, 0:300, 0] = 0.0
    data[:, 300:350, 1] = 1.0  # 50 frames: below the 20 % of the window needed to train
    seg = SlidingWindowFeature(data, seg.sliding_window)
    params = {"method": "centroid", "min_cluster_size": 12, "threshold": 0.72}
    ours, stock = _both(emb, seg, params)
    assert (stock[0] == 0).all()
    np.testing.assert_array_equal(ours[0], stock[0])


@pytest.mark.parametrize("num_clusters", [1, 2])
def test_speaker_count_is_respected(num_clusters):
    emb, activity = _two_speaker_windows(0.60, overlap_frames=100)
    hard, _, centroids = _cluster(emb, activity, threshold=0.3, num_clusters=num_clusters)
    assert _n_speakers(hard) == num_clusters == len(centroids)


def test_slots_without_embedding_are_handled_like_pyannote():
    # pyannote gives a slot without embedding (NaN) cluster 0 and no similarity; the pipeline masks
    # inactive slots itself afterwards. Soft mode must not drop such speech.
    emb, activity = _two_speaker_windows(0.60, overlap_frames=100)
    emb = np.concatenate([emb, np.full((1, 2, 2), np.nan)])
    hard, soft, _ = _cluster(emb, activity + [[None, None]])
    assert (hard[-1] == 0).all() and np.isnan(soft[-1]).all()


def test_active_slot_whose_embedding_is_nan_goes_to_cluster_0_like_pyannote():
    emb, seg = _no_overlap_case(np.random.default_rng(0), n_windows=40)
    emb[3, 1] = np.nan  # active for 300 frames, but too short to embed
    ours, stock = _both(emb, seg, {"method": "centroid", "min_cluster_size": 12, "threshold": 0.9})
    assert (ours[0][3, 1], stock[0][3, 1]) == (0, 0)
    np.testing.assert_array_equal(ours[0], stock[0])


def test_only_centroid_linkage_is_supported():
    emb, activity = _two_speaker_windows(0.60, overlap_frames=100)
    with pytest.raises(ValueError, match="centroid"):
        _cluster(emb, activity, method="average")


# ---- pipeline wiring (random-init segmentation model, stubbed embedding: no checkpoints) ----
class _StubEmbedding:
    sample_rate = 16000
    metric = "cosine"

    def __init__(self, *args, **kwargs):
        pass


def _pipeline(monkeypatch, **kwargs):
    import torchaudio
    from pyannote.audio.core.task import Problem, Resolution, Specifications

    from suplime import SuplimeDiarization, pipeline
    from suplime.models import SuplimeSegmentation

    model = SuplimeSegmentation(wav2vec=dict(torchaudio.pipelines.WAVLM_BASE_PLUS._params))
    model.specifications = Specifications(
        problem=Problem.MONO_LABEL_CLASSIFICATION,
        resolution=Resolution.FRAME,
        duration=10.0,
        classes=["speaker#1", "speaker#2", "speaker#3", "speaker#4"],
        powerset_max_classes=2,
        permutation_invariant=True,
    )
    model.build()
    monkeypatch.setattr(pipeline, "PretrainedSpeakerEmbedding", _StubEmbedding)
    return SuplimeDiarization(segmentation=model, embedding="stub", **kwargs)


def test_pipeline_flag_selects_soft_clustering_and_default_is_untouched(monkeypatch):
    assert type(_pipeline(monkeypatch).clustering) is AgglomerativeClustering

    pipeline = _pipeline(monkeypatch, soft_cannot_link=True, cannot_link_penalty=0.3)
    assert isinstance(pipeline.clustering, SoftCannotLinkClustering)
    assert pipeline.clustering.penalty == 0.3 and pipeline.clustering.min_overlap == 0.1
    pipeline.instantiate(pipeline.default_parameters())
    assert pipeline.parameters(instantiated=True)["clustering"] == {
        "method": "centroid",
        "min_cluster_size": 12,
        "threshold": 0.72,
    }


def test_pipeline_flag_is_refused_for_other_clusterings():
    from suplime import SuplimeDiarization

    with pytest.raises(ValueError, match="AgglomerativeClustering"):
        SuplimeDiarization(clustering="KMeansClustering", soft_cannot_link=True)


def _naive_merge_history(x, forb, penalty, threshold):
    """Reference: greedy centroid linkage that recomputes every centroid distance from scratch at each step."""
    members = {i: [i] for i in range(len(x))}
    history = []
    while len(members) > 1:
        ids = list(members)
        best = None
        for p, a in enumerate(ids):
            for b in ids[p + 1 :]:
                cost = np.linalg.norm(x[members[a]].mean(0) - x[members[b]].mean(0))
                cost += penalty * forb[np.ix_(members[a], members[b])].any()
                if best is None or cost < best[0] - 1e-12:
                    best = (cost, a, b)
        cost, a, b = best
        if cost > threshold:
            break
        members[a] += members.pop(b)
        history.append((a, b))
    return history


@pytest.mark.parametrize("penalty", [0.0, 0.2, 0.6])
def test_merger_matches_naive_centroid_linkage_with_penalty(penalty):
    from suplime.clustering import _Merger

    rng = np.random.default_rng(7)
    centers = rng.normal(size=(4, 8))
    x = centers[rng.integers(0, 4, 60)] + 0.25 * rng.normal(size=(60, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    forb = np.zeros((60, 60), bool)
    for i in range(0, 60, 2):  # pairs that are cannot-link, as for two slots of one window
        forb[i, i + 1] = forb[i + 1, i] = True
    merger = _Merger(x, forb, penalty)
    merger.run(0.9)
    got = [(a, b) for a, b, _ in merger.history]
    want = _naive_merge_history(x, forb, penalty, 0.9)
    assert got == want
    assert len(got) > 10


def _merger_input(n, seed, noise=0.25, dim=8, forb_rate=0.3):
    rng = np.random.default_rng(seed)
    centers = rng.normal(size=(4, dim))
    x = centers[rng.integers(0, 4, n)] + noise * rng.normal(size=(n, dim))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    forb = np.zeros((n, n), bool)
    for i in range(0, n - 1, 2):
        if rng.random() < forb_rate:
            forb[i, i + 1] = forb[i + 1, i] = True
    return x, forb


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("noise", [0.1, 0.5])
def test_merger_matches_naive_centroid_linkage_on_more_inputs(seed, noise):
    # rows whose neighbour was merged away are only rescanned when they could be the next merge:
    # the order of the merges must not change
    from suplime.clustering import _Merger

    x, forb = _merger_input(70, seed, noise)
    merger = _Merger(x, forb, 0.2)
    merger.run(0.9)
    assert [(a, b) for a, b, _ in merger.history] == _naive_merge_history(x, forb, 0.2, 0.9)


def test_merger_rescans_few_rows():
    # once a big cluster has formed most rows point to it; rescanning all of them after every merge made the
    # clustering cubic. Eager rescanning needs 6783 rescans on this input, lazy 1862.
    from suplime.clustering import _Merger

    class Counting(_Merger):
        rescans = 0

        def _refresh_row(self, k):
            Counting.rescans += 1
            super()._refresh_row(k)

    x, forb = _merger_input(800, 3, noise=0.25, dim=16, forb_rate=0.2)
    merger = Counting(x, forb, 0.2)
    merger.run(0.72)
    assert len(merger.history) > 700
    assert Counting.rescans < 3 * len(x)
