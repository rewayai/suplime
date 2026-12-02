# MIT License
#
# Copyright (c) 2026 Re:WayAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Agglomerative clustering with a soft same-window cannot-link penalty.

Two speaker slots of the *same* segmentation window that are predicted active together for at
least ``min_overlap`` seconds are different people, but pyannote's ``AgglomerativeClustering`` only
sees the embeddings and can still put them in one recording-level cluster.
``SoftCannotLinkClustering`` adds a finite cost, ``penalty``, whenever two clusters (or a slot and
a cluster) would be joined across such a pair:

* merging: ``||mean(P) - mean(Q)|| + penalty * [any member of P conflicts with any member of Q]``
  on L2-normalised embeddings, merged while the cost is ``<= threshold``;
* small clusters go to the large cluster of lowest ``cosine distance + penalty * conflict``;
* every slot is finally assigned window by window, maximising
  ``sum(similarity) - penalty * (conflicting pairs sharing a cluster)``.

The penalty is in the units of ``threshold`` and it is soft: strong embedding evidence still
wins. Everything else follows ``AgglomerativeClustering``.
"""

import itertools
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pyannote.audio.pipelines.clustering import AgglomerativeClustering
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import cdist


def _n_large(labels: np.ndarray, min_size: int) -> int:
    return int((np.unique(labels, return_counts=True)[1] >= min_size).sum())


def _labels_from_history(n: int, history) -> np.ndarray:
    """Cluster labels after replaying the merges ``[(a, b, cost), ...]`` of ``n`` singletons."""
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, _ in history:
        parent[find(b)] = find(a)
    return np.unique([find(i) for i in range(n)], return_inverse=True)[1]


def _pairwise_distances(x: np.ndarray, block: int = 512, workers: int = 8) -> np.ndarray:
    """``cdist(x, x)`` computed in row blocks on a thread pool, straight into the output (same result)."""
    n = len(x)
    out = np.empty((n, n))

    def fill(lo):
        out[lo : lo + block] = cdist(x[lo : lo + block], x)

    starts = range(0, n, block)
    if n < 2 * block:
        for lo in starts:
            fill(lo)
    else:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(fill, starts))
    return out


class _Merger:
    """Centroid-linkage agglomeration with a soft cannot-link penalty.

    ``forb[i, j]`` marks embeddings ``i`` and ``j`` as cannot-link; a merged cluster holds the union
    of its members' rows. The cost of a pair is the Euclidean distance of the two centroids plus
    ``penalty`` if the pair is cannot-link; the penalty is not part of the distance that later merges
    are built on, so it does not accumulate along the merge history. The distance of a merged
    cluster to every other cluster follows from the old distances with the Lance-Williams update of
    centroid linkage (as in ``scipy.cluster.hierarchy.linkage``), so the centroids are never
    recomputed. Each row remembers its nearest neighbour, so a merge costs O(n) instead of O(n^2).

    A row whose nearest neighbour was just merged away is not rescanned straight away: it keeps a lower
    bound of its cheapest pair (``stale``) and is rescanned only if that bound makes it the next merge
    candidate. Rescanning all such rows after every merge made the whole run cubic once a big cluster had
    formed, because most rows then point to it.
    """

    def __init__(self, x: np.ndarray, forb: np.ndarray, penalty: float):
        n = len(x)
        self.n = n
        self.penalty = penalty
        self.size = np.ones(n)
        self.active = np.ones(n, bool)
        self.forb = forb.copy()
        d = _pairwise_distances(x.astype(np.float64))
        if penalty:
            rows, cols = np.nonzero(self.forb)
            d[rows, cols] += penalty
        np.fill_diagonal(d, np.inf)
        self.d = d
        self.nn = d.argmin(axis=1)
        self.nnv = d[np.arange(n), self.nn]  # exact, or for a stale row a lower bound of its cheapest pair
        self.stale = np.zeros(n, bool)
        self.history: list = []

    def _refresh_row(self, k):
        self.nn[k] = self.d[k].argmin()
        self.nnv[k] = self.d[k, self.nn[k]]
        self.stale[k] = False

    def step(self, threshold: float) -> bool:
        """Merge the cheapest pair if its cost is within ``threshold``; False if none merged."""
        i = int(self.nnv.argmin())
        while self.stale[i]:  # the bound is not exact: look at the row for real, then choose again
            self._refresh_row(i)
            i = int(self.nnv.argmin())
        cost = self.nnv[i]
        if not np.isfinite(cost) or cost > threshold:
            return False
        j = int(self.nn[i])
        a, b = min(i, j), max(i, j)  # b is merged into a
        size_a, size_b = self.size[a], self.size[b]
        total = size_a + size_b
        # centroid distances (penalty removed) of the two clusters to all others, before the merge
        dist_a = self.d[a] - self.penalty * self.forb[a]
        dist_b = self.d[b] - self.penalty * self.forb[b]
        dist_ab = dist_a[b]
        squared = (size_a * dist_a**2 + size_b * dist_b**2) / total - size_a * size_b * dist_ab**2 / total**2
        row = np.sqrt(np.maximum(squared, 0.0))
        self.size[a] = total
        self.active[b] = False
        self.forb[a, :] |= self.forb[b, :]
        self.forb[:, a] |= self.forb[:, b]
        row[~self.active] = np.inf
        row += self.penalty * self.forb[a]
        row[a] = np.inf
        self.d[b, :] = np.inf
        self.d[:, b] = np.inf
        self.nnv[b] = np.inf
        self.stale[b] = False
        self.d[a, :] = row
        self.d[:, a] = row
        self._refresh_row(a)
        # rows that pointed to a or b lose their neighbour: their cheapest pair is now at least
        # min(old bound, new distance to a), because every other entry of the row is unchanged
        lost = self.active & ~self.stale & ((self.nn == a) | (self.nn == b))
        lost[a] = False
        self.stale |= lost
        np.minimum(self.nnv, row, out=self.nnv, where=self.stale)
        closer = self.active & ~self.stale & (row < self.nnv)
        closer[a] = False
        self.nn[closer], self.nnv[closer] = a, row[closer]
        self.history.append((a, b, float(cost)))
        return True

    def run(self, threshold: float, stop=None):
        while (stop is None or not stop(self.labels())) and self.step(threshold):
            pass

    def labels(self) -> np.ndarray:
        return _labels_from_history(self.n, self.history)


def _assign_windows(sims: np.ndarray, pair: np.ndarray, penalty: float) -> np.ndarray:
    """Jointly assign the slots of W windows that each have k valid slots.

    ``sims`` (W, k, K): similarity of every slot to every cluster. ``pair`` (W, k, k): True at
    ``[i, j]`` (``i < j``) when slots ``i`` and ``j`` are cannot-link. Each slot may take any of its
    ``k`` most similar clusters (at most ``k - 1`` others can block it); all ``k ** k`` combinations
    are scored as ``sum(similarity) - penalty * (cannot-link pairs sharing a cluster)`` and the best
    one wins (the first on ties). Returns (W, k) cluster indices.
    """
    n_win, k, _ = sims.shape
    cand = np.argsort(-sims, axis=-1)[..., :k]  # (W, k, kk)
    combos = np.array(list(itertools.product(range(cand.shape[-1]), repeat=k)))  # (M, k)
    cid = cand[:, np.arange(k)[None, :], combos]  # (W, M, k)
    val = np.take_along_axis(sims[:, None], cid[..., None], axis=-1)[..., 0]  # (W, M, k)
    score = np.zeros(cid.shape[:2])
    for i in range(k):
        clashes = np.zeros(cid.shape[:2], dtype=np.int64)
        for j in range(i):
            clashes += pair[:, j, i][:, None] & (cid[:, :, j] == cid[:, :, i])
        score = (score + val[:, :, i]) - penalty * clashes
    return cid[np.arange(n_win), np.argmax(score, axis=1)]


class SoftCannotLinkClustering(AgglomerativeClustering):
    """``AgglomerativeClustering`` where same-window overlapping slots pay ``penalty`` to share.

    Parameters
    ----------
    metric : {"cosine", ...}, optional
        Distance to attach small clusters and to assign slots to centroids. Defaults to "cosine".
    penalty : float, optional
        Cost added when two clusters (or a slot and a cluster) hold a cannot-link pair, in the units
        of ``threshold``. ``0`` disables the constraint. Defaults to 0.2.
    min_overlap : float, optional
        Two slots of one window are cannot-link when the model predicts both active for at least
        this many seconds. Defaults to 0.1.

    Hyper-parameters
    ----------------
    Those of ``AgglomerativeClustering``; ``method`` must be ``"centroid"``.
    """

    def __init__(self, metric: str = "cosine", penalty: float = 0.2, min_overlap: float = 0.1):
        super().__init__(metric=metric)
        if penalty < 0:
            raise ValueError(f"penalty must be non-negative, got {penalty}")
        self.penalty = penalty
        self.min_overlap = min_overlap

    def __call__(
        self,
        embeddings: np.ndarray,
        segmentations=None,
        num_clusters=None,
        min_clusters=None,
        max_clusters=None,
        frames=None,
        **kwargs,
    ):
        """Same contract as ``BaseClustering.__call__``; ``segmentations`` (binary) is required."""
        if self.method != "centroid":
            raise ValueError(f"only method='centroid' is supported, got {self.method!r}")
        if segmentations is None:
            raise ValueError("SoftCannotLinkClustering needs the binarized segmentations")

        seg = np.nan_to_num(np.asarray(segmentations.data, dtype=np.float32), nan=0.0)
        n_chunks, n_frames, n_slots = seg.shape
        dim = embeddings.shape[2]
        # duration of one segmentation frame
        if frames is not None and hasattr(frames, "step"):
            step = float(frames.step)
        else:
            step = float(segmentations.sliding_window.duration) / n_frames

        valid = ~np.any(np.isnan(embeddings), axis=2)
        if not valid.any():
            empty = np.zeros((n_chunks, n_slots, 0)), np.zeros((0, dim))
            return (-2 * np.ones((n_chunks, n_slots), dtype=np.int64), *empty)

        # same filter as BaseClustering.filter_embeddings: enough speech while alone
        alone = seg.sum(axis=2, keepdims=True) == 1
        clean_frames = (seg * alone).sum(axis=1)  # (C, S)
        train = (clean_frames >= 0.2 * n_frames - 1e-9) & valid
        tc, ts = np.where(train)
        n = len(tc)

        _, lo, hi = self.set_num_clusters(
            n, num_clusters=num_clusters, min_clusters=min_clusters, max_clusters=max_clusters
        )
        if hi < 2:  # as pyannote: a single speaker (num_speakers=1, or fewer than 2 embeddings to train on)
            centroids = (
                embeddings[tc, ts].mean(axis=0, keepdims=True)
                if n
                else np.full((1, dim), np.nan, dtype=embeddings.dtype)
            )
            return np.zeros((n_chunks, n_slots), dtype=np.int64), np.ones((n_chunks, n_slots, 1)), centroids
        x = embeddings[tc, ts].astype(np.float64)
        unit = x / np.linalg.norm(x, axis=-1, keepdims=True)  # unit-normalised, as pyannote does before linkage

        # cannot-link slot pairs (same window only), then the pairs between training embeddings
        overlap = np.matmul(seg.transpose(0, 2, 1), seg).astype(np.float64) * step  # seconds
        overlap[:, np.arange(n_slots), np.arange(n_slots)] = 0.0
        conflict = (overlap >= self.min_overlap - 1e-9) & valid[:, :, None] & valid[:, None, :]
        pos = -np.ones((n_chunks, n_slots), dtype=np.int64)
        pos[tc, ts] = np.arange(n)
        forb = np.zeros((n, n), bool)
        wc, wa, wb = np.where(conflict)
        a, b = pos[wc, wa], pos[wc, wb]
        keep = (a >= 0) & (b >= 0)
        forb[a[keep], b[keep]] = True
        has_forb = bool(forb.any()) and self.penalty > 0

        min_size = min(int(self.min_cluster_size), max(1, round(0.1 * n)))
        threshold = float(self.threshold)

        # ---- merging ----
        if has_forb:
            merger = _Merger(unit, forb, self.penalty)
            merger.run(threshold)
            labels = merger.labels()
        else:
            merger = None
            dendrogram = linkage(unit, method="centroid", metric="euclidean")
            labels = fcluster(dendrogram, threshold, criterion="distance") - 1
        n_large = _n_large(labels, min_size)
        target = lo if n_large < lo else (hi if n_large > hi else None)
        if target is not None:
            labels = self._towards_count(
                labels, target, min_size, threshold, merger, None if has_forb else dendrogram
            )

        # ---- small clusters go to the closest large one, conflicts cost `penalty` ----
        labels = np.asarray(labels).astype(np.int64)
        ids, counts = np.unique(labels, return_counts=True)
        large, small = ids[counts >= min_size], ids[counts < min_size]
        if len(large) == 0:
            if not has_forb:  # as pyannote: everything is one speaker
                labels = np.zeros_like(labels)
                small = np.array([], dtype=labels.dtype)
            else:  # one cluster would join every conflict: anchor on the biggest
                large = np.array([ids[np.argmax(counts)]])
                small = ids[ids != large[0]]
        if len(small):  # on the unit-normalised embeddings, as pyannote
            dist = cdist(
                np.vstack([unit[labels == k].mean(axis=0) for k in large]),
                np.vstack([unit[labels == k].mean(axis=0) for k in small]),
                metric=self.metric,
            )
            members = {k: list(np.flatnonzero(labels == k)) for k in large}
            size = {k: int((labels == k).sum()) for k in small}
            for j in sorted(range(len(small)), key=lambda j: -size[small[j]]):
                rows = np.flatnonzero(labels == small[j])
                cost = dist[:, j].copy()
                if has_forb:
                    cost += self.penalty * np.array(
                        [forb[np.ix_(rows, members[k])].any() for k in large]
                    )
                target_cluster = large[np.argsort(cost)[0]]
                members[target_cluster].extend(rows)
                labels[rows] = target_cluster
        labels = np.unique(labels, return_inverse=True)[1]
        centroids = np.vstack([x[labels == k].mean(axis=0) for k in range(labels.max() + 1)])

        # ---- every valid slot (also those left out of the merge) goes to a cluster ----
        # like pyannote, a slot without embedding (NaN) is left in cluster 0; the pipeline masks the
        # inactive ones afterwards, and an active one keeps its speech as speaker 0
        hard = np.zeros((n_chunks, n_slots), dtype=np.int64)
        ci, si = np.where(valid)
        dist = cdist(embeddings[ci, si], centroids, metric=self.metric)
        soft = np.full((n_chunks, n_slots, len(centroids)), np.nan)
        soft[ci, si] = 2.0 - dist
        hard[ci, si] = np.argmax(2.0 - dist, axis=1)
        if self.penalty > 0:
            # windows with a cannot-link pair are assigned jointly; the others keep the plain argmax
            row_of = -np.ones((n_chunks, n_slots), dtype=np.int64)
            row_of[ci, si] = np.arange(len(ci))
            pairs = conflict & np.triu(np.ones((n_slots, n_slots), bool), 1)
            windows = np.flatnonzero(pairs.any(axis=(1, 2)))
            n_valid = valid[windows].sum(axis=1)
            for k in np.unique(n_valid):  # windows with the same number of valid slots go together
                w = windows[n_valid == k]
                slots = np.argsort(~valid[w], axis=1, kind="stable")[:, :k]  # valid, ascending
                sims = 2.0 - dist[row_of[w[:, None], slots]]  # (W, k, K)
                pm = pairs[w[:, None, None], slots[:, :, None], slots[:, None, :]]
                hard[w[:, None], slots] = _assign_windows(sims, pm, self.penalty)
        return hard, soft, centroids

    @staticmethod
    def _towards_count(labels, target, min_size, threshold, merger, dendrogram):
        """Move the cut towards ``target`` large clusters (``num_clusters``, min/max bounds)."""
        n_large = _n_large(labels, min_size)
        if merger is None:  # no conflicts: traverse the dendrogram exactly as pyannote does
            by_step = dendrogram.copy()
            by_step[:, 2] = np.arange(len(dendrogram))
            best, best_gap = labels, abs(n_large - target)
            for it in np.argsort(np.abs(dendrogram[:, 2] - threshold)):
                if by_step[it, 3] < min_size:
                    continue
                candidate = fcluster(by_step, it, criterion="distance") - 1
                gap = abs(_n_large(candidate, min_size) - target)
                if gap < best_gap:
                    best, best_gap = candidate, gap
                if gap == 0:
                    break
            return best
        if n_large > target:  # keep merging, cheapest pairs first, however costly
            merger.run(np.inf, stop=lambda lab: _n_large(lab, min_size) <= target)
            return merger.labels()
        best, best_gap = labels, abs(n_large - target)  # too few: undo merges
        for k in range(len(merger.history) - 1, -1, -1):
            candidate = _labels_from_history(merger.n, merger.history[:k])
            gap = abs(_n_large(candidate, min_size) - target)
            if gap < best_gap:
                best, best_gap = candidate, gap
            if gap == 0:
                break
        return best
