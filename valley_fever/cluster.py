"""Partitioning algorithms that operate on a precomputed mixed type distance matrix.

Method choice, and why k-means is only present as a comparator
--------------------------------------------------------------
k-means requires a coordinate space and minimises squared Euclidean deviation
from a *mean*. Neither is available here: there is no meaningful mean of
``{uninsured, medicaid, medicare}``, and the Gower matrix is a distance matrix,
not an embedding. Partitioning around medoids (PAM) solves the analogous problem
using only pairwise distances and returns an actual patient as each group's
exemplar.

That last property is not a technical detail, it is the reason a clinician can
use the output. A k-means centroid is a fictional patient who is 0.4 employed and
0.3 insured. A medoid is patient VF00417, whose chart can be read. When the
question is "who is in this group and what should we do about them", an
exemplar that exists is worth more than a centroid that does not.

Average linkage hierarchical clustering is included as a second method with
different inductive bias. Agreement between two methods that fail differently is
weak evidence that the structure is real; agreement between two runs of the same
method is not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

Method = Literal["pam", "hierarchical", "kmeans_euclidean"]


@dataclass
class ClusterResult:
    labels: np.ndarray
    k: int
    method: Method
    cost: float
    medoid_indices: np.ndarray | None = None
    n_iter: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def sizes(self) -> dict[int, int]:
        uniq, counts = np.unique(self.labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(uniq, counts)}


def _assign(distance: np.ndarray, medoids: np.ndarray) -> tuple[np.ndarray, float]:
    sub = distance[:, medoids]
    labels = np.argmin(sub, axis=1)
    cost = float(sub[np.arange(len(labels)), labels].sum())
    return labels, cost


def _build(distance: np.ndarray, k: int) -> np.ndarray:
    """PAM BUILD: greedy seeding that is deterministic and far better than random.

    Random initialisation makes k-medoids look unstable for reasons that have
    nothing to do with the data. BUILD removes that confound, which matters a
    great deal here because stability is one of the things being measured.
    """
    n = len(distance)
    first = int(np.argmin(distance.sum(axis=1)))
    medoids = [first]
    nearest = distance[:, first].copy()

    while len(medoids) < k:
        # Gain from adding candidate h: how much closer every point gets.
        gain = np.maximum(nearest[:, None] - distance, 0.0).sum(axis=0)
        gain[medoids] = -np.inf
        best = int(np.argmax(gain))
        medoids.append(best)
        nearest = np.minimum(nearest, distance[:, best])

    return np.array(medoids, dtype=int)


def pam(
    distance: np.ndarray,
    k: int,
    max_iter: int = 100,
    init: np.ndarray | None = None,
) -> ClusterResult:
    """Partitioning around medoids on a precomputed distance matrix.

    Uses BUILD for seeding and the classical SWAP phase, vectorised so that all
    candidate swaps for a given medoid slot are evaluated in one pass.
    """
    n = len(distance)
    if not 2 <= k <= n:
        raise ValueError(f"k must be in [2, {n}], got {k}")

    medoids = _build(distance, k) if init is None else np.asarray(init, dtype=int).copy()
    labels, cost = _assign(distance, medoids)

    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        best_delta, best_swap = 0.0, None

        for slot in range(k):
            others = np.delete(medoids, slot)
            # Distance to the nearest medoid excluding the one being replaced.
            nearest_other = distance[:, others].min(axis=1)
            # Cost if candidate h takes this slot, evaluated for every h at once.
            costs = np.minimum(nearest_other[:, None], distance).sum(axis=0)
            costs[medoids] = np.inf  # a current medoid cannot fill another slot
            h = int(np.argmin(costs))
            delta = costs[h] - cost
            if delta < best_delta - 1e-12:
                best_delta, best_swap = delta, (slot, h)

        if best_swap is None:
            break
        slot, h = best_swap
        medoids[slot] = h
        labels, cost = _assign(distance, medoids)

    # Relabel by descending group size so that cluster ids are stable and
    # comparable across runs and across resamples.
    order = [int(c) for c, _ in sorted(
        ((c, (labels == c).sum()) for c in range(k)), key=lambda t: -t[1]
    )]
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(v)] for v in labels], dtype=int)
    medoids = medoids[order]

    return ClusterResult(
        labels=labels,
        k=k,
        method="pam",
        cost=cost,
        medoid_indices=medoids,
        n_iter=n_iter,
    )


def hierarchical(
    distance: np.ndarray, k: int, linkage_method: str = "average"
) -> ClusterResult:
    """Agglomerative clustering on the same precomputed distance matrix.

    Average linkage is the default because single linkage chains through the
    boundary patients this cohort is full of, and Ward's method is not valid on a
    non-Euclidean distance matrix (it assumes squared Euclidean geometry, which
    Gower does not provide).
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    condensed = squareform(distance, checks=False)
    tree = linkage(condensed, method=linkage_method)
    labels = fcluster(tree, t=k, criterion="maxclust") - 1

    order = [int(c) for c, _ in sorted(
        ((c, (labels == c).sum()) for c in np.unique(labels)), key=lambda t: -t[1]
    )]
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(v)] for v in labels], dtype=int)

    cost = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        within = distance[np.ix_(idx, idx)]
        medoid = idx[int(np.argmin(within.sum(axis=1)))]
        cost += float(distance[idx, medoid].sum())

    return ClusterResult(
        labels=labels, k=k, method="hierarchical", cost=cost,
        extra={"linkage": linkage_method},
    )


def kmeans_euclidean(features: np.ndarray, k: int, seed: int = 0) -> ClusterResult:
    """The conventional baseline, run honestly so the comparison is fair.

    Given the same k and a sensible number of restarts, this is what a default
    pipeline would produce. Reporting it alongside PAM turns "Euclidean is
    inappropriate for mixed data" from an assertion into a measurement.
    """
    from sklearn.cluster import KMeans

    model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(features)
    labels = model.labels_.astype(int)

    order = [int(c) for c, _ in sorted(
        ((c, (labels == c).sum()) for c in np.unique(labels)), key=lambda t: -t[1]
    )]
    remap = {old: new for new, old in enumerate(order)}
    labels = np.array([remap[int(v)] for v in labels], dtype=int)

    return ClusterResult(
        labels=labels, k=k, method="kmeans_euclidean",
        cost=float(model.inertia_), n_iter=int(model.n_iter_),
    )
