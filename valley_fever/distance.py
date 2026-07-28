"""Gower distance for mixed type patient records.

Why not Euclidean on one-hot encoded data
-----------------------------------------
The default pipeline for this kind of task is: one-hot the categoricals,
standardise everything, run k-means. That pipeline is wrong here for three
separate reasons, and the failure is silent.

1. *It fabricates interval structure.* Standardised ordinal codes assert that
   the distance from "unhoused" to "temporary" equals the distance from
   "stable rental" to "owned". Clinically these are not remotely equivalent.
2. *It re-weights by cardinality.* One-hot encoding ``employment_status`` (six
   levels) contributes six standardised columns, so it exerts roughly six times
   the pull of ``transportation_barrier``. Nothing about the research question
   justifies that; it is an artefact of the encoding.
3. *It cannot represent missingness.* Euclidean distance is undefined over NaN,
   so the pipeline must impute. Under the missing-not-at-random mechanism in
   this cohort, imputing toward the mean pulls exactly the least-connected
   patients toward the centre of the space and dissolves the subgroup a health
   equity study exists to find.

Gower's coefficient addresses all three: it computes a per-variable similarity
appropriate to that variable's type, averages them with explicit weights, and
handles missing values by excluding that variable from that pair's average
rather than inventing a value.

Two design decisions here go beyond the textbook definition.

**Ranges are fitted, not recomputed.** Textbook Gower normalises each numeric
variable by its observed range in the data at hand. That is subtly wrong for our
evaluation: every bootstrap resample would get a slightly different metric, so
measured instability would partly reflect a moving ruler rather than moving
clusters. This implementation fits ranges once on the reference cohort and
reuses them, exactly like a fitted scaler.

**Symptom absence is configurable.** For binary symptoms, two patients who both
lack erythema nodosum share very little information, since almost nobody has it.
Counting joint absence as evidence of similarity (symmetric treatment) inflates
similarity across the whole cohort and compresses the space. The asymmetric
option, which ignores joint-absence pairs in the style of the Jaccard
coefficient, is available and reported as a sensitivity analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from .schema import DEFAULT_SPEC, Domain, FeatureSpec, NUMERIC_LIKE, VarType

BinaryMode = Literal["symmetric", "asymmetric"]


@dataclass
class GowerMetric:
    """Gower distance with fitted, reusable per-variable scaling.

    Parameters
    ----------
    spec
        Typed variable schema.
    binary_mode
        ``symmetric`` counts joint absence as a match (standard Gower).
        ``asymmetric`` ignores joint-absence pairs for symptom variables, which
        is the appropriate treatment for sparse presence/absence indicators.
    asymmetric_domains
        Which domains asymmetric treatment applies to when enabled.
    """

    spec: FeatureSpec = DEFAULT_SPEC
    binary_mode: BinaryMode = "symmetric"
    asymmetric_domains: tuple[Domain, ...] = (Domain.SYMPTOM,)
    ranges_: dict[str, float] = field(default_factory=dict)
    fitted_: bool = False

    def fit(self, frame: pd.DataFrame) -> "GowerMetric":
        self.ranges_ = {}
        for var in self.spec:
            if var.vtype not in NUMERIC_LIKE:
                continue
            col = pd.to_numeric(frame[var.name], errors="coerce")
            observed = float(np.nanmax(col) - np.nanmin(col)) if col.notna().any() else 0.0
            if observed <= 0:
                # Degenerate in this sample; fall back to the schema bounds so the
                # variable still contributes rather than dividing by zero.
                lo, hi = var.bounds or (0.0, 1.0)
                observed = float(hi - lo) or 1.0
            self.ranges_[var.name] = observed
        self.fitted_ = True
        return self

    def _require_fit(self) -> None:
        if not self.fitted_:
            raise RuntimeError(
                "GowerMetric must be fitted before use so that numeric scaling is "
                "held fixed across resamples; call .fit(reference_frame) first"
            )

    def _variable_similarity(
        self, var, col: pd.Series
    ) -> tuple[np.ndarray, np.ndarray]:
        """Per-variable similarity in [0, 1] and the mask of comparable pairs.

        Returned separately rather than pre-multiplied because the mask is
        needed on its own: a pair compared on fewer variables is scored on the
        variables it does share, instead of being penalised for the ones it
        does not.
        """
        observed = col.notna().to_numpy()
        comparable = observed[:, None] & observed[None, :]

        if var.vtype in NUMERIC_LIKE:
            x = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            sim = 1.0 - np.abs(x[:, None] - x[None, :]) / self.ranges_[var.name]
            np.clip(sim, 0.0, 1.0, out=sim)
            # Missing entries produce NaN above. They must be zeroed *before* the
            # mask is applied, because NaN * 0.0 is still NaN and would poison
            # the whole accumulator.
            sim = np.nan_to_num(sim, nan=0.0)
            mask = comparable.astype(float)

        elif var.vtype is VarType.ORDINAL:
            # Map level index onto [0, 1] and treat as numeric on that scale.
            # This preserves the ordering, which is the whole clinical point,
            # while refusing to claim the levels are equally spaced in any unit
            # other than rank.
            rank = {lv: i for i, lv in enumerate(var.levels)}
            x = col.map(rank).to_numpy(dtype=float)
            denom = max(var.n_levels - 1, 1)
            sim = 1.0 - np.abs(x[:, None] - x[None, :]) / denom
            sim = np.nan_to_num(sim, nan=0.0)
            np.clip(sim, 0.0, 1.0, out=sim)
            mask = comparable.astype(float)

        elif var.vtype is VarType.NOMINAL:
            codes = pd.Categorical(col, categories=list(var.levels)).codes.astype(float)
            codes[~observed] = np.nan
            sim = (codes[:, None] == codes[None, :]).astype(float)
            sim[~comparable] = 0.0
            mask = comparable.astype(float)

        else:  # BINARY
            x = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            present = np.nan_to_num(x, nan=0.0) > 0.5
            sim = (present[:, None] == present[None, :]).astype(float)
            sim[~comparable] = 0.0
            if self.binary_mode == "asymmetric" and var.domain in self.asymmetric_domains:
                # Drop joint-absence pairs from both numerator and denominator:
                # neither patient has the feature, so the pair carries no evidence
                # about similarity.
                joint_absent = (~present[:, None]) & (~present[None, :])
                mask = (comparable & ~joint_absent).astype(float)
                sim = sim * mask
            else:
                mask = comparable.astype(float)

        return sim, mask

    def pairwise(self, frame: pd.DataFrame) -> np.ndarray:
        """Return the dense ``n x n`` distance matrix in [0, 1]."""
        self._require_fit()
        n = len(frame)
        num = np.zeros((n, n), dtype=np.float64)  # weighted similarity accumulator
        den = np.zeros((n, n), dtype=np.float64)  # weighted comparability accumulator

        for var in self.spec:
            sim, mask = self._variable_similarity(var, frame[var.name])
            num += var.weight * sim * mask
            den += var.weight * mask

        with np.errstate(invalid="ignore", divide="ignore"):
            similarity = np.divide(num, den, out=np.zeros_like(num), where=den > 0)

        distance = 1.0 - similarity
        # Pairs with no jointly observed variable are maximally distant rather
        # than silently zero. This is a conservative choice: it refuses to call
        # two records similar on the basis of no evidence at all.
        distance[den == 0] = 1.0
        np.fill_diagonal(distance, 0.0)
        # Enforce exact symmetry against floating point drift, since downstream
        # medoid search and silhouette both assume it.
        distance = 0.5 * (distance + distance.T)
        return distance

    def comparability(self, frame: pd.DataFrame) -> dict[str, Any]:
        """Diagnostics on how much evidence pairs actually share.

        Reported because a Gower matrix computed over sparse records can look
        perfectly well behaved while most pairs are being compared on a handful
        of variables. That is worth knowing before trusting the geometry.
        """
        self._require_fit()
        observed = frame[self.spec.names].notna().to_numpy()
        weights = np.array([v.weight for v in self.spec], dtype=float)
        shared = (observed.astype(float) * weights) @ observed.T.astype(float)
        total = float(weights.sum())
        offdiag = ~np.eye(len(frame), dtype=bool)
        vals = shared[offdiag] / total
        return {
            "mean_shared_weight_fraction": float(vals.mean()),
            "min_shared_weight_fraction": float(vals.min()),
            "p05_shared_weight_fraction": float(np.percentile(vals, 5)),
            "pairs_below_half_evidence": float((vals < 0.5).mean()),
        }


def euclidean_feature_matrix(
    frame: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC
) -> np.ndarray:
    """Median/mode impute, one-hot, standardise: the naive encoding, in one place.

    Extracted because this logic previously existed twice, once here and once
    inlined in `evaluate.compare_methods`. Two copies of a baseline can drift
    apart, and a comparison against a drifted baseline is worthless. The
    baseline is the load-bearing part of the argument that the type-correct
    method underperformed it, so it gets one definition.
    """
    from sklearn.preprocessing import StandardScaler

    parts: list[np.ndarray] = []
    for var in spec:
        col = frame[var.name]
        if var.vtype in (*NUMERIC_LIKE, VarType.BINARY):
            x = pd.to_numeric(col, errors="coerce")
            x = x.fillna(x.median())
            parts.append(x.to_numpy(dtype=float)[:, None])
        elif var.vtype is VarType.ORDINAL:
            rank = {lv: i for i, lv in enumerate(var.levels)}
            x = col.map(rank).astype(float)
            x = x.fillna(x.median())
            parts.append(x.to_numpy(dtype=float)[:, None])
        else:
            mode = col.mode()
            filled = col.fillna(mode.iloc[0] if len(mode) else var.levels[0])
            dummies = pd.get_dummies(
                pd.Categorical(filled, categories=list(var.levels))
            ).to_numpy(dtype=float)
            parts.append(dummies)

    return StandardScaler().fit_transform(np.hstack(parts))


def euclidean_baseline_matrix(
    frame: pd.DataFrame, spec: FeatureSpec = DEFAULT_SPEC
) -> np.ndarray:
    """Pairwise Euclidean distance over the naive encoding above."""
    matrix = euclidean_feature_matrix(frame, spec)
    diff = matrix[:, None, :] - matrix[None, :, :]
    dist = np.sqrt((diff**2).sum(axis=-1))
    np.fill_diagonal(dist, 0.0)
    return dist
