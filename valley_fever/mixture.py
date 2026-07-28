"""Mixed type latent class analysis: a finite mixture fitted by EM.

Why this, after distance based methods
--------------------------------------
This module exists because the distance based approach was measured and found
wanting, not because it was chosen first. The sequence was:

1. Gower with PAM is the type-correct distance based choice and was expected to
   beat a naive one-hot Euclidean pipeline. Measured against planted labels, it
   did not: 0.264 adjusted Rand versus 0.630.
2. Diagnosis: Gower is a bounded, equally weighted average, so no variable can
   exceed ``1/p`` of the distance. When only a minority of variables carry group
   structure, the majority dilutes it. Squared Euclidean distance has no ceiling
   and amplifies discriminative variables instead.
3. Attempted repair by learning sparse variable weights made it worse. The
   separation objective is degenerate for low cardinality variables: any
   partition that splits on a binary variable explains essentially all of that
   variable's dispersion, so the optimiser is rewarded for finding partitions
   aligned with single binary variables rather than with real structure.
4. The remaining move is to stop summarising patients by a distance and instead
   model how the data arose.

Latent class analysis assumes each patient belongs to one of ``K`` unobserved
classes, and that within a class the variables are conditionally independent.
Each variable contributes the likelihood appropriate to its own type, which is
what makes mixed data natural rather than awkward: Bernoulli for binary,
categorical for nominal and ordinal, Gaussian for numeric. Nothing is encoded
into a shared geometry, so none of the encoding artefacts arise.

Three properties matter for this application specifically.

**Soft membership.** Twelve percent of this cohort are boundary patients
generated from a blend of two phenotypes. They have no correct hard label. A
partition must assign them somewhere and will be scored as wrong roughly half
the time; a mixture reports that they are 0.5/0.5 and is right. For a clinical
deployment this is the difference between a confident misclassification and a
flag for review.

**Principled model selection.** The number of groups is chosen by BIC on the
observed data likelihood rather than by eyeballing a silhouette curve.

**Correct handling of this cohort's missingness.** Missingness here is generated
as a function of ``access_to_care`` alone, and ``access_to_care`` is never itself
blanked. Missingness therefore depends only on observed data, which is precisely
the ignorability condition: likelihood based EM that skips absent terms is valid
without modelling the missingness mechanism. Mean and mode imputation, which the
Euclidean baseline requires, is *not* valid under the same mechanism, because it
pulls the least connected patients toward the cohort centre.

Assumption to state plainly
---------------------------
Conditional independence within a class is an assumption, and it is the one this
model is most likely to violate on real data (cough and dyspnoea will correlate
within any class). It is testable, and :func:`residual_dependence` reports the
bivariate residual diagnostics that detect it. On this synthetic cohort the
assumption holds by construction, which is a caveat on the headline number and
is reported as such rather than buried.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import gammaln, logsumexp

from .schema import DEFAULT_SPEC, FeatureSpec, VarType

_EPS = 1e-10


@dataclass
class LCAResult:
    labels: np.ndarray
    responsibilities: np.ndarray  # (n, K) posterior class membership
    proportions: np.ndarray  # (K,)
    params: dict[str, Any]
    loglik: float
    bic: float
    aic: float
    n_params: int
    n_iter: int
    converged: bool
    k: int
    spec: FeatureSpec = field(default=DEFAULT_SPEC, repr=False)
    history: list[float] = field(default_factory=list)

    @property
    def sizes(self) -> dict[int, int]:
        uniq, counts = np.unique(self.labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(uniq, counts)}

    @property
    def max_posterior(self) -> np.ndarray:
        return self.responsibilities.max(axis=1)

    def entropy_r2(self) -> float:
        """Normalised entropy: 1.0 means perfectly separated classes, 0.0 means none.

        The standard latent class fit diagnostic. Values above roughly 0.8 are
        conventionally read as good separation. Reported because a model can have
        excellent BIC while assigning nearly every patient an ambiguous
        posterior, which would make the groups useless for targeting.
        """
        r = np.clip(self.responsibilities, _EPS, 1.0)
        entropy = -(r * np.log(r)).sum()
        n, k = r.shape
        return float(1.0 - entropy / (n * np.log(k))) if k > 1 else 1.0

    def ambiguous(self, threshold: float = 0.7) -> np.ndarray:
        """Indices whose top posterior falls below ``threshold``."""
        return np.where(self.max_posterior < threshold)[0]

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        """Posterior class membership for records the model was not fitted on.

        Required for honest stability assessment. Comparing two partitions fitted
        on two different resamples conflates two things: whether the structure
        moved, and whether the two runs happened to label the same structure in a
        different order. Fitting on a resample and then scoring the *same*
        reference patients isolates the first, which is the question actually
        being asked.
        """
        encoded = _prepare(frame, self.spec)
        ll = _loglik_matrix(encoded, self.params, self.k, len(frame))
        joint = ll + np.log(np.clip(self.proportions, _EPS, None))[None, :]
        return np.exp(joint - logsumexp(joint, axis=1)[:, None])

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(frame).argmax(axis=1)


def _prepare(frame: pd.DataFrame, spec: FeatureSpec) -> dict[str, Any]:
    """Encode each variable to the representation its likelihood term needs."""
    encoded: dict[str, Any] = {}
    for var in spec:
        col = frame[var.name]
        observed = col.notna().to_numpy()
        if var.vtype is VarType.NUMERIC:
            x = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            if var.transform == "log1p":
                # Applied before the Gaussian within-class density is fitted. See
                # schema.TRANSFORM_RATIONALE: skipping this lets the mixture
                # spend latent classes approximating a skewed marginal, which
                # BIC rewards and which the permutation null exposes.
                x = np.log1p(np.clip(x, 0.0, None))
            elif var.transform is not None:
                raise ValueError(
                    f"unknown transform {var.transform!r} on variable {var.name}"
                )
            encoded[var.name] = {"kind": "numeric", "x": x, "obs": observed}
        elif var.vtype is VarType.COUNT:
            # Poisson rather than Gaussian. A Gaussian component can shrink its
            # variance onto a single integer and collect unbounded likelihood;
            # Poisson has no variance parameter, so the degeneracy cannot arise.
            x = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            encoded[var.name] = {"kind": "count", "x": x, "obs": observed}
        elif var.vtype is VarType.BINARY:
            x = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
            encoded[var.name] = {"kind": "binary", "x": x, "obs": observed}
        else:
            # Ordinal is modelled as unordered categorical. This discards the
            # ordering, which is a real cost, but the alternative (an ordered
            # probit or a constrained monotone parameterisation) adds parameters
            # and identifiability problems for little gain at these level counts.
            # The ordering is recovered in interpretation via the profile tables.
            codes = pd.Categorical(col, categories=list(var.levels)).codes.astype(int)
            encoded[var.name] = {
                "kind": "categorical",
                "codes": codes,
                "obs": observed & (codes >= 0),
                "n_levels": var.n_levels,
            }
    return encoded


def _loglik_matrix(encoded: dict[str, Any], params: dict[str, Any], k: int,
                   n: int) -> np.ndarray:
    """``(n, k)`` matrix of per-class observed data log likelihoods."""
    ll = np.zeros((n, k), dtype=np.float64)
    for name, enc in encoded.items():
        theta = params[name]
        obs = enc["obs"]
        if enc["kind"] == "binary":
            x = np.nan_to_num(enc["x"], nan=0.0)
            p = np.clip(theta["p"], _EPS, 1 - _EPS)  # (k,)
            term = x[:, None] * np.log(p)[None, :] + (1 - x)[:, None] * np.log(1 - p)[None, :]
            ll += np.where(obs[:, None], term, 0.0)
        elif enc["kind"] == "count":
            x = np.nan_to_num(enc["x"], nan=0.0)
            lam = np.clip(theta["lam"], 1e-6, None)  # (k,)
            # log P(x | lam) = x log lam - lam - log(x!); gammaln(x+1) = log(x!).
            term = (
                x[:, None] * np.log(lam)[None, :]
                - lam[None, :]
                - gammaln(x + 1.0)[:, None]
            )
            ll += np.where(obs[:, None], term, 0.0)
        elif enc["kind"] == "categorical":
            codes = enc["codes"]
            logp = np.log(np.clip(theta["p"], _EPS, 1.0))  # (k, n_levels)
            safe = np.where(codes >= 0, codes, 0)
            term = logp[:, safe].T  # (n, k)
            ll += np.where(obs[:, None], term, 0.0)
        else:
            x = np.nan_to_num(enc["x"], nan=0.0)
            mu, sd = theta["mu"], np.clip(theta["sd"], 1e-6, None)
            z = (x[:, None] - mu[None, :]) / sd[None, :]
            term = -0.5 * z**2 - np.log(sd)[None, :] - 0.5 * np.log(2 * np.pi)
            ll += np.where(obs[:, None], term, 0.0)
    return ll


def _m_step(encoded: dict[str, Any], resp: np.ndarray, k: int,
            smoothing: float) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, enc in encoded.items():
        obs = enc["obs"]
        r_obs = resp * obs[:, None]  # zero out unobserved rows for this variable
        denom = r_obs.sum(axis=0) + 2 * smoothing

        if enc["kind"] == "binary":
            x = np.nan_to_num(enc["x"], nan=0.0)
            num = (r_obs * x[:, None]).sum(axis=0) + smoothing
            params[name] = {"p": np.clip(num / denom, _EPS, 1 - _EPS)}

        elif enc["kind"] == "count":
            x = np.nan_to_num(enc["x"], nan=0.0)
            w = r_obs.sum(axis=0) + _EPS
            # Poisson MLE is the responsibility-weighted mean, with a small
            # smoothing term so an empty class cannot produce lambda = 0.
            params[name] = {"lam": np.clip((r_obs * x[:, None]).sum(axis=0) / w, 1e-6, None)}

        elif enc["kind"] == "categorical":
            codes, n_levels = enc["codes"], enc["n_levels"]
            counts = np.zeros((k, n_levels))
            for level in range(n_levels):
                sel = (codes == level) & obs
                counts[:, level] = resp[sel].sum(axis=0)
            counts += smoothing
            params[name] = {"p": counts / counts.sum(axis=1, keepdims=True)}

        else:
            x = np.nan_to_num(enc["x"], nan=0.0)
            w = r_obs.sum(axis=0) + _EPS
            mu = (r_obs * x[:, None]).sum(axis=0) / w
            var = (r_obs * (x[:, None] - mu[None, :]) ** 2).sum(axis=0) / w
            # Variance floor prevents a class collapsing onto a single patient,
            # the classic Gaussian mixture degeneracy where likelihood diverges.
            sd = np.sqrt(np.maximum(var, 1e-4))
            params[name] = {"mu": mu, "sd": sd}

    return params


def fit_lca(
    frame: pd.DataFrame,
    k: int,
    spec: FeatureSpec = DEFAULT_SPEC,
    n_init: int = 10,
    max_iter: int = 500,
    tol: float = 1e-6,
    smoothing: float = 0.5,
    seed: int = 0,
) -> LCAResult:
    """Fit a mixed type latent class model by EM with random restarts.

    ``n_init`` restarts are used because the EM likelihood surface for mixtures
    is multimodal and a single run lands in a local optimum. The best run by
    observed data log likelihood is returned.
    """
    encoded = _prepare(frame, spec)
    n = len(frame)
    rng = np.random.default_rng(seed)

    best: LCAResult | None = None
    for init in range(n_init):
        # Random soft start: draw responsibilities from a Dirichlet so the first
        # M-step sees classes that differ without any hard commitment.
        resp = rng.dirichlet(np.ones(k) * 2.0, size=n)
        params = _m_step(encoded, resp, k, smoothing)
        proportions = resp.mean(axis=0)

        prev_ll, history, converged, it = -np.inf, [], False, 0
        for it in range(1, max_iter + 1):
            ll = _loglik_matrix(encoded, params, k, n)
            joint = ll + np.log(np.clip(proportions, _EPS, None))[None, :]
            total = logsumexp(joint, axis=1)
            loglik = float(total.sum())
            resp = np.exp(joint - total[:, None])

            proportions = np.clip(resp.mean(axis=0), _EPS, None)
            proportions /= proportions.sum()
            params = _m_step(encoded, resp, k, smoothing)

            history.append(loglik)
            if abs(loglik - prev_ll) < tol * abs(prev_ll):
                converged = True
                break
            prev_ll = loglik

        # Final E-step. Without it the reported responsibilities come from the
        # parameters of the *previous* iteration, so they are inconsistent with
        # the parameters actually returned and predict_proba on the training
        # frame would not reproduce them. The discrepancy is small enough to go
        # unnoticed and large enough to make stability numbers subtly wrong.
        ll = _loglik_matrix(encoded, params, k, n)
        joint = ll + np.log(np.clip(proportions, _EPS, None))[None, :]
        total = logsumexp(joint, axis=1)
        loglik = float(total.sum())
        resp = np.exp(joint - total[:, None])

        n_params = _count_params(spec, k)
        candidate = LCAResult(
            labels=resp.argmax(axis=1),
            responsibilities=resp,
            proportions=proportions,
            params=params,
            loglik=loglik,
            bic=float(-2 * loglik + n_params * np.log(n)),
            aic=float(-2 * loglik + 2 * n_params),
            n_params=n_params,
            n_iter=it,
            converged=converged,
            k=k,
            spec=spec,
            history=history,
        )
        if best is None or candidate.loglik > best.loglik:
            best = candidate

    assert best is not None
    return _relabel_by_size(best)


def _relabel_by_size(result: LCAResult) -> LCAResult:
    """Order classes by descending prevalence so ids are comparable across runs."""
    counts = np.bincount(result.labels, minlength=result.k)
    order = np.argsort(-counts)
    remap = np.empty(result.k, dtype=int)
    remap[order] = np.arange(result.k)
    result.labels = remap[result.labels]
    result.responsibilities = result.responsibilities[:, order]
    result.proportions = result.proportions[order]
    for name, theta in result.params.items():
        for key, value in theta.items():
            theta[key] = value[order]
    return result


def _count_params(spec: FeatureSpec, k: int) -> int:
    per_class = 0
    for var in spec:
        if var.vtype is VarType.BINARY:
            per_class += 1
        elif var.vtype is VarType.COUNT:
            per_class += 1  # Poisson rate only
        elif var.vtype is VarType.NUMERIC:
            per_class += 2  # mean and standard deviation
        else:
            per_class += var.n_levels - 1
    return (k - 1) + k * per_class


def select_k(
    frame: pd.DataFrame,
    k_values: range | list[int],
    spec: FeatureSpec = DEFAULT_SPEC,
    seed: int = 0,
    n_init: int = 10,
) -> tuple[int, list[dict[str, Any]]]:
    """Choose the number of classes by BIC, reporting the whole curve.

    The full curve is returned rather than only the argmin because a flat BIC
    region is itself the finding: it means the data do not distinguish those
    values of k, and a report claiming exactly five groups would be overstating
    what the evidence supports.
    """
    rows = []
    for k in k_values:
        result = fit_lca(frame, k, spec=spec, seed=seed, n_init=n_init)
        rows.append(
            {
                "k": k,
                "loglik": result.loglik,
                "bic": result.bic,
                "aic": result.aic,
                "n_params": result.n_params,
                "entropy_r2": result.entropy_r2(),
                "smallest_class": min(result.sizes.values()),
                "converged": result.converged,
            }
        )
    best_k = min(rows, key=lambda r: r["bic"])["k"]
    return best_k, rows


def residual_dependence(
    frame: pd.DataFrame, result: LCAResult, spec: FeatureSpec = DEFAULT_SPEC,
    top: int = 10,
) -> list[dict[str, Any]]:
    """Bivariate residuals for the conditional independence assumption.

    For each pair of binary variables, compare the observed joint co-occurrence
    against what the fitted model predicts under within-class independence. Large
    positive residuals mean the model is missing real dependence, which usually
    shows up as spurious extra classes absorbing the correlation.
    """
    binaries = [v for v in spec if v.vtype is VarType.BINARY]
    resp = result.responsibilities
    rows = []
    for i, a in enumerate(binaries):
        xa = pd.to_numeric(frame[a.name], errors="coerce")
        for b in binaries[i + 1:]:
            xb = pd.to_numeric(frame[b.name], errors="coerce")
            both = xa.notna() & xb.notna()
            if both.sum() < 30:
                continue
            observed = float((xa[both] * xb[both]).mean())
            pa = result.params[a.name]["p"]
            pb = result.params[b.name]["p"]
            weights = resp[both.to_numpy()].mean(axis=0)
            expected = float((weights * pa * pb).sum())
            se = np.sqrt(max(expected * (1 - expected), _EPS) / both.sum())
            rows.append(
                {
                    "var_a": a.name,
                    "var_b": b.name,
                    "observed": round(observed, 4),
                    "expected": round(expected, 4),
                    "z": round((observed - expected) / se, 2),
                }
            )
    rows.sort(key=lambda r: -abs(r["z"]))
    return rows[:top]
