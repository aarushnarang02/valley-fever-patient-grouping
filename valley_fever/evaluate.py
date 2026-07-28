"""Evaluation gates and the stratification certificate.

The problem with evaluating clustering
--------------------------------------
Clustering always returns an answer. Ask for five groups and you get five
groups, whether or not the cohort contains any. Internal indices like silhouette
do not fix this: they measure how compact the returned partition is, and a
partition of pure noise into five parts still has a computable, often
respectable, silhouette. So the usual reported number cannot distinguish
"we found structure" from "we imposed structure".

This module treats that as the central problem rather than a footnote, and
answers it with three gates that a grouping must pass before it is reported.

**Gate 1, structure.** Compare the fitted model against a null cohort built by
permuting each variable independently. Permutation preserves every marginal
distribution exactly (the same prevalence of diabetes, the same age
distribution, the same rate of uninsurance) while destroying all association
between variables. Any structure that survives is an artefact of the method or
of the marginals, not evidence of patient subgroups. This yields an empirical
p-value.

**Gate 2, stability.** Refit on bootstrap resamples and score the original
patients with each refitted model. If a small perturbation of the sample
reshuffles the groups, the groups are a property of the sample rather than of
the population, and no intervention should be built on them.

**Gate 3, usability.** A grouping can be real and stable and still be useless:
classes too small to act on, or posteriors so diffuse that most patients cannot
be confidently assigned. Both are checked explicitly.

The output is a certificate: a single artefact recording what was claimed, what
was tested, which gates passed, and what would have had to happen for the claim
to fail. It is designed so that a reviewer can disagree with the conclusion by
pointing at a specific number rather than at a vibe.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .mixture import LCAResult, fit_lca, residual_dependence, select_k
from .schema import DEFAULT_SPEC, FeatureSpec, NUMERIC_LIKE, VarType

FitFn = Callable[[pd.DataFrame, int], LCAResult]


def _default_fit(frame: pd.DataFrame, k: int) -> LCAResult:
    return fit_lca(frame, k, n_init=6, seed=0)


def permute_within_columns(
    frame: pd.DataFrame, rng: np.random.Generator, spec: FeatureSpec = DEFAULT_SPEC
) -> pd.DataFrame:
    """Independently permute each variable, preserving marginals, destroying joins.

    This is the right null for this question. A parametric null (say, sampling
    each variable from its fitted marginal) would additionally assume a
    distributional form and could fail for reasons unrelated to structure.
    Permutation assumes nothing: it is the same patients' values, redealt.
    """
    out = frame.copy()
    for var in spec:
        out[var.name] = frame[var.name].to_numpy()[rng.permutation(len(frame))]
    return out


@dataclass
class GateResult:
    name: str
    passed: bool
    statistic: float
    threshold: float
    detail: dict[str, Any] = field(default_factory=dict)
    note: str = ""


def structure_gate(
    frame: pd.DataFrame,
    k: int,
    observed: LCAResult,
    n_permutations: int = 25,
    spec: FeatureSpec = DEFAULT_SPEC,
    fit_fn: FitFn = _default_fit,
    seed: int = 0,
    alpha: float = 0.05,
) -> GateResult:
    """Is there more structure than independent variables alone would produce?

    The statistic is the BIC improvement of a ``k`` class model over a single
    class model, per patient. Under the null this should be near zero or
    negative, because a one class model is the truth when variables are
    independent.
    """
    # A permutation test with B resamples cannot produce a p-value below
    # 1/(B+1). If that floor sits above alpha the gate would report FAIL for
    # every possible dataset, including one with overwhelming structure, and the
    # failure would look like a substantive result rather than a design error.
    # Refusing to run is the only safe behaviour.
    min_achievable = 1.0 / (n_permutations + 1)
    if min_achievable > alpha:
        raise ValueError(
            f"n_permutations={n_permutations} cannot achieve alpha={alpha}: the "
            f"smallest attainable p-value is {min_achievable:.3f}. Use at least "
            f"{int(np.ceil(1 / alpha)) - 1} permutations."
        )

    rng = np.random.default_rng(seed)

    baseline = fit_fn(frame, 1) if k > 1 else observed
    observed_gain = float((baseline.bic - observed.bic) / len(frame))

    null_gains = []
    for _ in range(n_permutations):
        null_frame = permute_within_columns(frame, rng, spec)
        null_k = fit_fn(null_frame, k)
        null_1 = fit_fn(null_frame, 1)
        null_gains.append(float((null_1.bic - null_k.bic) / len(frame)))

    null_gains_arr = np.array(null_gains)
    # Empirical p-value with the standard +1 correction, so a p of exactly zero
    # is never reported from a finite number of permutations.
    p_value = float((1 + (null_gains_arr >= observed_gain).sum()) / (n_permutations + 1))
    # The p-value saturates at its floor as soon as no null exceeds the observed
    # value, so it cannot distinguish "just significant" from "overwhelming".
    # The standardised effect size can, and is what should be quoted when the
    # p-value is already pinned at the floor.
    null_sd = float(null_gains_arr.std(ddof=1)) if n_permutations > 1 else 0.0
    effect = (
        float((observed_gain - null_gains_arr.mean()) / null_sd)
        if null_sd > 0 else float("inf")
    )

    return GateResult(
        name="structure",
        passed=bool(p_value <= alpha),
        statistic=observed_gain,
        threshold=alpha,
        detail={
            "bic_gain_per_patient_observed": round(observed_gain, 4),
            "bic_gain_per_patient_null_mean": round(float(null_gains_arr.mean()), 4),
            "bic_gain_per_patient_null_max": round(float(null_gains_arr.max()), 4),
            "null_sd_units_above_mean": (
                round(effect, 1) if np.isfinite(effect) else "inf"
            ),
            "n_permutations": n_permutations,
            "p_value": round(p_value, 4),
            "smallest_attainable_p": round(min_achievable, 4),
            # The full distribution, not just its summary. A reader should be
            # able to redraw the permutation histogram and see the separation
            # rather than take a standard-deviation count on trust.
            "null_gains": [round(float(g), 4) for g in null_gains_arr],
        },
        note=(
            "Permuting each variable independently preserves all marginals and "
            "destroys all association. A model that still fits well on permuted "
            "data is describing the marginals, not the patients."
        ),
    )


def stability_gate(
    frame: pd.DataFrame,
    k: int,
    observed: LCAResult,
    n_boot: int = 30,
    fit_fn: FitFn = _default_fit,
    seed: int = 0,
    threshold: float = 0.6,
) -> GateResult:
    """Does the partition survive resampling the cohort?

    Each bootstrap model scores the *original* patients, so the comparison is
    between two labellings of the same people and the adjusted Rand index is
    directly interpretable as agreement.
    """
    rng = np.random.default_rng(seed + 1)
    n = len(frame)
    reference = observed.labels
    scores = []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        resampled = frame.iloc[idx].reset_index(drop=True)
        try:
            model = fit_fn(resampled, k)
            scores.append(float(adjusted_rand_score(reference, model.predict(frame))))
        except (ValueError, np.linalg.LinAlgError):
            # A degenerate resample (a class vanishing entirely) is itself
            # evidence of instability, so it is recorded as a zero rather than
            # quietly dropped, which would bias the estimate upward.
            scores.append(0.0)

    arr = np.array(scores)
    return GateResult(
        name="stability",
        passed=bool(arr.mean() >= threshold),
        statistic=float(arr.mean()),
        threshold=threshold,
        detail={
            "mean_ari": round(float(arr.mean()), 4),
            "sd_ari": round(float(arr.std()), 4),
            "p05_ari": round(float(np.percentile(arr, 5)), 4),
            "p95_ari": round(float(np.percentile(arr, 95)), 4),
            "min_ari": round(float(arr.min()), 4),
            "n_bootstrap": n_boot,
        },
        note=(
            "Bootstrap models score the original patients, so agreement measures "
            "movement of the structure rather than relabelling between runs."
        ),
    )


def usability_gate(
    observed: LCAResult,
    min_class_fraction: float = 0.05,
    min_confident_fraction: float = 0.70,
    posterior_threshold: float = 0.7,
) -> GateResult:
    """Are the groups big enough and confident enough to act on?"""
    n = len(observed.labels)
    sizes = observed.sizes
    smallest = min(sizes.values()) / n
    confident = float((observed.max_posterior >= posterior_threshold).mean())
    passed = smallest >= min_class_fraction and confident >= min_confident_fraction

    return GateResult(
        name="usability",
        passed=bool(passed),
        statistic=float(confident),
        threshold=min_confident_fraction,
        detail={
            "smallest_class_fraction": round(float(smallest), 4),
            "min_class_fraction_required": min_class_fraction,
            "confidently_assigned_fraction": round(confident, 4),
            "posterior_threshold": posterior_threshold,
            "entropy_r2": round(observed.entropy_r2(), 4),
            "class_sizes": sizes,
        },
        note=(
            "A statistically real grouping that assigns most patients ambiguously "
            "cannot be used to target an intervention, so this is a separate gate "
            "rather than part of the structure test."
        ),
    )


def assumption_gate(
    frame: pd.DataFrame,
    observed: LCAResult,
    spec: FeatureSpec = DEFAULT_SPEC,
    z_threshold: float = 4.0,
) -> GateResult:
    """Does the conditional independence assumption hold well enough?

    Reported as a gate rather than an appendix because violation has a specific,
    misleading consequence: the model absorbs residual correlation by inventing
    extra classes, so a violated assumption inflates the apparent number of
    patient subgroups.
    """
    residuals = residual_dependence(frame, observed, spec=spec, top=10)
    worst = max((abs(r["z"]) for r in residuals), default=0.0)
    return GateResult(
        name="assumptions",
        passed=bool(worst <= z_threshold),
        statistic=float(worst),
        threshold=z_threshold,
        detail={"top_bivariate_residuals": residuals},
        note=(
            "Large bivariate residuals mean within-class correlation the model "
            "cannot represent; the usual symptom is spurious extra classes."
        ),
    )


@dataclass
class Certificate:
    """A falsifiable, reproducible claim about a patient stratification."""

    claim: str
    k: int
    n_patients: int
    gates: list[GateResult]
    model_selection: list[dict[str, Any]]
    class_sizes: dict[int, int]
    provenance: dict[str, Any] = field(default_factory=dict)
    recovery: dict[str, Any] | None = None
    falsification: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        if all(g.passed for g in self.gates):
            return "PASS"
        critical = {"structure", "stability"}
        if any(not g.passed and g.name in critical for g in self.gates):
            return "FAIL"
        return "QUALIFIED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "claim": self.claim,
            "k": self.k,
            "n_patients": self.n_patients,
            "class_sizes": self.class_sizes,
            "gates": [asdict(g) for g in self.gates],
            "model_selection": self.model_selection,
            "recovery": self.recovery,
            "falsification": self.falsification,
            "provenance": self.provenance,
        }

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str) + "\n",
                        encoding="utf-8")
        return path

    def to_markdown(self) -> str:
        icon = {"PASS": "PASS", "QUALIFIED": "QUALIFIED", "FAIL": "FAIL"}[self.verdict]
        lines = [
            "# Stratification certificate",
            "",
            f"**Verdict: {icon}**",
            "",
            f"{self.claim}",
            "",
            f"- Patients: {self.n_patients}",
            f"- Classes: {self.k}",
            f"- Class sizes: {self.class_sizes}",
            "",
            "## Gates",
            "",
            "| Gate | Result | Statistic | Threshold |",
            "| --- | --- | --- | --- |",
        ]
        for g in self.gates:
            lines.append(
                f"| {g.name} | {'pass' if g.passed else 'FAIL'} | "
                f"{g.statistic:.4f} | {g.threshold} |"
            )
        lines += ["", "## What would have falsified this", ""]
        lines += [f"- {f}" for f in self.falsification]
        if self.recovery:
            lines += [
                "",
                "## Recovery against planted labels (synthetic cohort only)",
                "",
                f"- Adjusted Rand index: {self.recovery.get('adjusted_rand'):.4f}",
                f"- Excluding boundary patients: "
                f"{self.recovery.get('adjusted_rand_excluding_boundary'):.4f}",
            ]
        return "\n".join(lines) + "\n"


def certify(
    frame: pd.DataFrame,
    k_range: Sequence[int] = (2, 3, 4, 5, 6, 7),
    spec: FeatureSpec = DEFAULT_SPEC,
    truth: pd.Series | None = None,
    boundary_mask: np.ndarray | None = None,
    n_permutations: int = 25,
    n_boot: int = 30,
    seed: int = 0,
    fit_fn: FitFn = _default_fit,
) -> tuple[Certificate, LCAResult]:
    """Select k, fit, run every gate, and assemble the certificate."""
    best_k, curve = select_k(frame, list(k_range), spec=spec, seed=seed, n_init=8)
    model = fit_fn(frame, best_k)

    gates = [
        structure_gate(frame, best_k, model, n_permutations=n_permutations,
                       spec=spec, fit_fn=fit_fn, seed=seed),
        stability_gate(frame, best_k, model, n_boot=n_boot, fit_fn=fit_fn, seed=seed),
        usability_gate(model),
        assumption_gate(frame, model, spec=spec),
    ]

    recovery = None
    if truth is not None:
        codes = truth.astype("category").cat.codes.to_numpy()
        recovery = {
            "adjusted_rand": float(adjusted_rand_score(codes, model.labels)),
            "n_true_classes": int(truth.nunique()),
        }
        if boundary_mask is not None:
            keep = ~boundary_mask
            recovery["adjusted_rand_excluding_boundary"] = float(
                adjusted_rand_score(codes[keep], model.labels[keep])
            )
            recovery["mean_posterior_boundary"] = float(
                model.max_posterior[boundary_mask].mean()
            )
            recovery["mean_posterior_clean"] = float(model.max_posterior[keep].mean())

    passed = [g for g in gates if g.passed]
    claim = (
        f"This cohort of {len(frame)} patients separates into {best_k} classes that "
        f"pass {len(passed)} of {len(gates)} pre-registered gates. The number of "
        f"classes was chosen by BIC, not by inspection."
    )

    certificate = Certificate(
        claim=claim,
        k=best_k,
        n_patients=len(frame),
        gates=gates,
        model_selection=curve,
        class_sizes=model.sizes,
        recovery=recovery,
        falsification=[
            "If the same model fitted on cohorts with every variable independently "
            "permuted had achieved a comparable BIC gain, the structure gate would "
            "have failed and no grouping would be reported.",
            "If bootstrap refits had disagreed with the reference labelling (mean "
            "adjusted Rand below 0.6), the stability gate would have failed.",
            "If any class had fallen below 5 percent of the cohort, or fewer than "
            "70 percent of patients had been assigned at posterior 0.7 or above, "
            "the usability gate would have failed.",
            "If bivariate residuals had exceeded |z| = 4, the conditional "
            "independence assumption would have been rejected and the class count "
            "treated as inflated.",
        ],
    )
    return certificate, model


def compare_methods(
    frame: pd.DataFrame,
    k: int,
    truth: pd.Series,
    spec: FeatureSpec = DEFAULT_SPEC,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Head to head recovery comparison across the methods considered.

    Kept in the shipped code rather than deleted after the fact, because the
    negative results are part of the argument: the type-correct distance method
    losing to the naive baseline is the finding that motivated the mixture model.
    """
    from .cluster import hierarchical, kmeans_euclidean, pam
    from .distance import GowerMetric, euclidean_feature_matrix

    codes = truth.astype("category").cat.codes.to_numpy()
    rows = []

    gower = GowerMetric(spec=spec).fit(frame)
    distance = gower.pairwise(frame)
    rows.append(
        {
            "method": "Gower + PAM (equal weights)",
            "family": "distance",
            "adjusted_rand": round(float(adjusted_rand_score(codes, pam(distance, k).labels)), 4),
            "handles_missing": "pairwise deletion",
            "soft_assignment": False,
        }
    )
    rows.append(
        {
            "method": "Gower + average linkage",
            "family": "distance",
            "adjusted_rand": round(
                float(adjusted_rand_score(codes, hierarchical(distance, k).labels)), 4
            ),
            "handles_missing": "pairwise deletion",
            "soft_assignment": False,
        }
    )

    features = euclidean_feature_matrix(frame, spec)
    rows.append(
        {
            "method": "One-hot + standardise + k-means",
            "family": "distance",
            "adjusted_rand": round(
                float(adjusted_rand_score(codes, kmeans_euclidean(features, k, seed).labels)), 4
            ),
            "handles_missing": "median/mode imputation",
            "soft_assignment": False,
        }
    )

    model = fit_lca(frame, k, spec=spec, n_init=8, seed=seed)
    rows.append(
        {
            "method": "Latent class mixture (EM)",
            "family": "model",
            "adjusted_rand": round(float(adjusted_rand_score(codes, model.labels)), 4),
            "handles_missing": "likelihood, ignorable given observed",
            "soft_assignment": True,
        }
    )

    rows.sort(key=lambda r: -r["adjusted_rand"])
    return rows


def sensitivity_analysis(
    frame: pd.DataFrame,
    k: int,
    truth: pd.Series,
    spec: FeatureSpec = DEFAULT_SPEC,
) -> list[dict[str, Any]]:
    """Do the distance-method conclusions depend on choices we made arbitrarily?

    Two configuration decisions were defensible either way, and the schema
    documentation asserted that the alternatives were checked. They were not,
    until this function existed. An unrun sensitivity analysis is a claim, and
    the point of this repository is that claims get measured.

    * **Domain balancing.** Eleven symptom variables against eight social ones
      means an unweighted Gower lets symptomatology dominate. Weighting each
      domain to contribute equally is the alternative.
    * **Asymmetric binary treatment.** Two patients who both lack a rare symptom
      share little information. Ignoring joint-absence pairs is the alternative.
    """
    from .cluster import pam
    from .distance import GowerMetric

    codes = truth.astype("category").cat.codes.to_numpy()
    rows = []
    for label, active_spec, mode in (
        ("equal weights, symmetric (headline)", spec, "symmetric"),
        ("equal weights, asymmetric binary", spec, "asymmetric"),
        ("domain balanced, symmetric", spec.balanced_by_domain(), "symmetric"),
        ("domain balanced, asymmetric binary", spec.balanced_by_domain(), "asymmetric"),
    ):
        metric = GowerMetric(spec=active_spec, binary_mode=mode).fit(frame)
        distance = metric.pairwise(frame)
        rows.append(
            {
                "configuration": label,
                "adjusted_rand": round(
                    float(adjusted_rand_score(codes, pam(distance, k).labels)), 4
                ),
            }
        )
    return rows


def contamination_sensitivity(
    k: int = 5,
    rates: Sequence[float] = (0.0, 0.10, 0.20, 0.30),
    n_patients: int = 700,
    seed: int = 20260727,
    spec: FeatureSpec = DEFAULT_SPEC,
) -> list[dict[str, Any]]:
    """What happens to the stratification when the cohort is not purely cases.

    Every result in this project assumes the 900 patients all have Valley Fever.
    That assumption is the weakest link, and it is weak for a documented reason
    rather than a hypothetical one: identifying coccidioidomycosis cases from
    structured records is itself an open problem, and administrative code based
    case definitions are known to be unreliable for this disease. A cohort
    assembled by ICD code will contain people who never had it, most often the
    community acquired pneumonia patients the disease is mistaken for.

    That is not a nuisance, it is a threat to the entire finding. The
    contaminating patients are drawn from precisely the population that looks
    most like the group we care about, so they will not scatter harmlessly; they
    will land on top of the phenotype with the pneumonia-mimicking presentation.

    This function injects non-case patients at increasing rates and reports what
    survives: whether the structure gate still passes, whether BIC still picks
    the same number of classes, and how much recovery of the true phenotypes
    degrades. Contaminants are generated as a cohort with the phenotype
    structure removed, which is the conservative choice because it makes them
    internally homogeneous and therefore easy for a mixture to absorb into an
    extra class.
    """
    from .synth import CohortConfig, generate_cohort

    rows = []
    for rate in rates:
        rng = np.random.default_rng(seed)
        frame, truth, _ = generate_cohort(
            CohortConfig(n_patients=n_patients, seed=seed,
                         within_class_severity_sd=0.8)
        )
        features = frame.drop(columns=["patient_id"]).reset_index(drop=True)
        labels = truth.reset_index(drop=True)

        n_bad = int(round(rate * len(features)))
        if n_bad:
            # Non-cases: real patient records with every association destroyed,
            # so they carry the cohort's marginals but none of its structure.
            pool, _, _ = generate_cohort(
                CohortConfig(n_patients=max(n_bad, 50), seed=seed + 991,
                             within_class_severity_sd=0.8)
            )
            pool = permute_within_columns(
                pool.drop(columns=["patient_id"]).reset_index(drop=True), rng, spec
            ).iloc[:n_bad]
            features = pd.concat([features, pool], ignore_index=True)
            labels = pd.concat(
                [labels, pd.Series(["non_case"] * n_bad)], ignore_index=True
            )

        best_k, _ = select_k(features, [3, 4, 5, 6, 7], spec=spec, seed=seed, n_init=5)
        model = fit_lca(features, k, spec=spec, n_init=6, seed=seed)
        gate = structure_gate(features, k, model, n_permutations=20, spec=spec,
                              seed=seed, alpha=0.05)

        # Recovery is measured on the true cases only. Scoring the contaminants
        # too would reward a model for isolating them, which is a different and
        # easier task than recovering the phenotypes.
        real = (labels != "non_case").to_numpy()
        codes = labels[real].astype("category").cat.codes.to_numpy()

        rows.append(
            {
                "contamination_rate": round(float(rate), 3),
                "n_non_cases": n_bad,
                "structure_gate_passes": bool(gate.passed),
                "bic_gain_per_patient": round(gate.statistic, 3),
                "k_selected_by_bic": int(best_k),
                "ari_on_true_cases": round(
                    float(adjusted_rand_score(codes, model.labels[real])), 4
                ),
            }
        )
    return rows
