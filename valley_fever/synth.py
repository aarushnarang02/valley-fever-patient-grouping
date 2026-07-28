"""Synthetic Valley Fever cohort with planted, deliberately overlapping phenotypes.

Why synthetic data, and why this design
---------------------------------------
Using synthetic data here is not a convenience, it is the only way to make the
evaluation falsifiable. Clustering is unsupervised, so on real data there is no
answer key and a method can look excellent while recovering nothing. By
generating from a known latent class model we get a held-out ground truth that
lets us ask the question that actually matters: *does this pipeline recover
structure that is really there, and does it stay quiet when it is not?* The
labels are returned separately from the feature frame and are never visible to
the clustering code.

A generator that produces five tidy, well separated blobs would make the
evaluation meaningless. Three mechanisms are built in to prevent that:

1. **Overlapping phenotype definitions.** Phenotypes 1 and 5 share unstable
   housing, poor access and long diagnostic delay, and separate mainly on age,
   occupational dust exposure and prior utilisation. Phenotypes 3 and 4 share
   age band and insurance and separate on immune status and social support.
2. **Boundary patients.** A configurable fraction of records are generated as a
   per-variable mixture of two phenotypes, so they have no correct label. Real
   cohorts are full of these, and a method that claims high confidence on them
   is overfitting.
3. **Missing not at random.** Missingness probability rises as access to care
   falls. This mirrors the real mechanism, where the patients with the least
   contact with the health system have the thinnest records, and it means
   missingness is itself informative rather than a nuisance to be imputed away.

The epidemiological grounding (endemic region presentation, misdiagnosis as
community acquired pneumonia driving diagnostic delay, elevated dissemination
risk with immunocompromise and diabetes, occupational dust exposure among
outdoor workers) is drawn from the clinical literature on coccidioidomycosis.
The specific parameter values are plausible rather than estimated, and are
stated here as assumptions to be replaced with registry-derived values before
any claim about a real population is made.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .schema import ALL_VARIABLES, DEFAULT_SPEC, Domain, FeatureSpec, VarType

# Distribution mini-language used by the phenotype table below.
#   ("bin",  p)                Bernoulli
#   ("ord",  center, spread)   discretised Gaussian over ordinal level indices
#   ("cat",  {level: weight})  categorical over nominal levels
#   ("num",  mean, sd)         Gaussian, clipped to the schema bounds
#   ("pois", lam)              Poisson count, clipped to the schema bounds
#   ("lognorm", median, sigma) right-skewed positive, clipped to schema bounds
Spec = tuple


@dataclass(frozen=True)
class Phenotype:
    key: str
    label: str
    prevalence: float
    rationale: str
    params: Mapping[str, Spec]
    # A characteristic symptom cluster that co-occurs *beyond* what the marginal
    # rates predict. This is what makes symptom **combinations** informative
    # rather than just symptom rates: under conditional independence a triad
    # carries no more signal than its three members separately, so a generator
    # without this cannot support any claim about combinations at all.
    #
    # The clusters below are the recognised presentations of coccidioidomycosis.
    syndrome: tuple[str, ...] = ()
    syndrome_label: str = ""


# --------------------------------------------------------------------------
# Phenotype 1: the subgroup a prevention programme would target.
# --------------------------------------------------------------------------
P1 = Phenotype(
    key="occupational_exposure_underserved",
    label="Occupationally exposed, structurally underserved",
    prevalence=0.28,
    rationale=(
        "Working age outdoor labourers with high arthroconidia exposure, unstable "
        "housing and emergency-only care. They present late and repeatedly, and "
        "accumulate ineffective antibacterial courses before serology is ordered. "
        "High symptom burden is driven by delay, not by immune compromise."
    ),
    params={
        "age": ("num", 38.0, 11.0),
        "immunocompromised": ("bin", 0.06),
        "diabetes": ("bin", 0.16),
        "symptom_duration_weeks": ("lognorm", 14.0, 0.6),
        "diagnostic_delay_days": ("lognorm", 95.0, 0.70),
        "prior_visits_before_dx": ("pois", 3.5),
        "prior_antibiotic_courses": ("pois", 2.2),
        "ed_as_usual_source": ("bin", 0.62),
        "housing_stability": ("ord", 1.2, 1.0),
        "education": ("ord", 0.8, 0.9),
        "social_support": ("ord", 2.0, 1.1),
        "access_to_care": ("ord", 0.9, 0.8),
        "employment_status": ("cat", {"outdoor_manual": 0.72, "indoor_service": 0.14,
                                      "unemployed": 0.11, "student": 0.03}),
        "insurance": ("cat", {"uninsured": 0.55, "medicaid": 0.35,
                              "commercial": 0.09, "medicare": 0.01}),
        "transportation_barrier": ("bin", 0.45),
        "occupational_dust_exposure": ("bin", 0.92),
        "sx_fatigue": ("bin", 0.88), "sx_cough": ("bin", 0.85),
        "sx_fever": ("bin", 0.70), "sx_night_sweats": ("bin", 0.62),
        "sx_chest_pain": ("bin", 0.58), "sx_dyspnea": ("bin", 0.55),
        "sx_headache": ("bin", 0.35), "sx_myalgia": ("bin", 0.68),
        "sx_arthralgia": ("bin", 0.48), "sx_erythema_nodosum": ("bin", 0.12),
        "sx_weight_loss": ("bin", 0.52),
    },
    syndrome=("sx_cough", "sx_chest_pain", "sx_fever"),
    syndrome_label="Pneumonia-mimicking pulmonary presentation"
)

# --------------------------------------------------------------------------
# Phenotype 2: the comparison group. Same disease, different social position.
# --------------------------------------------------------------------------
P2 = Phenotype(
    key="early_detected_insured",
    label="Early detected, socially resourced",
    prevalence=0.24,
    rationale=(
        "Stably housed, commercially insured patients with an established primary "
        "care relationship. Short delay to serology and mild self-limited pulmonary "
        "disease. Their existence is what makes delay in the other groups legible "
        "as a social effect rather than a property of the organism."
    ),
    params={
        "age": ("num", 46.0, 13.0),
        "immunocompromised": ("bin", 0.04),
        "diabetes": ("bin", 0.09),
        "symptom_duration_weeks": ("lognorm", 5.0, 0.55),
        "diagnostic_delay_days": ("lognorm", 18.0, 0.60),
        "prior_visits_before_dx": ("pois", 1.4),
        "prior_antibiotic_courses": ("pois", 0.7),
        "ed_as_usual_source": ("bin", 0.05),
        "housing_stability": ("ord", 3.6, 0.7),
        "education": ("ord", 3.2, 0.8),
        "social_support": ("ord", 3.3, 0.9),
        "access_to_care": ("ord", 2.8, 0.5),
        "employment_status": ("cat", {"professional": 0.62, "indoor_service": 0.22,
                                      "retired": 0.10, "student": 0.06}),
        "insurance": ("cat", {"commercial": 0.84, "medicare": 0.09,
                              "medicaid": 0.05, "uninsured": 0.02}),
        "transportation_barrier": ("bin", 0.05),
        "occupational_dust_exposure": ("bin", 0.18),
        "sx_fatigue": ("bin", 0.70), "sx_cough": ("bin", 0.68),
        "sx_fever": ("bin", 0.40), "sx_night_sweats": ("bin", 0.28),
        "sx_chest_pain": ("bin", 0.30), "sx_dyspnea": ("bin", 0.22),
        "sx_headache": ("bin", 0.28), "sx_myalgia": ("bin", 0.35),
        "sx_arthralgia": ("bin", 0.25), "sx_erythema_nodosum": ("bin", 0.14),
        "sx_weight_loss": ("bin", 0.15),
    },
    syndrome=("sx_fatigue", "sx_cough"),
    syndrome_label="Mild self-limited presentation"
)

# --------------------------------------------------------------------------
# Phenotype 3: clinically severe but socially resourced. Separates on biology.
# --------------------------------------------------------------------------
P3 = Phenotype(
    key="immunocompromised_complex",
    label="Immunocompromised, disseminated risk",
    prevalence=0.14,
    rationale=(
        "Older, insured, already engaged with the health system, but at high risk "
        "of dissemination. Delay is moderate and driven by atypical presentation "
        "rather than by access. Included so that the method cannot succeed by "
        "simply ranking patients along a single deprivation axis."
    ),
    params={
        "age": ("num", 59.0, 12.0),
        "immunocompromised": ("bin", 0.93),
        "diabetes": ("bin", 0.42),
        "symptom_duration_weeks": ("lognorm", 11.0, 0.6),
        "diagnostic_delay_days": ("lognorm", 40.0, 0.75),
        "prior_visits_before_dx": ("pois", 4.2),
        "prior_antibiotic_courses": ("pois", 1.8),
        "ed_as_usual_source": ("bin", 0.20),
        "housing_stability": ("ord", 3.0, 1.0),
        "education": ("ord", 2.2, 1.1),
        "social_support": ("ord", 2.4, 1.1),
        "access_to_care": ("ord", 2.6, 0.7),
        "employment_status": ("cat", {"retired": 0.38, "unemployed": 0.22,
                                      "professional": 0.20, "indoor_service": 0.18,
                                      "outdoor_manual": 0.02}),
        "insurance": ("cat", {"medicare": 0.46, "commercial": 0.33,
                              "medicaid": 0.18, "uninsured": 0.03}),
        "transportation_barrier": ("bin", 0.22),
        "occupational_dust_exposure": ("bin", 0.22),
        "sx_fatigue": ("bin", 0.94), "sx_cough": ("bin", 0.78),
        "sx_fever": ("bin", 0.80), "sx_night_sweats": ("bin", 0.74),
        "sx_chest_pain": ("bin", 0.48), "sx_dyspnea": ("bin", 0.72),
        "sx_headache": ("bin", 0.52), "sx_myalgia": ("bin", 0.58),
        "sx_arthralgia": ("bin", 0.55), "sx_erythema_nodosum": ("bin", 0.06),
        "sx_weight_loss": ("bin", 0.72),
    },
    syndrome=("sx_night_sweats", "sx_weight_loss", "sx_dyspnea"),
    syndrome_label="Disseminated / constitutional presentation"
)

# --------------------------------------------------------------------------
# Phenotype 4: isolation as the operative barrier, not poverty.
# --------------------------------------------------------------------------
P4 = Phenotype(
    key="isolated_older_adult",
    label="Socially isolated older adult",
    prevalence=0.18,
    rationale=(
        "Medicare insured and often home owning, so a deprivation index would rate "
        "them as low risk. The operative barriers are near absent social support "
        "and transportation. Separating this group from phenotype 3 is the hardest "
        "task in the cohort and is where naive methods fail."
    ),
    params={
        "age": ("num", 71.0, 9.0),
        "immunocompromised": ("bin", 0.12),
        "diabetes": ("bin", 0.34),
        "symptom_duration_weeks": ("lognorm", 10.0, 0.6),
        "diagnostic_delay_days": ("lognorm", 62.0, 0.70),
        "prior_visits_before_dx": ("pois", 2.6),
        "prior_antibiotic_courses": ("pois", 1.5),
        "ed_as_usual_source": ("bin", 0.30),
        "housing_stability": ("ord", 3.2, 0.9),
        "education": ("ord", 1.6, 1.1),
        "social_support": ("ord", 0.7, 0.8),
        "access_to_care": ("ord", 1.8, 0.9),
        "employment_status": ("cat", {"retired": 0.80, "unemployed": 0.12,
                                      "indoor_service": 0.05, "professional": 0.03}),
        "insurance": ("cat", {"medicare": 0.82, "commercial": 0.10,
                              "medicaid": 0.07, "uninsured": 0.01}),
        "transportation_barrier": ("bin", 0.55),
        "occupational_dust_exposure": ("bin", 0.14),
        "sx_fatigue": ("bin", 0.86), "sx_cough": ("bin", 0.74),
        "sx_fever": ("bin", 0.48), "sx_night_sweats": ("bin", 0.42),
        "sx_chest_pain": ("bin", 0.38), "sx_dyspnea": ("bin", 0.58),
        "sx_headache": ("bin", 0.30), "sx_myalgia": ("bin", 0.44),
        "sx_arthralgia": ("bin", 0.40), "sx_erythema_nodosum": ("bin", 0.05),
        "sx_weight_loss": ("bin", 0.48),
    },
    syndrome=("sx_fatigue", "sx_dyspnea", "sx_weight_loss"),
    syndrome_label="Indolent chronic pulmonary presentation"
)

# --------------------------------------------------------------------------
# Phenotype 5: deliberately confusable with phenotype 1.
# --------------------------------------------------------------------------
P5 = Phenotype(
    key="transient_young_underutilizer",
    label="Young, transient, low utilisation",
    prevalence=0.16,
    rationale=(
        "Shares unstable housing, uninsurance and long delay with phenotype 1, so a "
        "method that keys only on deprivation will merge the two. They separate on "
        "age, occupational exposure and, critically, direction of utilisation: "
        "phenotype 1 presents repeatedly and is misdiagnosed, this group does not "
        "present at all. The intervention implied is completely different."
    ),
    params={
        "age": ("num", 26.0, 6.0),
        "immunocompromised": ("bin", 0.03),
        "diabetes": ("bin", 0.05),
        "symptom_duration_weeks": ("lognorm", 12.0, 0.7),
        "diagnostic_delay_days": ("lognorm", 78.0, 0.85),
        "prior_visits_before_dx": ("pois", 1.2),
        "prior_antibiotic_courses": ("pois", 0.6),
        "ed_as_usual_source": ("bin", 0.48),
        "housing_stability": ("ord", 1.4, 1.0),
        "education": ("ord", 2.1, 0.9),
        "social_support": ("ord", 1.3, 1.0),
        "access_to_care": ("ord", 0.8, 0.8),
        "employment_status": ("cat", {"student": 0.34, "indoor_service": 0.31,
                                      "unemployed": 0.24, "outdoor_manual": 0.11}),
        "insurance": ("cat", {"uninsured": 0.58, "commercial": 0.22,
                              "medicaid": 0.19, "medicare": 0.01}),
        "transportation_barrier": ("bin", 0.38),
        "occupational_dust_exposure": ("bin", 0.35),
        "sx_fatigue": ("bin", 0.80), "sx_cough": ("bin", 0.72),
        "sx_fever": ("bin", 0.52), "sx_night_sweats": ("bin", 0.44),
        "sx_chest_pain": ("bin", 0.40), "sx_dyspnea": ("bin", 0.30),
        "sx_headache": ("bin", 0.40), "sx_myalgia": ("bin", 0.55),
        "sx_arthralgia": ("bin", 0.38), "sx_erythema_nodosum": ("bin", 0.22),
        "sx_weight_loss": ("bin", 0.30),
    },
    syndrome=("sx_erythema_nodosum", "sx_arthralgia", "sx_fever"),
    syndrome_label="Desert rheumatism (classic primary triad)"
)

PHENOTYPES: tuple[Phenotype, ...] = (P1, P2, P3, P4, P5)


@dataclass
class CohortConfig:
    n_patients: int = 900
    seed: int = 20260727
    # Fraction generated as a per-variable blend of two phenotypes. These records
    # have no single correct label and exist to punish overconfident methods.
    boundary_fraction: float = 0.12
    # Missing not at random: baseline rate, and the extra rate applied at the
    # lowest level of access to care, interpolated across access levels.
    missing_base: float = 0.03
    missing_access_slope: float = 0.19
    # Pulls every Bernoulli toward the cohort mean, so no symptom is ever
    # phenotype-exclusive and a single indicator can never identify a group.
    symptom_shrinkage: float = 0.12
    # Standard deviation of a per-patient random effect added to the logit of
    # every symptom probability. This induces positive correlation among symptoms
    # *within* a phenotype, which violates the conditional independence
    # assumption that latent class analysis rests on. It exists so that the
    # comparison between methods is not rigged: a generator drawing every
    # variable independently given the class is exactly an LCA, and testing LCA
    # on it would be assuming the conclusion. Real patients have a shared
    # severity axis, so a non-zero value here is the realistic setting.
    within_class_severity_sd: float = 0.0
    # Probability that a patient expresses their phenotype's characteristic
    # symptom cluster. At 0.0 symptoms are conditionally independent given
    # phenotype and carry only marginal signal, which is the shipped default and
    # the regime the headline result was measured in. Raising it is what makes
    # symptom *combinations* diagnostic, and `valley_fever.symptoms` sweeps it.
    symptom_syndrome_strength: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_patients": self.n_patients,
            "seed": self.seed,
            "boundary_fraction": self.boundary_fraction,
            "missing_base": self.missing_base,
            "missing_access_slope": self.missing_access_slope,
            "symptom_shrinkage": self.symptom_shrinkage,
            "within_class_severity_sd": self.within_class_severity_sd,
            "symptom_syndrome_strength": self.symptom_syndrome_strength,
        }


def _draw(rng: np.random.Generator, spec: Spec, var, logit_shift: float = 0.0) -> Any:
    kind = spec[0]
    if kind == "bin":
        p = spec[1]
        if logit_shift:
            odds = np.clip(p, 1e-6, 1 - 1e-6)
            p = 1.0 / (1.0 + np.exp(-(np.log(odds / (1 - odds)) + logit_shift)))
        return int(rng.random() < p)
    if kind == "ord":
        _, center, spread = spec
        idx = np.arange(var.n_levels, dtype=float)
        logits = -0.5 * ((idx - center) / spread) ** 2
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        return var.levels[int(rng.choice(var.n_levels, p=probs))]
    if kind == "cat":
        weights = spec[1]
        levels = [lv for lv in var.levels if lv in weights]
        probs = np.array([weights[lv] for lv in levels], dtype=float)
        probs /= probs.sum()
        return str(rng.choice(levels, p=probs))
    lo, hi = var.bounds if var.bounds else (-np.inf, np.inf)
    if kind == "num":
        return float(np.clip(rng.normal(spec[1], spec[2]), lo, hi))
    if kind == "pois":
        return float(np.clip(rng.poisson(spec[1]), lo, hi))
    if kind == "lognorm":
        _, median, sigma = spec
        return float(np.clip(rng.lognormal(np.log(median), sigma), lo, hi))
    raise ValueError(f"unknown distribution kind: {kind!r}")


def _shrink_binaries(pheno: Phenotype, cohort_mean: Mapping[str, float],
                     amount: float) -> dict[str, Spec]:
    """Pull Bernoulli rates toward the cohort mean so no symptom is class-exclusive."""
    out = dict(pheno.params)
    for name, spec in pheno.params.items():
        if spec[0] == "bin" and name in cohort_mean:
            p = (1 - amount) * spec[1] + amount * cohort_mean[name]
            out[name] = ("bin", float(p))
    return out


def generate_cohort(
    config: CohortConfig | None = None,
    spec: FeatureSpec = DEFAULT_SPEC,
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Generate a cohort.

    Returns ``(features, true_labels, metadata)``. The labels are returned
    separately and deliberately never joined onto the feature frame, so that no
    downstream step can accidentally condition on them. They are used only by
    :mod:`valley_fever.evaluate` to measure recovery.
    """
    config = config or CohortConfig()
    rng = np.random.default_rng(config.seed)

    prevalence = np.array([p.prevalence for p in PHENOTYPES], dtype=float)
    prevalence /= prevalence.sum()

    binary_names = [v.name for v in spec if v.vtype is VarType.BINARY]
    cohort_mean = {
        name: float(np.dot(prevalence, [p.params[name][1] for p in PHENOTYPES]))
        for name in binary_names
    }
    shrunk = [
        _shrink_binaries(p, cohort_mean, config.symptom_shrinkage) for p in PHENOTYPES
    ]

    n = config.n_patients
    primary = rng.choice(len(PHENOTYPES), size=n, p=prevalence)
    is_boundary = rng.random(n) < config.boundary_fraction
    secondary = np.array([
        rng.choice([j for j in range(len(PHENOTYPES)) if j != k]) for k in primary
    ])

    severity = (
        rng.normal(0.0, config.within_class_severity_sd, size=n)
        if config.within_class_severity_sd > 0
        else np.zeros(n)
    )

    # Which patients express their phenotype's characteristic cluster.
    expresses_syndrome = rng.random(n) < config.symptom_syndrome_strength

    rows: list[dict[str, Any]] = []
    for i in range(n):
        a, b = shrunk[primary[i]], shrunk[secondary[i]]
        syndrome = (
            set(PHENOTYPES[primary[i]].syndrome) if expresses_syndrome[i] else set()
        )
        row: dict[str, Any] = {}
        for var in spec:
            source = a
            if is_boundary[i] and rng.random() < 0.5:
                source = b
            # The severity random effect applies only to symptoms: it represents
            # how floridly this individual expresses the disease, which is a
            # property of the patient, not of their social position.
            shift = severity[i] if var.domain is Domain.SYMPTOM else 0.0
            if var.name in syndrome:
                # Large positive shift applied to the whole cluster at once, so
                # these symptoms co-occur within a patient far more often than
                # their individual rates imply.
                shift += 2.4
            row[var.name] = _draw(rng, source[var.name], var, logit_shift=shift)
        rows.append(row)

    frame = pd.DataFrame(rows, columns=spec.names)
    frame.insert(0, "patient_id", [f"VF{i:05d}" for i in range(n)])

    _apply_mnar_missingness(frame, spec, rng, config)

    labels = pd.Series(
        [PHENOTYPES[k].key for k in primary], index=frame.index, name="true_phenotype"
    )
    metadata = {
        "config": config.to_dict(),
        "syndromes": {
            p.key: {"symptoms": list(p.syndrome), "label": p.syndrome_label}
            for p in PHENOTYPES
        },
        "n_expressing_syndrome": int(expresses_syndrome.sum()),
        "phenotypes": [
            {
                "key": p.key,
                "label": p.label,
                "prevalence": p.prevalence,
                "rationale": p.rationale,
            }
            for p in PHENOTYPES
        ],
        "n_boundary": int(is_boundary.sum()),
        "boundary_ids": frame.loc[is_boundary, "patient_id"].tolist(),
        "secondary_phenotype": [
            PHENOTYPES[k].key for k in secondary
        ],
        "variable_types": spec.describe(),
        "missing_cells": int(frame[spec.names].isna().sum().sum()),
        "missing_rate": float(
            frame[spec.names].isna().sum().sum() / (n * len(spec))
        ),
    }
    return frame, labels, metadata


def _apply_mnar_missingness(
    frame: pd.DataFrame,
    spec: FeatureSpec,
    rng: np.random.Generator,
    config: CohortConfig,
) -> None:
    """Blank cells with probability rising as access to care falls.

    This is missing not at random by construction. It is the honest mechanism:
    the patients with the least contact with the health system have the thinnest
    records, which means naive complete-case analysis would systematically drop
    exactly the subgroup a health equity study exists to find.
    """
    access = DEFAULT_SPEC["access_to_care"]
    rank = {lv: i for i, lv in enumerate(access.levels)}
    top = max(rank.values())
    access_rank = frame["access_to_care"].map(rank).astype(float)
    # Highest access -> base rate; lowest access -> base + slope.
    p_missing = config.missing_base + config.missing_access_slope * (
        1.0 - access_rank / top
    )

    # Access to care and the identifiers are never blanked: access drives the
    # mechanism and must stay observed for the mechanism to be auditable.
    maskable = [v.name for v in spec if v.name != "access_to_care"]
    draws = rng.random((len(frame), len(maskable)))
    mask = draws < p_missing.to_numpy()[:, None]
    for j, name in enumerate(maskable):
        frame.loc[mask[:, j], name] = np.nan
