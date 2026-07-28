"""Variable schema for the Valley Fever cohort.

Why an explicit schema exists
-----------------------------
The single most consequential modelling decision in this project is that the
patient record is **mixed type**. Symptoms are binary, three of the five social
determinants named in the brief are ordinal (housing stability, education,
social support, access to care), employment and insurance are nominal, and the
care pathway variables are skewed counts.

Squeezing that into one Euclidean space requires one-hot encoding the nominal
variables and standardising everything, which silently asserts two things that
are false: that the gap between "unstable" and "temporary" housing equals the
gap between "rented" and "owned", and that a nominal variable with six levels
deserves six times the geometric weight of a binary one. Declaring the type of
every variable up front lets the distance function respect those differences
instead of pretending they do not exist.

Ordinal level orders are stored explicitly because the ordering *is* the
clinical content; alphabetising them would destroy it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class VarType(str, Enum):
    BINARY = "binary"
    NOMINAL = "nominal"
    ORDINAL = "ordinal"
    NUMERIC = "numeric"
    # Small non-negative integer counts, modelled with a Poisson likelihood
    # rather than a Gaussian one. See COUNT_RATIONALE: this distinction was
    # added because treating a seven-valued count as continuous let the mixture
    # model manufacture entire latent classes out of nothing.
    COUNT = "count"


# Types whose values are numbers on a common scale, for distance and profiling.
# The mixture model deliberately does *not* use this grouping, because the whole
# point of the COUNT type is that it needs a different likelihood.
NUMERIC_LIKE = (VarType.NUMERIC, VarType.COUNT)


class Domain(str, Enum):
    SYMPTOM = "symptom"
    CLINICAL = "clinical"
    SDOH = "sdoh"
    CARE_PATHWAY = "care_pathway"


@dataclass(frozen=True)
class Variable:
    name: str
    vtype: VarType
    domain: Domain
    label: str
    # Ordered low -> high for ORDINAL; unordered for NOMINAL; unused otherwise.
    levels: tuple[str, ...] = ()
    # Clinically plausible bounds for NUMERIC, used for range normalisation in Gower.
    bounds: tuple[float, float] | None = None
    # Relative weight in the distance. Defaults to 1.0; see WEIGHTING_RATIONALE.
    weight: float = 1.0
    # Optional variance-stabilising transform applied to NUMERIC variables before
    # modelling. See TRANSFORM_RATIONALE: this is not cosmetic, an untransformed
    # skewed variable causes a Gaussian mixture to spend whole latent classes
    # approximating one variable's tail, producing subgroups that do not exist.
    transform: str | None = None

    @property
    def n_levels(self) -> int:
        return len(self.levels)


COUNT_RATIONALE = """
`prior_visits_before_dx` and `prior_antibiotic_courses` are typed COUNT rather
than NUMERIC, and the distinction was forced by a measurement rather than chosen
on principle.

Both variables take very few distinct values (10 and 7 in a cohort of 900).
Modelled as Gaussian, a latent class mixture can place a narrow component on an
individual integer and collect a large likelihood reward for doing so. The
reward is real, BIC pays for it, and the resulting classes describe nothing.

The permutation null made this unmistakable. Fitting on data with every variable
independently permuted, so that no structure exists at all, these two variables
alone produced a BIC gain of 5.04 per patient. On the real cohort they produced
5.09. A variable that scores identically on real and on destroyed data is
contributing pure artefact, and it was driving the model to select seven latent
classes when five were planted, splitting one real phenotype clean in half.

Under a Poisson likelihood there is no variance parameter to collapse, so the
degeneracy cannot occur. The general lesson is that "numeric" was too coarse a
type: age with 791 distinct values and antibiotic courses with 7 are both
numbers, and they need different densities.
""".strip()

TRANSFORM_RATIONALE = """
Two numeric variables carry a log1p transform: symptom duration and diagnostic
delay. Both are right skewed durations, and the latent class model gives every
numeric variable a Gaussian within-class density, which fits a lognormal
marginal badly.

The honest history matters here, because this transform was introduced for a
reason that turned out to be wrong.

It was added on the hypothesis that skewed marginals were causing the mixture to
spend latent classes approximating distribution tails, which would have explained
a permutation null that gained 2.95 BIC per patient on data containing no
structure and a BIC that selected seven classes when five were planted. The
transform was applied and measured, and it fixed neither: the null still gained
3.08 and BIC still chose seven. The real cause was two count variables being
modelled as Gaussian, and the fix was the COUNT type described in
COUNT_RATIONALE.

Re-measured on its own after that fix, the transform still earns its place, for
a narrower reason than originally claimed. Removing it moves the permutation
null from -0.90 to +0.03 BIC per patient. Both values are small, but the sign is
what matters: a null that gains slightly on structureless data makes the
structure gate marginally optimistic, and a gate that exists to be conservative
should not be. It does not change the selected number of classes (five either
way) and improves recovery only slightly (0.773 against 0.756).

So: kept, measured, and credited with the effect it actually has rather than the
one it was introduced to produce.
""".strip()

WEIGHTING_RATIONALE = """
All variables carry weight 1.0 by default and the weighting is exposed rather
than hard coded, because the correct weighting is a research decision, not a
technical one. Two defensible alternatives are supported by `FeatureSpec.reweight`:

1. Domain balancing. There are 11 symptom variables and 8 social determinant
   variables, so an unweighted distance lets symptomatology dominate the
   geometry roughly 1.4 to 1. If the research question is about social
   phenotypes, weight each domain to contribute equally.
2. Reliability weighting. Variables collected by patient self report at a single
   visit (social support, transportation) are noisier than administrative fields
   (insurance type). Down-weighting noisy variables is standard practice.

The shipped default is unweighted, so that the reported result is the one a
reviewer would reproduce without knowing our preferences. Domain balancing is
run as a sensitivity analysis rather than as the headline configuration.
""".strip()


SYMPTOMS: tuple[Variable, ...] = tuple(
    Variable(name, VarType.BINARY, Domain.SYMPTOM, label)
    for name, label in [
        ("sx_fatigue", "Fatigue"),
        ("sx_cough", "Cough"),
        ("sx_fever", "Fever"),
        ("sx_night_sweats", "Night sweats"),
        ("sx_chest_pain", "Pleuritic chest pain"),
        ("sx_dyspnea", "Shortness of breath"),
        ("sx_headache", "Headache"),
        ("sx_myalgia", "Muscle pain"),
        ("sx_arthralgia", "Joint pain"),
        ("sx_erythema_nodosum", "Erythema nodosum"),
        ("sx_weight_loss", "Unintentional weight loss"),
    ]
)

CLINICAL: tuple[Variable, ...] = (
    Variable("age", VarType.NUMERIC, Domain.CLINICAL, "Age (years)", bounds=(18.0, 95.0)),
    Variable("immunocompromised", VarType.BINARY, Domain.CLINICAL, "Immunocompromised"),
    Variable("diabetes", VarType.BINARY, Domain.CLINICAL, "Diabetes mellitus"),
    Variable(
        "symptom_duration_weeks",
        VarType.NUMERIC,
        Domain.CLINICAL,
        "Symptom duration at presentation (weeks)",
        bounds=(0.0, 52.0),
        transform="log1p",
    ),
)

# The care pathway block encodes the defining clinical failure mode of
# coccidioidomycosis in an endemic region: it presents like community acquired
# pneumonia, so patients accumulate visits and ineffective antibiotic courses
# before anyone orders serology. Diagnostic delay is therefore not a nuisance
# variable, it is one of the outcomes a stratification should be able to explain.
CARE_PATHWAY: tuple[Variable, ...] = (
    Variable(
        "diagnostic_delay_days",
        VarType.NUMERIC,
        Domain.CARE_PATHWAY,
        "Days from first presentation to diagnosis",
        bounds=(0.0, 400.0),
        transform="log1p",
    ),
    Variable(
        "prior_visits_before_dx",
        VarType.COUNT,
        Domain.CARE_PATHWAY,
        "Encounters before diagnosis",
        bounds=(0.0, 12.0),
    ),
    Variable(
        "prior_antibiotic_courses",
        VarType.COUNT,
        Domain.CARE_PATHWAY,
        "Ineffective antibacterial courses",
        bounds=(0.0, 6.0),
    ),
    Variable("ed_as_usual_source", VarType.BINARY, Domain.CARE_PATHWAY,
             "Emergency department is usual source of care"),
)

SDOH: tuple[Variable, ...] = (
    Variable(
        "housing_stability",
        VarType.ORDINAL,
        Domain.SDOH,
        "Housing stability",
        levels=("unhoused", "temporary", "unstable_rental", "stable_rental", "owned"),
    ),
    Variable(
        "education",
        VarType.ORDINAL,
        Domain.SDOH,
        "Highest education completed",
        levels=("less_than_hs", "hs_or_ged", "some_college", "bachelors", "graduate"),
    ),
    Variable(
        "social_support",
        VarType.ORDINAL,
        Domain.SDOH,
        "Perceived social support",
        levels=("none", "minimal", "moderate", "strong", "extensive"),
    ),
    Variable(
        "access_to_care",
        VarType.ORDINAL,
        Domain.SDOH,
        "Access to care",
        levels=("none", "emergency_only", "intermittent", "established_primary"),
    ),
    Variable(
        "employment_status",
        VarType.NOMINAL,
        Domain.SDOH,
        "Employment",
        levels=(
            "unemployed",
            "outdoor_manual",
            "indoor_service",
            "professional",
            "retired",
            "student",
        ),
    ),
    Variable(
        "insurance",
        VarType.NOMINAL,
        Domain.SDOH,
        "Insurance",
        levels=("uninsured", "medicaid", "medicare", "commercial"),
    ),
    Variable("transportation_barrier", VarType.BINARY, Domain.SDOH,
             "Transportation barrier to care"),
    # Occupational dust exposure is the bridge between a social variable
    # (what work you do) and the disease mechanism (inhaling arthroconidia).
    # It is the reason a purely clinical stratification would miss the
    # subgroup that matters most for prevention.
    Variable("occupational_dust_exposure", VarType.BINARY, Domain.SDOH,
             "Occupational or environmental dust exposure"),
)

ALL_VARIABLES: tuple[Variable, ...] = SYMPTOMS + CLINICAL + CARE_PATHWAY + SDOH


class FeatureSpec:
    """Ordered, typed view over the cohort columns used by the distance function."""

    def __init__(self, variables: Sequence[Variable] = ALL_VARIABLES) -> None:
        self.variables: tuple[Variable, ...] = tuple(variables)
        names = [v.name for v in self.variables]
        if len(names) != len(set(names)):
            dupes = sorted({n for n in names if names.count(n) > 1})
            raise ValueError(f"duplicate variable names in spec: {dupes}")
        self._by_name = {v.name: v for v in self.variables}

    def __len__(self) -> int:
        return len(self.variables)

    def __iter__(self):
        return iter(self.variables)

    def __getitem__(self, name: str) -> Variable:
        return self._by_name[name]

    @property
    def names(self) -> list[str]:
        return [v.name for v in self.variables]

    def of_domain(self, domain: Domain) -> list[Variable]:
        return [v for v in self.variables if v.domain is domain]

    def subset(self, names: Sequence[str]) -> "FeatureSpec":
        return FeatureSpec([self._by_name[n] for n in names])

    def reweight(self, weights: dict[str, float]) -> "FeatureSpec":
        """Return a copy with per-variable weights replaced (unnamed keep theirs)."""
        from dataclasses import replace

        return FeatureSpec(
            [replace(v, weight=weights.get(v.name, v.weight)) for v in self.variables]
        )

    def balanced_by_domain(self) -> "FeatureSpec":
        """Weight variables so each domain contributes equally to the distance."""
        domains = {v.domain for v in self.variables}
        weights = {}
        for domain in domains:
            members = self.of_domain(domain)
            for v in members:
                weights[v.name] = 1.0 / len(members)
        return self.reweight(weights)

    def describe(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for v in self.variables:
            counts[v.vtype.value] = counts.get(v.vtype.value, 0) + 1
        return counts


# Which variables a health system could actually change, and which are outcomes
# it would want to move. The distinction is what separates a grouping that is
# real from one that is useful: a stratification that separates patients only on
# age and immune status is valid and gives a programme nothing to act on.
MODIFIABLE = frozenset({
    "access_to_care",
    "transportation_barrier",
    "ed_as_usual_source",
    "housing_stability",
    "social_support",
    "insurance",
    "occupational_dust_exposure",
})

# The thing a Valley Fever programme is trying to reduce. Diagnostic delay is
# the operative harm: the disease is usually self-limiting if recognised, and
# the damage comes from months of being treated for bacterial pneumonia.
OUTCOMES = frozenset({
    "diagnostic_delay_days",
    "prior_visits_before_dx",
    "prior_antibiotic_courses",
})

DEFAULT_SPEC = FeatureSpec()
