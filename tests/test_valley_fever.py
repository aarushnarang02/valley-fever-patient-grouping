"""Tests for the Valley Fever stratification pipeline.

These target the properties that would silently corrupt a research result rather
than the ones that would raise an exception. Several encode defects that were
actually hit during development, so that they cannot come back.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from valley_fever.cluster import pam
from valley_fever.distance import GowerMetric
from valley_fever.evaluate import permute_within_columns, structure_gate
from valley_fever.mixture import fit_lca
from valley_fever.schema import DEFAULT_SPEC, NUMERIC_LIKE, VarType
from valley_fever.synth import CohortConfig, generate_cohort


@pytest.fixture(scope="module")
def cohort():
    frame, truth, meta = generate_cohort(CohortConfig(n_patients=240, seed=7))
    return frame.drop(columns=["patient_id"]), truth, meta


# --------------------------------------------------------------------------
# Schema and generator
# --------------------------------------------------------------------------

def test_generator_is_deterministic_given_seed():
    a, ya, _ = generate_cohort(CohortConfig(n_patients=120, seed=3))
    b, yb, _ = generate_cohort(CohortConfig(n_patients=120, seed=3))
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_series_equal(ya, yb)


def test_labels_are_not_leaked_into_features(cohort):
    frame, truth, _ = cohort
    assert "true_phenotype" not in frame.columns
    assert truth.name == "true_phenotype"


def test_missingness_increases_as_access_to_care_falls(cohort):
    """The MNAR mechanism is the point, so verify it actually fired."""
    frame, _, _ = cohort
    rates = frame.groupby("access_to_care").apply(
        lambda g: g.isna().mean().mean(), include_groups=False
    )
    assert rates["none"] > rates["established_primary"]


def test_access_to_care_is_never_blanked(cohort):
    """It drives the missingness mechanism, so blanking it would break ignorability."""
    frame, _, _ = cohort
    assert frame["access_to_care"].notna().all()


def test_counts_are_typed_count_not_numeric():
    """Regression: Gaussian densities on few-valued counts manufactured classes."""
    for name in ("prior_visits_before_dx", "prior_antibiotic_courses"):
        assert DEFAULT_SPEC[name].vtype is VarType.COUNT


# --------------------------------------------------------------------------
# Gower distance
# --------------------------------------------------------------------------

def test_gower_matrix_is_finite_symmetric_and_bounded(cohort):
    """Regression: NaN * 0.0 is NaN, which poisoned the whole matrix."""
    frame, _, _ = cohort
    distance = GowerMetric().fit(frame).pairwise(frame)
    assert np.isfinite(distance).all()
    assert np.allclose(distance, distance.T)
    assert distance.min() >= 0.0 and distance.max() <= 1.0
    assert np.allclose(np.diag(distance), 0.0)


def test_gower_requires_fit_before_use(cohort):
    frame, _, _ = cohort
    with pytest.raises(RuntimeError, match="must be fitted"):
        GowerMetric().pairwise(frame)


def test_gower_ranges_are_held_fixed_across_subsamples(cohort):
    """A metric that rescales per resample would confound the stability estimate."""
    frame, _, _ = cohort
    metric = GowerMetric().fit(frame)
    before = dict(metric.ranges_)
    metric.pairwise(frame.iloc[:80])
    assert metric.ranges_ == before


def test_identical_records_have_zero_distance():
    frame = pd.DataFrame([{v.name: _example(v) for v in DEFAULT_SPEC}] * 2)
    distance = GowerMetric().fit(frame).pairwise(frame)
    assert distance[0, 1] == pytest.approx(0.0, abs=1e-9)


def test_pair_with_no_shared_observed_variable_is_maximally_distant():
    """Refusing to call two records similar on the basis of no evidence."""
    names = DEFAULT_SPEC.names
    half = len(names) // 2
    row_a = {n: (_example(DEFAULT_SPEC[n]) if i < half else np.nan)
             for i, n in enumerate(names)}
    row_b = {n: (np.nan if i < half else _example(DEFAULT_SPEC[n]))
             for i, n in enumerate(names)}
    frame = pd.DataFrame([row_a, row_b])
    metric = GowerMetric().fit(pd.DataFrame([{n: _example(DEFAULT_SPEC[n]) for n in names}]))
    assert metric.pairwise(frame)[0, 1] == pytest.approx(1.0)


def _example(var):
    if var.vtype in NUMERIC_LIKE:
        lo, hi = var.bounds or (0.0, 1.0)
        return (lo + hi) / 2
    if var.vtype is VarType.BINARY:
        return 1.0
    return var.levels[0]


# --------------------------------------------------------------------------
# PAM
# --------------------------------------------------------------------------

def test_pam_returns_k_nonempty_clusters(cohort):
    frame, _, _ = cohort
    distance = GowerMetric().fit(frame).pairwise(frame)
    result = pam(distance, 4)
    assert len(result.sizes) == 4
    assert min(result.sizes.values()) > 0


def test_pam_labels_are_ordered_by_descending_size(cohort):
    frame, _, _ = cohort
    distance = GowerMetric().fit(frame).pairwise(frame)
    sizes = list(pam(distance, 4).sizes.values())
    assert sizes == sorted(sizes, reverse=True)


def test_pam_medoids_are_real_patients(cohort):
    frame, _, _ = cohort
    distance = GowerMetric().fit(frame).pairwise(frame)
    result = pam(distance, 3)
    assert result.medoid_indices is not None
    assert set(result.medoid_indices.tolist()) <= set(range(len(frame)))


def test_pam_swap_never_increases_cost(cohort):
    """The SWAP phase is a descent method; a rising cost means a sign error."""
    frame, _, _ = cohort
    distance = GowerMetric().fit(frame).pairwise(frame)
    initial = pam(distance, 4, max_iter=0)
    converged = pam(distance, 4, max_iter=50)
    assert converged.cost <= initial.cost + 1e-9


# --------------------------------------------------------------------------
# Latent class mixture
# --------------------------------------------------------------------------

def test_responsibilities_are_a_probability_distribution(cohort):
    frame, _, _ = cohort
    result = fit_lca(frame, 3, n_init=2, seed=0)
    assert np.allclose(result.responsibilities.sum(axis=1), 1.0)
    assert (result.responsibilities >= 0).all()


def test_loglikelihood_increases_monotonically(cohort):
    """EM guarantees this; a decrease means the E and M steps disagree."""
    frame, _, _ = cohort
    result = fit_lca(frame, 3, n_init=1, seed=0)
    history = np.array(result.history)
    assert (np.diff(history) >= -1e-6).all()


def test_predict_reproduces_training_assignments(cohort):
    frame, _, _ = cohort
    result = fit_lca(frame, 3, n_init=2, seed=0)
    assert np.allclose(result.predict_proba(frame), result.responsibilities, atol=1e-8)


def test_mixture_is_less_confident_on_blended_patients():
    """The soft-assignment argument, stated as a testable claim."""
    frame, _, meta = generate_cohort(CohortConfig(n_patients=700, seed=11))
    boundary = frame["patient_id"].isin(set(meta["boundary_ids"])).to_numpy()
    result = fit_lca(frame.drop(columns=["patient_id"]), 5, n_init=4, seed=0)
    assert result.max_posterior[boundary].mean() < result.max_posterior[~boundary].mean()


def test_count_variables_use_one_parameter_not_two():
    from valley_fever.mixture import _count_params

    counts = DEFAULT_SPEC.subset(["prior_visits_before_dx"])
    numeric = DEFAULT_SPEC.subset(["age"])
    assert _count_params(counts, 3) < _count_params(numeric, 3)


# --------------------------------------------------------------------------
# Null model and gates
# --------------------------------------------------------------------------

def test_permutation_preserves_marginals_but_breaks_association(cohort):
    frame, _, _ = cohort
    permuted = permute_within_columns(frame, np.random.default_rng(0))
    for var in DEFAULT_SPEC:
        pd.testing.assert_series_equal(
            frame[var.name].value_counts(dropna=False).sort_index(),
            permuted[var.name].value_counts(dropna=False).sort_index(),
            check_names=False,
        )


def test_structure_gate_refuses_impossible_permutation_budget(cohort):
    """Regression: too few permutations made the gate fail for every dataset."""
    frame, _, _ = cohort
    model = fit_lca(frame, 2, n_init=1, seed=0)
    with pytest.raises(ValueError, match="cannot achieve alpha"):
        structure_gate(frame, 2, model, n_permutations=5, alpha=0.05)


def test_no_structure_survives_on_permuted_data():
    """The headline negative control: destroyed data must not yield BIC gain.

    This is the property the whole certificate rests on. If a mixture can gain
    on independently permuted variables, then a passing structure gate on real
    data means nothing.
    """
    frame, _, _ = generate_cohort(CohortConfig(n_patients=500, seed=5))
    features = frame.drop(columns=["patient_id"])
    permuted = permute_within_columns(features, np.random.default_rng(1))
    one = fit_lca(permuted, 1, n_init=1, seed=0)
    many = fit_lca(permuted, 5, n_init=3, seed=0)
    gain_per_patient = (one.bic - many.bic) / len(permuted)
    assert gain_per_patient < 1.0, (
        f"mixture gained {gain_per_patient:.3f} BIC per patient on data with no "
        "structure; a variable's likelihood is misspecified"
    )


# --------------------------------------------------------------------------
# Claims made in documentation must be executable
# --------------------------------------------------------------------------

def test_sensitivity_analysis_covers_the_documented_alternatives():
    """schema.WEIGHTING_RATIONALE asserts these are checked; verify they are.

    Regression: the docstring claimed domain balancing was run as a sensitivity
    analysis when no code path ran it. Documentation that describes analyses
    nobody performed is the same defect as a reason code that cannot fire.
    """
    from valley_fever.evaluate import sensitivity_analysis

    frame, truth, _ = generate_cohort(CohortConfig(n_patients=200, seed=9))
    rows = sensitivity_analysis(frame.drop(columns=["patient_id"]), 3, truth)
    configurations = {r["configuration"] for r in rows}
    assert any("domain balanced" in c for c in configurations)
    assert any("asymmetric" in c for c in configurations)
    assert all(-1.0 <= r["adjusted_rand"] <= 1.0 for r in rows)


def test_one_definition_of_the_euclidean_baseline():
    """The baseline is load-bearing for the headline claim; it gets one copy."""
    import numpy as np
    from valley_fever.distance import euclidean_baseline_matrix, euclidean_feature_matrix

    frame, _, _ = generate_cohort(CohortConfig(n_patients=60, seed=4))
    features = frame.drop(columns=["patient_id"])
    matrix = euclidean_feature_matrix(features)
    distance = euclidean_baseline_matrix(features)
    expected = np.sqrt(((matrix[:, None, :] - matrix[None, :, :]) ** 2).sum(-1))
    assert np.allclose(distance, expected)


# --------------------------------------------------------------------------
# Symptom combinations
# --------------------------------------------------------------------------

def test_syndromes_are_off_by_default():
    """The headline result was measured without them; the default must not drift."""
    from valley_fever.synth import CohortConfig

    assert CohortConfig().symptom_syndrome_strength == 0.0


def test_every_phenotype_has_a_clinically_named_syndrome():
    from valley_fever.synth import PHENOTYPES

    for phenotype in PHENOTYPES:
        assert len(phenotype.syndrome) >= 2
        assert phenotype.syndrome_label
        assert all(name.startswith("sx_") for name in phenotype.syndrome)


def test_syndromes_create_cooccurrence_beyond_marginals():
    """Combinations only mean something if symptoms co-occur beyond their rates."""
    import numpy as np
    from valley_fever.synth import PHENOTYPES

    def triad_ratio(strength):
        frame, truth, _ = generate_cohort(
            CohortConfig(n_patients=900, seed=5, symptom_syndrome_strength=strength)
        )
        phenotype = PHENOTYPES[4]  # desert rheumatism triad
        members = list(phenotype.syndrome)
        block = frame.dropna(subset=members)
        inside = block[truth.reindex(block.index) == phenotype.key]
        outside = block[truth.reindex(block.index) != phenotype.key]

        def joint(b):
            return float(np.logical_and.reduce(
                [b[m].to_numpy() > 0.5 for m in members]).mean())

        return joint(inside) / max(joint(outside), 1e-9)

    assert triad_ratio(0.8) > triad_ratio(0.0) * 1.5


def test_combination_analysis_recovers_the_planted_triad():
    """The desert rheumatism triad must surface for the phenotype carrying it."""
    from valley_fever.mixture import fit_lca
    from valley_fever.symptoms import discriminative_combinations

    frame, truth, _ = generate_cohort(
        CohortConfig(n_patients=900, seed=3, within_class_severity_sd=0.8,
                     symptom_syndrome_strength=0.7)
    )
    features = frame.drop(columns=["patient_id"])
    model = fit_lca(features, 5, n_init=6, seed=0)
    found = discriminative_combinations(features, model.labels)

    triad = {"sx_erythema_nodosum", "sx_arthralgia", "sx_fever"}
    recovered = any(
        triad.issubset(set(entry["symptoms"]))
        for rows in found.values() for entry in rows
    )
    assert recovered, "planted desert rheumatism triad was not recovered"


def test_lift_is_not_deflated_by_missing_values():
    """Regression: fillna(0) for co-occurrence vs dropna() for marginals.

    Mixing the two counts a missing value as an absent symptom in one term and
    ignores it in the other, which pushed a genuine interaction below 1.0 and
    made it read as an anti-correlation.
    """
    from valley_fever.symptoms import combinations_by_delay

    frame, _, _ = generate_cohort(
        CohortConfig(n_patients=900, seed=8, symptom_syndrome_strength=0.8)
    )
    rows = combinations_by_delay(frame.drop(columns=["patient_id"]), top=40)
    assert max(r["lift"] for r in rows) > 1.0
