"""A small program that groups Valley Fever patients by symptoms and social determinants.

    python demo_valley_fever.py

This is the whole task in one readable file. It generates a synthetic cohort,
fits the model, checks the groups are real, and prints them. The `valley_fever`
package behind it holds the same steps with the full evaluation machinery; this
file is the short version you can read in one sitting.

Design choices in one paragraph: patient records mix binary symptoms, ordinal
social determinants (housing, education, social support, access to care) and
nominal ones (employment, insurance). k-means needs a coordinate space and a
meaningful mean, and neither exists here, so this uses a latent class mixture
fitted by EM. Each variable contributes the likelihood its own type calls for,
missing values are skipped rather than imputed, patients get probabilities
rather than hard labels, and the number of groups comes from BIC instead of
from inspection.
"""

from __future__ import annotations

import numpy as np

from valley_fever.evaluate import permute_within_columns, structure_gate
from valley_fever.mixture import fit_lca, select_k
from valley_fever.profile import profile_classes
from valley_fever.synth import CohortConfig, generate_cohort


def main() -> int:
    # 1. A synthetic cohort with five planted phenotypes we can check against.
    config = CohortConfig(n_patients=900, seed=20260727, within_class_severity_sd=0.8)
    frame, truth, _ = generate_cohort(config)
    features = frame.drop(columns=["patient_id"])
    print(f"cohort: {len(frame)} patients, {len(features.columns)} variables, "
          f"{features.isna().mean().mean():.0%} missing")

    # 2. How many groups? Chosen by BIC, not by looking at a plot.
    k, curve = select_k(features, [3, 4, 5, 6, 7], n_init=8)
    print(f"\nBIC selects k = {k}")
    for row in curve:
        mark = "  <-" if row["k"] == k else ""
        print(f"   k={row['k']}  BIC={row['bic']:10.1f}{mark}")

    # 3. Fit.
    model = fit_lca(features, k, n_init=10, seed=0)

    # 4. Are the groups real, or would this method invent groups in noise?
    #    Compare against cohorts whose columns have been shuffled independently:
    #    same marginals, no association. This is the check that matters most,
    #    because clustering always returns an answer whether or not one exists.
    gate = structure_gate(features, k, model, n_permutations=20, seed=0)
    d = gate.detail
    print(f"\nstructure check: real data gains {d['bic_gain_per_patient_observed']} "
          f"BIC per patient over a one-group model")
    print(f"                 shuffled data gains {d['bic_gain_per_patient_null_mean']} "
          f"(best of {d['n_permutations']}: {d['bic_gain_per_patient_null_max']})")
    print(f"                 {'PASS' if gate.passed else 'FAIL'}, p = {d['p_value']}")

    # 5. What are the groups?
    print("\ngroups found:")
    for p in profile_classes(frame, model, id_column="patient_id"):
        top = "; ".join(
            f"{r['label']} {r['this_group']}" for r in p.distinguishing[:3]
        )
        print(f"\n  Group {p.class_id}: {p.n} patients ({p.share:.0%}), "
              f"mean confidence {p.mean_posterior:.2f}")
        print(f"    {top}")

    # 6. Did we recover the planted phenotypes? Available only because the data
    #    is synthetic; on real data there is no such answer key, which is why
    #    step 4 exists.
    from sklearn.metrics import adjusted_rand_score
    codes = truth.astype("category").cat.codes.to_numpy()
    print(f"\nrecovery against planted phenotypes: "
          f"adjusted Rand = {adjusted_rand_score(codes, model.labels):.3f}")
    print("\nfull study with stability, contamination and symptom analysis:")
    print("    python -m valley_fever")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
