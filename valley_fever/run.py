"""End to end pipeline: generate, certify, profile, and write every artefact.

Run with ``python -m valley_fever.run``. Every output lands in ``artifacts/``
alongside a run manifest, so any number in the report can be traced to the exact
commit, seed and configuration that produced it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core.provenance import RunManifest
from .evaluate import (certify, compare_methods, contamination_sensitivity,
                       sensitivity_analysis)
from .profile import (domain_composition, profile_classes,
                      profiles_to_markdown, utility_report)
from .schema import COUNT_RATIONALE, DEFAULT_SPEC, TRANSFORM_RATIONALE
from .synth import CohortConfig, generate_cohort


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-patients", type=int, default=900)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--severity-sd", type=float, default=0.8,
                        help="within-class symptom correlation; 0 makes the "
                             "generator an exact latent class model, which "
                             "would unfairly favour the mixture")
    parser.add_argument("--permutations", type=int, default=30)
    parser.add_argument("--bootstrap", type=int, default=30)
    parser.add_argument("--k-max", type=int, default=8)
    parser.add_argument("--contamination", action="store_true",
                        help="run the cohort-purity sensitivity analysis "
                             "(slow; adds a few minutes)")
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    config = CohortConfig(
        n_patients=args.n_patients,
        seed=args.seed,
        within_class_severity_sd=args.severity_sd,
    )
    manifest = RunManifest(
        pipeline="valley_fever.stratification",
        seed=args.seed,
        config={**config.to_dict(), "permutations": args.permutations,
                "bootstrap": args.bootstrap, "k_max": args.k_max},
    )
    print(manifest.summary_line())

    print("generating cohort ...")
    frame, truth, meta = generate_cohort(config)
    features = frame.drop(columns=["patient_id"])
    manifest.record_input("cohort", features)
    manifest.record_input("truth", truth.to_frame())

    boundary = frame["patient_id"].isin(set(meta["boundary_ids"])).to_numpy()
    frame.to_csv(out / "cohort.csv", index=False)
    (out / "cohort_metadata.json").write_text(
        json.dumps(meta, indent=2, default=str) + "\n", encoding="utf-8"
    )

    print(f"certifying (k=2..{args.k_max}, {args.permutations} permutations, "
          f"{args.bootstrap} bootstraps) ...")
    certificate, model = certify(
        features,
        k_range=tuple(range(2, args.k_max + 1)),
        truth=truth,
        boundary_mask=boundary,
        n_permutations=args.permutations,
        n_boot=args.bootstrap,
        seed=args.seed,
    )
    certificate.provenance = manifest.to_dict()

    print("profiling classes ...")
    profiles = profile_classes(frame, model, id_column="patient_id")
    comparison = compare_methods(features, model.k, truth)
    utility = utility_report(frame, model, profiles)
    sensitivity = sensitivity_analysis(features, model.k, truth)
    from .distance import GowerMetric
    comparability = GowerMetric().fit(features).comparability(features)

    assignments = pd.DataFrame(
        {
            "patient_id": frame["patient_id"],
            "assigned_class": model.labels,
            "max_posterior": model.max_posterior,
            "true_phenotype": truth.values,
            "is_boundary_patient": boundary,
        }
    )
    assignments.to_csv(out / "assignments.csv", index=False)
    manifest.record_output("assignments", assignments)

    certificate.write(out / "certificate.json")
    (out / "certificate.md").write_text(certificate.to_markdown(), encoding="utf-8")
    (out / "profiles.md").write_text(
        profiles_to_markdown(profiles, model), encoding="utf-8"
    )
    (out / "profiles.json").write_text(
        json.dumps([p.to_dict() for p in profiles], indent=2) + "\n", encoding="utf-8"
    )
    (out / "method_comparison.json").write_text(
        json.dumps({"methods": comparison, "gower_sensitivity": sensitivity,
                    "pair_comparability": comparability}, indent=2) + "\n",
        encoding="utf-8",
    )
    contamination = None
    if args.contamination:
        print("running cohort contamination sensitivity ...")
        contamination = contamination_sensitivity(k=model.k, seed=args.seed)
        (out / "contamination_sensitivity.json").write_text(
            json.dumps(contamination, indent=2) + "\n", encoding="utf-8"
        )

    (out / "utility_report.json").write_text(
        json.dumps(utility, indent=2) + "\n", encoding="utf-8"
    )
    (out / "design_notes.md").write_text(
        "# Design notes carried in code\n\n## Why counts are not numeric\n\n"
        + COUNT_RATIONALE
        + "\n\n## Why skewed numerics are transformed\n\n"
        + TRANSFORM_RATIONALE
        + "\n",
        encoding="utf-8",
    )
    manifest.write(out / "manifest.json")

    crosstab = pd.crosstab(truth.values, model.labels)
    crosstab.to_csv(out / "crosstab_truth_vs_fitted.csv")

    print()
    print("=" * 68)
    print(f"VERDICT: {certificate.verdict}    classes selected by BIC: {certificate.k}")
    print("=" * 68)
    for gate in certificate.gates:
        flag = "pass" if gate.passed else "FAIL"
        print(f"  {gate.name:<12} {flag:<5} statistic={gate.statistic:9.4f} "
              f"threshold={gate.threshold}")
    print()
    structure = certificate.gates[0].detail
    print(f"  null model: observed BIC gain {structure['bic_gain_per_patient_observed']}"
          f" vs null mean {structure['bic_gain_per_patient_null_mean']}"
          f" (max {structure['bic_gain_per_patient_null_max']}),"
          f" {structure['null_sd_units_above_mean']} SD above null")
    print()
    print("  method comparison (adjusted Rand against planted phenotypes):")
    for row in comparison:
        print(f"    {row['method']:<36} {row['adjusted_rand']:.3f}")
    print()
    print("  Gower sensitivity (does the distance conclusion depend on our choices?):")
    for row in sensitivity:
        print(f"    {row['configuration']:<38} {row['adjusted_rand']:.3f}")
    print(f"    pairs share on average "
          f"{comparability['mean_shared_weight_fraction']:.0%} of the variable "
          f"weight; {comparability['pairs_below_half_evidence']:.1%} of pairs "
          f"share under half")
    print()
    if certificate.recovery:
        rec = certificate.recovery
        print(f"  recovery: ARI {rec['adjusted_rand']:.3f} overall, "
              f"{rec['adjusted_rand_excluding_boundary']:.3f} excluding boundary patients")
        print(f"  posterior confidence: {rec['mean_posterior_clean']:.3f} on clean "
              f"patients vs {rec['mean_posterior_boundary']:.3f} on blended ones")
    print()
    print(f"  usefulness: median diagnostic delay ranges "
          f"{min(g['median_diagnostic_delay_days'] for g in utility['groups']):.0f} to "
          f"{max(g['median_diagnostic_delay_days'] for g in utility['groups']):.0f} days "
          f"across groups (spread {utility['delay_spread_across_groups_days']:.0f}d, "
          f"adds signal: {utility['stratification_adds_signal']})")
    print(f"    {'group':>6} {'n':>5} {'delay':>7} {'vs coh':>8} {'actionable':>11}  levers")
    for g in utility["groups"]:
        print(f"    {g['class_id']:>6} {g['n']:>5} "
              f"{g['median_diagnostic_delay_days']:>6.0f}d {g['delay_vs_cohort_days']:>+7.0f}d "
              f"{g['actionable_fraction']:>11.2f}  {', '.join(g['modifiable_levers'][:2])}")
    if contamination:
        print()
        print("  cohort purity sensitivity (case definition is the weakest link):")
        print(f"    {'contamination':>14} {'gate':>7} {'k':>3} {'ARI on true cases':>19}")
        for row in contamination:
            print(f"    {row['contamination_rate']:>13.0%} "
                  f"{'pass' if row['structure_gate_passes'] else 'FAIL':>7} "
                  f"{row['k_selected_by_bic']:>3} {row['ari_on_true_cases']:>19.3f}")

    print()
    print("  domain composition of each group's distinctiveness:")
    print(domain_composition(profiles).to_string())
    print()
    print(f"artefacts written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
