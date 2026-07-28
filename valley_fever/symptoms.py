"""Symptom combination analysis.

Why this module exists
----------------------
The headline stratification is driven by social determinants and the care
pathway, and symptoms contribute almost nothing to it: clustering on the eleven
symptom variables alone recovers the planted phenotypes at an adjusted Rand
index of roughly 0.03. That is a real property of the shipped cohort, and it is
also a *design decision* rather than a fact about coccidioidomycosis, because
the brief asked about social determinants and the generator was written to put
the signal there.

That decision quietly assumes away the question a Valley Fever programme most
wants answered, which is which symptom presentations get recognised late. This
module removes the assumption and measures what happens instead of asserting it.

Three analyses, in order of what they are for:

1. :func:`signal_sweep` varies how strongly symptoms cluster into phenotype
   specific syndromes and reports, at each level, whether the method recovers
   structure from symptoms alone. This shows the headline result is a
   consequence of a stated generator setting rather than a limitation of the
   method.

2. :func:`discriminative_combinations` finds the symptom *combinations* that
   distinguish each group. This is the distinction that matters: under
   conditional independence a triad carries no more information than its three
   members separately, so "combination" only means something once symptoms
   co-occur beyond their marginal rates. Combinations are scored by observed
   co-occurrence against the product of the marginals, which isolates the
   interaction from the individual rates.

3. :func:`combinations_by_delay` ranks combinations by their association with
   diagnostic delay. This is the clinically actionable output: it names the
   presentations that are being missed, which is the input an early recognition
   effort actually needs. A combination that is common and *fast* to diagnose
   needs no intervention; one that is common and slow does.

The syndromes planted in the generator are the recognised presentations of
coccidioidomycosis, including the classic primary triad of erythema nodosum,
arthralgia and fever, known as desert rheumatism.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from .mixture import fit_lca
from .schema import DEFAULT_SPEC, Domain, FeatureSpec
from .synth import CohortConfig, generate_cohort

SYMPTOMS = [v.name for v in DEFAULT_SPEC.of_domain(Domain.SYMPTOM)]
LABELS = {v.name: v.label for v in DEFAULT_SPEC}


def _short(name: str) -> str:
    return LABELS.get(name, name).lower()


def signal_sweep(
    strengths: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8),
    n_patients: int = 700,
    seed: int = 20260727,
    severity_sd: float = 0.8,
    n_init: int = 5,
) -> list[dict[str, Any]]:
    """Recovery from symptoms alone, and overall, as syndrome strength rises.

    The symptoms-only column is the one that matters. If it stays near zero
    however strongly symptoms cluster, the method cannot use symptom structure
    and the headline finding would be a limitation of the approach. If it tracks
    the planted strength, the headline finding is a property of the cohort we
    chose to generate, which is a very different claim and the honest one.
    """
    symptom_spec = DEFAULT_SPEC.subset(SYMPTOMS)
    rows = []

    for strength in strengths:
        frame, truth, meta = generate_cohort(
            CohortConfig(
                n_patients=n_patients,
                seed=seed,
                within_class_severity_sd=severity_sd,
                symptom_syndrome_strength=float(strength),
            )
        )
        features = frame.drop(columns=["patient_id"])
        codes = truth.astype("category").cat.codes.to_numpy()

        symptoms_only = fit_lca(features, 5, spec=symptom_spec, n_init=n_init, seed=0)
        everything = fit_lca(features, 5, n_init=n_init, seed=0)

        # How much more prevalent each planted triad is inside the phenotype
        # that carries it than in the rest of the cohort.
        #
        # This replaces a within-phenotype co-occurrence lift, which was the
        # wrong statistic and saturates by construction: as a syndrome becomes
        # universal within its phenotype every marginal approaches 1, so the
        # ratio of joint to product of marginals necessarily approaches 1 too.
        # It therefore *fell* as the planted signal rose. Whether combinations
        # carry information is a between-group question, and this is the
        # between-group form of it.
        lifts = []
        for key, spec in meta["syndromes"].items():
            members = spec["symptoms"]
            if len(members) < 2:
                continue
            inside = features[truth.to_numpy() == key]
            # Complete cases on exactly these columns, so the numerator and the
            # denominator are computed over the same patients. Mixing fillna(0)
            # for co-occurrence with dropna() for the marginals, as an earlier
            # version did, counts a missing value as an absent symptom in one
            # term and ignores it in the other. With ten percent missingness and
            # a three-symptom triad that deflates the ratio below 1.0 and made
            # a genuine interaction look like an anti-correlation.
            outside = features[truth.to_numpy() != key]
            # Complete cases on exactly these columns in both groups, so the two
            # prevalences share a definition. Mixing fillna(0) for co-occurrence
            # with dropna() for marginals, as an earlier version did, counts a
            # missing value as an absent symptom in one term and ignores it in
            # the other.
            inside = inside.dropna(subset=list(members))
            outside = outside.dropna(subset=list(members))
            if len(inside) < 20 or len(outside) < 20:
                continue

            def _joint(block):
                return float(
                    np.logical_and.reduce(
                        [block[m].to_numpy() > 0.5 for m in members]
                    ).mean()
                )

            p_in, p_out = _joint(inside), _joint(outside)
            lifts.append(p_in / p_out if p_out > 0 else np.nan)

        rows.append(
            {
                "syndrome_strength": float(strength),
                "ari_symptoms_only": round(
                    float(adjusted_rand_score(codes, symptoms_only.labels)), 4
                ),
                "ari_all_variables": round(
                    float(adjusted_rand_score(codes, everything.labels)), 4
                ),
                "mean_triad_discrimination": (
                    round(float(np.nanmean(lifts)), 2) if lifts else None
                ),
            }
        )
    return rows


@dataclass
class Combination:
    symptoms: tuple[str, ...]
    n: int
    prevalence: float
    lift: float
    median_delay: float
    delay_vs_cohort: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "symptoms": list(self.symptoms),
            "label": " + ".join(_short(s) for s in self.symptoms),
            "n": self.n,
            "prevalence": round(self.prevalence, 4),
            "lift": round(self.lift, 3),
            "median_delay_days": round(self.median_delay, 1),
            "delay_vs_cohort_days": round(self.delay_vs_cohort, 1),
        }


def _enumerate(
    frame: pd.DataFrame, sizes: Sequence[int], min_n: int
) -> list[Combination]:
    delays = pd.to_numeric(frame["diagnostic_delay_days"], errors="coerce")
    cohort_delay = float(delays.median())

    found: list[Combination] = []
    for size in sizes:
        for members in combinations(SYMPTOMS, size):
            # Complete cases on these columns only, so co-occurrence and the
            # marginals it is compared against share a denominator.
            observed_rows = frame[list(members)].notna().all(axis=1).to_numpy()
            if observed_rows.sum() < min_n:
                continue
            flags = [
                (frame[m].to_numpy()[observed_rows] > 0.5) for m in members
            ]
            joint = np.logical_and.reduce(flags)
            n = int(joint.sum())
            if n < min_n:
                continue
            prevalence = float(joint.mean())
            expected = float(np.prod([f.mean() for f in flags]))
            mask = np.zeros(len(frame), dtype=bool)
            mask[np.where(observed_rows)[0][joint]] = True
            # Lift isolates the interaction: how much more often these symptoms
            # occur together than their individual rates would predict. A lift
            # near 1.0 means the combination is nothing more than its parts.
            lift = prevalence / expected if expected > 0 else 0.0
            median_delay = float(delays[mask].median())
            found.append(
                Combination(
                    symptoms=members,
                    n=n,
                    prevalence=prevalence,
                    lift=lift,
                    median_delay=median_delay,
                    delay_vs_cohort=median_delay - cohort_delay,
                )
            )
    return found


def discriminative_combinations(
    frame: pd.DataFrame,
    labels: np.ndarray,
    sizes: Sequence[int] = (2, 3),
    min_n: int = 20,
    top: int = 3,
) -> dict[int, list[dict[str, Any]]]:
    """Per group, the symptom combinations most over-represented against the rest.

    Scored on the ratio of within-group prevalence to prevalence elsewhere, not
    on within-group prevalence alone. Fatigue plus cough is the most common
    combination in almost every group and distinguishes none of them.
    """
    out: dict[int, list[dict[str, Any]]] = {}
    present = {s: frame[s].fillna(0).astype(float) > 0.5 for s in SYMPTOMS}

    for group in sorted(set(labels.tolist())):
        inside = labels == group
        rows = []
        for size in sizes:
            for members in combinations(SYMPTOMS, size):
                mask = np.logical_and.reduce([present[m].to_numpy() for m in members])
                n_in = int((mask & inside).sum())
                if n_in < min_n:
                    continue
                p_in = n_in / max(inside.sum(), 1)
                p_out = int((mask & ~inside).sum()) / max((~inside).sum(), 1)
                rows.append(
                    {
                        "label": " + ".join(_short(m) for m in members),
                        "symptoms": list(members),
                        "n_in_group": n_in,
                        "prevalence_in_group": round(p_in, 4),
                        "prevalence_elsewhere": round(p_out, 4),
                        "ratio": round(p_in / p_out, 2) if p_out > 0 else None,
                    }
                )
        rows = [r for r in rows if r["ratio"] is not None]
        rows.sort(key=lambda r: -r["ratio"])
        out[int(group)] = rows[:top]
    return out


def combinations_by_delay(
    frame: pd.DataFrame,
    sizes: Sequence[int] = (2, 3),
    min_n: int = 25,
    top: int = 8,
) -> list[dict[str, Any]]:
    """Symptom combinations ranked by how late they are diagnosed.

    The actionable output. A presentation that is common and diagnosed quickly
    needs no intervention; one that is common and diagnosed slowly is where an
    early recognition effort pays. Combinations below ``min_n`` are dropped
    because a median delay computed on a handful of patients is noise.
    """
    found = _enumerate(frame, sizes, min_n)
    found.sort(key=lambda c: -c.delay_vs_cohort)
    return [c.to_dict() for c in found[:top]]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-patients", type=int, default=900)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--strength", type=float, default=0.6,
                        help="syndrome strength for the combination analysis")
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)

    print("sweeping symptom syndrome strength ...")
    sweep = signal_sweep(seed=args.seed)
    print()
    print(f"  {'strength':>9} {'ARI symptoms only':>18} {'ARI all vars':>13} "
          f"{'triad in-group vs elsewhere':>29}")
    for row in sweep:
        d = row["mean_triad_discrimination"]
        print(f"  {row['syndrome_strength']:>9.1f} {row['ari_symptoms_only']:>18.3f} "
              f"{row['ari_all_variables']:>13.3f} "
              f"{'n/a' if d is None else f'{d:.2f}x':>29}")

    frame, truth, meta = generate_cohort(
        CohortConfig(
            n_patients=args.n_patients,
            seed=args.seed,
            within_class_severity_sd=0.8,
            symptom_syndrome_strength=args.strength,
        )
    )
    features = frame.drop(columns=["patient_id"])
    model = fit_lca(features, 5, n_init=8, seed=args.seed)

    by_group = discriminative_combinations(features, model.labels)
    by_delay = combinations_by_delay(features)

    print()
    print(f"  symptom combinations distinguishing each group "
          f"(syndrome strength {args.strength}):")
    for group, rows in by_group.items():
        if not rows:
            continue
        best = rows[0]
        print(f"    group {group}: {best['label']:<46} "
              f"{best['prevalence_in_group']:.0%} vs {best['prevalence_elsewhere']:.0%} "
              f"elsewhere ({best['ratio']}x)")

    print()
    print("  combinations diagnosed latest (the early-recognition targets):")
    print(f"    {'combination':<46} {'n':>4} {'median delay':>13} {'vs cohort':>11}")
    for row in by_delay[:5]:
        print(f"    {row['label']:<46} {row['n']:>4} "
              f"{row['median_delay_days']:>12.0f}d {row['delay_vs_cohort_days']:>+10.0f}d")

    payload = {
        "syndrome_sweep": sweep,
        "planted_syndromes": meta["syndromes"],
        "combination_strength_used": args.strength,
        "discriminating_by_group": by_group,
        "latest_diagnosed_combinations": by_delay,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "symptom_combinations.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print()
    print(f"written to {(args.out / 'symptom_combinations.json').resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
