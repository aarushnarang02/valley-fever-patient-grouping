"""Turn fitted latent classes into something a clinician can read and act on.

A class index and a posterior matrix are not a finding. The deliverable a
research team can actually use is a profile per group: how large it is, which
variables make it different from the rest of the cohort, which real patient best
exemplifies it, and what the group implies for action.

Two choices here are deliberate.

**Contrast against the rest of the cohort, not against the grand mean.** For a
group holding 30 percent of patients, the grand mean already contains that
group, which shrinks its apparent distinctiveness. Comparing against the
complement is what a reader means by "this group has more of X".

**Rank by absolute difference, not by significance.** With 900 patients almost
every difference is significant, so a p-value ranking would surface trivia.
Ranking by effect size surfaces what is clinically large. Standardised
differences are reported so that variables on different scales are comparable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .mixture import LCAResult
from .schema import (DEFAULT_SPEC, Domain, FeatureSpec, MODIFIABLE,
                     NUMERIC_LIKE, OUTCOMES, VarType)


@dataclass
class ClassProfile:
    class_id: int
    n: int
    share: float
    mean_posterior: float
    exemplar_id: str | None
    distinguishing: list[dict[str, Any]] = field(default_factory=list)
    # Every variable's effect, not only the displayed top few. Two consumers
    # need this and both were previously wrong without it: the summary matrix
    # painted absent entries as zero (reading "not in the top six" as "no
    # difference"), and the actionability score in `utility_report` was computed
    # over the displayed subset, making it an artefact of the display cutoff.
    all_rows: list[dict[str, Any]] = field(default_factory=list)

    @property
    def all_effects(self) -> dict[str, float]:
        """Effect keyed by display label, for the summary matrix."""
        return {r["label"]: r["effect"] for r in self.all_rows}

    @property
    def effects_by_variable(self) -> dict[str, float]:
        """Effect keyed by variable name, for policy lookups."""
        return {r["variable"]: r["effect"] for r in self.all_rows}
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "class_id": self.class_id,
            "n": self.n,
            "share": round(self.share, 4),
            "mean_posterior": round(self.mean_posterior, 4),
            "exemplar_id": self.exemplar_id,
            "summary": self.summary,
            "distinguishing": self.distinguishing,
            "all_effects": self.all_effects,
            "all_rows": self.all_rows,
        }


def _standardised_difference(
    var, inside: pd.Series, outside: pd.Series
) -> tuple[float, str, str]:
    """Return ``(effect, inside_display, outside_display)`` for one variable.

    Uses Cohen's d for numeric variables and the difference in proportions for
    binary. For nominal and ordinal variables the effect is the largest shift in
    any single level's prevalence, which is what a reader notices.
    """
    if var.vtype in NUMERIC_LIKE:
        a = pd.to_numeric(inside, errors="coerce").dropna()
        b = pd.to_numeric(outside, errors="coerce").dropna()
        if len(a) < 2 or len(b) < 2:
            return 0.0, "n/a", "n/a"
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) or 1e-9
        return (
            float((a.mean() - b.mean()) / pooled),
            f"{a.median():.1f}",
            f"{b.median():.1f}",
        )

    if var.vtype is VarType.BINARY:
        a = pd.to_numeric(inside, errors="coerce").dropna()
        b = pd.to_numeric(outside, errors="coerce").dropna()
        if not len(a) or not len(b):
            return 0.0, "n/a", "n/a"
        return float(a.mean() - b.mean()), f"{a.mean():.0%}", f"{b.mean():.0%}"

    a_counts = inside.value_counts(normalize=True)
    b_counts = outside.value_counts(normalize=True)
    levels = list(var.levels)
    diffs = {lv: a_counts.get(lv, 0.0) - b_counts.get(lv, 0.0) for lv in levels}
    top = max(diffs, key=lambda lv: abs(diffs[lv]))
    return (
        float(diffs[top]),
        f"{top} {a_counts.get(top, 0.0):.0%}",
        f"{top} {b_counts.get(top, 0.0):.0%}",
    )


def profile_classes(
    frame: pd.DataFrame,
    result: LCAResult,
    spec: FeatureSpec = DEFAULT_SPEC,
    id_column: str | None = "patient_id",
    top_n: int = 6,
) -> list[ClassProfile]:
    """Build one profile per fitted class."""
    profiles: list[ClassProfile] = []
    n_total = len(frame)

    for class_id in sorted(set(result.labels.tolist())):
        mask = result.labels == class_id
        inside_frame, outside_frame = frame[mask], frame[~mask]

        rows = []
        for var in spec:
            effect, inside_display, outside_display = _standardised_difference(
                var, inside_frame[var.name], outside_frame[var.name]
            )
            rows.append(
                {
                    "variable": var.name,
                    "label": var.label,
                    "domain": var.domain.value,
                    "effect": round(effect, 3),
                    "this_group": inside_display,
                    "rest_of_cohort": outside_display,
                }
            )
        rows.sort(key=lambda r: -abs(r["effect"]))

        # The exemplar is the patient the model is most confident about, which is
        # the closest thing to a prototypical member and, unlike a centroid, is a
        # real chart a clinician can open.
        idx_in_class = np.where(mask)[0]
        exemplar_pos = idx_in_class[np.argmax(result.responsibilities[mask, class_id])]
        exemplar = (
            str(frame.iloc[exemplar_pos][id_column])
            if id_column and id_column in frame.columns
            else str(exemplar_pos)
        )

        profiles.append(
            ClassProfile(
                class_id=class_id,
                n=int(mask.sum()),
                share=float(mask.sum() / n_total),
                mean_posterior=float(result.responsibilities[mask, class_id].mean()),
                exemplar_id=exemplar,
                distinguishing=rows[:top_n],
                all_rows=rows,
                summary=_narrate(rows[:4]),
            )
        )

    return profiles


def _narrate(rows: list[dict[str, Any]]) -> str:
    """One sentence naming the features that most separate this group."""
    parts = []
    for r in rows:
        direction = "higher" if r["effect"] > 0 else "lower"
        parts.append(f"{r['label'].lower()} {direction} ({r['this_group']} vs {r['rest_of_cohort']})")
    return "Distinguished by " + "; ".join(parts) + "."


def profiles_to_markdown(
    profiles: list[ClassProfile], result: LCAResult | None = None
) -> str:
    lines = ["# Patient group profiles", ""]
    if result is not None:
        lines += [
            f"Fitted {result.k} latent classes over {len(result.labels)} patients "
            f"(entropy R2 {result.entropy_r2():.3f}).",
            "",
            "Groups are ordered by size. Each is contrasted against the rest of the "
            "cohort rather than against the overall mean, and ranked by effect size "
            "rather than by p-value.",
            "",
        ]
    for p in profiles:
        lines += [
            f"## Group {p.class_id}  ({p.n} patients, {p.share:.0%})",
            "",
            f"Mean posterior {p.mean_posterior:.3f}. Exemplar patient `{p.exemplar_id}`.",
            "",
            p.summary,
            "",
            "| Variable | This group | Rest of cohort | Effect |",
            "| --- | --- | --- | --- |",
        ]
        for r in p.distinguishing:
            lines.append(
                f"| {r['label']} | {r['this_group']} | {r['rest_of_cohort']} | "
                f"{r['effect']:+.2f} |"
            )
        lines.append("")
    return "\n".join(lines)


def domain_composition(
    profiles: list[ClassProfile], spec: FeatureSpec = DEFAULT_SPEC
) -> pd.DataFrame:
    """How much of each group's distinctiveness comes from which domain.

    Answers a question a reviewer will ask directly: are these social phenotypes,
    clinical phenotypes, or a mixture? A grouping driven entirely by symptoms
    would not support a social determinants intervention no matter how stable it
    is.
    """
    records = []
    for p in profiles:
        totals: dict[str, float] = {d.value: 0.0 for d in Domain}
        for r in p.distinguishing:
            totals[r["domain"]] += abs(r["effect"])
        total = sum(totals.values()) or 1.0
        records.append({"class_id": p.class_id, **{k: v / total for k, v in totals.items()}})
    return pd.DataFrame(records).set_index("class_id").round(3)


def utility_report(
    frame: pd.DataFrame,
    result: LCAResult,
    profiles: list[ClassProfile],
    spec: FeatureSpec = DEFAULT_SPEC,
) -> dict[str, Any]:
    """Is this grouping *useful*, which is a different question from whether it is real.

    The certificate in :mod:`valley_fever.evaluate` establishes that the groups
    exist and are stable. Neither implies anyone should act on them. A grouping
    earns its place in a programme only if it clears four further tests, and
    they are reported separately because a grouping can pass some and fail
    others.

    1. **Actionable.** How much of what distinguishes a group comes from
       variables a health system can change? A group defined entirely by age and
       immune status is valid and offers nothing to do.
    2. **Outcome-differentiating.** Do the groups actually differ on diagnostic
       delay? If every group waits the same number of days, stratifying buys
       nothing over treating the cohort as one population.
    3. **Sized.** Large enough that a targeted programme is worth standing up.
    4. **Reachable.** Is there a channel through which this group can be found?
       This one is not computable and is left to the profile text, but naming it
       keeps it from being quietly skipped.

    The strongest evidence for stratifying at all is when two groups have
    similar overall deprivation but different operative barriers, because a
    single deprivation index would merge them and a single intervention would
    miss one of them.
    """
    outcome = "diagnostic_delay_days"
    delays = pd.to_numeric(frame[outcome], errors="coerce")
    cohort_median = float(delays.median())

    rows = []
    for profile in profiles:
        mask = result.labels == profile.class_id
        group_delay = float(delays[mask].median())

        effects = profile.effects_by_variable
        modifiable_effect = sum(
            abs(v) for name, v in effects.items() if name in MODIFIABLE
        )
        fixed_effect = sum(
            abs(v) for name, v in effects.items()
            if name not in MODIFIABLE and name not in OUTCOMES
        )
        total = modifiable_effect + fixed_effect

        # Ranked by effect so the levers listed are the ones worth pulling.
        levers = [
            r["label"] for r in profile.all_rows if r["variable"] in MODIFIABLE
        ]
        rows.append(
            {
                "class_id": profile.class_id,
                "n": profile.n,
                "share": round(profile.share, 4),
                "median_diagnostic_delay_days": round(group_delay, 1),
                "delay_vs_cohort_days": round(group_delay - cohort_median, 1),
                "actionable_fraction": round(modifiable_effect / total, 3) if total else 0.0,
                "modifiable_levers": levers[:3],
                "large_enough": bool(profile.share >= 0.05),
            }
        )

    spread = max(r["median_diagnostic_delay_days"] for r in rows) - min(
        r["median_diagnostic_delay_days"] for r in rows
    )
    return {
        "outcome": outcome,
        "cohort_median_delay_days": round(cohort_median, 1),
        "delay_spread_across_groups_days": round(spread, 1),
        "stratification_adds_signal": bool(spread >= 14),
        "groups": rows,
    }
