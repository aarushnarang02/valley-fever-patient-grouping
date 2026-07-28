"""Figures for the Valley Fever stratification.

Reads the artefacts written by ``valley_fever.run`` rather than refitting, so a
figure can never show numbers that differ from the certificate beside it.

Run with ``python -m valley_fever.figures`` after the pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from core import viz


def evaluation_figure(artifacts: Path, out: Path) -> Path:
    """Four panels covering how the grouping was evaluated.

    The null-model panel is placed first and given the most space because it is
    the only one that can return "there are no groups here". The other three
    are conditional on it.
    """
    import matplotlib.pyplot as plt

    viz.apply_style()
    certificate = json.loads((artifacts / "certificate.json").read_text())
    comparison = json.loads((artifacts / "method_comparison.json").read_text())

    gates = {g["name"]: g for g in certificate["gates"]}
    structure = gates["structure"]["detail"]
    stability = gates["stability"]["detail"]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    fig.suptitle(
        f"Valley Fever stratification: {certificate['k']} patient groups, "
        f"verdict {certificate['verdict']}",
        fontsize=13, fontweight="bold", color=viz.INK, y=0.98,
    )

    # -- 1. structure gate: observed against the permutation null --------------
    #
    # A strip plot rather than a histogram. All 30 null values fall within about
    # 0.04 of each other while the observed value sits ~4.9 away, so binned bars
    # render as invisible slivers on an axis wide enough to show both. The data
    # is a tight point cluster and one distant point; that is what gets drawn.
    # Both are direct-labelled, so no legend competes for the same space.
    ax = axes[0][0]
    nulls = np.array(structure.get("null_gains", []), dtype=float)
    observed = structure["bic_gain_per_patient_observed"]
    rng = np.random.default_rng(0)

    ax.scatter(nulls, rng.uniform(-0.16, 0.16, nulls.size), s=26,
               color=viz.NEUTRAL, zorder=3, edgecolor=viz.SURFACE, linewidth=0.6)
    ax.scatter([observed], [0], s=190, color=viz.PRIMARY, zorder=5,
               edgecolor=viz.SURFACE, linewidth=2.2)
    ax.axvline(0, color=viz.GRID, linewidth=0.9, zorder=1)

    span = observed - nulls.mean() if nulls.size else 1.0
    ax.annotate("", xy=(observed - span * 0.04, -0.34),
                xytext=(nulls.mean() + span * 0.04, -0.34),
                arrowprops=dict(arrowstyle="<->", color=viz.INK_MUTED, linewidth=1.1))
    ax.text((observed + nulls.mean()) / 2, -0.42,
            f"{structure['null_sd_units_above_mean']} SD", ha="center", va="top",
            fontsize=9, color=viz.INK_SECONDARY, fontweight="bold")

    ax.text(nulls.mean(), 0.30,
            f"null\n{nulls.size} permutations\n{nulls.min():.2f} to {nulls.max():.2f}",
            ha="center", va="bottom", fontsize=8.2, color=viz.INK_SECONDARY)
    ax.text(observed, 0.30, f"observed\n{observed:.2f}\np = {structure['p_value']}",
            ha="center", va="bottom", fontsize=8.2, color=viz.PRIMARY,
            fontweight="bold")

    pad = span * 0.22
    ax.set_xlim(nulls.min() - pad, observed + pad)
    ax.set_ylim(-0.62, 0.78)
    ax.set_yticks([])
    ax.set_xlabel("BIC gain per patient over a one-class model")
    ax.set_title("Structure gate: is any of this real?")
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)

    # -- 2. model selection ----------------------------------------------------
    ax = axes[0][1]
    curve = pd.DataFrame(certificate["model_selection"])
    selected = certificate["k"]
    ax.plot(curve["k"], curve["bic"], color=viz.PRIMARY, linewidth=2,
            marker="o", markersize=6, markeredgecolor=viz.SURFACE,
            markeredgewidth=1.5, zorder=3)
    best = curve.loc[curve["k"] == selected].iloc[0]
    ax.plot([selected], [best["bic"]], marker="o", markersize=12,
            color=viz.PRIMARY_DARK, zorder=4, markeredgecolor=viz.SURFACE,
            markeredgewidth=2)
    ax.annotate(f"selected k = {selected}", xy=(selected, best["bic"]),
                xytext=(6, 14), textcoords="offset points",
                fontsize=8.5, color=viz.PRIMARY_DARK, fontweight="bold")
    ax.set_xlabel("number of latent classes (k)")
    ax.set_ylabel("BIC (lower is better)")
    ax.set_title("Model selection by BIC, not by inspection")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    # -- 3. method comparison --------------------------------------------------
    ax = axes[1][0]
    methods = pd.DataFrame(comparison["methods"]).sort_values("adjusted_rand")
    colours = [viz.PRIMARY if row.family == "model" else viz.NEUTRAL
               for row in methods.itertuples()]
    bars = ax.barh(methods["method"], methods["adjusted_rand"], height=0.6,
                   color=colours, zorder=2)
    viz.bar_labels(ax, bars, methods["adjusted_rand"].tolist(), fmt="{:.3f}")
    ax.set_xlim(0, max(methods["adjusted_rand"]) * 1.22)
    ax.set_xlabel("adjusted Rand index against planted phenotypes")
    ax.set_title("The type-correct distance method lost")
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)

    # -- 4. stability ----------------------------------------------------------
    ax = axes[1][1]
    ax.barh([0], [stability["p95_ari"] - stability["p05_ari"]],
            left=[stability["p05_ari"]], height=0.34, color=viz.SEQ[1], zorder=2,
            label="5th to 95th percentile")
    ax.plot([stability["mean_ari"]], [0], marker="o", markersize=11,
            color=viz.PRIMARY, zorder=4, markeredgecolor=viz.SURFACE,
            markeredgewidth=2, linestyle="none",
            label=f"mean ({stability['mean_ari']:.3f})")
    ax.axvline(gates["stability"]["threshold"], color=viz.CRITICAL,
               linewidth=1.4, linestyle=(0, (4, 3)), zorder=3,
               label=f"pass threshold ({gates['stability']['threshold']})")
    # Zoomed to the region the data occupy; the full 0-1 range would compress
    # every bootstrap run into a sliver at the right edge.
    ax.set_xlim(min(stability["min_ari"], gates["stability"]["threshold"]) - 0.08, 1.0)
    ax.set_ylim(-0.45, 0.45)
    ax.set_yticks([])
    ax.set_xlabel(
        f"agreement with reference labels across {stability['n_bootstrap']} refits"
    )
    ax.set_title("Stability under resampling")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)

    fig.tight_layout(rect=(0, 0.03, 1, 0.955))
    viz.caption(
        fig,
        "Permuting each variable independently preserves every marginal and destroys "
        "all association; a model that still fits well on permuted data is describing "
        "the marginals, not the patients.",
        y=0.028,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def groups_figure(artifacts: Path, out: Path, top_n: int = 8) -> Path:
    """What actually separates each group, which is the deliverable a reader wants."""
    import matplotlib.pyplot as plt

    viz.apply_style()
    profiles = json.loads((artifacts / "profiles.json").read_text())
    certificate = json.loads((artifacts / "certificate.json").read_text())

    # Union of each group's strongest discriminators, so the matrix shows the
    # variables that do the work rather than all 27.
    ranked: dict[str, float] = {}
    for profile in profiles:
        for label, effect in profile["all_effects"].items():
            ranked[label] = max(ranked.get(label, 0.0), abs(effect))
    variables = [name for name, _ in
                 sorted(ranked.items(), key=lambda kv: -kv[1])[:top_n]]

    # Every cell carries the real effect, including small ones. Filling absent
    # entries with zero would paint "not in the top six" as "no difference".
    matrix = np.zeros((len(profiles), len(variables)))
    for i, profile in enumerate(profiles):
        for j, name in enumerate(variables):
            matrix[i, j] = profile["all_effects"][name]

    fig, ax = plt.subplots(figsize=(11, 4.6))
    limit = float(np.abs(matrix).max()) or 1.0
    image = ax.imshow(matrix, cmap=viz.diverging_cmap(), vmin=-limit, vmax=limit,
                      aspect="auto")

    ax.set_xticks(range(len(variables)))
    ax.set_xticklabels(variables, rotation=32, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(profiles)))
    ax.set_yticklabels(
        [f"Group {p['class_id']}  (n={p['n']}, {p['share']:.0%})" for p in profiles],
        fontsize=9,
    )
    ax.set_xticks(np.arange(-0.5, len(variables), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(profiles), 1), minor=True)
    ax.grid(which="minor", color=viz.SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)

    # Direct labels: the cell values are the finding, and relying on the colour
    # bar alone would put the whole result behind colour perception.
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix[i, j]
            ax.text(j, i, f"{value:+.2f}", ha="center", va="center", fontsize=7.6,
                    color=viz.SURFACE if abs(value) > 0.62 * limit else viz.INK,
                    fontweight="bold")

    bar = fig.colorbar(image, ax=ax, pad=0.015, shrink=0.86)
    bar.set_label("standardised difference from the rest of the cohort",
                  fontsize=8.5, color=viz.INK_SECONDARY)
    bar.outline.set_visible(False)

    ax.set_title(
        f"What separates each group  "
        f"(entropy R2 {[g for g in certificate['gates'] if g['name']=='usability'][0]['detail']['entropy_r2']:.3f})",
        fontsize=12, pad=12,
    )
    viz.caption(
        fig,
        "Each group is contrasted against the rest of the cohort, not the overall mean, "
        "and ranked by effect size rather than by p-value. Blue is higher than the rest "
        "of the cohort, red is lower.",
        y=-0.30,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def symptoms_figure(artifacts: Path, out: Path) -> Path:
    """Whether symptom combinations carry recoverable signal, and which ones.

    Recovery and the discrimination ratio are plotted in separate panels rather
    than on twin axes. They are different quantities in different units, and a
    dual axis would let the reader infer a relationship from whichever scaling
    happened to be chosen.
    """
    import matplotlib.pyplot as plt

    viz.apply_style()
    data = json.loads((artifacts / "symptom_combinations.json").read_text())
    sweep = data["syndrome_sweep"]
    strengths = [r["syndrome_strength"] for r in sweep]

    fig = plt.figure(figsize=(12, 7.4))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.42, wspace=0.24)
    fig.suptitle(
        "Do symptom combinations carry signal? Measured, not assumed",
        fontsize=13, fontweight="bold", color=viz.INK, y=0.98,
    )

    # -- 1. recovery as planted symptom structure strengthens -----------------
    ax = fig.add_subplot(grid[0, 0])
    ax.plot(strengths, [r["ari_all_variables"] for r in sweep], marker="o",
            markersize=6, linewidth=2, color=viz.SERIES[0],
            markeredgecolor=viz.SURFACE, markeredgewidth=1.5,
            label="all variables", zorder=3)
    ax.plot(strengths, [r["ari_symptoms_only"] for r in sweep], marker="s",
            markersize=6, linewidth=2, color=viz.SERIES[1],
            markeredgecolor=viz.SURFACE, markeredgewidth=1.5,
            label="symptoms only", zorder=3)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("planted syndrome strength")
    ax.set_ylabel("adjusted Rand index")
    ax.set_title("Symptom-only recovery rises with planted signal")
    ax.legend(loc="center right", fontsize=8.5)
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    # -- 2. the interaction the combinations analysis is meant to detect ------
    ax = fig.add_subplot(grid[0, 1])
    ratios = [r["mean_triad_discrimination"] for r in sweep]
    ax.plot(strengths, ratios, marker="o", markersize=6, linewidth=2,
            color=viz.PRIMARY, markeredgecolor=viz.SURFACE, markeredgewidth=1.5,
            zorder=3)
    ax.axhline(1.0, color=viz.INK_MUTED, linewidth=1.1, linestyle=(0, (4, 3)),
               zorder=2)
    ax.text(strengths[0], 1.04, "no discrimination", fontsize=8,
            color=viz.INK_SECONDARY, va="bottom")
    ax.set_xlabel("planted syndrome strength")
    ax.set_ylabel("triad prevalence, in-group vs elsewhere")
    ax.set_title("Planted triads become diagnostic")
    ax.grid(axis="y", zorder=0)
    ax.set_axisbelow(True)

    # -- 3. which combination marks each group --------------------------------
    ax = fig.add_subplot(grid[1, :])
    rows = []
    for group, entries in sorted(data["discriminating_by_group"].items(),
                                 key=lambda kv: int(kv[0])):
        if entries:
            rows.append((int(group), entries[0]))
    labels = [f"group {g}: {e['label']}" for g, e in rows]
    ratios = [e["ratio"] for _, e in rows]
    bars = ax.barh(labels, ratios, height=0.6, color=viz.PRIMARY, zorder=2)
    for bar, (_, entry) in zip(bars, rows):
        ax.text(bar.get_width() + max(ratios) * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{entry['ratio']}x   "
                f"({entry['prevalence_in_group']:.0%} vs "
                f"{entry['prevalence_elsewhere']:.0%})",
                va="center", fontsize=8.5, color=viz.INK_SECONDARY)
    ax.set_xlim(0, max(ratios) * 1.42)
    ax.invert_yaxis()
    ax.set_xlabel("how much more common inside the group than elsewhere")
    ax.set_title("The recovered combination for each group", pad=10)
    ax.tick_params(axis="y", labelsize=8.5)
    ax.grid(axis="x", zorder=0)
    ax.set_axisbelow(True)

    viz.caption(
        fig,
        "Group 3 recovers erythema nodosum with arthralgia and fever, the classic "
        "primary presentation known as desert rheumatism; group 1 recovers the "
        "pneumonia-mimicking triad that drives misdiagnosis.",
        y=0.035,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)

    if not (args.artifacts / "certificate.json").exists():
        raise SystemExit("run `python -m valley_fever.run` first")

    written = [
        evaluation_figure(args.artifacts, args.out / "valley_fever_evaluation.png"),
        groups_figure(args.artifacts, args.out / "valley_fever_groups.png"),
    ]
    if (args.artifacts / "symptom_combinations.json").exists():
        written.append(
            symptoms_figure(args.artifacts, args.out / "valley_fever_symptoms.png")
        )
    else:
        print("skipping symptom figure; run `python -m valley_fever.symptoms` first")
    for path in written:
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
