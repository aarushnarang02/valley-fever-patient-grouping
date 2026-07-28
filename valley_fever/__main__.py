"""Run the complete Valley Fever study: ``python -m valley_fever``.

Why this exists
---------------
The work was split across three entry points (`run`, `symptoms`, `figures`) and
two of the strongest results, the cohort contamination sweep and the symptom
combination analysis, were reachable only by knowing to ask for them. The
contamination sweep was additionally behind an opt-in flag. Anyone running the
obvious command would have seen a stratification and concluded that was the
whole study.

That is a packaging failure rather than a code failure, but it costs exactly as
much: a result nobody runs is a result nobody reads. This module makes the
obvious command produce the complete study, and leaves the individual entry
points intact for anyone who wants to re-run one stage.

Use ``--fast`` for a quick pass with fewer permutations and bootstraps. It is
the right choice for checking that the pipeline works and the wrong choice for
any number you intend to quote.

``--fast`` writes to ``artifacts-fast/`` rather than ``artifacts/``. It
originally shared the output directory, which meant a smoke test silently
replaced the reported results with 500-patient approximations, leaving files
that looked authoritative and were not. A mode that exists to be run casually
must not be able to overwrite the numbers you are going to quote.
"""

from __future__ import annotations

import argparse
import sys
import time


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m valley_fever", description=__doc__)
    parser.add_argument("--fast", action="store_true",
                        help="fewer permutations and bootstraps; for smoke "
                             "testing, not for quoting")
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args(argv)

    from . import figures, run, symptoms

    stages: list[tuple[str, list[str]]] = [
        (
            "stratification, certificate, utility, contamination",
            ["--contamination"] + (
                ["--permutations", "20", "--bootstrap", "12", "--n-patients", "500",
                 "--out", "artifacts-fast"]
                if args.fast else
                ["--permutations", "30", "--bootstrap", "30"]
            ),
        ),
        ("symptom combinations", []),
    ]

    started = time.time()
    print("=" * 70)
    print("VALLEY FEVER PATIENT STRATIFICATION" + ("  [fast mode]" if args.fast else ""))
    print("=" * 70)

    status = run.main(stages[0][1])
    if status != 0:
        return status

    print()
    symptom_args = ["--out", "artifacts-fast"] if args.fast else []
    status = symptoms.main(symptom_args)
    if status not in (0, None):
        return status

    if not args.skip_figures:
        print()
        # Figures read from the same directory the study just wrote to, so a
        # fast run cannot produce plots of one cohort labelled with another's
        # numbers.
        figures.main(["--artifacts", "artifacts-fast", "--out", "figures-fast"]
                     if args.fast else [])

    print()
    print(f"complete study finished in {time.time() - started:.0f}s")
    if args.fast:
        print("NOTE: --fast was used. Output went to artifacts-fast/ and "
              "figures-fast/;")
        print("      the reported numbers in artifacts/ are untouched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
