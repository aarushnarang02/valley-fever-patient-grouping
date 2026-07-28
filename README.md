# Valley Fever patient grouping

Groups patients with coccidioidomycosis into subgroups using their symptoms and
social determinants of health, and then tests whether those subgroups are real.

Written for Prof. Gondy Leroy's research programming exercise.

```bash
pip install -r requirements.txt

python demo_valley_fever.py     # the short version, one file, ~30 seconds
python -m valley_fever          # the full study: all gates, contamination, symptoms, figures
pytest -q                       # 29 tests
```

---

## 1. Design choices and assumptions

### The records are mixed type, and that decides everything else

A patient record here holds eleven binary symptoms; four ordinal social
determinants (housing stability, education, social support, access to care); two
nominal ones (employment, insurance); and skewed counts like diagnostic delay and
prior visits.

The reflex approach is to one-hot encode the categories, standardise everything,
and run k-means. That quietly asserts two things that are not true. It says the
step from unhoused to temporary housing is the same size as the step from stable
rental to owned. And it gives a six-level nominal variable roughly six times the
pull of a binary one, purely because one-hot encoding produced six columns.
k-means also needs a mean, and there is no meaningful average of
`{uninsured, medicaid, medicare}`.

### So this uses a latent class mixture, not clustering

Each variable contributes the likelihood its own type calls for: Bernoulli for
binary, categorical for nominal and ordinal, Gaussian for continuous, Poisson for
counts. Nothing is forced into a shared geometry, so none of the encoding
problems arise.

Three consequences matter for this application:

**Patients get probabilities, not hard labels.** Around 12% of any real cohort
sits genuinely between groups. A partition has to assign those people somewhere
and will be wrong about half the time. A mixture says 0.5/0.5, which is both
more accurate and more useful, because it flags them for review instead of
burying them.

**The number of groups comes from BIC**, not from looking at a plot and picking
the elbow.

**Missing values stay missing.** They are skipped in the likelihood rather than
imputed. This matters more than it sounds: missingness in this cohort depends on
access to care, and access to care is always observed, so missingness depends
only on observed data. That is the ignorability condition, which makes
likelihood-based EM valid without modelling the mechanism. Mean imputation, which
the k-means baseline needs, is *not* valid here, because it drags the least
connected patients toward the cohort centre and dissolves exactly the subgroup a
health equity study is trying to find.

### I did not start here

I started with Gower distance and k-medoids, which is the textbook type-correct
answer for mixed data, and expected it to beat the naive baseline. It lost, 0.265
against 0.518 on planted labels.

The reason is structural rather than a bug. Gower is a bounded, equally weighted
average, so no single variable can contribute more than 1/p of the distance. When
the group structure lives in a minority of variables, the rest dilute it. Squared
Euclidean distance has no ceiling and amplifies whatever separates groups, so on
a cohort with sparse signal the theoretically wrong method wins.

I then tried learning sparse variable weights to fix the dilution. That made
things worse at every sparsity setting, because the objective is degenerate for
binary variables: any partition that splits on one explains essentially all of
that variable's spread, so the optimiser chases single binary variables instead
of real structure.

Both attempts are written up in [`docs/valley_fever.md`](docs/valley_fever.md).
The lesson that shaped the final design is that the problem was never which
distance to use. It was using a distance at all, when the data have a generative
story worth modelling directly.

### Assumptions, stated plainly

Within a class, variables are assumed conditionally independent. This is the
assumption most likely to fail on real data, so there is a gate that tests it via
bivariate residuals. The synthetic parameters are clinically plausible rather
than estimated, and would need replacing with registry-derived values before
anyone claimed anything about a real population. And the cohort is assumed to
actually have Valley Fever, which is its own unsolved problem — see below.

---

## 2. How I would evaluate the quality and usefulness of the groupings

Clustering always returns an answer. Ask for five groups and you get five,
whether or not the cohort contains any, and a silhouette score cannot tell those
two situations apart. So quality is tested against a null, and usefulness is
tested separately.

### Quality: four gates, fixed in advance

| Gate | Question it answers | Result |
|---|---|---|
| Structure | Does this beat a cohort with identical marginals and no association? | pass — 4.04 vs −0.93 BIC per patient |
| Stability | Do bootstrap refits agree with the original labelling? | pass — adjusted Rand 0.921 |
| Usability | Are the groups big enough and confident enough to act on? | pass — 95% assigned at posterior ≥ 0.7 |
| Assumptions | Does conditional independence hold? | pass — largest residual \|z\| = 2.79 |

The structure gate is the one that earns its keep. It shuffles each variable
independently, which preserves every marginal exactly while destroying all
association between variables, then asks whether the model still fits well.

**This caught a real defect that BIC and every internal validity index scored as
a success.** Two count variables were being modelled as Gaussian, which let the
mixture put a narrow component on an individual integer and collect a large
likelihood reward for it. On permuted data containing no structure at all, those
two variables alone produced a BIC gain of 5.04 per patient; on the real cohort,
5.09. A variable that scores the same on real and destroyed data is contributing
pure artefact, and it was inflating the group count from five to seven, splitting
one real phenotype in half. Nothing else in the pipeline objected.

### Usefulness: a separate question

A grouping can be real, stable, and useless. So the groups are also checked
against an outcome and against whether anything about them can be changed.

The five groups span 73 days of median diagnostic delay, from 17 days in the
early-detected group to 90 in the occupationally exposed one. Each group carries
*modifiable* levers rather than just descriptors: insurance, access to care,
occupational dust exposure. And the two groups that a simple deprivation index
would score almost identically imply completely different responses — one
presents repeatedly and gets misdiagnosed as pneumonia, the other does not
present at all.

### The upstream risk: cohort definition

Identifying Valley Fever cases from structured data is unreliable, so rather than
noting that as a caveat I tested it. Injecting non-cases at increasing rates does
not destroy the grouping, and recovery on true cases barely moves. What it does
is **silently drop the selected number of groups from five to four at just 10%
contamination**. You lose a whole phenotype, and every gate still reports pass.

| contamination | structure gate | groups chosen | recovery on true cases |
|---|---|---|---|
| 0% | pass | **5** | 0.830 |
| 10% | pass | **4** | 0.833 |
| 20% | pass | **4** | 0.816 |
| 30% | pass | **4** | 0.800 |

That is a concrete argument for why extracting reliable case definitions from
clinical text sits upstream of any stratification work.

---

## 3. Results

![evaluation](figures/valley_fever_evaluation.png)

Five groups from 900 synthetic patients. Number of groups chosen by BIC, all four
gates passing, adjusted Rand 0.772 against the planted phenotypes.

![groups](figures/valley_fever_groups.png)

![symptoms](figures/valley_fever_symptoms.png)

The symptom analysis recovers combinations the model was never told about,
including the classic desert rheumatism triad (fever, joint pain, erythema
nodosum) at 7.9× enrichment in one group. It also ranks symptom combinations by
how long they take to diagnose, which is the direction that matters for early
recognition:

```
pleuritic chest pain + joint pain + erythema nodosum    median 67 days  (+18 vs cohort)
pleuritic chest pain + joint pain + weight loss         median 66 days  (+16)
muscle pain + joint pain + weight loss                  median 66 days  (+16)
```

Full numeric output is in [`artifacts/`](artifacts/), including the certificate,
group profiles, method comparison and contamination sweep.

---

## What is in here

| Path | What it does |
|---|---|
| `valley_fever/synth.py` | Generates the cohort. Five planted phenotypes, deliberate overlap, boundary patients, missingness that depends on access to care |
| `valley_fever/schema.py` | Declares every variable's type. The distinction between numeric and count is load-bearing |
| `valley_fever/mixture.py` | The latent class model and EM fitting |
| `valley_fever/evaluate.py` | The four gates and the certificate |
| `valley_fever/profile.py` | Turns fitted classes into readable group descriptions |
| `valley_fever/symptoms.py` | Symptom combinations and their relationship to diagnostic delay |
| `valley_fever/distance.py`, `cluster.py` | Gower and k-medoids, kept as the measured comparison |
| `core/provenance.py` | Run manifests, so any number traces back to a seed and a commit |

Longer write-up in [`docs/valley_fever.md`](docs/valley_fever.md); limitations
and possible extensions in [`docs/limitations.md`](docs/limitations.md).
