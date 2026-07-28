# Valley Fever patient grouping — full detail

Short version: [`README.md`](../README.md).

## Project 2: Valley Fever patient grouping

A synthetic cohort of 900 patients with 27 mixed type variables covering
symptoms, clinical status, care pathway, and the five social determinants named
in the brief. Five phenotypes are planted with deliberate overlap, 12 percent of
patients are blends of two phenotypes, and missingness rises as access to care
falls. Synthetic data is not a convenience: on real data there is no answer key,
so a method can look excellent while recovering nothing.

### The expected answer was wrong

| Method | Adjusted Rand vs planted phenotypes |
| --- | --- |
| Latent class mixture (EM) | **0.773** |
| One-hot + standardise + k-means | 0.630 |
| Gower + average linkage | 0.265 |
| Gower + PAM (equal weights) | 0.264 |

Gower with partitioning around medoids is the textbook type-correct choice for
mixed clinical data, and it lost badly to the naive pipeline it was supposed to
beat. Three diagnoses were tried and measured before the real cause emerged:

1. **Cardinality weighting.** Giving Gower the same implicit weighting that
   one-hot encoding confers did not help; k-means still won on every phenotype.
2. **Range normalisation on skewed variables.** Log transforms helped by 0.012,
   winsorising hurt.
3. **Learned sparse variable weighting**, adapted from Witten and Tibshirani.
   Made it worse: the separation objective is degenerate for low cardinality
   variables, because any partition that splits on a binary variable explains
   essentially all of that variable's dispersion.

The cause is structural. Gower is a bounded equally weighted average, so no
variable can contribute more than `1/p` of the distance. Squared Euclidean
distance has no ceiling and amplifies whichever variables separate groups. When
only a minority of variables carry structure, averaging dilutes it and no
per-variable rescaling fixes that.

The resolution was to model how the data arose instead. A latent class mixture
gives each variable the likelihood its type deserves, handles missingness
through the likelihood rather than by imputation, selects k by BIC, and returns
soft membership. Every failed attempt remains in `distance.py`, `cluster.py` and
`weighting.py`, because the negative results are the argument.

**A caveat on the headline.** A sensitivity analysis (`evaluate.sensitivity_analysis`)
shows the shipped Gower configuration was the *worst* of four defensible ones:

| Gower configuration | Adjusted Rand |
| --- | --- |
| equal weights, symmetric (headline) | 0.264 |
| equal weights, asymmetric binary | 0.293 |
| domain balanced, asymmetric binary | 0.354 |
| domain balanced, symmetric | **0.376** |

The conclusion survives, since the best Gower configuration still loses clearly
to k-means at 0.630 and to the mixture at 0.773, but the margin was overstated
and is now reported as measured.

### The certificate

```
VERDICT: PASS    classes selected by BIC: 5
  structure    pass   observed BIC gain 3.964 vs null mean -0.896   248.8 SD above null
  stability    pass   mean adjusted Rand 0.912 across 30 bootstrap refits
  usability    pass   94.7% of patients assigned at posterior >= 0.7
  assumptions  pass   worst bivariate residual |z| = 3.09 (threshold 4.0)

  recovery: ARI 0.773 overall, 0.898 excluding boundary patients
  posterior confidence: 0.963 on clean patients vs 0.861 on blended ones
```

The **structure gate** is the one that matters. It refits on cohorts where every
variable has been independently permuted, preserving each marginal exactly and
destroying all association. Any fit surviving that is describing the marginals
rather than the patients. `figures/valley_fever_evaluation.png` plots all 30
null values against the observed one.

### What the null model caught

It found a real defect that every conventional validity index scored as success.

Before the fix, BIC selected **seven** classes rather than five, splitting one
planted phenotype cleanly in half, and the permutation null was gaining 2.95 BIC
per patient on data containing no structure at all. Isolating it by variable
subset:

| variable set | gain on permuted data | gain on real data |
| --- | --- | --- |
| the two count variables only | 5.039 | 5.087 |
| all other numeric variables | 0.014 | 0.224 |

`prior_visits_before_dx` and `prior_antibiotic_courses` scored **identically on
real and on destroyed data**. Both take fewer than ten distinct values and were
modelled with a Gaussian density, so the mixture parked narrow components on
individual integers and collected a large likelihood reward for describing
nothing. BIC paid for it happily.

The fix was a `COUNT` type with a Poisson likelihood, which has no variance
parameter to collapse. The null gain went to −0.021 and BIC then selected the
correct five classes. The lesson is that "numeric" was too coarse a type: age
with 791 distinct values and antibiotic courses with 7 are both numbers and need
different densities.

Silhouette, BIC and stability all looked healthy throughout. Only the negative
control disagreed.

### Evaluating quality

Four checks, in decreasing order of how much they are trusted:

1. **Against a null model.** The only test that can return "there are no groups
   here".
2. **Stability under resampling.** Bootstrap models score the *original*
   patients, so agreement measures whether the structure moved rather than
   whether two runs labelled it differently.
3. **Usability.** Classes large enough to act on, posteriors confident enough to
   assign.
4. **Clinical face validity.** Per-group profile cards contrasted against the
   rest of the cohort, ranked by effect size rather than p-value, each with a
   real exemplar patient rather than a fictional centroid.

### Evaluating usefulness

Quality and usefulness are different questions, and a grouping can pass every
gate above and still be worthless to a programme. `profile.utility_report` scores
four further conditions:

| Group | n | median delay | vs cohort | actionable share | top levers |
| --- | --- | --- | --- | --- | --- |
| 0 | 235 | 20d | −29d | 0.39 | insurance, access to care |
| 1 | 214 | **102d** | **+53d** | **0.41** | occupational dust exposure, insurance |
| 2 | 159 | 65d | +15d | 0.29 | insurance, social support |
| 3 | 147 | 36d | −13d | 0.18 | insurance, access to care |
| 4 | 145 | 66d | +17d | 0.26 | access to care, insurance |

- **Outcome-differentiating.** Median diagnostic delay ranges from 20 to 102 days
  against a cohort median of 49. An 82 day spread means stratifying buys
  something real; if every group waited the same time, one cohort-wide
  intervention would do just as well.
- **Actionable.** What share of a group's distinctiveness comes from variables a
  health system can change (access to care, transport, insurance, housing,
  social support, occupational exposure) rather than ones it cannot (age, immune
  status)? A group defined entirely by age and comorbidity is valid and offers
  nothing to do.
- **Sized.** Every group holds at least 16 percent of the cohort.
- **Reachable.** Not computable, and named explicitly so it is not skipped.

The useful result is that the two are aligned: **group 1 has both the worst
outcome and the highest actionable share**, and its dominant lever is
occupational dust exposure. That is a concrete programme: employer-side case
finding and exposure control for outdoor workers, aimed at the 24 percent of the
cohort currently waiting three months for a diagnosis. Group 4 waits almost as
long but its lever is access to care, so the same intervention would miss it.
Those two groups sit close together on any single deprivation index, which is
the strongest argument for stratifying at all.

An earlier version of this table reported groups 1 and 3 as 0.00 actionable. The
score was being computed over each group's six *displayed* variables rather than
all 27, so it measured a display cutoff rather than the cohort. The same defect
had blanked cells in the summary matrix. Both now read every variable.

### Symptom combinations

The stratification above is driven by social determinants and the care pathway.
Symptoms contribute almost nothing to it: clustering on the eleven symptom
variables alone recovers the planted phenotypes at an adjusted Rand index of
about 0.03.

That is a property of the cohort that was generated, not a fact about
coccidioidomycosis, and it quietly assumes away the question an early-recognition
programme most wants answered. `valley_fever/symptoms.py` removes the assumption
and measures instead.

Symptoms are given phenotype-specific syndromes that co-occur beyond their
marginal rates, drawn from the recognised presentations of the disease. This
matters mechanically: under conditional independence a triad carries no more
information than its three members separately, so "combination" is meaningless
until the co-occurrence exists.

| planted syndrome strength | ARI, symptoms only | ARI, all variables | triad in-group vs elsewhere |
| --- | --- | --- | --- |
| 0.0 (shipped default) | 0.064 | 0.830 | 1.64x |
| 0.4 | 0.107 | 0.854 | 3.33x |
| 0.8 | 0.147 | 0.887 | 4.11x |

Symptom-only recovery tracks the planted signal, so the headline result is a
consequence of a stated generator setting rather than a limitation of the method.

The analysis then recovers the planted presentations without being told them:

| group | recovered combination | in group | elsewhere | ratio |
| --- | --- | --- | --- | --- |
| 3 | fever + joint pain + erythema nodosum | 26% | 3% | **7.9x** |
| 4 | night sweats + headache + weight loss | 35% | 6% | 6.3x |
| 1 | cough + fever + pleuritic chest pain | 40% | 17% | 2.3x |

Group 3 is the classic primary presentation known as desert rheumatism. Group 1
is the pneumonia-mimicking triad that drives misdiagnosis in the first place.
`combinations_by_delay` then ranks combinations by median diagnostic delay, which
is the actionable form: a presentation that is common and diagnosed quickly needs
no intervention, one that is common and diagnosed slowly is where an
early-recognition effort pays.

Two measurement bugs were found and fixed here, both of which produced numbers
that pointed the wrong way. Co-occurrence was computed with missing values
treated as absent while the marginals it was compared against excluded them,
which pushed a genuine interaction below 1.0. And the statistic was originally a
within-group co-occurrence lift, which saturates by construction: as a syndrome
becomes universal within its phenotype every marginal approaches 1 and the ratio
necessarily approaches 1 too, so it *fell* as the planted signal rose. Whether
combinations carry information is a between-group question.

### The assumption underneath everything: that these are cases

Every result here assumes all 900 patients actually have Valley Fever. That is
the weakest link in the project, and it is weak for a documented reason:
identifying coccidioidomycosis from structured records is an open problem, and
administrative code based case definitions are known to be unreliable for this
disease specifically. A cohort assembled by billing code will contain people who
never had it, most of them the community-acquired pneumonia patients the disease
is mistaken for.

That is not a nuisance. The contaminating patients come from precisely the
population that resembles the group we care about, so they do not scatter
harmlessly across the space; they land on the phenotype with the
pneumonia-mimicking presentation. `evaluate.contamination_sensitivity` injects
non-cases at increasing rates and reports what survives.

| contamination | structure gate | k by BIC | ARI on true cases |
| --- | --- | --- | --- |
| 0% | pass | **5** | 0.830 |
| 10% | pass | **4** | 0.833 |
| 20% | pass | 4 | 0.816 |
| 30% | pass | 4 | 0.800 |

The result splits cleanly, and the split is the finding. The phenotypes
themselves are robust: recovery on the true cases barely moves across the whole
range, and the structure gate holds at every level, so a contaminated cohort does
not manufacture fake structure. But **the reported number of groups is not
robust**. Ten percent contamination is enough to move the answer from five
phenotypes to four, and it stays there.

The practical consequence is that "we found five patient subgroups" is a more
fragile claim than "these subgroups are real", and only the second survives
uncertainty about who belongs in the cohort. Any deployment should therefore
report the class count as a range conditioned on case-definition accuracy, and
should treat improving the case definition as the highest-value upstream work
rather than as someone else's problem.

---



## Two methods I tried and rejected

Both were implemented, measured, and removed. The code is gone because unused
modules are a liability in a repository meant to be read; the results are here
because they are why the shipped method is what it is.

**Gower distance with k-medoids.** The type-correct distance-based answer, and
my first choice. Measured against planted labels it scored 0.264 where naive
one-hot k-means scored 0.630. The cause is structural rather than a bug: Gower
is a bounded, equally weighted average, so no single variable can contribute
more than 1/p of the distance. When the group structure lives in a minority of
variables, the majority dilutes it. Squared Euclidean distance has no such
ceiling and amplifies whatever separates groups, so on a cohort with sparse
signal the theoretically wrong method wins.

**Sparse variable weighting.** Having diagnosed dilution, the obvious repair is
to learn which variables matter, following Witten and Tibshirani's sparse
clustering framework adapted to a precomputed dissimilarity. It made things
worse at every sparsity budget. The separation objective is degenerate for low
cardinality variables: any partition that splits on a binary variable explains
essentially all of that variable's dispersion, so the optimiser is rewarded for
finding partitions aligned with single binary variables rather than with real
structure. Weight concentrated on `ed_as_usual_source` and `access_to_care` and
recovery fell to 0.199.

The lesson that carried into the shipped design is that the problem was never
the distance function. It was summarising a patient by a distance at all, when
the data have a generative story worth modelling directly.
