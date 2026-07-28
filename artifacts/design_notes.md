# Design notes carried in code

## Why counts are not numeric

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

## Why skewed numerics are transformed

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
