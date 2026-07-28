# Stratification certificate

**Verdict: PASS**

This cohort of 900 patients separates into 5 classes that pass 4 of 4 pre-registered gates. The number of classes was chosen by BIC, not by inspection.

- Patients: 900
- Classes: 5
- Class sizes: {0: 237, 1: 224, 2: 162, 3: 145, 4: 132}

## Gates

| Gate | Result | Statistic | Threshold |
| --- | --- | --- | --- |
| structure | pass | 4.0449 | 0.05 |
| stability | pass | 0.9214 | 0.6 |
| usability | pass | 0.9467 | 0.7 |
| assumptions | pass | 2.7900 | 4.0 |

## What would have falsified this

- If the same model fitted on cohorts with every variable independently permuted had achieved a comparable BIC gain, the structure gate would have failed and no grouping would be reported.
- If bootstrap refits had disagreed with the reference labelling (mean adjusted Rand below 0.6), the stability gate would have failed.
- If any class had fallen below 5 percent of the cohort, or fewer than 70 percent of patients had been assigned at posterior 0.7 or above, the usability gate would have failed.
- If bivariate residuals had exceeded |z| = 4, the conditional independence assumption would have been rejected and the class count treated as inflated.

## Recovery against planted labels (synthetic cohort only)

- Adjusted Rand index: 0.7716
- Excluding boundary patients: 0.9042
