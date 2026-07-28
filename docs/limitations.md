# Limitations and extensions

## Limitations

- Both cohorts and corpora are synthetic. Every parameter is plausible rather
  than estimated, and no claim transfers to a real population without refitting.
- The Valley Fever generator draws variables independently given phenotype,
  which is exactly the latent class assumption and favours the winning method. A
  within-class severity effect is included to violate it deliberately; LCA still
  leads at every level tested but degrades from 0.77 to 0.49 as the violation
  grows, and the residual diagnostic detects it.
- Ordinal variables are modelled as unordered categorical in the mixture, which
  discards ordering the profile tables then recover by hand.
- Synthetic templated text is far more separable than real search metadata, so
  the screen's 1.000 per-axis accuracy and 0.8 percent abstention rate are both
  optimistic. The abstention machinery is exercised in tests with a widened band
  rather than relying on the shipped one to fire.
- The simulated adjudicators exercise the workflow; they are not a substitute
  for real annotation, and this abstention sample is far too small for kappa to
  be interpretable (it is reported with an explicit reliability flag).


## Extensions

- Replace the synthetic cohort with a real Valley Fever registry and refit. The
  certificate machinery is unchanged and would immediately report whether the
  phenotypes survive.
- Real SDOH rarely arrives structured; it arrives in clinical notes. An NLP
  extraction front end feeding the same schema is the natural next component,
  and the same permutation null would then test whether extracted variables add
  structure or noise.
- Extend the certificate to longitudinal stability: do patients stay in their
  class over time, and is class transition itself the outcome of interest?
- For collection, add an appeals path so any automated refusal can be escalated
  with its explanation attached, and measure adjudicator drift against a
  held-out gold set over time.

