# Reproducible clinical meta-analysis toolkit

An open-source toolkit for checking extracted study data and running
reproducible clinical meta-analyses: extraction-data verification,
random-effects pooling for single-arm proportions and two-arm contrasts,
subgroup analyses, outlier and influence diagnostics, and RevMan-style
forest plots.

The emphasis is on verification. Every pooled number in a finished review
should be recomputable from the extraction file by an independent script,
and every sensitivity analysis should be declared rather than discovered.
The tools here were built to make that the default way of working.

## What it does

- **Extraction-data checks** (`python/verify_extraction.py`): internal
  consistency checks on an extraction CSV (events within totals, no
  duplicate studies, no missing labels), plus recomputation of pooled
  results against reference values, reported pool by pool as MATCH or
  MISMATCH.
- **Pooling of single-arm proportions** (`python/subgroup_analysis.py`,
  `R/meta_analysis_proportions.R`): a binomial-normal generalised linear
  mixed model (GLMM) on the logit scale, fitted by maximum likelihood. The
  counts are modelled directly, so no continuity correction is needed and
  zero-event studies are handled naturally.
- **Pooling of two-arm contrasts** (`R/meta_analysis_contrasts.R`,
  `python/subgroup_analysis.py`): risk ratios, risk differences, odds
  ratios and mean differences pooled with REML random effects and modified
  Knapp-Hartung intervals, which avoid the anti-conservative Wald intervals
  that REML alone produces when the number of studies is small.
- **Subgroup analyses**: per-level GLMM pools with a likelihood ratio test
  for subgroup differences, and Cochran's Q-between for contrast data.
- **Outlier and influence diagnostics** (`python/outlier_diagnostics.py`):
  externally studentized residuals with a Bonferroni threshold, a
  Cook's-distance analogue and leave-one-out refits, a Baujat-style
  decomposition of heterogeneity, and a refit excluding studies that meet
  at least two of the three criteria.
- **RevMan-style forest plots** (`python/forest_plot_revman.py`): figures
  in the Cochrane RevMan layout, with square markers whose area is
  proportional to study weight, Wilson score intervals for proportions,
  and standard heterogeneity and test-for-overall-effect footer lines.

## Methods implemented

- Logit GLMM (binomial-normal, ML, 200-point Gauss-Hermite quadrature) for
  single-arm proportions.
- REML random-effects pooling with modified Knapp-Hartung inference
  (variance scaling factor truncated at 1, t distribution on k-1 df).
- Wilson score intervals for study-level proportions.
- Likelihood ratio tests and Q-between tests for subgroup differences.
- Studentized residuals, Cook's distance, leave-one-out influence and
  Baujat-style Q contributions for outlier diagnostics.
- Prediction intervals where the number of studies supports them.

## Repository layout

```
python/
  forest_plot_revman.py   RevMan-style forest plot renderer and helpers
  subgroup_analysis.py    GLMM and REML estimators, subgroup tests, CSV driver
  outlier_diagnostics.py  Outlier and influence diagnostics for proportion pools
  verify_extraction.py    Extraction-data checks and recomputation vs reference
R/
  meta_analysis_proportions.R  GLMM and REML pooling of proportions (metafor)
  meta_analysis_contrasts.R    REML pooling of contrasts, modified Knapp-Hartung
examples/
  example_proportions.csv Synthetic single-arm dataset (invented data)
  example_contrasts.csv   Synthetic two-arm dataset (invented data)
  run_example.py          End-to-end demonstration on the synthetic data
```

## Quick start

Requirements:

- Python 3 with numpy, scipy, matplotlib and pandas (statsmodels is not
  required by the current modules; the estimators are implemented directly
  with numpy and scipy).
- R with the metafor package, for the R scripts.

Run the example, which pools the synthetic datasets, runs the subgroup
test and the outlier diagnostics, and draws a forest plot:

```
cd examples
python run_example.py
```

The forest plot is written to `examples/output/example_forest.png` (with a
PDF twin). The R scripts each contain a demonstration function that runs on
synthetic data when the script is executed directly:

```
Rscript R/meta_analysis_proportions.R
Rscript R/meta_analysis_contrasts.R
```

Typical command-line use on your own data:

```
# subgroup analysis of single-arm proportions (columns: study, events, total, group)
python python/subgroup_analysis.py extraction.csv subgroup_results.csv

# outlier diagnostics for one pool (columns: study, events, total)
python python/outlier_diagnostics.py pool.csv pool_out

# verify an extraction file, optionally against reference pooled values
python python/verify_extraction.py extraction.csv --reference reference.csv
```

## Origin

The code in this repository was generalised from the analysis workflows of
several completed clinical systematic reviews and meta-analyses. Project
specifics (study data, file paths, review questions) were removed; the
estimators, diagnostics and plotting code are the ones used in those
analyses, cleaned up and documented for reuse. The example datasets are
synthetic and are included only so that every tool can be run immediately.

## License

MIT License. See `LICENSE`. Copyright (c) 2026 Mohamad Mehdi Johari Moghadam.
