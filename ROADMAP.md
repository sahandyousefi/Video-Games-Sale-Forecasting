# Roadmap

This file tracks the conversion of the original exploratory notebook into a
reproducible forecasting project. The task is defined as pre-release
forecasting: predict the lifetime global unit sales of a title from attributes
that are known at or before its release date, and validate the predictions on
release years that the model has not seen.

## Target layout

```
.
|-- .github/workflows/ci.yml   lint, type checks and tests on every push
|-- configs/                   YAML configuration (data, split, features, models, series, tuning, recency, model_set, challenger, combination, stability, monotone, censoring, ablation, intervals, slate, decisions, events, simulation, explain, drift, tracking)
|   `-- tuned/                 tuned parameters written by `vgsales tune`, one file per model
|-- constraints/service.txt    pinned library versions of the service image
|-- data/README.md             source, license, schema, acquisition
|-- docs/                      methodology, model card and model validation summary
|-- notebooks/                 exploration and walkthrough notebooks
|-- reports/figures/           generated figures
|-- reports/examples/          example reports generated from synthetic data
|-- src/vgsales/
|   |-- config.py              typed configuration loader
|   |-- dataset.py             raw extract to features, target and holdout split; monthly series
|   |-- provenance.py          SHA-256 fingerprints of the raw extract and the configuration, library versions and their pins
|   |-- cli/                   command-line interface, one module per group of commands (train, evaluate, challenge, seeds, monotone, censoring, ablation, bundle, serve, reconcile, series, intervals, slate, decisions, events, simulate, explain, drift, recency, tune, index, environment)
|   |-- tracking.py            optional MLflow tracking of runs and model registration
|   |-- data/                  schema, loading, cleaning, title and franchise keys, splits, profiling, platform taxonomies, aggregate series, synthetic data
|   |-- features/              leakage-safe encoders, pre-release features, embedding inputs, sequence windows
|   |-- models/                target transform, recency weights, baselines, censored regression, gradient boosting with squared error and with the accelerated failure time loss, forecast combination, quantile regression on interval levels and on a grid, conformal, Mondrian, weighted and normalized conformal intervals, conformal intervals over overlapping groups, adaptive conformal levels, conformal predictive distributions, the generalized Pareto tail of their scores, Gaussian and Student-t predictive distributions and their recalibration, Gaussian mixture distributions, quantile averages of predictive distributions, slate totals with a shared year effect, registries, series baselines
|   |   `-- neural/            PyTorch data loading, networks, multi-quantile network, mixture density network and training
|   |-- tuning/                search spaces, Optuna search with time-series CV, tuned-parameter files
|   |-- evaluation/            point and interval metrics, CRPS and PIT calibration checks, cross-validation runners, retransformation comparison, half-life selection, coverage diagnostics, Kupiec and Christoffersen backtests of interval misses, bounds on the miss rate under right-censoring, rolling-origin evaluation, holdout bootstrap of model differences, model confidence sets, seed stability, feature group ablation, monotonicity of fitted models and constrained fits, stacked combination weights by fold, year-by-year adaptive conformal coverage, slate forecasts by fold, Monte Carlo coverage of the conformal methods, newsvendor costs of quantity rules, Murphy diagrams and forecast dominance of quantile forecasts, event forecasts with their Brier score decomposition and reliability diagrams, outcomes of served forecasts, treatments of incomplete sales on artificially censored training years, comparison of tail models by fold, comparison of the links of the scale model by fold, the index of the reports
|   |   `-- reports/           JSON and markdown reports, one module per analysis, with shared metadata lines and table helpers
|   |-- explain/               SHAP importance, dependence plots, local explanations, permutation importance
|   |-- monitoring/            drift statistics, classifier two-sample test of the joint input distribution, reports
|   `-- serving/               model bundle with adaptive level updates, its SHA-256 manifest checked before loading, forecast log and FastAPI application
|-- tests/                     unit and integration tests on synthetic data
|-- Dockerfile
|-- LICENSE
|-- Makefile
`-- pyproject.toml
```

## Known issues

Findings from the audit of `ml-models-and-cross-validation.ipynb` (now
`notebooks/00_original_exploration.ipynb`) and `README.md`. Each is addressed
by one or more items below.

1. Integer cast destroys features and target. `encoded_df.astype(int)`
   truncates the frequency encodings of `console`, `publisher` and `developer`
   to zero (standard deviation 0.0 in the notebook output), truncates
   `total_sales` to whole millions (mean falls from 0.116 to 0.049) and
   truncates `critic_score`. All reported metrics refer to an integer target
   and constant categorical features.
2. Target leakage through regional sales. `na_sales`, `jp_sales`, `pal_sales`
   and `other_sales` are used as features, while `total_sales` is their sum up
   to rounding. The model reconstructs the target from its components, and
   none of these columns exists before release.
3. Missing target treated as zero. 45,094 of 64,016 rows (70.4%) have no
   recorded `total_sales`. Filling them with 0 turns "not tracked" into "zero
   sales" and dominates the target distribution.
4. Target statistics computed on all rows. `publisher_avg_sales` and
   `developer_avg_sales` are group means of the target over the full dataset,
   test rows included. After issue 1 they collapse to a single constant.
5. Encoders fitted before the split. Frequency encoding and the per-console
   critic score normalisation use the full dataset.
6. Index misalignment during cleaning. `critic_score` imputation and date
   parsing read from the uncleaned frame `df` rather than `df_cleaned`. The
   `last_update` fill is overwritten by re-parsing `df['last_update']`,
   leaving 44,376 missing values that are later cast to integers.
7. Splits ignore time and title identity. The 80/20 split and all
   cross-validation schemes shuffle rows, so later releases inform
   predictions for earlier ones, and a title released on several platforms
   appears on both sides of the split.
8. Cross-validation is misread. The unshuffled `KFold` fold with RMSE 0.965
   reflects rows ordered by sales (the first fold holds the best sellers). The
   gain under `StratifiedKFold` comes from shuffling, and stratifying a
   continuous target only runs because of the integer cast (scikit-learn warns
   that a class has one member).
9. Model selection on the test set. The "tuned" XGBoost configuration was
   chosen by comparing test-set scores.
10. The serialized model is unfitted. `joblib.dump` saves the estimator that
    was passed to `cross_val_score`, which fits clones, so
    `sales_forecasting_xgb.pkl` holds an unfitted model. The file is also not
    in the repository.
11. Metrics on the raw scale only. For a heavy-tailed target, RMSE on raw
    units is dominated by a few titles. There are no log-scale metrics and no
    uncertainty estimates.
12. Documentation errors. The README mentions `nameOrig` and `nameDest`,
    which are not columns of this dataset, lists label encoding, which is not
    used, lists a `.pkl` file that is absent, and gives a clone URL that does
    not match the repository name.
13. No reproducibility infrastructure: no dependency specification, tests,
    configuration, data documentation or license, and hard-coded Kaggle
    paths.

## Phase 1: Foundation


## Phase 2: Data pipeline and time-aware validation


## Phase 3: Evaluation framework and baselines


## Phase 4: Gradient boosting


## Phase 5: Deep learning (PyTorch)


## Phase 6: Hyperparameter optimisation


## Phase 7: Prediction intervals


## Phase 8: Explainability


## Phase 9: Experiment tracking


## Phase 10: Serving


## Phase 11: Drift monitoring


## Phase 12: Documentation


## Phase 13: Retransformation, non-stationarity and model risk

The methodology lists open issues that this phase addresses: forecasts in
units estimate a geometric rather than an arithmetic mean, older release
years weigh as much as recent ones, interval coverage is only guaranteed
marginally and under exchangeability, and the comparison of a challenger
with the served model rests on one holdout without an uncertainty estimate.


## Phase 14: Probabilistic forecasts and reproducibility controls

The intervals are scored at one nominal level only, the served bundle offers
split conformal intervals whatever method scores best on the folds, the
width of the conformal band does not depend on the release, and reports
carry no fingerprint of the data they were computed from. This phase scores
full predictive distributions, adds release-specific interval widths, and
adds controls on the stability and provenance of the results.


## Phase 15: Franchise history, forecast combination and distributional forecasts

The features describe a release by its platform, genre, studio and calendar
position, but not by the history of the franchise it belongs to, although
the sales of earlier entries are known before a sequel is released. Model
comparison selects a single model, while combined forecasts are often more
accurate than the best of their components. The interval methods define
three quantiles of a release, so the CRPS and the PIT are only approximated,
and no interval method corrects its level after a shift in coverage between
release years. This phase adds franchise features, forecast combination,
full predictive distributions and an adaptive conformal method.


## Phase 16: Model risk controls and slate forecasts

The README still describes the methods as of phase 12. Reports record the
extract and the configuration they were computed from, but not the library
versions, which also change results. Interval coverage is reported by
release year, genre and console generation, but not across the range of the
forecast itself, where a scale that depends on the size of the release shows
first. Forecasts are made one release at a time, while budgets are set for a
slate of releases whose errors share the market conditions of their release
year, so the uncertainty of a total is not the sum of independent
uncertainties. The served bundle keeps its nominal level, although the
adaptive conformal rule of phase 15 shows how to correct it as the sales of
each new year become known. This phase addresses these gaps.


## Phase 17: Heavy tails, decision costs and distributional deep learning

The Gaussian predictive distribution of phase 15 assumes light tails on the
log scale, which its tail ratio and the continuous PIT only check, while
unit sales keep a heavy right tail after the log transform. The predictive
distributions are scored by proper scores but not by the cost of the
decisions they inform: a production volume or a marketing budget is set at
a quantile whose level depends on the relative cost of over- and
under-supply, not at the median. The entity-embedding network of phase 5
gives a point forecast only. The conformal methods are tested on fixed
examples, but their finite-sample coverage is not checked by simulation
against the guarantee. This phase addresses these gaps.


## Phase 18: Recalibration, backtesting and forecast dominance

The PIT diagnostics of phases 14 to 17 detect miscalibration of the
predictive distributions but do not correct it, and both parametric
distributions are symmetric on the log scale, so a skewed residual
distribution is misrepresented whatever the weight of its tails. The
network of phase 17 gives quantiles on a grid but no density. Coverage is
tested by group with Wilson intervals and chi-square tests, but not by the
likelihood ratio tests with which interval forecasts are backtested in
market risk, which also test whether misses cluster in time. The decision
evaluation ranks the quantity rules at three cost ratios; whether one rule
is preferable under every consistent scoring function at a level is not
examined. This phase addresses these gaps.


## Phase 19: Conformal predictive distributions, combination and event forecasts

The predictive distributions of phases 15 to 18 carry no finite-sample
guarantee: the Gaussian and Student-t distributions are calibrated only when
their family is right, recalibration corrects their shape on the calibration
years without a guarantee, and the networks are not calibrated on later
years. The conformal methods guarantee the coverage of one central interval,
not the calibration of a full distribution. Several predictive distributions
are scored on the folds, but a forecast uses one of them, although averages
of predictive distributions are often better than their best component. The
CRPS weights all levels equally, while planning questions concern the upper
tail, such as whether a release will sell more than one million units, which
is a probability forecast with proper scores of its own. The documentation
describes the methods but does not set out the validation of the model in
the terms that model risk guidance uses for models that inform decisions.
This phase addresses these gaps.


## Phase 20: Model confidence sets, outcome tracking and extreme tails

`docs/model_validation.md` lists open findings, and this phase addresses
those that the package can resolve. Models are compared with the best one by
signed-rank tests over five folds, whose smallest p-value is 0.0625, so the
tests cannot separate the models, although the folds hold hundreds of
releases. The holdout coverage of recent releases treats their recorded sales
as final, although they are a lower bound of the lifetime sales (finding F4);
a lower bound settles some of the misses and leaves the others open. The
service keeps no record of its forecasts, so they cannot be compared with
outcomes later (finding F7). Probabilities of very large volumes rest on an
assumed exponential tail. Library versions are recorded but not pinned
(finding F9).


## Phase 21: Censored sales, conditional coverage and maintainability

The recorded sales of releases close to the snapshot are lower bounds of their
lifetime sales. Phase 20 bounds the miss rate of their intervals, but the models
are still fitted as if these sales were final (finding F4 of
`docs/model_validation.md`). Mondrian intervals guarantee coverage within
disjoint categories only, while the questions asked of the model concern groups
that overlap, such as a genre and a range of the forecast. Bundles are pickled
and execute code on loading, which nothing checks (finding F8). The report
writer and the command line have grown to several thousand lines in one module
each, which makes a change hard to review. This phase addresses these gaps.


## Phase 22: Joint drift, served group intervals and type coverage

The drift report tests each input on its own, so a change in the joint
distribution of the inputs, such as a genre that moves to a new console
generation while both margins stay stable, is not flagged. Intervals over
overlapping groups are evaluated on the folds but not served, so the bundle
guarantees coverage within the categories of one partition at most (item 26
of section 13 of `docs/methodology.md`). The width of a normalized interval
follows a fitted scale model that no explanation covers. Static type checks
cover the `models` and `evaluation` subpackages only, and the methods of phase
21 have neither a walkthrough notebook nor an example report. This phase
addresses these gaps.

- [ ] 22.2b Report the classifier test in `vgsales drift` with its settings in the `drift` configuration section, and flag the batch when the test rejects.
- [ ] 22.3a Let the bundle carry intervals over overlapping groups: the calibration scores and group indicators, thresholds recomputed at an updated working level, and the groups of each forecast with whether they have their own coefficient.
- [ ] 22.3b Add `group_conformal` to `intervals.bundle_method` and `vgsales bundle --interval-method`, and return the groups of a forecast in the service responses.
- [ ] 22.4 Explain the width of normalized intervals: permutation importance of the inputs in the scale model on the calibration years, reported by `vgsales explain` next to the importance of the point model.
- [ ] 22.5 Add `notebooks/08_censoring_and_groups.ipynb`, a walkthrough of the censored models, the comparison of the treatments of incomplete sales and the intervals over overlapping groups on synthetic data.
- [ ] 22.6 Add example reports of `vgsales censoring` and of the drift classifier test, generated from synthetic data, to `reports/examples/`.
- [ ] 22.7 Document the new methods in `docs/methodology.md`, `docs/model_card.md`, `docs/model_validation.md` and `README.md`.

## Completed

- [x] 2026-11-19: 1.1 Add `pyproject.toml` (src layout, Python 3.10+, core dependencies, optional extras for heavy libraries), `LICENSE`, `.gitignore`, package skeleton and a smoke test.
- [x] 2026-11-19: 1.2 Add typed configuration: `configs/default.yaml` and a validated dataclass loader in `src/vgsales/config.py`.
- [x] 2026-11-19: 1.3 Add the raw data schema (column groups, dtypes, leakage list) in `src/vgsales/data/schema.py`.
- [x] 2026-11-19: 1.4 Add a seeded synthetic generator that reproduces the VGChartz 2024 schema and missingness pattern for tests.
- [x] 2026-11-19: 1.5 Add a `Makefile` (install, lint, format, test) and a GitHub Actions workflow running ruff and pytest on Python 3.10 and 3.12.
- [x] 2026-11-19: 1.6 Add `data/README.md` (source, license, schema, acquisition, coverage limits) and the `reports/figures/` directory.
- [x] 2026-11-20: 2.1 Implement the CSV loader with schema validation and dtype coercion.
- [x] 2026-11-20: 2.2 Implement cleaning: keep rows with an observed target only (no zero imputation), parse dates, drop exact duplicates, normalise categorical strings.
- [x] 2026-11-20: 2.3 Add release-year filtering and a right-censoring flag for titles released close to the data snapshot.
- [x] 2026-11-20: 2.4 Implement a release-year holdout split and an expanding-window cross-validator over release years.
- [x] 2026-11-20: 2.5 Group titles across platforms so that a title never appears on both sides of a split.
- [x] 2026-11-20: 2.6 Implement a leakage-safe frequency encoder fitted on training folds only.
- [x] 2026-11-21: 2.7 Implement a temporal target encoder for publisher and developer that uses only strictly earlier release years, with smoothing.
- [x] 2026-11-21: 2.8 Implement the pre-release feature builder (calendar features, platform lifecycle stage, platform count, critic score with a missingness indicator), excluding regional sales by construction.
- [x] 2026-11-21: 2.9 Assemble the scikit-learn preprocessing pipeline and add leakage tests (future rows do not change past features, regional columns are rejected).
- [x] 2026-11-21: 2.10 Move the original notebook to `notebooks/00_original_exploration.ipynb` with a header cell that lists the known issues.
- [x] 2026-11-21: 2.11a Add descriptive profiling in `vgsales.data.profiling`: missingness, coverage by release year, target summary on both scales, censoring comparison.
- [x] 2026-11-21: 2.11b Add `notebooks/01_eda.ipynb` built on the package: target distribution, coverage by release year, missingness, censoring.
- [x] 2026-11-22: 3.1 Implement metrics on the log and original scales (RMSLE, MAE, median absolute error, R^2) with tests.
- [x] 2026-11-22: 3.2 Implement the cross-validation runner that returns per-fold and aggregate metric tables.
- [x] 2026-11-22: 3.3 Add baselines: global median, genre-by-platform median, and ridge regression on one-hot features.
- [x] 2026-11-22: 3.4a Add dataset preparation (coercion, cleaning, scope, features, holdout split) and a `models` configuration section consumed by the baseline factory.
- [x] 2026-11-22: 3.4b Add a command-line entry point (`vgsales train`, `vgsales evaluate`) driven by the configuration.
- [x] 2026-11-22: 3.5 Add a report writer for JSON metrics and markdown comparison tables under `reports/`.
- [x] 2026-11-23: 4.1 Add an XGBoost regressor with early stopping on a temporal validation fold.
- [x] 2026-11-23: 4.2 Add a LightGBM regressor with native categorical handling.
- [x] 2026-11-23: 4.3 Add a CatBoost regressor with ordered target statistics.
- [x] 2026-11-23: 4.4 Add a model registry and compare baselines and boosting models on identical folds.
- [x] 2026-11-23: 4.5 Add a paired Wilcoxon signed-rank test on per-fold errors to the comparison report.
- [x] 2026-11-24: 5.1 Add a tabular dataset and data loader for categorical indices and standardised numeric inputs.
- [x] 2026-11-24: 5.2 Implement an entity-embedding MLP with dropout and weight decay.
- [x] 2026-11-24: 5.3 Implement the training loop with early stopping, learning-rate scheduling and seeded determinism.
- [x] 2026-11-24: 5.4 Register the MLP in the model registry and the cross-validation runner.
- [x] 2026-11-24: 5.5 Build aggregate sales series (sales by release month for each genre and platform family).
- [x] 2026-11-25: 5.6a Add per-segment scaling and sliding windows with direct multi-horizon targets for the aggregate series.
- [x] 2026-11-25: 5.6b Implement a GRU sequence model for the aggregate series with windowed training.
- [x] 2026-11-25: 5.7a Add seasonal naive and additive seasonal exponential smoothing baselines for the monthly series.
- [x] 2026-11-25: 5.7b Implement rolling-origin evaluation for the series forecasters: refit at every origin, RMSLE, MASE and per-step scores, paired tests over origins.
- [x] 2026-11-25: 5.7c Add a `series` configuration section and a `vgsales series` command that evaluates the GRU against seasonal naive and exponential smoothing baselines from rolling origins and writes a report.
- [x] 2026-11-25: 6.1 Define Optuna search spaces for XGBoost, LightGBM and CatBoost.
- [x] 2026-11-26: 6.2 Implement the Optuna objective on the expanding-window cross-validator with median pruning.
- [x] 2026-11-26: 6.3 Persist best parameters to `configs/tuned/` and add a `vgsales tune` command.
- [x] 2026-11-26: 6.4 Add an Optuna search for the embedding MLP.
- [x] 2026-11-26: 7.1a Add interval metrics: pinball loss, coverage with the shares below and above the interval, mean width and interval score on both scales.
- [x] 2026-11-26: 7.1b Add LightGBM quantile regression: one booster per quantile level with temporal early stopping on the pinball loss, and non-crossing quantiles.
- [x] 2026-11-27: 7.1c Evaluate prediction intervals on the expanding-window folds: per-fold and pooled interval metrics, and an `intervals` configuration section.
- [x] 2026-11-27: 7.2 Add split conformal prediction with a calibration set drawn from later release years.
- [x] 2026-11-27: 7.3 Add conformalized quantile regression.
- [x] 2026-11-27: 7.4a Evaluate coverage by release year and genre with Wilson intervals, and a reliability figure of each method's coverage against the nominal level.
- [x] 2026-11-27: 7.4b Add a `vgsales intervals` command that compares the configured interval methods on the expanding-window folds and writes the interval report, the coverage tables and the reliability figure.
- [x] 2026-11-27: 8.1a Add TreeSHAP values of the boosting models with global importance by model column and by input column, and importance and summary figures.
- [x] 2026-11-28: 8.1b Add a `vgsales explain` command that fits a boosting model on the development years and writes the SHAP importance table and figures.
- [x] 2026-11-28: 8.2a Add SHAP dependence plots and local explanations for individual titles: an exact additive decomposition by input column and a waterfall figure.
- [x] 2026-11-28: 8.2b Add dependence plots of the most important ordered columns and local explanations of selected titles to `vgsales explain` and its report.
- [x] 2026-11-28: 8.3a Compute permutation importance on held-out rows, with linked columns permuted jointly, and compare its ranking with the grouped SHAP ranking.
- [x] 2026-11-28: 8.3b Add a `--holdout` option to `vgsales explain` that computes permutation importance on the temporal holdout and reports it next to the SHAP ranking.
- [x] 2026-11-28: 9.1 Add MLflow tracking utilities behind an optional-dependency guard.
- [x] 2026-11-29: 9.2 Log cross-validation, tuning and final training runs, and register the selected model.
- [x] 2026-11-29: 10.1a Add a model bundle (fitted pipeline, conformal quantile, feature metadata, release reference, version) with save and load.
- [x] 2026-11-29: 10.1b Add a `vgsales bundle` command that fits the bundle on the development years, reports the holdout coverage of its intervals and saves it.
- [x] 2026-11-29: 10.2 Add a FastAPI service with pydantic schemas, `/health` and `/predict` (point estimate and interval), and API tests.
- [x] 2026-11-29: 10.3 Add a batch prediction endpoint and structured validation errors.
- [x] 2026-11-30: 10.4 Add a slim, non-root `Dockerfile` and Makefile targets to build and run the image.
- [x] 2026-11-30: 11.1 Implement population stability index, Kolmogorov-Smirnov and chi-square drift statistics with tests.
- [x] 2026-11-30: 11.2 Build a drift report that compares a reference window with a new batch, including prediction drift.
- [x] 2026-11-30: 11.3 Add a `vgsales drift` command and an example report under `reports/`.
- [x] 2026-11-30: 12.1 Write `docs/methodology.md`: problem statement, notation, validation design, models, intervals, references.
- [x] 2026-12-01: 12.2 Write `docs/model_card.md` following Mitchell et al. (2019).
- [x] 2026-12-01: 12.3 Add `notebooks/02_modeling.ipynb`, an end-to-end walkthrough built on the package.
- [x] 2026-12-01: 12.4 Rewrite the README: motivation, results from full runs, reproduction steps, project layout.
- [x] 2026-12-01: 13.1a Add the smearing retransformation of Duan (1983), with the factor estimated from out-of-sample residuals of the latest training years, and a paired comparison of naive and smeared forecasts on the folds.
- [x] 2026-12-01: 13.1b Add `target.retransform` to the configuration, apply it in `vgsales train`, and add `vgsales evaluate --smearing` to report both retransformations of every model.
- [x] 2026-12-02: 13.2a Add recency weights that decay exponentially with release age (configurable half-life, mean one, Kish effective sample size), sample weights in the boosting models, and selection of the half-life on the expanding-window folds.
- [x] 2026-12-02: 13.2b Add a `half_life` model parameter applied by the model registry, a `recency` configuration section, and a `vgsales recency` command that selects the half-life of each configured model on the folds and writes a report.
- [x] 2026-12-02: 13.3a Add Mondrian conformal intervals calibrated within groups (genre, console generation) with a minimum group size and a fallback to the pooled quantile, and a console generation taxonomy next to the manufacturer families.
- [x] 2026-12-02: 13.3b Register Mondrian intervals as the interval method `mondrian` with its grouping columns and minimum group size in the `intervals` configuration, and report the coverage of the interval methods by console generation.
- [x] 2026-12-02: 13.4a Add weighted conformal intervals under covariate shift (Tibshirani et al., 2019), with likelihood ratios estimated by a classifier that separates calibration rows from forecast rows.
- [x] 2026-12-03: 13.4b Register weighted conformal intervals as the interval method `weighted` with its classifier settings in the `intervals` configuration, and report the share of unbounded rows and the effective calibration size of each fold.
- [x] 2026-12-03: 13.5a Add a paired bootstrap over title groups of holdout metric differences between a champion and a challenger model, with percentile intervals.
- [x] 2026-12-03: 13.5b Add a `challenger` configuration section and a `vgsales challenge` command that fits the champion and the challenger on the development years, bootstraps their holdout differences and writes a report.
- [x] 2026-12-03: 13.6 Add a `vgsales ablation` command that refits a model without each feature group, including a launch-day variant without the critic score and the platform footprint.
- [x] 2026-12-03: 13.7 Add a `make reproduce` target that runs the full pipeline in order and writes an index of the generated reports.
- [x] 2026-12-03: 13.8 Document the new methods in `docs/methodology.md` and `docs/model_card.md`.
- [x] 2026-12-04: 14.1 Add the continuous ranked probability score of a predictive distribution given by quantiles, as the mean pinball loss over a grid of levels, and of a Gaussian on the log scale, and the probability integral transform with a uniformity test.
- [x] 2026-12-04: 14.2a Add normalized split conformal intervals whose scores divide the absolute residual by a fitted model of its scale, with cross-fitted residuals of the proper training set as the scale target and a floor on the scale, so that the interval width varies with the release (Lei et al., 2018).
- [x] 2026-12-04: 14.2b Register normalized intervals as the interval method `normalized` with its scale model, cross-fitting folds and floor in the `intervals` configuration, and report the spread of the scale and the share of floored rows of each fold.
- [x] 2026-12-04: 14.3 Report the CRPS of the quantile-based methods and PIT histograms of the interval methods in `vgsales intervals`.
- [x] 2026-12-04: 14.4a Add a seed stability check that refits a model with several seeds on identical folds and on the development years, and summarises the across-seed spread of fold scores and of holdout forecasts.
- [x] 2026-12-04: 14.4b Add a `stability` configuration section and a `vgsales seeds` command that runs the check for the seeded models and writes a report.
- [x] 2026-12-05: 14.5 Add a SHA-256 fingerprint of the raw extract and of the configuration to every report and bundle, and flag mixed fingerprints in `vgsales index`.
- [x] 2026-12-05: 14.6a Let the bundle carry the configured interval method (split, Mondrian or normalized conformal) through `intervals.bundle_method` and `vgsales bundle --interval-method`, and record the method and its calibration in the bundle summary and report.
- [x] 2026-12-05: 14.6b Report the interval method in the service responses, with the calibration applied to each forecast: the Mondrian category and whether it has its own quantile, or the normalized scale.
- [x] 2026-12-05: 14.7a Add optional monotone constraints to the XGBoost, LightGBM and CatBoost wrappers, set by model column through `models.params`.
- [x] 2026-12-05: 14.7b Add a monotonicity check that measures how often the prediction path of a fitted model over a grid of one input decreases, and a comparison of constrained and unconstrained fits on identical folds with paired tests.
- [x] 2026-12-05: 14.7c Add a `monotone` configuration section and a `vgsales monotone` command that runs the comparison for the boosting models, with the critic score as an increasing input, and writes a report.
- [x] 2026-12-06: 14.8 Document the new methods in `docs/methodology.md` and `docs/model_card.md`.
- [x] 2026-12-06: 15.1 Add a franchise key that removes sequel numbering (arabic and roman numerals, release years) and subtitles from the normalised title, with tests on typical title patterns.
- [x] 2026-12-06: 15.2 Add franchise features from release metadata (number of earlier releases of the franchise, years since its latest earlier release, sequel indicator), and an option of the synthetic generator that groups titles into franchises with a shared quality.
- [x] 2026-12-06: 15.3 Encode the franchise key with the frequency and temporal target encoders, so that a release receives the shrunken mean log sales of franchise releases in strictly earlier years of the training rows, and add the franchise features to the default configuration and the ablation groups.
- [x] 2026-12-06: 15.4a Add a combination estimator with equal weights or simplex weights fitted on out-of-fold forecasts of inner expanding-window folds over the latest training years, with the components refitted on all training rows.
- [x] 2026-12-07: 15.4b Register the equal-weight and stacked combinations as models with a `combination` configuration section, so that `vgsales evaluate` compares them with their components on identical folds.
- [x] 2026-12-07: 15.4c Report the stacked weights and the inner-fold scores of the components in every cross-validation fold in `vgsales evaluate` and its report.
- [x] 2026-12-07: 15.5a Add a Gaussian predictive distribution on the log scale from a point model and a fitted scale model, with the scale factor estimated by maximum likelihood on the calibration years and a tail ratio against the conformal quantile.
- [x] 2026-12-07: 15.5b Register the Gaussian distribution as the interval method `gaussian`, and score the methods that give a full distribution by the closed-form CRPS and the continuous PIT with the Kolmogorov-Smirnov test in `vgsales intervals`.
- [x] 2026-12-07: 15.6a Add LightGBM quantile regression on a grid of levels $k / (K + 1)$, one booster per level, with rearrangement and a check that the grid contains the levels of the central interval.
- [x] 2026-12-07: 15.6b Register the quantile grid as the interval method `quantile_grid` with its number of levels in the `intervals` configuration, and score it by $\mathrm{CRPS}_K$ and the binned PIT on the grid in `vgsales intervals`, with the Gaussian distribution scored on the same grid.
- [x] 2026-12-08: 15.7a Add adaptive conformal inference (Gibbs and Candès, 2021): a working level updated after each block of release years from its realized miscoverage, conformal quantiles at levels outside (0, 1), the long-run bound, and a year-by-year evaluation that refits the point model and its calibration for every forecast year and compares step sizes with split conformal intervals (step size zero) on identical fits.
- [x] 2026-12-08: 15.7b Add `intervals.adaptive_years` and `intervals.adaptive_gammas` to the configuration, and report the year-by-year coverage of adaptive and split conformal intervals, with the long-run miscoverage and its bound, in `vgsales intervals` and its report.
- [x] 2026-12-08: 15.8 Document the new methods in `docs/methodology.md` and `docs/model_card.md`.
- [x] 2026-12-08: 16.1 Update `README.md` for phases 13 to 15: the methods table, the analyses table, the configuration notes and the references.
- [x] 2026-12-08: 16.2 Record the Python version and the versions of the core and optional libraries in every report and bundle, and flag reports computed under different versions in `vgsales index`.
- [x] 2026-12-09: 16.3 Report the coverage and interval score of every interval method by quantile bins of the point forecast in `vgsales intervals`, as a check of conditional coverage across the range of predicted sales.
- [x] 2026-12-09: 16.4 Add slate forecasts: the predictive distribution of the total units of a set of releases by Monte Carlo draws from the Gaussian predictive distributions, with a shared year effect on the log scale whose variance is estimated from yearly mean out-of-sample residuals of the training years.
- [x] 2026-12-09: 16.5a Evaluate slate intervals on the expanding-window folds: the releases of each validation year form one slate, forecast with and without the year effect estimated on the training years of the fold and scored by the coverage, interval score, CRPS and PIT of the total, with a paired test of the two forecasts; add a shared year shock to the synthetic generator.
- [x] 2026-12-09: 16.5b Add a `slate` configuration section and a `vgsales slate` command that runs the slate evaluation and writes a report.
- [x] 2026-12-10: 16.6a Let the serving bundle update its working level with the adaptive conformal rule from the observed sales of a later release year, with the quantiles of the split, Mondrian and normalized methods recomputed at the new level and clipped to the calibration scores, keep the history of levels in the bundle and return it from `/health`.
- [x] 2026-12-10: 16.6b Add `intervals.bundle_gamma` to the configuration and `vgsales bundle --update-level`, which loads a saved bundle, updates its level year by year from the uncensored releases of the release years after its fitting years and its latest update, saves it and reports the levels.
- [x] 2026-12-10: 16.7 Add `notebooks/03_intervals.ipynb`, a walkthrough of the interval methods, the predictive distributions and adaptive conformal inference on synthetic data.
- [x] 2026-12-10: 16.8 Document the new methods in `docs/methodology.md` and `docs/model_card.md`.
- [x] 2026-12-10: 17.1a Add a Student-t predictive distribution of log sales (`models.student_t`), with location from the point model, scale from the scale model and the scale factor and degrees of freedom estimated by maximum likelihood on the calibration years, and its closed-form CRPS and PIT.
- [x] 2026-12-10: 17.1b Register the Student-t distribution as the interval method `student_t`, and score it by its closed-form CRPS and continuous PIT in `vgsales intervals`, with the degrees of freedom of each fold.
- [x] 2026-12-11: 17.2a Add a Monte Carlo simulation of the finite-sample coverage of split, Mondrian and normalized conformal intervals and of adaptive conformal inference, on exchangeable data and under a shift of the residual scale, with the expected coverage $k / (n + 1)$ and its spread across replications as reference values.
- [x] 2026-12-11: 17.2b Add a `simulation` configuration section and a `vgsales simulate` command that runs the coverage simulation and writes a report.
- [x] 2026-12-11: 17.3a Add a decision-based evaluation: production quantities at the critical fractile $c_u / (c_u + c_o)$ of each predictive distribution, compared by their realized newsvendor cost on the folds with the point forecast and with the point forecast raised by a one-sided conformal markup from the latest training years, with paired signed-rank tests.
- [x] 2026-12-11: 17.3b Add a `decisions` configuration section and a `vgsales decisions` command that runs the decision-based evaluation and writes a report, as a step of `make reproduce` after the slate forecasts.
- [x] 2026-12-11: 17.4a Add a multi-quantile entity-embedding network in PyTorch, trained on the pinball loss averaged over the quantile grid with non-crossing quantiles by construction (cumulative softplus increments) and temporal early stopping, with a loss argument in the training loop.
- [x] 2026-12-11: 17.4b Register the multi-quantile network as the interval method `mlp_quantile_grid`, scored as a predictive distribution in `vgsales intervals` and available to `vgsales decisions`.
- [x] 2026-12-12: 17.5 Add `notebooks/04_decisions.ipynb`, a walkthrough of the heavy-tailed distribution, the coverage simulation and the decision-based evaluation on synthetic data.
- [x] 2026-12-12: 17.6 Document the new methods in `docs/methodology.md`, `docs/model_card.md` and `README.md`.
- [x] 2026-12-12: 18.1a Add recalibration of a parametric predictive distribution (Kuleshov et al., 2018): the empirical quantile function $\hat Q_u$ of the PIT values of the Gaussian or Student-t distribution on its calibration years, on which its point and scale models are out of sample, maps every level $\tau$ to $\hat Q_u(\tau)$, and the distribution returns the quantiles $F^{-1}(\hat Q_u(\tau))$ on the grid.
- [x] 2026-12-12: 18.1b Register recalibration as the interval method `recalibrated` with its base distribution in the `intervals` configuration, report the recalibrated levels of the interval bounds by fold, and make it available to `vgsales decisions`.
- [x] 2026-12-12: 18.2a Add backtests of interval forecasts from market risk: the proportion-of-failures likelihood ratio test of Kupiec (1995), and the test of independence of consecutive misses against a first-order Markov alternative and the joint conditional coverage test of Christoffersen (1998), with releases ordered by release date.
- [x] 2026-12-13: 18.2b Report the backtests of every interval method on the pooled out-of-fold rows in `vgsales intervals`, and of the bundle on the holdout in `vgsales bundle`.
- [x] 2026-12-13: 18.3a Add a mixture density network (Bishop, 1994): the entity-embedding network with heads for the weights, means and scales of $M$ Gaussian components of $z$, trained on the negative log-likelihood with temporal early stopping, with quantiles on the grid by bisection of the mixture distribution function.
- [x] 2026-12-13: 18.3b Register the mixture network as the interval method `mlp_mixture` (dl extras), scored on the quantile grid in `vgsales intervals` and available to `vgsales decisions`.
- [x] 2026-12-13: 18.4a Add Murphy diagrams of quantile forecasts (Ehm et al., 2016): the mean elementary quantile score of each rule over a grid of thresholds at a fractile, whose integral over the thresholds is the pinball loss, and a check of dominance between two rules over all consistent scoring functions at that level.
- [x] 2026-12-13: 18.4b Report the Murphy diagrams of the quantity rules at each fractile in `vgsales decisions`, with the share of thresholds at which each distribution scores below the point forecast.
- [x] 2026-12-13: 18.5 Add `notebooks/05_recalibration.ipynb`, a walkthrough of recalibration, the backtests, the mixture network and the Murphy diagrams on synthetic data.
- [x] 2026-12-14: 18.6 Document the new methods in `docs/methodology.md`, `docs/model_card.md` and `README.md`.
- [x] 2026-12-14: 19.1a Add split conformal predictive distributions (Vovk et al., 2019): the predictive distribution of a release is its point forecast plus the signed calibration residuals of the latest training years, optionally standardized by the fitted scale of the normalized method, with a randomized PIT that is uniform in finite samples when the calibration and forecast releases are exchangeable, and quantiles on the grid of the quantile grid method.
- [x] 2026-12-14: 19.1b Register the conformal predictive distribution as the interval method `conformal_distribution` with its standardization in the `intervals` configuration, scored like the quantile grid and by its randomized PIT in `vgsales intervals`, and available to `vgsales decisions`.
- [x] 2026-12-14: 19.1c Add the conformal predictive distribution to the coverage simulation, with the Kolmogorov-Smirnov distance of its PIT from the uniform on exchangeable and on shifted test rows.
- [x] 2026-12-15: 19.2a Add quantile averaging of predictive distributions on a common grid (Lichtendahl et al., 2013), with equal weights or simplex weights that minimize $\mathrm{CRPS}_K$ on out-of-fold quantiles of inner expanding-window folds over the latest training years, and the components refitted on all training rows.
- [x] 2026-12-15: 19.2b Register quantile averaging as the interval method `quantile_average` with its components and weighting in the `intervals` configuration, and report the weights by fold in `vgsales intervals`.
- [x] 2026-12-15: 19.3 Add the quantile-weighted CRPS of Gneiting and Ranjan (2011) on the grid, with weight functions that emphasize the upper tail, the lower tail or the centre, to the scores of every predictive distribution in `vgsales intervals`.
- [x] 2026-12-15: 19.4a Add event forecasts: the probability that the sales of a release exceed each of a set of volume thresholds, from the distribution function of every predictive distribution, scored by the Brier score with its decomposition into miscalibration, discrimination and uncertainty from the isotonic CORP reliability diagram (Dimitriadis et al., 2021).
- [x] 2026-12-15: 19.4b Add an `events` configuration section and a `vgsales events` command that evaluates the event forecasts on the expanding-window folds and writes a report with reliability diagrams.
- [x] 2026-12-15: 19.5 Write `docs/model_validation.md`, a validation summary in the structure of the supervisory guidance on model risk management (SR 11-7): conceptual soundness, ongoing monitoring and outcomes analysis, with each element mapped to the analyses, reports and limitations of the package. The document follows SR 26-2, which superseded SR 11-7 in April 2026.
- [x] 2026-12-16: 19.6 Add `notebooks/06_conformal_distributions.ipynb`, a walkthrough of the conformal predictive distribution, quantile averaging and the event forecasts on synthetic data.
- [x] 2026-12-16: 19.7 Document the new methods in `docs/methodology.md`, `docs/model_card.md` and `README.md`.
- [x] 2026-12-16: 20.1a Add the model confidence set (Hansen et al., 2011): the set of models that contains the best one with a given probability, obtained by sequential elimination with the $T_{\max}$ statistic on the out-of-fold losses of every model, with a bootstrap that resamples title groups.
- [x] 2026-12-16: 20.1b Add a `model_set` configuration section, and report the model confidence set of the models in `vgsales evaluate` and of the interval methods by their interval score in `vgsales intervals`.
- [x] 2026-12-16: 20.2a Add bounds on the interval miss rate under right-censoring (Manski, 2003): recorded sales above the upper bound settle a miss, while recorded sales below it leave the outcome open, so the miss rate of a set of releases is partially identified.
- [x] 2026-12-16: 20.2b Report the bounds on all holdout rows, by release year, in `vgsales bundle`, next to the coverage of the uncensored rows.
- [x] 2026-12-17: 20.3a Add an optional forecast log to the service: one JSON line per forecast with a request identifier, the time, the request, the forecast with its interval and working level, and the fingerprints of the bundle.
- [x] 2026-12-17: 20.3b Add a `vgsales reconcile` command that joins a forecast log with a later extract and reports the errors, the coverage and the backtests of the served forecasts.
- [x] 2026-12-17: 20.4a Add a generalized Pareto tail (Pickands, 1975; McNeil and Frey, 2000) fitted to the calibration scores of the conformal predictive distribution above a high threshold, with profile likelihood intervals of the shape parameter.
- [x] 2026-12-17: 20.4b Use the fitted tail for the exceedance probabilities of `vgsales events` beyond the outermost scores, and compare it with the exponential tail on the folds.
- [x] 2026-12-19: 20.5 Pin the library versions of the service image with a constraints file that the container job of the CI installs and checks.
- [x] 2026-12-19: 20.6 Add `notebooks/07_model_risk.ipynb`, a walkthrough of the model confidence set, the coverage bounds, the forecast log and the tail model on synthetic data.
- [x] 2026-12-19: 20.7 Document the new methods in `docs/methodology.md`, `docs/model_card.md`, `docs/model_validation.md` and `README.md`.
- [x] 2026-12-19: 20.8 Set the penalty of the classifier of the weighted conformal method without the `C` argument of `LogisticRegression`, which scikit-learn 1.10 deprecates and 1.14 removes, on all supported versions.
- [x] 2026-12-19: 20.9a Add a log link to the scale model of the normalized intervals and the conformal predictive distribution (`intervals.scale_link`), as in the Gaussian distribution, and report the share of releases at the floor among the largest calibration scores. In a synthetic run with ridge point and scale models, 58% to 93% of the largest standardized residuals of each fold came from releases with the scale at its floor, so the tail of the scores describes the floor.
- [x] 2026-12-19: 20.9b Compare the two links on the folds in `vgsales intervals --scale-links`, by coverage, width, interval score, the CRPS on the grid and the share of the floor in the largest scores, with paired tests and the model confidence set.
- [x] 2026-12-20: 21.1 Split `evaluation/reports.py` into a package with one module per analysis and shared table helpers, keeping the import paths and the output of every report.
- [x] 2026-12-20: 21.2 Split `cli.py` into a package with one module per group of commands, keeping the command line and its help unchanged.
- [x] 2026-12-20: 21.3a Add a censored Gaussian regression of log sales (Tobin, 1958) with a ridge penalty, fitted by maximum likelihood with the sales of releases inside the censoring window as lower bounds, with tests against the uncensored fit and on simulated censoring.
- [x] 2026-12-20: 21.3b Pass the censoring flag from the dataset to the models that use it, and register the censored regression as the model `tobit`.
- [x] 2026-12-20: 21.3c Register the accelerated failure time loss of XGBoost with interval-valued labels (Barnwal et al., 2022), whose labels are intervals that are unbounded above for releases inside the censoring window.
- [x] 2026-12-21: 21.4a Compare the treatments of incomplete sales (complete, taken as final, left out, censored likelihood) on the folds, by censoring the latest training years of each fold artificially, so that the final sales of the scored releases are known: the recorded sales of a release of age $a$ at the snapshot of the fold are the share $1 - 2^{-a/h}$ of its final sales, and the treatments are compared by their scores, the sign of their mean log error, signed-rank tests against taking recorded sales as final and the model confidence set.
- [x] 2026-12-21: 21.4b Add a `censoring` configuration section and a `vgsales censoring` command that runs the comparison for the censored models at each configured half-life of the sales rate and writes a report.
- [x] 2026-12-21: 21.5a Add conformal intervals with coverage guarantees over overlapping groups (Gibbs, Cherian and Candès, 2023, arXiv:2305.12616), by quantile regression of the scores on group indicators: an intercept and the categories of several partitions (genre, console generation, ranges of the point forecast), with the threshold of a new row from the dual linear program of the regression with that row imputed.
- [x] 2026-12-21: 21.5b Register the intervals over overlapping groups as the interval method `group_conformal` with its partitions in the `intervals` configuration, next to Mondrian intervals, and report the groups of their calibration sets in `vgsales intervals`.
- [x] 2026-12-21: 21.6 Write a SHA-256 manifest next to every bundle, optionally signed with a key from the environment, and verify it before the file is unpickled.
- [x] 2026-12-21: 21.7a Add static type checking with mypy to the lint step of the CI, starting with the `models` subpackage.
- [x] 2026-12-22: 21.7b Extend the type check to the `evaluation` subpackage.
- [x] 2026-12-22: 21.8a Document the censored models, the comparison of the treatments of incomplete sales, the intervals over overlapping groups and the bundle manifest in `docs/methodology.md`.
- [x] 2026-12-22: 21.8b Document the censored models, the intervals over overlapping groups and the bundle manifest in `docs/model_card.md`, `docs/model_validation.md` and `README.md`.
- [x] 2026-12-22: 22.1 Extend the type check to every module of the package.
- [x] 2026-12-22: 22.2a Add a classifier two-sample test of the joint distribution of the inputs (Lopez-Paz and Oquab, 2017): a classifier that separates the reference rows from the batch, its cross-fitted AUC with a permutation p-value, and the inputs that carry the separation.
