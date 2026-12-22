# Model card: pre-release forecast of lifetime unit sales

This card follows the structure proposed by Mitchell et al. (2019). It
describes the model served by `vgsales serve`, that is the bundle written by
`vgsales bundle`, and the evidence on which its use rests. The methods are
specified in `docs/methodology.md`; section numbers below refer to that
document. Quantitative results are left as placeholders until the pipeline
is run on the VGChartz extract, because numbers from the synthetic generator
carry no information about the market. The coverage simulation of section
7.12 is the exception: it checks the interval methods on simulated data with
a known generating process, reads no extract, and its results are reported.

## 1. Model details

| Field | Value |
|---|---|
| Developer | Sahand Yousefi |
| Package | `vgsales` 0.1.0, bundle format 1 |
| Task | Regression of lifetime global unit sales of one (title, console) release, in millions of units |
| Output | Point forecast $\hat y$ and a central $(1 - \alpha)$ prediction interval, $\alpha = 0.1$ by default |
| Point model | The registered model named by `models.train` (default `ridge`); candidates are the global and genre-by-console medians, ridge regression, XGBoost, LightGBM, CatBoost, an entity-embedding network and combinations of ridge, LightGBM and CatBoost with equal or stacked weights (Bates and Granger, 1969; section 6.8), optionally fitted with exponential recency weights (`half_life`, section 6.6) and, for the boosting models, monotone constraints (`monotone`, section 6.7); the censored regression of Tobin (1958) and XGBoost with the accelerated failure time loss (Barnwal et al., 2022) take the recorded sales of releases inside the censoring window as lower bounds (section 6.9) |
| Target scale | Fitted on $z = \log(1 + y)$ and back-transformed as $\hat y = e^{\hat z} - 1$; `vgsales train` can instead apply the smearing factor of Duan (1983) (`target.retransform: smearing`, section 6.5), while the bundle keeps the naive forecast at the centre of its interval |
| Interval method | Set by `intervals.bundle_method`: split conformal intervals (Vovk et al., 2005; Lei et al., 2018) on the log scale by default (section 9.2), or Mondrian (section 9.5) or normalized (section 9.7) conformal intervals, calibrated on the latest `intervals.calibration_years` (2) release years of the fitting rows; weighted conformal intervals, intervals with coverage over overlapping groups (Gibbs et al., 2023; section 9.28), the quantile-based methods, the Gaussian, Student-t, recalibrated and conformal predictive distributions, the LightGBM and network quantile grids, the mixture density network and the quantile average of several distributions are evaluated on the development years but not served |
| Interval level | The nominal $\alpha$ until the bundle is updated; `vgsales bundle --update-level` then moves the working level by the adaptive conformal rule of Gibbs and Candès (2021) from the uncensored releases of each later release year, with step size `intervals.bundle_gamma` (0.25), and recomputes the quantiles at that level (section 12.1) |
| Inputs | Console, genre, publisher, developer, release date and critic score of the release, the release dates of the title on other consoles, and the earlier entries of its franchise as inferred from the title; features as in section 5 |
| Artifact | A joblib file holding the fitted pipeline, the interval method with its calibration (pooled quantile, category quantiles or scale model), the working level with the history of its updates, the categories seen in fitting, the release reference used for the platform features, the configuration and data summary of the run, SHA-256 fingerprints of the extract and the configuration, and the Python and library versions of the fit with their fingerprint (section 12.3); a manifest next to the file holds its SHA-256 digest, signed with HMAC-SHA256 when `VGSALES_BUNDLE_KEY` is set, and the file is checked against it before it is unpickled (section 12.5) |
| License | MIT for the code; the data are subject to the terms of the Kaggle dataset page |
| Questions | Issues on the GitHub repository |

The point model is chosen by `vgsales evaluate`, which compares all
candidates on the same expanding-window folds of the development years
(section 4.2) with paired Wilcoxon tests (section 7.3) and reports the model
confidence set, the models that the out-of-fold releases cannot tell apart from
the best one (section 7.8). The default
`models.train: ridge` is a placeholder for that choice and should be set to
the selected model before a bundle is built for use. A model that is to
replace a served one is first compared with it on the holdout by `vgsales
challenge`, with title-group bootstrap intervals of the score differences
(section 7.4); the replacement is supported when the interval of the RMSLE
difference lies below zero.

## 2. Intended use

### 2.1 Primary uses

- Estimating the commercial scale of a planned release before launch, for
  portfolio planning, production volumes and marketing budgets, where a
  range of plausible outcomes is more useful than a single number.
- Comparing launch scenarios of one title that differ in inputs the model
  sees (console set, release month), with the caveat on causal reading in
  section 2.3.
- Providing a reference forecast against which analyst forecasts and
  post-launch sales can be compared.
- Forecasting the total units of a slate of releases of one year with an
  interval that accounts for the market conditions they share
  (`vgsales slate`, section 9.13), rather than summing the intervals of
  individual releases.
- Setting a production quantity or an initial shipment at the critical
  fractile of a predictive distribution, given the relative cost of unmet
  demand and of unsold units, with the rule chosen by its realized cost on
  the folds (`vgsales decisions`, section 9.17).
- Estimating the probability that a release exceeds a given sales volume,
  for example a break-even volume, from a predictive distribution whose
  reliability was checked at that volume (`vgsales events`, section 9.25).

### 2.2 Primary users

Analysts in publishing, platform or investment teams who read the forecast
together with its interval and with domain information the model does not
have (marketing spend, competing releases, franchise links that the
title-based key misses).

### 2.3 Out-of-scope uses

- Decisions about a single title made on the forecast alone. Unit sales of
  individual titles have a heavy right tail, and the interval is wide.
- Titles that VGChartz would not track, such as small digital-only
  releases. The model is fitted on tracked titles only (section 3) and its
  error on untracked titles is not measured.
- Forecasts after launch. The model uses no post-release information; once
  early sales are known, a model of the sales curve is more accurate.
- Regional forecasts or revenue. Regional sales are excluded as inputs and
  are not modelled as outputs, and the target is units, not revenue.
- Causal statements. Differences between forecasts for two scenarios
  describe associations in past releases, for example between a November
  release and sales, not the effect of moving a release date.

## 3. Factors

Performance is expected to vary with the following factors, which are
recorded for every row and used to split the evaluation.

| Factor | Reason | Evaluation |
|---|---|---|
| Release year | Console generations and the shift to digital distribution change the sales distribution | Per-fold scores, holdout coverage by year with Wilson intervals |
| Console generation | Releases of a new generation have little history and a different sales level | Interval coverage by console generation; Mondrian intervals by generation (section 9.5); intervals with coverage in every genre, console generation and forecast range at once (section 9.28) |
| Right-censoring | Releases within `data.censoring_window_years` of the snapshot have incomplete sales | Holdout scores on all rows and on uncensored rows; bounds on the miss rate (section 9.26); treatments of incomplete sales compared on artificially censored folds (section 7.9) |
| Genre | Genres differ in volume and in tail behaviour | Interval coverage by genre; intervals over overlapping groups (section 9.28) |
| Unseen categories | New publishers, developers or consoles are encoded like rare categories and receive the prior of the target encoder | Reported per request by the service in `unseen_categories` |
| Critic score and platform footprint | The critic score is missing for about 90% of rows, and both are only partly known before release | Enter with a missingness indicator; the accuracy lost without them is measured by the `launch_day` ablation (section 7.5) |
| Franchise history | Sequels inherit the audience of earlier entries, while first entries have no such history; the franchise is inferred from titles by rules (section 5.3) | Franchise target encoding and counts of earlier entries; the accuracy they add is measured by the `franchise` ablation group (section 7.5) |

## 4. Metrics

| Metric | Scale | Role |
|---|---|---|
| RMSLE | $\log(1 + y)$ | Primary metric for selection and tuning (section 7.1) |
| Mean and median absolute log error, $R^2$ | $\log(1 + y)$ | Error of a typical release |
| RMSE, MAE, median absolute error, $R^2$ | millions of units | Error on the best-selling titles that dominate revenue |
| Coverage, shares below and above | interval | Calibration of the interval against $1 - \alpha$ |
| Mean width, interval score $S_\alpha$ | both | Sharpness and a proper score of the interval (Gneiting and Raftery, 2007) |
| $\mathrm{CRPS}_3$ | both | Proper score of the lower bound, median and upper bound together, equal to the weighted interval score of Bracher et al. (2021) with one interval (section 9.8) |
| PIT histogram, chi-square test | quantile bins | Calibration of the median and of both bounds; separates a biased median from an interval of the wrong width (section 9.8) |
| CRPS in closed form, continuous PIT with the Kolmogorov-Smirnov test | $\log(1 + y)$ | Score and calibration of the Gaussian and Student-t predictive distributions (sections 9.9 and 9.14), with the tail ratio and the degrees of freedom of each fold |
| $\mathrm{CRPS}_K$, PIT on the quantile grid | both | Comparison of the LightGBM and network quantile grids, the recalibrated and conformal distributions, the mixture density network and the quantile average with the parametric distributions at the same $K$ levels (sections 9.10, 9.15, 9.18, 9.20, 9.22 and 9.23) |
| Quantile-weighted CRPS of the lower tail, the centre and the upper tail | both | Part of the distribution in which a method earns or loses its score (Gneiting and Ranjan, 2011; section 9.24) |
| Randomized PIT, median score, quartile skewness of the scores | PIT, $\log(1 + y)$ | Calibration of the conformal predictive distribution on later years and the bias and asymmetry of its calibration residuals (section 9.22) |
| Brier score with miscalibration, discrimination and uncertainty, skill against climatology | event probability | Reliability and value of the probability of exceeding a volume (Dimitriadis et al., 2021; section 9.25) |
| Kolmogorov-Smirnov distance of the calibration PIT, recalibrated levels of the bounds | PIT | Shape of the parametric distribution on its calibration years and the correction applied to it (section 9.18) |
| Effective number of components, quartile skewness | $\log(1 + y)$ | Departure of the mixture density network from a single symmetric distribution (section 9.20) |
| Mean yearly coverage, deviation from $\alpha$ and its bound | interval | Long-run calibration of adaptive (Gibbs and Candès, 2021) and split conformal intervals over consecutive years (section 9.11), and of the updated levels of the served bundle (section 12.1) |
| Coverage by bin of the point forecast, chi-square test of equal coverage | interval | Calibration across the range of predicted sales, where a residual scale that depends on the size of the release shows (section 9.12) |
| Coverage, interval score, CRPS and PIT of slate totals | $\log(1 + S)$ | Calibration of the total of the releases of one year, with and without the shared year effect (section 9.13) |
| Newsvendor cost, in-stock rate, quantity ratio | millions of units | Cost of production quantities set at critical fractiles by each predictive distribution, against the point forecast with and without a conformal markup (section 9.17) |
| Simulated coverage against $k / (n + 1)$ and its spread | interval | Check of the conformal implementations on data with a known generating process, with and without a shift of the residual scale (section 9.16) |
| Kupiec $\mathrm{LR}_{uc}$, Christoffersen $\mathrm{LR}_{ind}$ and $\mathrm{LR}_{cc}$ | interval misses in order of release month | Miss rate and clustering of misses in time, on the out-of-fold rows and on the holdout of the bundle (section 9.19) |
| Model confidence set | RMSLE, interval score | Models and interval methods that the out-of-fold releases do not separate from the best one (Hansen et al., 2011; section 7.8) |
| Bounds on the miss rate, with exact binomial limits | interval | Coverage of recent releases whose recorded sales are a lower bound of their lifetime sales (Manski, 2003; section 9.26) |
| Coverage, width, scores and share of the scale floor by link of the scale model | interval | Choice between a regression on the residuals and on their logarithm for the scale of the normalized intervals and the conformal distribution (section 9.7) |
| Shape of the generalized Pareto tail with its profile likelihood interval, exceedances of high quantiles | scores of the conformal distribution | Tail on which the probabilities of very large volumes rest, against an exponential tail (McNeil and Frey, 2000; section 9.27) |
| Mean log error, signed-rank tests against recorded sales taken as final, model confidence set of the treatments | $\log(1 + y)$ | Direction and size of the bias of each treatment of incomplete sales on artificially censored folds (section 7.9) |
| Groups with an indicator, ratio of the 90th to the 10th percentile of the thresholds, share of unbounded rows | interval | Calibration sets of the intervals over overlapping groups (section 9.28) |
| Outcomes of served forecasts | all of the above point and interval scores | Accuracy and coverage of the forecasts that the service returned (section 12.4) |
| Murphy diagram, dominance against the point forecast | quantity rules at one fractile | Ranking of the quantity rules under every scoring function consistent for the quantile at the fractile (section 9.21) |

Variation is reported as the fold mean and standard deviation, the pooled
value over all out-of-fold rows, Holm-adjusted paired Wilcoxon tests of
per-fold RMSLE between models, and Wilson score intervals for coverage by
release year and by genre. With five folds the smallest attainable two-sided
p-value is 0.0625, so the tests describe the consistency of a ranking across
years rather than significance at conventional levels. Differences between
the served model and a challenger on the holdout carry percentile intervals
from a paired bootstrap over title groups (section 7.4). The seed check
(section 7.7) gives the standard deviation of the fold mean across seeds for
the boosting models; a difference between two models below it is within the
seed noise.

The forecast has no decision threshold of its own. Production quantities
are scored by `vgsales decisions` at the cost ratios of
`decisions.underage_costs` and `decisions.overage_cost`, and probabilities
of exceeding a volume by `vgsales events` at the volumes of
`events.thresholds` (0.1, 0.5 and 1 million units). Users whose costs or
volumes differ should set their own and rerun both before relying on a rule
or a probability.

## 5. Evaluation data

- Cross-validation: the last `split.cv_folds` (5) development years, one
  validation year per fold, each scored by a model trained on strictly
  earlier years with titles purged across the boundary (sections 4.2 and
  4.3).
- Holdout: the latest `split.holdout_years` (3) release years with observed
  sales. It does not enter model selection, tuning or interval calibration.
  Its targets are read only after the model and its parameters have been
  fixed, by `vgsales train`, `vgsales bundle`, `vgsales challenge`,
  `vgsales seeds` and `vgsales explain --holdout`. With the default settings
  the right-censored releases fall in the holdout years; they are scored
  separately.

The evaluation rows pass through the same cleaning, release scope and
feature builder as the training rows. Encoders and target statistics are
fitted on the training rows of each split only (section 4.5).

## 6. Training data

The VGChartz 2024 extract on Kaggle (`asaniczka/video-game-sales-2024`),
64,016 rows with one row per (title, console) pair, of which 18,922 (29.6%)
have an observed `total_sales`. Only those rows are used; a missing value
means that the title was not tracked. Rows without a release date, outside
the configured release years or released after the snapshot are removed.
Regional sales and `last_update` are excluded as inputs (section 3). The
bundle fits its point model on the development years before the calibration
years and calibrates the interval on the latest calibration years. Details
of the source, schema and coverage are in `data/README.md`.

## 7. Quantitative analyses

Results to be filled from a full run on the VGChartz extract. The tables
below list the analyses and the commands that produce them.

### 7.1 Model selection

| Model | RMSLE (fold mean $\pm$ sd) | RMSLE pooled | RMSE pooled | Holm p vs best |
|---|---|---|---|---|
| Results to be filled from a full run | | | | |

Source: `vgsales evaluate`, `reports/cv_comparison.md`, which also lists the
members of the 90% model confidence set.

### 7.2 Holdout performance of the served model

| Rows | RMSLE | MAE log | RMSE | Coverage | Mean width (log) | Interval score (log) |
|---|---|---|---|---|---|---|
| All holdout rows | Results to be filled from a full run | | | | | |
| Uncensored rows | | | | | | |

| Release year | Releases | Censored | Settled misses | Open | Miss rate, lower bound | Miss rate, upper bound | p |
|---|---|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | | | |

Source: `vgsales bundle --model <name>`, `reports/bundle_<name>.md`, which
also lists the holdout coverage by release year. The second table bounds the
miss rate of all holdout rows without an assumption on the sales that censored
releases are still to make (section 9.26).

### 7.3 Disaggregated interval coverage

Coverage of each interval method by release year, genre and console
generation on the cross-validation folds, with Wilson intervals and a
reliability figure, together with $\mathrm{CRPS}_3$ and the PIT histogram
of each method, the CRPS and PIT of the Gaussian and Student-t
distributions and of the quantile grids, the tail ratio of the parametric
distributions and the degrees of freedom of the Student-t fit, the
calibration PIT distance and the recalibrated levels of the bounds of the
recalibrated method, the randomized PIT and the median score of the
conformal distribution, the effective number of components and the quartile
skewness of the mixture density network, the weights of the quantile
average, the quantile-weighted scores of every distribution, and, for
normalized intervals, the spread of the predicted scale, and, for intervals
over overlapping groups, the number of groups with their own coefficient and
the spread of the thresholds. The same report
compares adaptive and split conformal intervals year by year over the last
`intervals.adaptive_years` (10) development years, and reports the coverage
and interval score of every method by bin of its point forecast with a
chi-square test of equal coverage across the bins.

| Method | Mean coverage | Deviation from $\alpha$ | Bound | RMS deviation by year | Width (log) |
|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | |

| Method | Coverage, lowest forecast bin | Coverage, highest forecast bin | Chi-square p | Spread |
|---|---|---|---|---|
| Results to be filled from a full run | | | | |

Source: `vgsales intervals`, `reports/interval_comparison.md`.

### 7.4 Drivers of the forecast

TreeSHAP importance by input column on the development rows, and
permutation importance on the holdout with the rank correlation of the two
rankings. Results to be filled from a full run. Source:
`vgsales explain --holdout`, `reports/shap_importance.md`.

### 7.5 Champion and challenger

| Rows | RMSLE champion | RMSLE challenger | Difference | 95% interval | Verdict |
|---|---|---|---|---|---|
| All holdout rows | Results to be filled from a full run | | | | |
| Uncensored rows | | | | | |

Source: `vgsales challenge --challenger <name>`,
`reports/challenge_<champion>_vs_<name>.md`.

### 7.6 Feature groups and the launch-day variant

| Ablation | Removed columns | RMSLE effect (fold mean $\pm$ sd) | Folds worse |
|---|---|---|---|
| Results to be filled from a full run | | | |

The effect is the RMSLE without the group minus the RMSLE of the full model
on each fold. The `launch_day` row gives the accuracy expected when the
critic score and the platform footprint are not yet known. Source:
`vgsales ablation --model <name>`, `reports/ablation_<name>.md`.

### 7.7 Monotone constraints

| Model | Violating rows (unconstrained) | Max drop (log) | RMSLE difference (constrained minus unconstrained) | Wilcoxon p |
|---|---|---|---|---|
| Results to be filled from a full run | | | | |

Share of validation releases whose prediction path over the critic score
decreases at least once, and the accuracy cost of constraining the boosting
models to be non-decreasing in it (section 7.6). Source: `vgsales monotone`,
`reports/monotone_comparison.md`.

### 7.8 Seed stability

| Model | RMSLE fold mean | Seed sd | Fold sd | Holdout RMSLE (mean $\pm$ sd) | Mean forecast sd (log) |
|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | |

Source: `vgsales seeds`, `reports/seed_stability.md` (section 7.7).

### 7.9 Slate totals

| Forecast | Slates | Coverage | Interval score (log) | CRPS (log) | Mean log ratio |
|---|---|---|---|---|---|
| Independent releases | Results to be filled from a full run | | | | |
| Year effect | | | | | |

One slate per validation year, with the estimated standard deviation of the
year effect in each fold and the paired signed-rank test of the interval
scores. Source: `vgsales slate`, `reports/slate_forecasts.md`.

### 7.10 Level updates of the served bundle

| Release year | Releases | Level | Miscoverage | Next level | Clipped |
|---|---|---|---|---|---|
| Results to be filled from a run on later release years | | | | | |

Source: `vgsales bundle --update-level`, `reports/bundle_levels_<name>.md`,
and `/health` of the service.

### 7.11 Decision costs

| Fractile | Rule | Cost per release | Relative to point | In-stock rate | Quantity ratio |
|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | |

Quantities at the fractiles 0.5, 0.75 and 0.9 from the configured
predictive distributions, the point forecast and the point forecast with a
conformal markup, with signed-rank tests of the fold mean costs against the
point forecast.

| Fractile | Rule | Share of thresholds below point | Share above point | Dominates point | Dominated by point |
|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | |

Murphy diagrams of every rule against the point forecast on the pooled
validation releases (section 9.21). Source: `vgsales decisions`,
`reports/decision_costs.md` and `reports/figures/murphy_diagrams.png`.

### 7.12 Coverage simulation

Coverage of 90% conformal intervals on simulated data (section 9.16): 500
replications of 400 calibration rows over two release years and 1,000 test
rows, Student-t noise with 5 degrees of freedom and three groups of
residual scale 0.5, 1 and 2, at the default configuration and seed. The
numbers describe the implementations on a known generating process, not the
market. Coverage is the mean over replications with its 95% Monte Carlo
interval; the expected coverage, $k / (n + 1)$ or
$(k_u - k_l) / (n + 1)$ for the central interval of the conformal predictive
distribution (section 9.22), and its spread across replications apply on
exchangeable rows only.

| Test rows | Method | Coverage (95% interval) | Expected | SD | Expected SD |
|---|---|---|---|---|---|
| Exchangeable | Split | 0.899 (0.897, 0.900) | 0.900 | 0.017 | 0.018 |
| Exchangeable | Mondrian | 0.904 (0.902, 0.905) | 0.903 | 0.017 | n/a |
| Exchangeable | Normalized | 0.901 (0.899, 0.902) | 0.900 | 0.017 | 0.018 |
| Exchangeable | Conformal distribution | 0.901 (0.900, 0.902) | 0.900 | 0.016 | 0.018 |
| Scale shift 1.5 | Split | 0.815 (0.813, 0.817) | n/a | 0.024 | n/a |
| Scale shift 1.5 | Mondrian | 0.788 (0.786, 0.790) | n/a | 0.026 | n/a |
| Scale shift 1.5 | Normalized | 0.796 (0.793, 0.799) | n/a | 0.031 | n/a |
| Scale shift 1.5 | Conformal distribution | 0.796 (0.794, 0.799) | n/a | 0.030 | n/a |

On exchangeable rows the coverage of every method agrees with its expected
value within Monte Carlo error. Within the groups, split intervals of
constant width covered 0.987, 0.902 and 0.675 of the rows of the groups of
scale 0.5, 1 and 2, and Mondrian intervals 0.903, 0.902 and 0.907. A 50%
increase of the residual scale of the test rows lowered coverage by 8 to 12
points for every method. The PIT values of the conformal predictive
distribution, pooled over the replications in ten equal bins, had shares
between 0.099 and 0.101 on exchangeable rows; under the shift the two outer
bins held 0.176 and 0.173 of the rows. In the sequential design, with the
residual scale growing by 5% per year, split conformal intervals covered
0.881 of the rows on average over 20 years and adaptive intervals 0.893,
0.897 and 0.898 with step sizes 0.1, 0.25 and 0.5, every replication within
the long-run bound. Source: `vgsales simulate`, `coverage_simulation.md` in
the `simulation` subdirectory of the report directory.

### 7.13 Backtests of interval misses

| Rows | Method | Releases | Miss rate | $\mathrm{LR}_{uc}$ p | $\mathrm{LR}_{ind}$ p | $\mathrm{LR}_{cc}$ p | $\hat\pi_{01}$ | $\hat\pi_{11}$ |
|---|---|---|---|---|---|---|---|---|
| Out-of-fold | Results to be filled from a full run | | | | | | | |
| Holdout, all rows | | | | | | | | |
| Holdout, uncensored rows | | | | | | | | |

Kupiec and Christoffersen tests of the interval misses with the releases in
order of release month and the releases of one month in a seeded random
order (section 9.19). Sources: `vgsales intervals`,
`reports/interval_comparison.md`, for every method on the out-of-fold rows,
and `vgsales bundle`, `reports/bundle_<name>.md`, for the served method on
the holdout.

### 7.14 Event forecasts

| Volume | Method | Events | Event rate | Brier | Skill | Miscalibration | Discrimination | Uncertainty |
|---|---|---|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | | | | |

Probabilities that a release sells more than each volume, on the pooled
validation releases of the folds, with the skill against the event frequency
of the training years, signed-rank tests of the fold scores and reliability
diagrams (section 9.25). Source: `vgsales events`,
`reports/event_forecasts.md`.

| Fold | Scores | Excesses | Shape | 95% interval | p, exponential tail | Excesses at the scale floor |
|---|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | | |

Generalized Pareto tail of the calibration scores of the conformal
distribution, which sets its probabilities beyond the largest score (section
9.27). The same report compares the validation scores above the high quantiles
of this tail and of the exponential one with their expected number.

### 7.15 Outcomes of served forecasts

| Rows | Releases | RMSLE | Coverage | Miss rate bounds | $\mathrm{LR}_{uc}$ p |
|---|---|---|---|---|---|
| Results to be filled once a service is in use and the sales of its requests are known | | | | | |

Source: `vgsales reconcile --log <path>`, `reports/reconciliation.md`, with
the status of every logged forecast, the lead times and the scores by bundle
(section 12.4).

### 7.16 Treatments of incomplete sales

| Model | Half-life | Treatment | RMSLE (fold mean $\pm$ sd) | Mean log error | Wilcoxon p vs final | In 90% set |
|---|---|---|---|---|---|---|
| Results to be filled from a full run | | | | | | |

Each fold censors its latest training years artificially, with recorded
sales equal to the share $1 - 2^{-a/h}$ of final sales for a release of age
$a$, and fits the censored models with the final sales of every release
(`complete`), with the recorded sales taken as final (`final`), without the
censored releases (`dropped`) and with the recorded sales as lower bounds
(`censored`), section 7.9. Source: `vgsales censoring`,
`reports/censoring_comparison.md`.

## 8. Ethical considerations

- Data. The rows describe products and companies, not people. The sales
  figures are third-party estimates collected by web scraping; their use is
  subject to the terms of the source.
- Feedback. Forecasts that inform budgets can confirm themselves: titles
  forecast to sell little receive less support and then sell little. New
  publishers and developers receive the prior of the target encoder and the
  embedding of rare categories, which tends to place them near the average
  of earlier releases rather than reflect their own plans. Forecasts for
  such releases should be read with this in mind and with the
  `unseen_categories` field of the response.
- Selection. Tracking favours commercially visible releases, so the model
  describes the market as VGChartz records it. Using it to compare
  established and small studios inherits this bias.

## 9. Caveats and recommendations

1. Read the interval, not only the point. On the original scale the point
   forecast estimates the geometric mean of $1 + y$ minus one, which is
   below the conditional mean (section 6), and errors are large for the
   best-selling titles. Volumes summed over a slate of releases should use
   smeared forecasts (`target.retransform: smearing`), whose total is
   calibrated on the latest training years (section 6.5), and the interval
   of such a total should come from `vgsales slate` (section 9.13): releases
   of one year share market conditions, so summing their intervals, or
   drawing them independently, understates the uncertainty of the total.
2. Coverage is guaranteed only under exchangeability of the calibration
   years and the forecast years. Check the holdout coverage by year and by
   console generation before use, and expect under-coverage after a market
   shift. When the interval report shows the weighted intervals with a small
   effective calibration size or a large unbounded share, the forecast years
   differ strongly from the calibration years. When adaptive conformal
   intervals stay close to the nominal level over the years while split
   conformal intervals do not, coverage shifts between consecutive years.
   Update the level of the served bundle with `vgsales bundle
   --update-level` as soon as the sales of a later release year are known,
   with a step size that the year-by-year evaluation supports, and rebuild
   the bundle on the latest years when its level moves far from $\alpha$ or
   its steps are clipped (section 12.1).
3. Forecasts made before reviews and ports are known are less accurate than
   the cross-validated scores of the full model suggest; the `launch_day`
   ablation gives the expected loss.
4. Monitor inputs and predictions with `vgsales drift`, which flags a column
   when its population stability index reaches 0.1 (moderate) or 0.25
   (major) and its Holm-adjusted test rejects at the 5% level. Use
   `--fail-on` in scheduled jobs, and rebuild the bundle when releases of a
   new console generation or a major shift in the console mix appear.
5. Rebuild the bundle on a newer extract rather than reuse an old one: the
   platform features of a request are computed from the release reference
   stored in the bundle, and consoles released after it have no history.
6. Censored releases in the holdout understate lifetime sales, so holdout
   errors on recent years mix model error with incomplete outcomes. Read the
   bounds on the miss rate for these years: a lower bound well above $\alpha$
   is evidence of undercoverage whatever the releases go on to sell, while
   bounds that contain $\alpha$ leave the question open.
7. Load bundles only from trusted locations and with the library versions
   that wrote them, since joblib unpickles arbitrary objects. A bundle is
   checked against its manifest before it is read (section 12.5); set
   `VGSALES_BUNDLE_KEY` wherever bundles are written and served, so that a
   bundle replaced together with its manifest is refused as well. Build the
   service image with `make docker-bundle`, which fits the bundle inside it.
   The image installs the versions pinned in `constraints/service.txt`, and
   `make docker-check` verifies them; after a change of the pins the bundle
   has to be fitted again.
8. Check that the reports behind a decision share one data, one
   configuration and one environment fingerprint. `vgsales index` notes
   mixed or missing fingerprints, and `/health` returns those of the served
   bundle with its library versions.
9. Treat differences between boosting models that are smaller than their
   seed standard deviation (section 7.7) as ties. Apply a monotone
   constraint only when the comparison of section 7.6 shows no loss of
   accuracy. Prefer a normalized bundle when the coverage of split conformal
   intervals varies across genres or console generations and the normalized
   intervals reduce that variation at a similar interval score, with the link
   of its scale model that `vgsales intervals --scale-links` supports.
10. Select a combination like any other model, by its fold scores against
    its components. When the stacked weights reported for each fold change
    markedly from one fold to the next, prefer equal weights.
11. Read forecasts for first entries and for titles whose franchise the
    key does not recognise as forecasts without franchise history; for
    sequels, the forecast leans on the sales of earlier entries in the
    training years.
12. Check coverage across the range of the forecast (section 9.12) before
    relying on the interval of a very large or a very small forecast. When
    the coverage of the served method falls in the highest or the lowest
    forecast bins, prefer a method whose width depends on the release, such
    as normalized intervals, if its interval score is similar.
13. Set a production quantity at the critical fractile of the actual costs,
    not at the point forecast, which ignores them. Prefer the rule with the
    lowest cost on the folds at that fractile and an in-stock rate close to
    it. When the Student-t degrees of freedom are small, the Gaussian and
    Student-t quantiles differ most at fractiles far from 0.5, so the choice
    between them should follow the comparison at the fractile in use. The
    costs of a few large releases dominate every rule, and folds are few, so
    small differences in cost are not evidence.
14. Read the coverage simulation (section 7.12) as a check of the
    implementations. It shows the coverage the methods attain when the
    calibration and forecast years are exchangeable and how much it falls
    after a change of the residual scale, not the coverage to expect on
    future release years.
15. Prefer the recalibrated distribution to its base distribution when it
    lowers $\mathrm{CRPS}_K$ on the folds and flattens the PIT. Levels of
    the interval bounds that move in the same direction in every fold point
    to a biased median, and an asymmetric shift to skewed residuals, which
    the mixture density network can represent directly. When the effective
    number of components stays close to one and the quartile skewness close
    to zero, the mixture adds little to the Student-t distribution.
16. Read a rejection of the Kupiec test on the holdout as evidence that
    the served intervals miss their nominal rate on recent years, and
    prefer a method whose out-of-fold backtests do not reject. When only
    the independence test rejects, misses cluster in time: expect runs of
    undercoverage after a market shift and update the working level of the
    bundle as soon as a year of sales is known (caveat 2).
17. When a quantity rule dominates the point forecast in the Murphy diagram
    at a fractile, it is preferable for every cost structure consistent with
    that fractile, so the choice does not rest on the linear cost. When the
    curves cross, compare the rules over the range of quantities where the
    costs of the business are concentrated before choosing one.
18. Prefer the conformal predictive distribution when the parametric PIT
    tests reject and its own does not: its calibration assumes no family. A
    median score of the same sign in every fold shows a point model that is
    biased on later years, which a refit on recent years should reduce. The
    quantiles at the outermost levels rest on a few calibration releases and
    should not set quantities on their own.
19. Use the quantile average when its $\mathrm{CRPS}_K$ on the folds is below
    that of its best component. When its weights concentrate on one
    component, use that component, which is simpler to explain.
20. Use the probability of exceeding a volume only where `vgsales events`
    shows a positive skill at that volume and a reliability curve inside its
    consistency band. At volumes that few releases reach, neither can be
    established, and a probability below the outermost level of the grid (5%
    by default) reflects the assumed form of the tail.
21. When the model confidence set holds several models, prefer the one that is
    simpler to explain and cheaper to refit. A selected model outside the set
    needs a reason other than its accuracy.
22. Read the shape of the fitted tail with its interval. When the interval
    contains zero, the fitted and the exponential tail are both compatible
    with the calibration years, and the difference between their probabilities
    at a volume is a measure of what is not known there. When a large share
    of the excesses has its scale at the floor, do not use the probabilities
    beyond the largest score before the scale model is refitted with
    `intervals.scale_link: log` (section 9.7).
23. Switch on the forecast log before the service is used for a decision, since
    a forecast that was not recorded cannot be scored later, and reconcile it
    with every new extract. The log names planned releases and needs the
    access rights of confidential data.
24. Fit a censored model (section 6.9) only when the training years reach
    into the censoring window, and only when the comparison of section 7.9
    shows a lower error than taking the recorded sales as final at every
    half-life of the sales rate that is plausible for the releases in
    question. Under cumulative sales the two treatments err in opposite
    directions, which the sign of their mean log error shows, so neither is
    unbiased, and the comparison rests on an assumed sales curve.
25. Use the intervals over overlapping groups (section 9.28) to check
    whether a single interval method covers the genres, console generations
    and forecast ranges at once. Coverage is guaranteed only in the groups
    with their own coefficient, which the interval report lists, and the
    served bundle does not offer these intervals.

## References

Arrow, K. J., Harris, T., and Marschak, J. (1951). Optimal inventory
policy. Econometrica, 19(3), 250-272.

Barnwal, A., Cho, H., and Hocking, T. (2022). Survival regression with
accelerated failure time model in XGBoost. Journal of Computational and
Graphical Statistics, 31(4).

Bates, J. M. and Granger, C. W. J. (1969). The combination of forecasts.
Operational Research Quarterly, 20(4), 451-468.

Bishop, C. M. (1994). Mixture density networks. Technical Report
NCRG/94/004, Aston University.

Bracher, J., Ray, E. L., Gneiting, T., and Reich, N. G. (2021). Evaluating
epidemic forecasts in an interval format. PLOS Computational Biology, 17(2),
e1008618.

Christoffersen, P. F. (1998). Evaluating interval forecasts. International
Economic Review, 39(4), 841-862.

Dimitriadis, T., Gneiting, T., and Jordan, A. I. (2021). Stable reliability
diagrams for probabilistic classifiers. Proceedings of the National Academy
of Sciences, 118(8), e2016191118.

Duan, N. (1983). Smearing estimate: A nonparametric retransformation method.
Journal of the American Statistical Association, 78(383), 605-610.

Ehm, W., Gneiting, T., Jordan, A., and Krüger, F. (2016). Of quantiles and
expectiles: Consistent scoring functions, Choquet representations and
forecast rankings. Journal of the Royal Statistical Society: Series B,
78(3), 505-562.

Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under
distribution shift. Advances in Neural Information Processing Systems 34.

Gibbs, I., Cherian, J. J., and Candès, E. J. (2023). Conformal prediction
with conditional guarantees. arXiv:2305.12616.

Gneiting, T. (2011). Quantiles as optimal point forecasts. International
Journal of Forecasting, 27(2), 197-207.

Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
prediction, and estimation. Journal of the American Statistical Association,
102(477), 359-378.

Gneiting, T. and Ranjan, R. (2011). Comparing density forecasts using
threshold- and quantile-weighted scoring rules. Journal of Business and
Economic Statistics, 29(3), 411-422.

Hansen, P. R., Lunde, A., and Nason, J. M. (2011). The model confidence set.
Econometrica, 79(2), 453-497.

Krawczyk, H., Bellare, M., and Canetti, R. (1997). HMAC: Keyed-hashing for
message authentication. RFC 2104, Internet Engineering Task Force.

Kuleshov, V., Fenner, N., and Ermon, S. (2018). Accurate uncertainties for
deep learning using calibrated regression. Proceedings of the 35th
International Conference on Machine Learning, PMLR 80, 2796-2804.

Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
measurement models. Journal of Derivatives, 3(2), 73-84.

Lange, K. L., Little, R. J. A., and Taylor, J. M. G. (1989). Robust
statistical modeling using the t distribution. Journal of the American
Statistical Association, 84(408), 881-896.

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., and Wasserman, L. (2018).
Distribution-free predictive inference for regression. Journal of the
American Statistical Association, 113(523), 1094-1111.

Manski, C. F. (2003). Partial Identification of Probability Distributions.
Springer.

McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for
heteroscedastic financial time series: An extreme value approach. Journal of
Empirical Finance, 7(3-4), 271-300.

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B.,
Spitzer, E., Raji, I. D., and Gebru, T. (2019). Model cards for model
reporting. Proceedings of the Conference on Fairness, Accountability, and
Transparency (FAT* '19), 220-229.

Tobin, J. (1958). Estimation of relationships for limited dependent
variables. Econometrica, 26(1), 24-36.

Vovk, V. (2012). Conditional validity of inductive conformal predictors.
Proceedings of the Asian Conference on Machine Learning, PMLR 25, 475-490.

Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a
Random World. Springer.
