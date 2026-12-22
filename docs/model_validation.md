# Model validation summary

This document sets out the validation of the forecasting model in the
structure of the United States supervisory guidance on model risk management
(Board of Governors of the Federal Reserve System, OCC and FDIC, 2026; SR 26-2
and OCC Bulletin 2026-13). That guidance superseded SR 11-7 (Board of Governors
of the Federal Reserve System and OCC, 2011) in April 2026 and retains its
three lines of assessment: conceptual soundness, outcomes analysis and ongoing
monitoring. The guidance addresses banking organizations and does not apply to
this project. It is used here as a checklist, because it states what a reader
who relies on a model should be able to verify.

Methods are specified in [`methodology.md`](methodology.md) and the served
model is described in [`model_card.md`](model_card.md). Section numbers with the
prefix M refer to the methodology and with the prefix C to the model card.

## 1. Status and conclusion

| Item | Status |
|---|---|
| Scope | Package `vgsales` 0.1.0: the point models, the interval methods and the served bundle |
| Type of review | Self-assessment by the developer, not an independent validation (finding F2) |
| Conceptual soundness | Assessed, section 4 |
| Outcomes analysis | Analyses implemented and tested on synthetic data; results to be filled from a full run on the VGChartz extract (finding F1) |
| Ongoing monitoring | Procedures implemented, not in operation (section 6) |
| Conclusion | Not validated for use. The design supports the intended use within the limitations of section 8; use is conditional on the acceptance criteria of section 5.2 being met on the extract and on an independent review |

## 2. Model identification and materiality

The guidance defines a model as a complex quantitative method that applies
statistical, economic or financial theories to turn input data into
quantitative estimates. The forecast meets this definition: it estimates the
lifetime unit sales $y$ of a release from attributes $x$ known before release,
with a central $(1 - \alpha)$ prediction interval.

Materiality combines the exposure, that is the weight of the output in business
decisions, with the purpose of the model.

| Dimension | Assessment |
|---|---|
| Purpose | Planning input for portfolio size, production volumes and marketing budgets (C 2.1). No regulatory or financial reporting purpose |
| Exposure | None at present, since the model supports no live decision. It would rise with the volumes and budgets set from the forecast, most of all if quantities were set at the critical fractile without review (M 9.17) |
| Inherent risk: data | High. The target is a third-party estimate observed for 29.6% of the rows, and it is right-censored for recent releases (M 3) |
| Inherent risk: complexity | Moderate. The candidates range from ridge regression to boosting and neural networks, and all are compared with simple baselines |
| Inherent risk: stability | High. The market changes between console generations, so past accuracy is weak evidence on future accuracy (M 13, item 5) |
| Misuse | A point forecast read without its interval, forecasts of titles that VGChartz would not track, and causal readings of scenario differences (C 2.3) |

## 3. Development and use

| Element | Evidence |
|---|---|
| Statement of purpose | M 1 and C 2, including uses that are out of scope |
| Data suitability | Source, license, schema and coverage limits in `data/README.md`; profiling of missingness, coverage by release year and censoring in `notebooks/01_eda.ipynb` |
| Correction of the original analysis | The audit in `ROADMAP.md` lists thirteen defects of the first notebook, among them target leakage through regional sales, missing targets treated as zero, and model selection on the test set. Each is addressed by a listed change |
| Developmental testing | Unit and integration tests on synthetic data with a known generating process, run on every push with Python 3.10 and 3.12 and with the optional libraries; static type checks of the `models` and `evaluation` subpackages |
| Alternatives considered | Medians by genre and console, ridge regression, XGBoost, LightGBM, CatBoost, an entity-embedding network, combinations, and censored ridge and XGBoost models that take incomplete sales as lower bounds (M 6) |
| Selection | Paired comparison on identical expanding-window folds (M 7.3); the holdout is not used for selection or tuning (C 5) |

## 4. Conceptual soundness

Each row gives a design choice, its justification, the evidence that the
package produces on it, and what remains uncertain.

| Choice | Justification | Evidence | Remaining uncertainty |
|---|---|---|---|
| Model $z = \log(1 + y)$ | Sales have a heavy right tail, and errors are closer to proportional than to additive | Metrics on both scales (M 7.1); comparison of naive and smeared forecasts in units (M 6.5) | The back-transformed forecast is not the conditional mean of $y$ |
| Use rows with observed sales only | A missing value means that the title was not tracked; imputing zero distorts the target | Profiling of missingness | Performance on untracked titles is not measurable |
| Exclude regional sales and `last_update` | They do not exist before release, and the regional columns sum to the target | Allowlist of inputs and a guard that rejects these columns in every pipeline, with tests | None known |
| Validate by release year with titles purged | The model is used on later years, and ports of one title share its quality | Expanding-window folds and a holdout of the latest years (M 4) | Few validation years, which share training rows |
| Encode publishers, developers and franchises by shrunken target means of strictly earlier years | High-cardinality categories carry information, and statistics of later years would leak | Tests that later rows do not change earlier features (M 4.5) | New studios receive the prior; franchises are inferred from titles by rules (M 5.3) |
| Recorded sales of releases inside the censoring window as lower bounds | These sales are incomplete, and taking them as final biases the fit of recent releases downward | Censored ridge and XGBoost models (M 6.9), compared with taking the sales as final and with dropping the releases on artificially censored folds (M 7.9) | The censored likelihood assumes that recorded sales carry no information on final sales given the inputs, which cumulative sales violate, and the comparison rests on an assumed sales curve |
| Conformal intervals around the point model | Coverage holds in finite samples without a distributional assumption when the calibration and forecast years are exchangeable | Simulation against the theoretical coverage $k / (n + 1)$ (M 9.16, C 7.12) | Release years are not exchangeable in general; adaptive levels correct the mean miscoverage after the fact (M 9.11) |
| Parametric and quantile distributions for decisions | Quantities and event probabilities need more than one interval | Proper scores, PIT checks, newsvendor costs and Brier scores on the folds (M 9.8, M 9.17, M 9.24, M 9.25); a conformal predictive distribution whose calibration assumes no family (M 9.22) | Probabilities of very large volumes are extrapolations: from an assumed exponential tail for the quantile grids, and from a generalized Pareto tail fitted to a few tens of calibration scores for the conformal distribution (M 9.27) |

Interpretation of the fitted models supports the review of their design.
TreeSHAP and permutation importance show which inputs drive the forecasts (M 10),
the ablation measures what each feature group contributes and what is lost when
reviews and ports are not yet known (M 7.5), and the monotonicity check measures
how often a forecast falls as the critic score rises (M 7.6).

## 5. Outcomes analysis

### 5.1 Analyses

| Question | Analysis | Command | Report |
|---|---|---|---|
| Is the model more accurate than simple alternatives? | Fold and pooled RMSLE with paired signed-rank tests | `vgsales evaluate` | `reports/cv_comparison.md` |
| Which models cannot be told apart from the best one? | Model confidence set on the out-of-fold releases, with titles resampled (M 7.8) | `vgsales evaluate`, `vgsales intervals` | `reports/cv_comparison.md`, `reports/interval_comparison.md` |
| Does accuracy hold on later years? | Holdout of the latest three release years, all and uncensored rows | `vgsales train` | `reports/holdout_<name>.md` |
| Should a challenger replace the served model? | Bootstrap of holdout differences over title groups | `vgsales challenge` | `reports/challenge_<champion>_vs_<name>.md` |
| Do intervals have their nominal coverage, overall and by group? | Coverage by release year, genre, console generation and forecast range; intervals with coverage over these groups at once (M 9.28); Kupiec and Christoffersen backtests | `vgsales intervals`, `vgsales bundle` | `reports/interval_comparison.md`, `reports/bundle_<name>.md` |
| What can be said about coverage on releases whose sales are incomplete? | Bounds on the miss rate that hold whatever these releases go on to sell (M 9.26) | `vgsales bundle` | `reports/bundle_<name>.md` |
| How should incomplete sales enter the fit? | Treatments compared on artificially censored folds by their errors, the sign of their mean log error and the model confidence set (M 7.9) | `vgsales censoring` | `reports/censoring_comparison.md` |
| Are the predictive distributions calibrated and sharp? | CRPS, quantile-weighted CRPS by part of the distribution, PIT | `vgsales intervals` | `reports/interval_comparison.md` |
| Are probabilities of large sales reliable? | Brier score with its decomposition, skill against the frequency of the training years, reliability diagrams; comparison of tail models beyond the largest calibration score (M 9.27) | `vgsales events` | `reports/event_forecasts.md` |
| What does a decision based on the forecast cost? | Newsvendor cost and Murphy diagrams against the point forecast | `vgsales decisions` | `reports/decision_costs.md` |
| Does the uncertainty of a total hold? | Coverage of the total units of each validation year | `vgsales slate` | `reports/slate_forecasts.md` |
| How did the forecasts do that were served? | Scores, coverage and backtests of logged forecasts against a later extract (M 12.4) | `vgsales reconcile` | `reports/reconciliation.md` |
| How much of a difference is noise of the fit? | Refits with several seeds on identical folds | `vgsales seeds` | `reports/seed_stability.md` |

### 5.2 Acceptance criteria

The criteria are fixed before the full run, so that they cannot be adapted to
its results. They apply to the model proposed for use and to the interval
method of its bundle.

| Id | Criterion | Result |
|---|---|---|
| A1 | RMSLE below that of the genre-by-console median on every validation fold | To be filled from a full run |
| A2 | RMSLE on the uncensored holdout rows no higher than the largest fold RMSLE | To be filled from a full run |
| A3 | The Kupiec test does not reject the nominal miss rate at the 5% level, on the pooled out-of-fold rows and on the uncensored holdout rows | To be filled from a full run |
| A4 | No genre, console generation or forecast bin with at least 50 out-of-fold releases whose Wilson interval for coverage lies entirely below $1 - \alpha - 0.05$ | To be filled from a full run |
| A5 | Difference in fold mean RMSLE to the next best model larger than the seed standard deviation; otherwise the simpler model is chosen | To be filled from a full run |
| A6 | Positive Brier skill against climatology at every volume that informs a decision | To be filled from a full run |
| A7 | All reports carry the same data, configuration and environment fingerprints | To be filled from a full run |
| A8 | The model proposed for use belongs to the 90% model confidence set by RMSLE | To be filled from a full run |
| A9 | The test of the settled misses on all holdout rows, censored ones included, does not reject a miss probability of at most $\alpha$ at the 5% level | To be filled from a full run |

A model that replaces a served one must also improve on it on the holdout: the
95% bootstrap interval of the RMSLE difference lies below zero (C 1). With five
folds the smallest two-sided p-value of the signed-rank test is 0.0625, so A1
asks for consistency over the folds and not for significance, and A8 uses the
out-of-fold releases instead of the folds. A3 has limited power when the scored
releases are few, so passing it does not prove calibration, and A9, which counts
only the misses that later sales cannot undo, has less.

## 6. Ongoing monitoring

| Trigger | Measure | Threshold | Response |
|---|---|---|---|
| New batch of releases | Population stability index of each input and of the forecasts, with Holm-adjusted tests (`vgsales drift`) | 0.1 moderate, 0.25 major, with adjusted p below 0.05 | Moderate: review the flagged columns. Major: suspend use for the affected releases and rebuild the bundle. `--fail-on` stops a scheduled job at the chosen level |
| Sales of a later release year observed | Miscoverage of the year and working level (`vgsales bundle --update-level`) | Any difference from $\alpha$ moves the level; a clipped step is flagged | Update the level each year; rebuild the bundle when a step is clipped |
| Sales of served forecasts known in a new extract | Errors, coverage and backtests of the logged forecasts (`vgsales reconcile`) | Kupiec test on the uncensored releases rejects at the 5% level, or RMSLE above the largest fold RMSLE | Compare the requested releases with the holdout; update the level or rebuild the bundle when both show the same change |
| New extract | Holdout scores and backtests of a refitted bundle against the served one (`vgsales challenge`) | Criteria of section 5.2 | Replace, keep or redevelop |
| New console generation | Share of requests with categories not seen in fitting, returned with every response | Any unseen console | Treat the forecast as outside the validated range until the bundle is rebuilt |
| Change of library versions | Environment fingerprint recorded in the bundle; pins of the service image (`make docker-check`) | Any difference, which raises a warning on loading, or a departure from a pin, which fails the build job | Refit the bundle in the new environment |

Lifetime sales accumulate over years. Outcomes are therefore known with a long
delay, and input drift is the only early signal. Drift of the inputs does not
imply a loss of accuracy, and a change in the relation between attributes and
sales can occur without it. A full review should follow every new extract and
at least every new console generation.

## 7. Governance and controls

| Control | Implementation | Gap |
|---|---|---|
| Documentation | Methodology, model card, data description, this summary and the docstrings of each module | None known |
| Change control | Version history of the repository; linting, static type checks and tests on every push; completed and open items in `ROADMAP.md` | Changes are not reviewed by a second person; the type checks do not yet cover every subpackage |
| Reproducibility | Typed and validated configuration, fixed seeds, SHA-256 fingerprints of data and configuration, recorded library versions, pinned versions in the service image (M 12.3), `make reproduce` | The versions of the analysis environment are recorded but not pinned |
| Inventory | `vgsales index` lists the reports with their fingerprints; optional MLflow tracking registers trained models | No inventory of downstream uses |
| Access | Service image runs as a non-root user; requests are validated and limited in size; bundles are checked against a SHA-256 manifest, signed with a key from the environment when one is set, before they are unpickled (M 12.5) | The service has no authentication |
| Record of forecasts | Optional log of every request with its forecast and the identity of the bundle (M 12.4); a forecast that cannot be recorded is not returned | Off by default; access rights and retention of the file are left to the operator |
| Roles | One developer, who is also the author of this summary | No separation between development, validation and use |

### Third-party products

The guidance extends to data and software obtained from others.

- Data. The extract is collected from VGChartz and distributed on Kaggle. The
  method behind the sales estimates is not published in detail, so their error
  cannot be assessed here. The loader checks schema, types and ranges, and the
  fingerprint detects a changed file, but neither checks the estimates.
- Software. Estimators come from scikit-learn, XGBoost, LightGBM, CatBoost and
  PyTorch. They are tested through the behaviour of the package on synthetic
  data, not at source level. The conformal methods, the scores and the tests
  are implemented in the package and checked against closed forms, enumeration
  or simulation.

## 8. Findings

Severity is high when the finding prevents use, medium when it limits the use,
and low when it is an improvement. Identifiers are kept when a finding is
closed.

| Id | Finding | Severity | Remediation |
|---|---|---|---|
| F1 | No results on the VGChartz extract are recorded, so no acceptance criterion has been assessed | High | Run `make reproduce` on the extract and fill section 5.2 and C 7 |
| F2 | The validation was carried out by the developer. Effective challenge requires reviewers who are independent of the development | High | Review by a person who did not build the model, starting from section 4 and the criteria of section 5.2 |
| F3 | The model is fitted on tracked titles only and its error on other titles is unknown | Medium | Restrict use to titles that VGChartz would track (C 2.3) |
| F4 | Lifetime sales of recent releases are understated. Censored rows are flagged, the miss rate is bounded without assumptions on their later sales (M 9.26), and censored models take the recorded sales as lower bounds (M 6.9). Their likelihood assumes that recorded sales carry no information on final sales, which cumulative sales violate, so they correct the downward bias only partly and can overshoot | Medium | Compare the treatments with `vgsales censoring` at plausible half-lives of the sales rate (M 7.9) before fitting on censored years; read uncensored holdout rows and the bounds first; a model of the sales curve would remove the assumption |
| F5 | Coverage guarantees need exchangeability between calibration and forecast years | Medium | Update the working level each year; check coverage by year before use |
| F6 | Few validation years limit every test across folds | Medium | Report intervals and the smallest attainable p-values, and treat tests as descriptive |

Closed findings:

| Id | Finding | Severity | Resolution |
|---|---|---|---|
| F7 | The service recorded no forecasts, so served forecasts could not later be compared with outcomes | Medium | Closed on 2026-12-17 by the forecast log of the service and `vgsales reconcile` (M 12.4). The log has to be switched on |
| F9 | Library versions were not pinned, so a rebuild could differ from the recorded results | Low | Closed on 2026-12-19 by `constraints/service.txt`, which the service image installs and continuous integration checks (M 12.3) |
| F8 | Bundles are pickled and execute code on loading, and nothing checked a file before it was loaded | Low | Closed on 2026-12-21 by a SHA-256 manifest written next to every bundle and verified before the file is unpickled, signed with HMAC-SHA256 when `VGSALES_BUNDLE_KEY` is set (M 12.5). Without the key a bundle replaced together with its manifest is not detected (C 9, item 7) |

## References

Board of Governors of the Federal Reserve System and Office of the Comptroller
of the Currency (2011). Guidance on Model Risk Management. SR Letter 11-7 and
OCC Bulletin 2011-12, 4 April 2011. Superseded in April 2026.

Board of Governors of the Federal Reserve System, Office of the Comptroller of
the Currency and Federal Deposit Insurance Corporation (2026). Revised Guidance
on Model Risk Management. SR Letter 26-2 and OCC Bulletin 2026-13, 17 April
2026. https://www.federalreserve.gov/supervisionreg/srletters/sr2602.htm

Christoffersen, P. F. (1998). Evaluating interval forecasts. International
Economic Review, 39(4), 841-862.

Dimitriadis, T., Gneiting, T. and Jordan, A. I. (2021). Stable reliability
diagrams for probabilistic classifiers. Proceedings of the National Academy of
Sciences, 118(8), e2016191118.

Hansen, P. R., Lunde, A. and Nason, J. M. (2011). The model confidence set.
Econometrica, 79(2), 453-497.

Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement
models. Journal of Derivatives, 3(2), 73-84.

Manski, C. F. (2003). Partial Identification of Probability Distributions.
Springer.

McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for
heteroscedastic financial time series: an extreme value approach. Journal of
Empirical Finance, 7(3-4), 271-300.

Mitchell, M., Wu, S., Zaldivar, A., Barnes, P., Vasserman, L., Hutchinson, B.,
Spitzer, E., Raji, I. D. and Gebru, T. (2019). Model cards for model reporting.
Proceedings of the Conference on Fairness, Accountability, and Transparency,
220-229.
