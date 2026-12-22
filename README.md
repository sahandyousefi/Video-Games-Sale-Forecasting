# Pre-release Forecasting of Video Game Sales

[![CI](https://github.com/sahandyousefi/Video-Games-Sale-Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/sahandyousefi/Video-Games-Sale-Forecasting/actions/workflows/ci.yml)

This repository forecasts the lifetime global unit sales of a video game
release from information available before launch, using the VGChartz 2024
extract published on Kaggle. Models are selected and scored on release years
they have not seen, forecasts carry conformal prediction intervals and full
predictive distributions that are scored by the cost of the production
decisions they support, and the selected model is served over HTTP with
input and prediction drift monitoring. The code is a tested Python package,
`vgsales`, with a command-line interface. The methods are specified in
[`docs/methodology.md`](docs/methodology.md), the served model is
described in [`docs/model_card.md`](docs/model_card.md), and
[`docs/model_validation.md`](docs/model_validation.md) summarizes its
validation in the structure of the supervisory guidance on model risk
management, with acceptance criteria and open findings.

## Motivation

Publishers, platform holders and investors commit production and marketing
budgets before a title is released, when its sales can only be estimated
from its attributes and from the history of comparable releases. Three
properties of the data make this estimate hard and make naive validation
misleading:

1. Unit sales have a heavy right tail. A few titles account for a large
   share of all units, so squared error in units is dominated by them.
2. The market is not stationary. Console generations, the shift to digital
   distribution and changes in which titles are tracked alter the sales
   distribution over time, so a random split overstates accuracy on future
   releases.
3. Tracking is selective. Sales are recorded for 29.6% of the 64,016 rows,
   and a missing value means that the title was not tracked, not that it
   sold nothing.

The project started as a Kaggle notebook, kept unchanged as
[`notebooks/00_original_exploration.ipynb`](notebooks/00_original_exploration.ipynb).
An audit of that notebook, recorded under Known issues in
[`ROADMAP.md`](ROADMAP.md), found that its reported scores could not be
trusted: the regional sales columns, whose sum is the target, were used as
features; rows without recorded sales were set to zero; an integer cast
truncated the target to whole millions and the frequency encodings to zero;
and shuffled splits let later releases inform predictions of earlier ones.
The present version redefines the task so that each of these errors is
excluded by construction and covered by tests.

## Problem definition

| Element | Definition |
|---|---|
| Unit of observation | One release of a title on one console |
| Target | Lifetime global sales $y$ in millions of units (`total_sales`), modelled as $z = \log(1 + y)$ and back-transformed as $\hat y = e^{\hat z} - 1$ |
| Sample | Rows with observed sales only; every forecast is conditional on the title being tracked |
| Inputs | Console, genre, publisher, developer, release date, the release footprint of the title across consoles, the earlier entries of its franchise, and the critic score with a missingness indicator |
| Excluded | Regional sales (components of the target) and `last_update` (post-release); a guard at the start of every model pipeline rejects them |
| Holdout | The latest 3 release years with observed sales, read once to score the selected model |
| Model selection | Expanding-window cross-validation over the 5 preceding release years, with titles purged across every time boundary and all encoders fitted inside the training folds |
| Primary metric | RMSLE, the root mean squared error of $\hat z$; errors in units are reported alongside |

## Methods

| Component | Implementation | Reference |
|---|---|---|
| Baselines | Global median, genre-by-console median, ridge regression | |
| Encoders | Frequency encoding and a temporal target encoder that uses strictly earlier release years with shrinkage, for publisher, developer and franchise | |
| Franchise history | Franchise key inferred from the title (subtitles, editions and sequel numbering removed); number of earlier entries, years since the latest entry, sequel indicator | |
| Gradient boosting | XGBoost, LightGBM with native categorical splits, CatBoost with ordered target statistics in release order; rounds chosen by early stopping on an inner temporal fold; optional monotone constraints by input column | Chen and Guestrin (2016); Ke et al. (2017); Prokhorenkova et al. (2018) |
| Censored sales | Censored Gaussian regression with a ridge penalty and XGBoost with the accelerated failure time loss, which take the recorded sales of releases inside the censoring window as lower bounds; comparison with taking these sales as final and with dropping the releases, on folds whose latest training years are censored artificially | Tobin (1958); Barnwal et al. (2022) |
| Neural network | Entity-embedding MLP in PyTorch with AdamW, dropout, learning-rate scheduling and seeded training | Guo and Berkhahn (2016) |
| Forecast combination | Equal weights, and stacked weights on the simplex fitted to inner-fold forecasts, of ridge, LightGBM and CatBoost | Bates and Granger (1969); Wolpert (1992); Breiman (1996) |
| Non-stationarity and retransformation | Exponential recency weights with a half-life selected on the folds; smearing retransformation to units from out-of-sample residuals | Duan (1983) |
| Model comparison | Identical folds for all models, paired Wilcoxon signed-rank tests with Holm adjustment; model confidence set on the out-of-fold releases with titles resampled; champion and challenger compared on the holdout by a paired bootstrap over titles; seed stability, feature group ablation and monotonicity checks | Wilcoxon (1945); Holm (1979); Hansen et al. (2011); Efron and Tibshirani (1993) |
| Hyperparameter search | Optuna TPE on the cross-validation folds with median pruning | Akiba et al. (2019) |
| Prediction intervals | LightGBM quantile regression; split, Mondrian, weighted and normalized conformal intervals; conformal intervals with coverage over overlapping groups (genre, console generation, range of the forecast); conformalized quantile regression; adaptive conformal inference over release years; coverage by release year, genre and console generation with Wilson intervals, and across the range of the forecast with a chi-square test; interval score; likelihood ratio backtests of the miss rate and of clustered misses in order of release; bounds on the miss rate of releases whose sales are incomplete | Koenker and Bassett (1978); Vovk et al. (2005); Lei et al. (2018); Romano et al. (2019); Tibshirani et al. (2019); Gibbs and Candès (2021); Gibbs et al. (2023); Gneiting and Raftery (2007); Kupiec (1995); Christoffersen (1998); Manski (2003) |
| Predictive distributions | Gaussian and Student-t distributions of log sales with a fitted scale, the Student-t degrees of freedom estimated by maximum likelihood on recent years, and their recalibration by the empirical quantile function of the PIT on recent years; quantile grids from LightGBM and from a multi-quantile entity-embedding network with non-crossing outputs; a mixture density network on the same embeddings; split conformal predictive distributions with a finite-sample calibrated PIT under exchangeability; quantile averages with equal or stacked weights; CRPS in closed form, on the grid and weighted towards the tails, PIT histograms with uniformity tests | Harvey (1976); Lange et al. (1989); Kuleshov et al. (2018); Koenker and Bassett (1978); Bishop (1994); Vovk et al. (2020); Lichtendahl et al. (2013); Gneiting and Raftery (2007); Gneiting and Ranjan (2011); Jordan et al. (2019) |
| Event forecasts | Probability that a release exceeds a sales volume from every predictive distribution, scored on the folds by the Brier score against the event frequency of the training years, with its CORP decomposition and reliability diagrams; generalized Pareto tail of the calibration scores for very large volumes, backtested against an exponential tail | Brier (1950); Dimitriadis et al. (2021); Pickands (1975); McNeil and Frey (2000) |
| Decision costs | Production quantities at the critical fractile of each predictive distribution, scored by the realized newsvendor cost on the folds against the point forecast with and without a one-sided conformal markup; Murphy diagrams and dominance over every scoring function consistent for the quantile | Arrow et al. (1951); Gneiting (2011); Ehm et al. (2016) |
| Coverage simulation | Monte Carlo coverage of split, Mondrian, normalized and adaptive conformal intervals and of the conformal predictive distribution on data with a known generating process, against the finite-sample expectation, with and without a shift of the residual scale | Vovk (2012); Gibbs and Candès (2021) |
| Slate forecasts | Monte Carlo distribution of the total units of the releases of one year, with a year effect shared by those releases whose variance is a moment estimate from out-of-sample residuals | Searle et al. (1992) |
| Explanations | TreeSHAP importance, dependence plots, additive local explanations, holdout permutation importance with linked columns | Lundberg and Lee (2017); Breiman (2001) |
| Aggregate series | Monthly sales by genre and platform family; seasonal naive, exponential smoothing and a GRU, compared from rolling origins by RMSLE and the mean absolute scaled error | Cho et al. (2014); Hyndman and Koehler (2006) |
| Serving | Bundle of the fitted model with split, Mondrian or normalized conformal intervals and the release reference, verified against a SHA-256 manifest, optionally signed with HMAC-SHA256, before it is unpickled; working level updated by the adaptive conformal rule from the sales of later release years; FastAPI service with single and batch endpoints and an optional forecast log; non-root Docker image with pinned library versions | Gibbs and Candès (2021); Krawczyk et al. (1997) |
| Monitoring | Population stability index, Kolmogorov-Smirnov and chi-square tests with Holm adjustment, on inputs and predictions; scores, coverage and backtests of logged forecasts once their sales are known | |
| Tracking and provenance | Optional MLflow runs and model registry; SHA-256 fingerprints of the extract, the configuration and the Python and library versions in every report and bundle | |

## Results

Results to be filled from full runs on the VGChartz extract. The extract is
not redistributed with this repository, and the environments in which the
pipeline was developed and tested use the seeded synthetic generator, whose
numbers describe the generator rather than the market. The tables below
list what a full run reports and where.

### Cross-validated comparison on the development years

| Model | RMSLE, fold mean (sd) | RMSLE, pooled | RMSE, pooled (millions) | Holm-adjusted p vs best |
|---|---|---|---|---|
| Results to be filled from a full run | | | | |

Source: `vgsales evaluate`, written to `reports/cv_comparison.md`. The
comparison includes the equal-weight and stacked combinations, with the
stacked weights of every fold, and the 90% model confidence set.

### Holdout performance of the selected model

| Holdout rows | RMSLE | RMSE (millions) | Interval coverage (nominal 90%) | Mean interval width (log scale) |
|---|---|---|---|---|
| All | Results to be filled from a full run | | | |
| Uncensored | | | | |

Source: `vgsales bundle --model <name>`, written to
`reports/bundle_<name>.md` with the coverage by release year, the bounds on
the miss rate of all rows and the backtests of the interval misses.

### Further analyses

| Analysis | Command | Report |
|---|---|---|
| Holdout score of a refitted model | `vgsales train --model <name>` | `reports/holdout_<name>.md` |
| Challenger against the served model, with title-group bootstrap intervals | `vgsales challenge --challenger <name>` | `reports/challenge_<champion>_vs_<name>.md` |
| Spread of fold scores and holdout forecasts across random seeds | `vgsales seeds` | `reports/seed_stability.md` |
| Interval methods and predictive distributions on the folds, coverage across the range of the forecast, backtests of the interval misses, links of the scale model, and adaptive against split conformal coverage year by year | `vgsales intervals --scale-links` | `reports/interval_comparison.md` |
| Totals of the releases of each validation year, with and without a shared year effect | `vgsales slate` | `reports/slate_forecasts.md` |
| Newsvendor costs of quantities set at critical fractiles by the predictive distributions, with Murphy diagrams against the point forecast | `vgsales decisions` | `reports/decision_costs.md` |
| Probability of exceeding fixed sales volumes, with Brier skill, decomposition and reliability diagrams, and the tail models behind the largest volumes | `vgsales events` | `reports/event_forecasts.md` |
| Finite-sample coverage of the conformal methods on simulated data | `vgsales simulate` | `reports/simulation/coverage_simulation.md` |
| Working level of a saved bundle updated from the sales of later release years | `vgsales bundle --update-level` | `reports/bundle_levels_<name>.md` |
| Outcomes of served forecasts from a forecast log and a later extract | `vgsales reconcile --log <path>` | `reports/reconciliation.md` |
| Half-life of recency weights on the folds | `vgsales recency` | `reports/recency_selection.md` |
| Feature group ablation and launch-day variant on the folds | `vgsales ablation --model <name>` | `reports/ablation_<name>.md` |
| Boosting models with and without a non-decreasing critic score effect, with the monotonicity of their prediction paths | `vgsales monotone` | `reports/monotone_comparison.md` |
| Treatments of incomplete sales (final sales, recorded sales taken as final, censored releases dropped, censored likelihood) on artificially censored folds | `vgsales censoring` | `reports/censoring_comparison.md` |
| SHAP and permutation importance | `vgsales explain --holdout` | `reports/shap_importance.md` |
| Monthly series forecasters | `vgsales series` | `reports/series_comparison.md` |
| Drift of the holdout years | `vgsales drift` | `reports/drift_report.md` |

Example reports generated from synthetic data, which show the format of each
report, are in [`reports/examples/`](reports/examples/).

## Reproducing the analysis

### Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/sahandyousefi/Video-Games-Sale-Forecasting.git
cd Video-Games-Sale-Forecasting
python -m pip install -e ".[dev]"      # core package, tests and linting
python -m pip install -e ".[dev,all]"  # all optional dependencies
```

Heavy libraries are optional extras, and models or commands whose library is
missing are skipped with a note:

| Extra | Installs | Needed for |
|---|---|---|
| `gbm` | XGBoost, LightGBM, CatBoost | Boosting models and their combinations, quantile regression on interval levels and on a grid, conformalized quantile regression, the default point model of the conformal methods |
| `dl` | PyTorch | Entity-embedding MLP, multi-quantile and mixture density networks, GRU series model |
| `tune` | Optuna | `vgsales tune` |
| `explain` | SHAP, matplotlib | `vgsales explain` |
| `track` | MLflow | Experiment tracking and model registry |
| `serve` | FastAPI, uvicorn, pydantic | `vgsales serve` |
| `viz` | matplotlib, seaborn | Figures and notebooks |

### Data

With the Kaggle CLI configured:

```bash
kaggle datasets download -d asaniczka/video-game-sales-2024 -p data/raw --unzip
```

The pipeline reads `data/raw/vgchartz-2024.csv`. Source, schema, coverage
and limitations are documented in [`data/README.md`](data/README.md).

### Pipeline

All settings are in [`configs/default.yaml`](configs/default.yaml). A full
run, with LightGBM as an example of the selected model:

```bash
vgsales evaluate                                 # compare all models on the folds
vgsales tune --model lightgbm                    # Optuna search, saved to configs/tuned/
vgsales evaluate --tuned                         # compare again with tuned parameters
vgsales recency --tuned                          # half-life of recency weights on the folds
vgsales ablation --model lightgbm --tuned        # refit without each feature group
vgsales monotone --tuned                         # constrained against unconstrained fits
vgsales censoring --tuned                        # treatments of incomplete sales
vgsales train --model lightgbm --tuned           # refit on development years, score holdout
vgsales challenge --challenger lightgbm --tuned  # holdout bootstrap against models.train
vgsales seeds --tuned                            # spread of scores across seeds
vgsales intervals --scale-links                  # interval methods, distributions, adaptive conformal
vgsales slate                                    # slate totals with a shared year effect
vgsales decisions                                # newsvendor costs at critical fractiles
vgsales events                                   # probabilities of exceeding sales volumes
vgsales bundle --model lightgbm --tuned          # serving bundle with holdout coverage
vgsales explain --holdout                        # SHAP and permutation importance
vgsales series                                   # monthly segment forecasters
vgsales drift                                    # drift of the holdout years
vgsales simulate                                 # coverage simulation, reads no extract
```

The forecast combinations evaluated with the other models are set in the
`combination` section, and the interval methods, the number of levels of the
quantile grid, the base distribution of the recalibrated method, the
number of mixture components, the components and weighting of the quantile
average, the link of the scale model, the groups of the intervals over
overlapping groups and the step sizes of adaptive conformal inference in the
`intervals` section. The `censoring` section sets the censored models and the
half-lives of the sales rate under which the treatments of incomplete sales
are compared. The `decisions` section sets the distributions and the
costs of the decision evaluation and the number of thresholds of its Murphy
diagrams, the `events` section the distributions and the sales volumes of
the event forecasts, and the `simulation` section the
generating process and the number of replications of the coverage
simulation. Cross-validation scores of tuned models are optimistic, because
the folds that select the parameters are the folds that score them; the
holdout score is not. Every command also runs on the synthetic generator
with `--synthetic N_TITLES`. Such runs print their scores, labelled as
synthetic, and write reports only to an explicit `--report-dir`:

```bash
vgsales evaluate --synthetic 3000 --models global_median group_median ridge
```

`make reproduce` runs the steps above except the search and the simulation,
in this order, and ends with `vgsales index`, which writes
`reports/index.md`: every report in pipeline order with its data source,
package version, creation time and the SHA-256 fingerprints of the extract,
of the configuration and of the environment it was computed from. The index
flags a directory whose reports come from more than one extract,
configuration or environment. It needs all extras (`make install-all`).
`MODEL` and `CHAMPION` choose the selected model and the model it is
compared with, `TUNED=--tuned` applies saved parameters, and
`SYNTHETIC=N_TITLES` runs the pipeline on the generator, with models saved
under a `synthetic_` prefix:

```bash
make reproduce MODEL=lightgbm TUNED=--tuned
make reproduce MODEL=lightgbm SYNTHETIC=3000 REPORT_DIR=reports/synthetic
```

### Serving

```bash
vgsales bundle --model ridge --interval-method mondrian
vgsales serve --bundle models/ridge_bundle.joblib
curl -X POST http://127.0.0.1:8000/predict \
    -H "Content-Type: application/json" \
    -d '{"title": "Orbit Harvest", "console": "PS4", "genre": "Action",
         "publisher": "Ubisoft", "release_date": "2023-11-14"}'
```

The bundle carries the interval method of `intervals.bundle_method`, or of
`--interval-method`: split conformal intervals of constant log width,
Mondrian intervals with one conformal quantile per category of
`intervals.mondrian_by`, or normalized intervals whose width follows a
fitted model of the residual scale. The response names the interval method
and holds the point forecast `prediction` and the interval bounds `lower`
and `upper` in millions of units, the nominal coverage, the half-width of
the interval on the modelling scale, and the categories of the request that
were not seen in fitting. A Mondrian forecast adds its category and whether
the category fell back to the pooled quantile; a normalized forecast adds
its predicted residual scale. `POST /predict/batch` forecasts up to 1,000
releases together, so that the releases of one title on several consoles
count each other in the platform features, and `GET /health` reports the
model, the interval method, the working level of the intervals with the
history of its updates, the fitting years, the calibration years, and the
fingerprints and library versions of the fit. Loading a bundle under
other library versions than those it records raises a warning. Invalid
requests are answered with status 422 and one entry per failed check.

Once the sales of release years after the fitting years are known, the
working level of a saved bundle is updated by the adaptive conformal rule,
one release year at a time, from the releases that are no longer
right-censored. The point model and the calibration scores are kept; the
conformal quantiles are recomputed at the new level, and the history of
levels is stored in the bundle:

```bash
vgsales bundle --model ridge --update-level --gamma 0.25
```

With `--forecast-log` the service appends every request with its forecast
and the identity of the bundle to a JSON lines file, and answers no request
that it cannot record. Once a later extract holds the sales of these
releases, `vgsales reconcile` scores the last forecast of each one made
before its release date, and reports errors, coverage, backtests and the
scores by bundle. The log names planned releases and has to be protected
accordingly:

```bash
vgsales serve --bundle models/ridge_bundle.joblib --forecast-log logs/forecasts.jsonl
vgsales reconcile --log logs/forecasts.jsonl --data data/raw/<later extract>.csv
```

The Docker image fits and serves the bundle with the same library versions
(`LOG_DIR=logs` adds the forecast log):

```bash
make docker-build EXTRAS=serve,gbm
make docker-bundle BUNDLE=models/lightgbm_bundle.joblib BUNDLE_ARGS="--model lightgbm"
make docker-run BUNDLE=models/lightgbm_bundle.joblib
```

`vgsales bundle` writes a manifest next to the bundle,
`<bundle>.manifest.json`, with the SHA-256 digest and the size of the file,
and the bundle is loaded only if it matches, since unpickling runs code. When
the environment variable `VGSALES_BUNDLE_KEY` holds a secret key, the
manifest is signed with HMAC-SHA256 and a bundle loads only with a valid
signature, so a bundle replaced together with its manifest is refused as
well. `make docker-bundle` and `make docker-run` pass the key from the
environment, and `make docker-run` mounts the manifest with the bundle.

The image installs its direct and indirect dependencies at the versions
pinned in [`constraints/service.txt`](constraints/service.txt), so a rebuild
gives the same library versions. `make docker-check` compares the versions
installed in the image with the file through
`vgsales environment --constraints`, and fails when one departs from its pin or
has none. `make constraints UPGRADE=--upgrade` resolves the file again with uv,
after which bundles have to be fitted again in the new image.

### Notebooks and tests

[`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb) describes the target,
coverage by release year, missingness and right-censoring.
[`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb) runs the
pipeline end to end, from the folds to a forecast for a planned release.
[`notebooks/03_intervals.ipynb`](notebooks/03_intervals.ipynb) compares the
interval methods on the folds, checks their coverage by group and across the
range of the forecast, scores the predictive distributions, runs adaptive
conformal inference year by year and updates the level of a serving bundle.
[`notebooks/04_decisions.ipynb`](notebooks/04_decisions.ipynb) compares the
tails of the Gaussian and Student-t predictive distributions, runs the
coverage simulation of the conformal methods and scores the predictive
distributions by the newsvendor cost of the production quantities they set.
[`notebooks/05_recalibration.ipynb`](notebooks/05_recalibration.ipynb)
recalibrates the parametric distributions, backtests the interval misses in
order of release, fits the mixture density network and compares the
quantity rules in Murphy diagrams.
[`notebooks/06_conformal_distributions.ipynb`](notebooks/06_conformal_distributions.ipynb)
builds the conformal predictive distribution, averages it with other
distributions and reads event probabilities and reliability diagrams from
them.
[`notebooks/07_model_risk.ipynb`](notebooks/07_model_risk.ipynb) finds the
models that the out-of-fold releases cannot tell apart, bounds the miss rate
of the intervals when some sales are still to come, reconciles a simulated
forecast log with its outcomes and compares tail models of the calibration
scores. All seven fall back to the synthetic generator when the extract is
absent.

```bash
make check   # ruff check, ruff format --check, mypy and pytest
```

The tests run on synthetic data. Continuous integration runs the core suite
on Python 3.10 and 3.12, with static type checks of the `models` and
`evaluation` subpackages, separate jobs with the boosting, tuning, tracking,
serving and deep learning extras, and a job that builds the image, checks its
library versions against the pins, fits a bundle inside it and queries the
service.

## Repository layout

```
.
|-- .github/workflows/ci.yml   lint, type checks, tests and container build
|-- configs/                   YAML configuration; tuned/ holds tuned parameters
|-- constraints/service.txt    library versions of the service image
|-- data/README.md             source, license, schema, acquisition
|-- docs/                      methodology, model card and model validation summary
|-- notebooks/                 original notebook, EDA, modelling, interval, decision, recalibration, conformal distribution and model risk walkthroughs
|-- reports/                   generated reports; examples/ from synthetic data
|-- src/vgsales/
|   |-- cli/                   command-line interface, one module per group of commands
|   |-- config.py              typed configuration loader
|   |-- dataset.py             raw extract to features, target and holdout
|   |-- provenance.py          SHA-256 fingerprints of the extract and configuration
|   |-- tracking.py            optional MLflow tracking
|   |-- data/                  schema, loading, cleaning, title and franchise keys, splits, series, synthetic data
|   |-- features/              leakage-safe encoders, pre-release and franchise features, windows
|   |-- models/                baselines, boosting, censored regression, combinations, quantile, conformal, group conformal, parametric, recalibrated and mixture distributions, quantile averages, neural/
|   |-- tuning/                search spaces and Optuna search
|   |-- evaluation/            metrics, cross-validation, intervals, distributions, coverage, backtests, decisions, events, reports
|   |-- explain/               TreeSHAP, local explanations, permutation importance
|   |-- monitoring/            drift statistics and reports
|   `-- serving/               model bundle, its manifest, forecast log and FastAPI service
|-- tests/                     unit and integration tests on synthetic data
|-- Dockerfile
|-- Makefile
`-- pyproject.toml
```

## Limitations

The forecasts apply to titles that VGChartz would track, and the sales are
third-party estimates. Releases close to the data snapshot are
right-censored; they are flagged and scored separately, and the miss rate of
their intervals is bounded. Two models take their recorded sales as lower
bounds, under an assumption that cumulative sales violate, and their bias is
measured only under an assumed sales curve; the sales are not corrected by a
model of the sales curve.
The critic score and the multi-platform footprint are only partly known
before release, and the franchise of a title is inferred from its name by
rules that miss some entries. Temporal validation measures accuracy under
the drift that occurred in the past. Split conformal coverage holds only
when the calibration years and the forecast years are exchangeable, and
intervals over overlapping groups guarantee it only in the groups with
enough calibration releases, under the same assumption;
adaptive conformal inference controls the miscoverage averaged over years,
not the coverage of a given year, and an updated bundle reacts to a shift
only after a year of observed sales. Slate totals assume Gaussian errors on
the log scale and a year effect as the only dependence between releases.
The Student-t distribution allows heavy tails but, like the Gaussian, is
symmetric on the log scale. Recalibration corrects the shape of a
distribution on its calibration years marginally, not release by release,
and the mixture density network is not calibrated on recent years. The
calibration of the conformal predictive distribution is marginal and needs
exchangeable years, and a quantile average has no guarantee of its own.
Probabilities of exceeding high volumes rest on few events and on the
assumed or fitted form of the tail. The model confidence set describes
the sampling of titles, not changes of the ranking between years. The
backtests rely on asymptotic distributions and have little power against
weak clustering of misses. The decision evaluation uses linear costs
that are the same for every release, and recorded sales stand in for
demand, which a stock-out would cap; the Murphy diagrams extend the
comparison to other costs at the same fractile but describe one sample
without a test. The coverage simulation checks the implementations on
one generating process, not the market. Section 13 of the methodology
discusses each point.

## References

Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. (2019). Optuna: A
next-generation hyperparameter optimization framework. KDD 2019.

Arrow, K. J., Harris, T., and Marschak, J. (1951). Optimal inventory
policy. Econometrica, 19(3), 250-272.

Barnwal, A., Cho, H., and Hocking, T. (2022). Survival regression with
accelerated failure time model in XGBoost. Journal of Computational and
Graphical Statistics, 31(4).

Bates, J. M. and Granger, C. W. J. (1969). The combination of forecasts.
Operational Research Quarterly, 20(4), 451-468.

Bishop, C. M. (1994). Mixture density networks. Technical Report
NCRG/94/004, Aston University.

Breiman, L. (1996). Stacked regressions. Machine Learning, 24(1), 49-64.

Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.

Brier, G. W. (1950). Verification of forecasts expressed in terms of
probability. Monthly Weather Review, 78(1), 1-3.

Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system.
KDD 2016.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
Schwenk, H., and Bengio, Y. (2014). Learning phrase representations using RNN
encoder-decoder for statistical machine translation. EMNLP 2014.

Christoffersen, P. F. (1998). Evaluating interval forecasts. International
Economic Review, 39(4), 841-862.

Dimitriadis, T., Gneiting, T., and Jordan, A. I. (2021). Stable reliability
diagrams for probabilistic classifiers. Proceedings of the National Academy
of Sciences, 118(8), e2016191118.

Duan, N. (1983). Smearing estimate: A nonparametric retransformation method.
Journal of the American Statistical Association, 78(383), 605-610.

Efron, B. and Tibshirani, R. J. (1993). An Introduction to the Bootstrap.
Chapman and Hall.

Ehm, W., Gneiting, T., Jordan, A., and Krüger, F. (2016). Of quantiles and
expectiles: Consistent scoring functions, Choquet representations and
forecast rankings. Journal of the Royal Statistical Society: Series B,
78(3), 505-562.

Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under
distribution shift. NeurIPS 2021.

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

Guo, C. and Berkhahn, F. (2016). Entity embeddings of categorical variables.
arXiv:1604.06737.

Hansen, P. R., Lunde, A., and Nason, J. M. (2011). The model confidence set.
Econometrica, 79(2), 453-497.

Harvey, A. C. (1976). Estimating regression models with multiplicative
heteroscedasticity. Econometrica, 44(3), 461-465.

Holm, S. (1979). A simple sequentially rejective multiple test procedure.
Scandinavian Journal of Statistics, 6(2), 65-70.

Hyndman, R. J. and Koehler, A. B. (2006). Another look at measures of forecast
accuracy. International Journal of Forecasting, 22(4), 679-688.

Jordan, A., Krüger, F., and Lerch, S. (2019). Evaluating probabilistic
forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu,
T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree.
NeurIPS 2017.

Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica,
46(1), 33-50.

Krawczyk, H., Bellare, M., and Canetti, R. (1997). HMAC: Keyed-hashing for
message authentication. RFC 2104.

Kuleshov, V., Fenner, N., and Ermon, S. (2018). Accurate uncertainties for
deep learning using calibrated regression. ICML 2018.

Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
measurement models. Journal of Derivatives, 3(2), 73-84.

Lange, K. L., Little, R. J. A., and Taylor, J. M. G. (1989). Robust
statistical modeling using the t distribution. Journal of the American
Statistical Association, 84(408), 881-896.

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., and Wasserman, L. (2018).
Distribution-free predictive inference for regression. Journal of the
American Statistical Association, 113(523), 1094-1111.

Lichtendahl, K. C., Grushka-Cockayne, Y., and Winkler, R. L. (2013). Is it
better to average probabilities or quantiles? Management Science, 59(7),
1594-1611.

Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting
model predictions. NeurIPS 2017.

Manski, C. F. (2003). Partial Identification of Probability Distributions.
Springer.

McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for
heteroscedastic financial time series: An extreme value approach. Journal of
Empirical Finance, 7(3-4), 271-300.

Pickands, J. (1975). Statistical inference using extreme order statistics.
Annals of Statistics, 3(1), 119-131.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A.
(2018). CatBoost: Unbiased boosting with categorical features. NeurIPS 2018.

Romano, Y., Patterson, E., and Candès, E. (2019). Conformalized quantile
regression. NeurIPS 2019.

Searle, S. R., Casella, G., and McCulloch, C. E. (1992). Variance
Components. Wiley.

Tibshirani, R. J., Foygel Barber, R., Candès, E. J., and Ramdas, A. (2019).
Conformal prediction under covariate shift. NeurIPS 2019.

Tobin, J. (1958). Estimation of relationships for limited dependent
variables. Econometrica, 26(1), 24-36.

Vovk, V. (2012). Conditional validity of inductive conformal predictors.
Proceedings of the Asian Conference on Machine Learning, PMLR 25, 475-490.

Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a
Random World. Springer.

Vovk, V., Petej, I., Nouretdinov, I., Manokhin, V., and Gammerman, A. (2020).
Computationally efficient versions of conformal predictive distributions.
Neurocomputing, 397, 292-308.

Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics
Bulletin, 1(6), 80-83.

Wolpert, D. H. (1992). Stacked generalization. Neural Networks, 5(2),
241-259.

## License

The code is released under the MIT License (see [`LICENSE`](LICENSE)). The
data are not redistributed; their use is subject to the terms of the Kaggle
dataset page.

## Author

Sahand Yousefi
[GitHub](https://github.com/sahandyousefi) | [LinkedIn](https://www.linkedin.com/in/sahand-yousefi/)
