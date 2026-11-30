# Methodology

This document describes the forecasting task, the validation design, the
models and the uncertainty, explanation and monitoring methods implemented in
the `vgsales` package. Module paths refer to `src/vgsales/`. Default values
are those of `configs/default.yaml`.

## 1. Problem statement

The task is pre-release forecasting: given the attributes of a title that are
known at or before its release date (platform, genre, publisher, developer,
release date, release footprint across platforms and, where available, the
critic score), predict the lifetime global unit sales of the title on one
platform. The intended use is planning before launch, so every model input
must be available at that time, and every evaluation must score forecasts of
releases that the model has not seen, made from data that precede them.

The data are the VGChartz 2024 extract published on Kaggle (64,016 rows, one
row per title and console; see `data/README.md`). Sales are recorded for
29.6% of the rows. A missing value means that the title was not tracked, not
that it sold nothing, so the models are fitted and evaluated on tracked rows
only and every forecast is conditional on a title being tracked.

## 2. Notation

| Symbol | Meaning |
|---|---|
| $i$ | a row, that is a (title, console) pair |
| $y_i \ge 0$ | observed lifetime sales of row $i$, millions of units (`total_sales`) |
| $z_i = \log(1 + y_i)$ | modelling-scale target |
| $x_i$ | pre-release features of row $i$ |
| $t_i$ | release year of row $i$ |
| $g_i$ | title key of row $i$, shared by the ports of one title |
| $s$ | snapshot date of the extract |
| $\hat z(x)$, $\hat y(x) = e^{\hat z(x)} - 1$ | prediction on the modelling and original scales |
| $\alpha$ | nominal miscoverage of a prediction interval |

## 3. Sample definition

`vgsales.dataset.prepare_dataset` turns the raw extract into the modelling
rows in four steps.

1. Schema coercion (`data.loading`): every column is parsed to its schema
   type, and values outside their range (critic scores outside $[0, 10]$,
   negative sales) are rejected.
2. Cleaning (`data.cleaning`): text is normalised, rows without `total_sales`
   are dropped and exact duplicates are removed. No input is imputed at this
   stage; imputation is a fitted step of the preprocessing pipeline.
3. Release scope (`data.temporal`): rows without a release date, outside the
   configured release years or released after the snapshot are removed. The
   snapshot $s$ is the latest `last_update` unless configured; this is the
   only use of `last_update`.
4. Right-censoring: sales are cumulative up to $s$, so a title released at
   $r$ has accumulated sales over $[r, s]$ only. Rows with
   $r > s - w$, where $w$ is `data.censoring_window_years` (2), are flagged as
   censored. They are kept, because they are the most recent evidence, and
   evaluation reports scores on all rows and on uncensored rows separately.

Regional sales (`na_sales`, `jp_sales`, `pal_sales`, `other_sales`) are
components of the target and `last_update` is a post-release date. These
columns form `data.schema.LEAKAGE_COLUMNS`. The feature builder reads an
explicit allowlist of inputs, and the first step of every model pipeline
(`features.pipeline.LeakageGuard`) rejects a frame that contains the target
or any of these columns.

## 4. Validation design

### 4.1 Holdout of the latest release years

Let $T$ be the latest release year with observed sales and $h$ the value of
`split.holdout_years` (3). Rows with $t_i > T - h$ form the holdout, and
all modelling choices are made on the development rows ($t_i \le T - h$).
Model comparison, tuning and interval calibration never read the holdout.
Its targets are used to score the final model (`vgsales train`, `vgsales
bundle`) and for permutation importance (`vgsales explain --holdout`); its
inputs serve as the default batch of the drift report.

### 4.2 Expanding-window cross-validation

On the development rows, `data.splits.ExpandingWindowSplit` builds $K$
(`split.cv_folds`, 5) folds whose validation blocks are the last $K$
development years, one year per fold. For fold $k$ with validation years
$[a_k, b_k]$ the training set is

$$
\mathcal{T}_k = \{ i : t_i < a_k - \gamma \},
$$

where $\gamma$ is `split.gap_years` (0), and the earliest fold must hold at
least `split.min_train_years` (10) distinct training years. Training windows grow
with $k$, and no fold trains on a year later than the one it validates. This
replaces the shuffled $K$-fold and stratified schemes of the original
notebook, under which later releases informed predictions of earlier ones.

### 4.3 Title groups and purging

A title released on several consoles yields several rows with correlated
targets. `data.grouping.title_key` maps titles to a normalised key
(case-folded, diacritics and punctuation removed). When a title has rows on
both sides of a time boundary, because it was ported in a later year, the
training rows of that title are purged:

$$
\mathcal{T}_k \leftarrow \{ i \in \mathcal{T}_k : g_i \notin
\{ g_j : j \in \mathcal{V}_k \} \},
$$

where $\mathcal{V}_k$ is the evaluation block. The evaluation block is left
unchanged, so both the temporal order and the group separation hold. The same
rule applies to the holdout split and to every inner split below.

### 4.4 Inner temporal validation

The gradient boosting models and the neural network select their number of
rounds or epochs by early stopping. The stopping set is the latest
`validation_years` (2) of the training window of the outer fold, with the
same purging rule, so the outer validation years never influence the
selected capacity. With `refit=True` the model is then refitted on the whole
training window with the selected number of rounds or epochs.

### 4.5 Leakage-safe encoders

Every statistic learned from the data (one-hot vocabularies, category
frequencies, target encodings, imputation medians, scaling constants) is a
fitted step of a scikit-learn pipeline and is refitted on the training rows of
each fold. In addition, target statistics only use strictly earlier release
years (section 5.2), so even within a training window a row is never encoded
with its own target or with targets of its own year.

## 5. Features

### 5.1 Pre-release features

`features.prerelease.build_prerelease_features` computes, for a row with
release date $d$, release year $t$, console $p$ and title key $g$:

| Feature | Definition |
|---|---|
| `release_year` | $t$ |
| `release_month`, `release_quarter` | calendar position of $d$ |
| `holiday_season` | $\mathbf{1}\{d \text{ in November or December}\}$ |
| `platform_age_years` | $(d - L_p) / 365.25$, with $L_p$ the earliest release date on console $p$ |
| `n_platforms` | number of consoles on which title $g$ was released in year $t$ or earlier |
| `is_port` | $\mathbf{1}\{g \text{ released on another console before year } t\}$ |
| `critic_score` | as recorded, missing values kept for the fitted imputer |
| `critic_missing` | $\mathbf{1}\{\text{critic score missing}\}$ |

The platform features are estimated from the release metadata of all loaded
rows, tracked or not, released no later than the calendar year of the row.
No feature reads the target, so the builder runs once on the full frame, and
appending later releases leaves the features of earlier rows unchanged.

Two limitations apply. The critic score is missing for about 90% of rows and
is only partly available before release, so it enters together with its
missingness indicator. `n_platforms` counts the platforms of the release year
as observed in the extract, which assumes that the multi-platform launch plan
of a title is known at release.

### 5.2 Categorical encoders

Console and genre are one-hot encoded, with categories that have fewer than
`features.min_category_count` (5) training rows pooled. Publisher and
developer have thousands of levels and receive two encodings
(`features.encoders`).

Frequency encoding replaces category $c$ of column $j$ by its training share
$\hat p_j(c) = n_j(c) / n$; unseen categories map to zero.

Temporal target encoding uses only training rows released before the year of
the row being encoded. With $\mathcal{H}(t) = \{k : t_k < t\}$,

$$
n_c(t) = \sum_{k \in \mathcal{H}(t)} \mathbf{1}\{c_k = c\}, \qquad
S_c(t) = \sum_{k \in \mathcal{H}(t)} \mathbf{1}\{c_k = c\}\, z_k, \qquad
\mu(t) = \frac{1}{|\mathcal{H}(t)|} \sum_{k \in \mathcal{H}(t)} z_k,
$$

the encoding of category $c$ in year $t$ is the shrinkage estimate

$$
\hat m_c(t) = \frac{S_c(t) + \lambda\, \mu(t)}{n_c(t) + \lambda},
$$

with $\lambda$ = `features.target_encoding_smoothing` (20). Categories without
earlier rows receive the prior $\mu(t)$, and rows of the same year never
inform each other. This replaces the full-data group means of the original
notebook, which included test rows.

Each model family receives the encoding that suits it. Console and genre
enter ridge regression and XGBoost as one-hot indicators and LightGBM as
integer codes with native categorical splits, while publisher and developer
enter these models through the two encodings above. Missing numeric values
are imputed with the training median, except for LightGBM, which learns the
branch that missing values follow. CatBoost receives the four columns as
strings and computes ordered target statistics with the rows sorted by
release date (section 6.3). The network learns embeddings of the four
columns and receives the two encodings as numeric inputs (section 6.4).

## 6. Models

All models are fitted on $z = \log(1 + y)$ through
`models.target.with_target_transform` and predict
$\hat y = e^{\hat z} - 1$. The heavy right tail of unit sales makes squared
error on the original scale dominated by a few best-selling titles, whereas
squared error on the log scale measures relative error. If $\hat z(x)$
estimates $E[z \mid x]$, then $\hat y(x)$ estimates the geometric mean of
$1 + y$ minus one, which by Jensen's inequality does not exceed
$E[y \mid x]$, so forecasts on the original scale are biased downward. Both
scales are reported (section 7).

### 6.1 Baselines

`models.baselines` provides three reference models: the global median of $z$;
the median of $z$ within each genre and console cell, backing off to the genre
and then to the global median for cells with fewer than 5 training rows; and
ridge regression on the standardized one-hot, frequency, target-encoded and
numeric features.

### 6.2 Gradient boosting

XGBoost (Chen and Guestrin, 2016), LightGBM (Ke et al., 2017) and CatBoost
(Prokhorenkova et al., 2018) fit additive tree ensembles

$$
\hat z(x) = \sum_{m=1}^{M} \eta\, f_m(x),
$$

with learning rate $\eta$ and trees $f_m$. The number of rounds $M$ is chosen
by early stopping on the inner temporal validation fold (section 4.4) with
patience `early_stopping_rounds` (100) and a maximum of `n_estimators` (2000).

### 6.3 Ordered target statistics in CatBoost

For a training row $i$ at position $\sigma(i)$ of a permutation $\sigma$, CatBoost
encodes category $c$ by

$$
\hat x_i = \frac{\sum_{j : \sigma(j) < \sigma(i)} \mathbf{1}\{x_j = c\}\, z_j + a\, p}
{\sum_{j : \sigma(j) < \sigma(i)} \mathbf{1}\{x_j = c\} + a},
$$

with prior $p$ and prior weight $a$. The rows are sorted by release year and
month and fitted with `has_time=True`, so $\sigma$ is the release order and a
title is encoded from titles released before it. This is the in-model
counterpart of the temporal target encoder.

### 6.4 Entity-embedding network

The neural model (`models.neural`) follows Guo and Berkhahn (2016). Each
categorical variable $j$ with $K_j$ levels has an embedding table
$E_j \in \mathbb{R}^{K_j \times q_j}$ with $q_j = \min(q_{\max},
\lceil K_j / 2 \rceil)$. Index 0 is shared by rare and unseen categories, so
its embedding is learned from the rare training categories and serves new
publishers and developers. For embedding indices $c_1, \dots, c_m$ and
standardized numeric inputs $u$,

$$
h_0 = [E_1[c_1], \dots, E_m[c_m], u], \qquad
h_l = \mathrm{dropout}_p(\mathrm{ReLU}(W_l h_{l-1} + b_l)), \qquad
\hat z = w^\top h_L + b.
$$

The network minimizes the mean squared error on $z$ with AdamW (Loshchilov
and Hutter, 2019), with decoupled weight decay on weight matrices and
embeddings, dropout (Srivastava et al., 2014) after each hidden layer and on
the embeddings, and a learning rate reduced on plateaus of the validation
loss. The number of epochs is selected by early stopping on the inner
temporal fold, and the refit replays the learning-rate schedule of the
selected epochs. Shuffling and dropout draw from seeded generators, so runs
on the same data and hardware are reproducible.

## 7. Evaluation

### 7.1 Metrics

With $r_i = \hat z_i - z_i$ and $e_i = \hat y_i - y_i$, the primary metric is
the root mean squared logarithmic error

$$
\mathrm{RMSLE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} r_i^2},
$$

reported with the mean and median absolute log error and $R^2$ on the log
scale. RMSE, MAE, median absolute error and $R^2$ in millions of units are
reported alongside, because they describe the error on the best-selling
titles that dominate revenue.

### 7.2 Aggregation over folds

For each metric the fold mean $\bar m = K^{-1} \sum_k m_k$ and its sample
standard deviation weight every validation year equally. The pooled value is
computed once on the concatenated out-of-fold predictions and weights every
row equally. The two can differ when the number of tracked releases varies
across years.

### 7.3 Paired comparison of models

All models are evaluated on identical folds. For models $A$ and $B$, the
paired differences $d_k = m_k^A - m_k^B$ of the per-fold RMSLE are tested
with the Wilcoxon (1945) signed-rank test, computed exactly for up to 20
folds, and the p-values of all comparisons with the best model are adjusted
with the step-down procedure of Holm (1979). With five folds the smallest
attainable two-sided p-value is $2^{1-5} = 0.0625$, and folds of an expanding
window share training rows, so the differences are not independent (Nadeau
and Bengio, 2003; Demšar, 2006). The test is a check on the consistency of a
ranking across validation years, not a formal inference on generalization
error.

## 8. Hyperparameter optimisation

`vgsales tune` searches the hyperparameters of one model with the
tree-structured Parzen estimator (Bergstra et al., 2011) of Optuna (Akiba et
al., 2019). The objective is the fold mean of the RMSLE over the
expanding-window folds of the development years,

$$
L(\theta) = \frac{1}{K} \sum_{k=1}^{K} m_k(\theta).
$$

After fold $k$ the running mean is reported as the intermediate value, and
the median stopping rule (Golovin et al., 2017) prunes a trial whose running
mean is worse than the median of earlier trials at the same fold. The
earliest folds have the shortest training windows and are the cheapest, so
poor configurations stop before the expensive folds. The number of boosting
rounds and of epochs is not searched; it is selected by early stopping inside
every trial. Scale parameters are sampled on a log scale.

Because the folds that select the parameters are the folds that `vgsales
evaluate` scores, cross-validation scores of tuned models are optimistically
biased. The holdout score of `vgsales train --tuned` is not.

## 9. Prediction intervals

All methods produce central $(1 - \alpha)$ intervals with $\alpha$ =
`intervals.alpha` (0.1) and are evaluated on the same folds as the point
models.

### 9.1 Quantile regression

Three LightGBM models are fitted on the pinball loss
$\rho_\tau(u) = u(\tau - \mathbf{1}\{u < 0\})$ (Koenker and Bassett, 1978) at
the levels $\tau \in \{\alpha/2, 1/2, 1 - \alpha/2\}$, each with temporal early
stopping on its own loss. Crossing quantiles are removed by sorting the three
predictions of each row, the rearrangement of Chernozhukov et al. (2010).
Quantiles are equivariant under the monotone map $z \mapsto e^z - 1$, so the
back-transformed bounds are quantiles of $y$ at the same levels.

### 9.2 Split conformal intervals

The training window is divided by release year into a proper training set
$\mathcal{D}_1$ and a calibration set $\mathcal{D}_2$ holding the latest
`intervals.calibration_years` (2) years, with titles purged across the
boundary. A point model $\hat\mu$ fitted on $\mathcal{D}_1$ yields the scores
$s_i = |z_i - \hat\mu(x_i)|$ on $\mathcal{D}_2$. With $n = |\mathcal{D}_2|$,

$$
\hat q = s_{(k)}, \qquad k = \lceil (n + 1)(1 - \alpha) \rceil,
$$

and the interval is $[\hat\mu(x) - \hat q, \hat\mu(x) + \hat q]$ on the log
scale, that is $[(1 + \hat y) e^{-\hat q} - 1, (1 + \hat y) e^{\hat q} - 1]$
in units, a band of constant relative width. If the calibration rows and a
new row are exchangeable, the coverage is at least $1 - \alpha$ (Vovk et al.,
2005; Lei et al., 2018). The point model is not refitted on
$\mathcal{D}_1 \cup \mathcal{D}_2$, since that would make the calibration
residuals in-sample.

### 9.3 Conformalized quantile regression

Conformalized quantile regression (Romano et al., 2019) fits the quantile
models of section 9.1 on $\mathcal{D}_1$ and scores calibration rows by

$$
E_i = \max\{\hat q_{lo}(x_i) - z_i,\; z_i - \hat q_{hi}(x_i)\}.
$$

With $\hat Q$ the conformal quantile of the $E_i$, the interval
$[\hat q_{lo}(x) - \hat Q, \hat q_{hi}(x) + \hat Q]$ has the same
finite-sample guarantee, while its width follows the conditional spread
estimated by the quantile models. Bounds that would cross the point
prediction when $\hat Q < 0$ are extended to it, which keeps the guarantee.

### 9.4 Interval scores

Intervals $[l_i, u_i]$ are scored by their coverage, the shares of
observations below and above them, their mean width and the interval score
of Gneiting and Raftery (2007),

$$
S_\alpha(l, u; y) = (u - l) + \frac{2}{\alpha}(l - y)\mathbf{1}\{y < l\}
+ \frac{2}{\alpha}(y - u)\mathbf{1}\{y > u\},
$$

a proper scoring rule that rewards narrow intervals and penalizes misses in
proportion to their distance. Coverage is computed by release year and by
genre with Wilson (1927) score intervals, since pooled coverage near the
nominal level can hide under-covered years after a market shift.

Release years are not exchangeable. Calibrating on the latest years of the
training window places the calibration set as close as possible to the years
being forecast, but under drift the guarantee does not hold, and coverage on
the holdout is measured empirically by `vgsales bundle`.

## 10. Explanations

`vgsales explain` computes TreeSHAP values (Lundberg and Lee, 2017) of the
boosting models fitted on the development years. The
values are additive on the log scale,
$\hat z(x) = \phi_0 + \sum_j \phi_j(x)$, so $e^{\phi_j(x)}$ is the factor by
which column $j$ multiplies the forecast of $1 + y$. Model columns that come
from one input column (the indicators of a console, the two encodings of a
publisher) are summed before the global importance
$I_j = n^{-1} \sum_i |\phi_j(x_i)|$ is taken. The values are computed in the
path-dependent form without background data, so correlated columns share
credit according to the splits the trees chose; they describe the model, not
causal effects.

With `--holdout`, permutation importance (Breiman, 2001; Fisher et al., 2019)
measures the increase in holdout RMSLE when a group of columns is permuted,
averaged over repeated permutations. Linked columns (critic score and its
missingness indicator; release month, quarter and holiday flag) are permuted
together. Permuting other correlated columns separately creates rows outside
the joint distribution (Hooker et al., 2021), and columns that vary mainly
between years are nearly constant within the holdout, so the two rankings
answer different questions and are compared by their Spearman correlation.

## 11. Aggregate monthly series

The title-level task is complemented by a segment-level view. For a segment
$k$ (genre and platform family) and month $t$, with $R_{k,t}$ the tracked
releases of that month, the series is $S_{k,t} = \sum_{i \in R_{k,t}} y_i$.
Months without tracked releases are zero by definition at this level, and the
series end before the censoring window.

Three forecasters predict the next $H$ = 12 months: the seasonal naive
forecast; additive seasonal exponential smoothing on $\log(1 + S_t)$,
ETS(A,N,A) in the taxonomy of Hyndman et al. (2008), related to the seasonal
method of Winters (1960); and a GRU (Cho et al., 2014) that reads windows of
24 months and predicts all horizons at once, with a learned segment
embedding. They are compared by rolling-origin evaluation (Tashman, 2000):
each forecaster is refitted at each of 5 origins spaced 12 months apart and
scored on the following months by RMSLE and by the mean absolute scaled error
of Hyndman and Koehler (2006) with the in-sample seasonal naive scale.

## 12. Serving and monitoring

### 12.1 Model bundle and service

`vgsales bundle` fits the point model on the earlier development years,
calibrates split conformal intervals on the latest
`intervals.calibration_years`, scores the bundle once on the holdout and
saves the fitted pipeline with its conformal quantile, the categories seen in
fitting and the release metadata needed to compute the platform features of
new requests. The FastAPI service (`serving.api`) answers single and batch
requests with a point forecast, an interval and the list of categories not
seen in fitting. Bundles are pickled with joblib and must be loaded from
trusted locations with the library versions that wrote them, which is why
`make docker-bundle` fits the bundle inside the service image.

### 12.2 Drift monitoring

`vgsales drift` compares the inputs of a batch, by default the holdout years
or a CSV of requests, with the development years, and compares the predicted
sales when a bundle is available (`monitoring`). For each column the
population stability index over bins $i = 1, \dots, k$ with reference shares
$q_i$ and current shares $p_i$ is

$$
\mathrm{PSI} = \sum_{i=1}^{k} (p_i - q_i) \ln \frac{p_i}{q_i}
= \mathrm{KL}(p \,\|\, q) + \mathrm{KL}(q \,\|\, p)
$$

(Siddiqi, 2006). Numeric columns are binned at reference quantiles and
categorical columns keep their most frequent reference categories; both get a
bin for missing values, and empty bins are smoothed by a pseudo-count of 0.5.
For two samples of sizes $m$ and $n$ from one distribution,
$\mathrm{PSI} \cdot mn/(m + n)$ is close to the Pearson statistic of the
$2 \times k$ table, so

$$
E[\mathrm{PSI}] \approx (k - 1)\left(\frac{1}{m} + \frac{1}{n}\right),
$$

which is reported next to each index because small batches inflate it.
Continuous columns are tested with the two-sample Kolmogorov-Smirnov test
(Kolmogorov, 1933; Smirnov, 1948); categorical and discrete numeric columns
with Pearson's (1900) chi-square test of homogeneity after merging sparse
categories, with Cramér's (1946) $V$ as effect size. P-values of the input
columns are adjusted with the procedure of Holm (1979). A column is flagged
when its index reaches 0.1 (moderate) or 0.25 (major) and its adjusted
p-value is below 0.05, so a flag requires both an effect of practical size and
evidence beyond sampling error. The release year is not monitored, since a
later batch differs from the reference in this column by construction.

## 13. Assumptions and limitations

1. Selection. Only tracked titles are modelled, and tracking favours
   commercially visible releases. Forecasts apply to titles that VGChartz
   would track, and errors on small releases are not measured.
2. Measurement. Sales are third-party estimates, not audited publisher
   figures, and their error is not modelled.
3. Censoring. Lifetime sales of recent releases are understated. Censored
   rows are flagged and scored separately but are not corrected, for example
   by a survival model of the sales curve.
4. Pre-release information. The critic score and the multi-platform footprint
   are partly known before release only. A strict launch-day model would
   drop them or replace them by forecasts.
5. Non-stationarity. The market changes across console generations and with
   digital distribution. Temporal validation measures performance under the
   drift that occurred in the past; it does not guarantee it for future
   years, and conformal coverage holds only under exchangeability.
6. Dependence. Validation years are few and share training data, and rows of
   one year share market conditions, so tests across folds and coverage
   intervals by year understate the uncertainty.

## 14. Results

Results to be filled from a full run on the VGChartz extract:

| Analysis | Command | Report |
|---|---|---|
| Cross-validated model comparison | `vgsales evaluate` | `reports/cv_comparison.md` |
| Holdout score of the selected model | `vgsales train --model <name>` | `reports/holdout_<name>.md` |
| Interval methods | `vgsales intervals` | `reports/interval_comparison.md` |
| Serving bundle and holdout coverage | `vgsales bundle` | `reports/bundle_<name>.md` |
| SHAP and permutation importance | `vgsales explain --holdout` | `reports/shap_importance.md` |
| Monthly series forecasters | `vgsales series` | `reports/series_comparison.md` |
| Drift of the holdout years | `vgsales drift` | `reports/drift_report.md` |

The test suite and the examples in `reports/examples/` use the synthetic
generator, whose numbers carry no information about the market.

## References

Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. (2019). Optuna: A
next-generation hyperparameter optimization framework. Proceedings of the
25th ACM SIGKDD International Conference on Knowledge Discovery and Data
Mining.

Bergstra, J., Bardenet, R., Bengio, Y., and Kégl, B. (2011). Algorithms for
hyper-parameter optimization. Advances in Neural Information Processing
Systems 24.

Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.

Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system.
Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
Discovery and Data Mining.

Chernozhukov, V., Fernández-Val, I., and Galichon, A. (2010). Quantile and
probability curves without crossing. Econometrica, 78(3), 1093-1125.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
Schwenk, H., and Bengio, Y. (2014). Learning phrase representations using RNN
encoder-decoder for statistical machine translation. Proceedings of EMNLP
2014.

Cramér, H. (1946). Mathematical Methods of Statistics. Princeton University
Press.

Demšar, J. (2006). Statistical comparisons of classifiers over multiple data
sets. Journal of Machine Learning Research, 7, 1-30.

Fisher, A., Rudin, C., and Dominici, F. (2019). All models are wrong, but many
are useful: Learning a variable's importance by studying an entire class of
prediction models simultaneously. Journal of Machine Learning Research,
20(177), 1-81.

Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
prediction, and estimation. Journal of the American Statistical Association,
102(477), 359-378.

Golovin, D., Solnik, B., Moitra, S., Kochanski, G., Karro, J., and Sculley, D.
(2017). Google Vizier: A service for black-box optimization. Proceedings of
the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data
Mining.

Guo, C. and Berkhahn, F. (2016). Entity embeddings of categorical variables.
arXiv:1604.06737.

Holm, S. (1979). A simple sequentially rejective multiple test procedure.
Scandinavian Journal of Statistics, 6(2), 65-70.

Hooker, G., Mentch, L., and Zhou, S. (2021). Unrestricted permutation forces
extrapolation: Variable importance requires at least one more model, or there
is no free variable importance. Statistics and Computing, 31(6).

Hyndman, R. J. and Koehler, A. B. (2006). Another look at measures of forecast
accuracy. International Journal of Forecasting, 22(4), 679-688.

Hyndman, R. J., Koehler, A. B., Ord, J. K., and Snyder, R. D. (2008).
Forecasting with Exponential Smoothing: The State Space Approach. Springer.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu,
T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree.
Advances in Neural Information Processing Systems 30.

Kolmogorov, A. N. (1933). Sulla determinazione empirica di una legge di
distribuzione. Giornale dell'Istituto Italiano degli Attuari, 4, 83-91.

Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica,
46(1), 33-50.

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., and Wasserman, L. (2018).
Distribution-free predictive inference for regression. Journal of the
American Statistical Association, 113(523), 1094-1111.

Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization.
International Conference on Learning Representations.

Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting
model predictions. Advances in Neural Information Processing Systems 30.

Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error.
Machine Learning, 52(3), 239-281.

Pearson, K. (1900). On the criterion that a given system of deviations from
the probable in the case of a correlated system of variables is such that it
can be reasonably supposed to have arisen from random sampling. Philosophical
Magazine, 50(302), 157-175.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A.
(2018). CatBoost: Unbiased boosting with categorical features. Advances in
Neural Information Processing Systems 31.

Romano, Y., Patterson, E., and Candès, E. (2019). Conformalized quantile
regression. Advances in Neural Information Processing Systems 32.

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. Wiley.

Smirnov, N. (1948). Table for estimating the goodness of fit of empirical
distributions. Annals of Mathematical Statistics, 19(2), 279-281.

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and
Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks
from overfitting. Journal of Machine Learning Research, 15, 1929-1958.

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An
analysis and review. International Journal of Forecasting, 16(4), 437-450.

Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a
Random World. Springer.

Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics
Bulletin, 1(6), 80-83.

Wilson, E. B. (1927). Probable inference, the law of succession, and
statistical inference. Journal of the American Statistical Association,
22(158), 209-212.

Winters, P. R. (1960). Forecasting sales by exponentially weighted moving
averages. Management Science, 6(3), 324-342.
