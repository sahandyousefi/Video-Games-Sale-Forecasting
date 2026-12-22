# Methodology

This document describes the forecasting task, the validation design, the
models, the uncertainty, decision, explanation and monitoring methods, and
the controls on the stability and provenance of results implemented in the
`vgsales` package. Module paths refer to `src/vgsales/`. Default values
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
| $f_i$ | franchise key of row $i$, shared by the entries of one series |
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
   The models of section 6.9 take their recorded sales as lower bounds.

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
bundle`), to compare a challenger with the served model (`vgsales
challenge`, section 7.4), to measure the spread of holdout scores across
seeds (`vgsales seeds`, section 7.7) and for permutation importance
(`vgsales explain --holdout`); its inputs serve as the default batch of the
drift report.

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
| `prior_franchise_titles` | number of other titles of franchise $f$ whose first release falls in a year before $t$ |
| `franchise_gap_years` | years between $d$ and the latest first release among those titles, missing for the first entry |
| `is_sequel` | $\mathbf{1}\{\text{at least one earlier title of franchise } f\}$ |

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
`features.min_category_count` (5) training rows pooled. Publisher,
developer and the franchise key (section 5.3) have thousands of levels and
receive two encodings (`features.encoders`).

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

### 5.3 Franchise history

The sales of earlier entries of a series are known before a sequel is
released and are among the most direct evidence of its audience. The
extract has no franchise column, so `data.grouping.franchise_key` derives
the key $f_i$ from the title by rules: text in brackets and everything after
a subtitle separator (a colon, or a dash with spaces on both sides) are
removed, the rest is normalised as for the title key, and trailing edition
suffixes ("Remastered", "Game of the Year Edition") and sequel numbering are
stripped. Numbering is an arabic number from 1 to 99 without a leading zero,
a release year from 1970 to 2039, a roman numeral up to 39 or a 2K year tag,
so "FIFA 14" loses its numbering while "Battlefield 1942" keeps it, and the
first word is never removed.

The key enters the models in two ways. The three numeric features of
section 5.1 count the earlier entries of the franchise and the time since
the latest one, from release metadata only. The key itself is a
high-cardinality category for the frequency and temporal target encoders of
section 5.2, so a release receives the shrunken mean of $z$ over the
releases of its franchise in strictly earlier years of the training rows,
and a first entry receives the prior $\mu(t)$. Entries released in the same
year as the row are not counted by either, which keeps the two consistent.
The rules recover franchises whose entries share a main title. They miss
entries whose subtitle follows the main title without a separator
("Assassin's Creed IV Black Flag") and merge unrelated titles that share a
main title. The `franchise` group of the ablation (section 7.5) measures the
accuracy that the four inputs add. The synthetic generator can group titles
into franchises with a shared quality (`SyntheticSpec.franchise_share`),
which gives test data with a franchise effect.

## 6. Models

All models are fitted on $z = \log(1 + y)$ through
`models.target.with_target_transform` and predict
$\hat y = e^{\hat z} - 1$. The heavy right tail of unit sales makes squared
error on the original scale dominated by a few best-selling titles, whereas
squared error on the log scale measures relative error. If $\hat z(x)$
estimates $E[z \mid x]$, then $\hat y(x)$ estimates the geometric mean of
$1 + y$ minus one, which by Jensen's inequality does not exceed
$E[y \mid x]$, so forecasts on the original scale are biased downward. Both
scales are reported (section 7), and section 6.5 describes the correction.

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
on the same data and hardware are reproducible. Section 9.15 extends the
network to a grid of conditional quantiles and section 9.20 to a mixture of
Gaussian distributions.

### 6.5 Retransformation to units

Write $z = m(x) + \varepsilon$ with $E[\varepsilon \mid x] = 0$. When
$\varepsilon$ is independent of $x$,

$$
E[y \mid x] = e^{m(x)}\, E[e^{\varepsilon}] - 1,
$$

and the smearing estimate of Duan (1983) replaces $E[e^{\varepsilon}]$ by
$\hat S = n^{-1} \sum_i e^{r_i}$ over residuals $r_i = z_i - \hat z_i$, giving
$\hat y_S = (1 + \hat y)\, \hat S - 1$. In-sample residuals of flexible models
understate the error of new forecasts, so `models.target.SmearedTargetRegressor`
takes them out of sample: the model is fitted on the training rows before
the latest `target.smearing_years` (2), the factor is computed from its
residuals on those years, with titles purged across the boundary, and the
model is then refitted on all rows. Out-of-sample residuals also carry a
shift in the level of $z$ between the earlier and the latest years, which
the factor corrects together with the retransformation bias.

`target.retransform` (`naive` by default) sets the forecasts of `vgsales
train`. `vgsales evaluate --smearing` scores the naive and the smeared
forecasts of every model from the same fits, so their per-fold scores are
paired; the quantities that smearing targets are the mean error in units and
the ratio $\sum_i \hat y_i / \sum_i y_i$ of forecast to observed units over a
slate of releases. Interval methods and the serving bundle keep the naive
point forecast, which lies at the centre of their intervals on the log scale.

### 6.6 Recency weights

The relation between pre-release attributes and sales changes across console
generations, so older rows are less informative about the next release years.
With $T$ the latest training release year and half-life $h > 0$ in years, row
$i$ receives the weight

$$
w_i = c\, 2^{-(T - t_i)/h},
$$

with $c$ scaling the weights to mean one, so that penalties expressed in sums
of weights keep their unweighted scale; $h = \infty$ gives equal weights. The
Kish (1965) effective sample size

$$
n_{\mathrm{eff}} = \frac{\left(\sum_i w_i\right)^2}{\sum_i w_i^2}
$$

measures the variance cost of a short half-life. The weights enter the final
estimator only; encoders, including the temporal target encoder, are fitted
unweighted. `vgsales recency` cross-validates each model at the candidate
half-lives in `recency.candidates` (2, 4, 8 and 16 years) and with equal
weights, on the same folds, with the weights of each fold computed from its
own training rows. The half-life with the best fold mean RMSLE is selected,
ties go to the longer half-life, and equal weights are kept unless a
candidate improves on them. The selection uses the folds that also score it,
so the selected score is optimistic in the same way as that of a tuned
model. A selected half-life is applied as `models.params.<model>.half_life`.

### 6.7 Monotone constraints

A boosting model can be constrained to move in one direction with a model
column $j$ while the other columns are held fixed. Writing
$x^{(j \leftarrow a)}$ for $x$ with column $j$ set to $a$, direction
$d_j \in \{-1, 1\}$ requires

$$
d_j \left\{ \hat z(x^{(j \leftarrow a)}) - \hat z(x^{(j \leftarrow b)})
\right\} \ge 0 \qquad \text{for all } x \text{ and } a > b.
$$

XGBoost, LightGBM and CatBoost enforce this during tree growth: a split on
column $j$ is accepted only when its child values respect the order, and
the values of later splits below it are bounded accordingly. Constraints are
set by column of the preprocessed matrix in
`models.params.<model>.monotone`, for example `{critic_score: 1}`. On an
imputed column the constraint applies to the imputed values, and the
missingness indicator keeps an unconstrained effect. A constraint encodes
prior knowledge where the data are sparse, such as the extremes of the
critic score, and biases the fit when the true relation is not monotone.
Section 7.6 describes the check that informs the choice.

### 6.8 Forecast combination

`models.combination` combines the forecasts of $M$ registered components
(`combination.components`: ridge, LightGBM and CatBoost) on the log scale,

$$
\hat z_c(x) = \sum_{m=1}^{M} w_m\, \hat z_m(x), \qquad
w_m \ge 0, \quad \sum_{m=1}^{M} w_m = 1.
$$

The errors of different model families are imperfectly correlated, so a
combination is often more accurate than its best component (Bates and
Granger, 1969). `combination_mean` uses equal weights, which are not
estimated and in many applications are not improved upon by estimated
weights (Smith and Wallis, 2009). `combination_stacked` estimates the
weights from out-of-fold forecasts (Wolpert, 1992; Breiman, 1996). The
latest `combination.inner_folds` (3) years of the training window form an
inner expanding-window split, one year per fold, each fitted on at least
`combination.min_train_years` (5) earlier years with titles purged across
the boundary. With $\tilde z_{im}$ the forecast of component $m$ for row $i$
of the inner validation years $\mathcal{O}$,

$$
\hat w = \arg\min_{w \in \Delta_M} \sum_{i \in \mathcal{O}}
\Big(z_i - \sum_{m=1}^{M} w_m \tilde z_{im}\Big)^2,
$$

with $\Delta_M$ the probability simplex, solved by sequential least
squares. Breiman (1996) found the non-negativity constraint necessary for
stable weights; the sum-to-one constraint keeps the combination within the
range of the component forecasts. The components are then refitted on all
training rows, so the weights describe their relative accuracy on recent
years under slightly shorter training windows. A training window with too
few years for the inner split falls back to equal weights.

Both combinations are registered models: `vgsales evaluate` compares them
with their components on the same outer folds, and the report lists the
stacked weights and the inner-fold scores of the components in every fold.
The weights are estimated inside each outer training window, so the outer
validation years never inform them. A stacked combination costs
`inner_folds` + 1 fits of every component per outer fold.

### 6.9 Censored regression

The sales $c_i$ recorded for a release inside the censoring window (section 3)
are a lower bound of its lifetime sales. With $\delta_i = 1$ for such a release
and $\tilde c_i = \log(1 + c_i)$, the modelling-scale target satisfies
$z_i \ge \tilde c_i$ when $\delta_i = 1$ and $z_i = \tilde c_i$ otherwise. The
models of sections 6.1 to 6.8 take every recorded value as final, which biases
their fit downward for recent releases. `models.censored` and `models.aft` fit
two models that use the recorded value of a censored release as a lower bound.

`tobit` is the censored Gaussian regression of Tobin (1958), with one censoring
point per row, on the standardized inputs of the ridge baseline:

$$
z_i = \beta_0 + x_i^\top \beta + \sigma \varepsilon_i, \qquad
\varepsilon_i \sim \mathcal{N}(0, 1).
$$

It minimizes the penalized negative log-likelihood

$$
-\sum_{i : \delta_i = 0} w_i \left[ \log \phi(r_i) - \log \sigma \right]
- \sum_{i : \delta_i = 1} w_i \log \Phi(-r_i)
+ \frac{\lambda}{2 \sigma^2} \lVert \beta \rVert^2,
\qquad r_i = \frac{\tilde c_i - \beta_0 - x_i^\top \beta}{\sigma},
$$

with the recency weights $w_i$ of section 6.6 and the penalty $\lambda$ of the
`alpha` parameter (1.0), on the scale of the squared error as in ridge
regression. In the parameters $\gamma = \beta / \sigma$,
$\gamma_0 = \beta_0 / \sigma$ and $\theta = 1 / \sigma$ the objective is convex
(Olsen, 1978) and the penalty becomes $\lambda \lVert \gamma \rVert^2 / 2$, so
Newton's method with step halving, started from the ridge solution, reaches its
minimum. Without censored rows the coefficients are those of ridge regression
with penalty $\lambda$, and `tobit` equals the ridge baseline. The forecast
$\hat z(x) = \hat\beta_0 + x^\top \hat\beta$ is the mean of the uncensored
target.

`xgboost_aft` replaces the linear predictor by a tree ensemble with the
accelerated failure time loss of XGBoost (Barnwal et al., 2022). The labels are
intervals of $1 + y_i$: $[1 + c_i, 1 + c_i]$ for a release with final sales and
$[1 + c_i, \infty)$ for a censored release. Under the model
$z_i = T(x_i) + \sigma \varepsilon_i$ with Gaussian errors the loss is the
negative log-likelihood above with the linear predictor replaced by the
ensemble $T$. XGBoost takes $\sigma$ as a constant. It is set to the maximum
likelihood estimate of `tobit` on the same rows, and the labels are
standardized by their mean $\bar z$ and by $\hat\sigma$, so that the hessian of
a row with final sales is one, as for the squared error. Penalties and the
minimum hessian sum of a leaf keep the meaning they have for `xgboost`, and
without censored rows the two models coincide up to single precision. Early
stopping (section 4.4) minimizes the same loss on the inner validation fold,
whose censored rows also enter as lower bounds.

Both models read the flags from the `censored` column of the feature frame and
pass them to the final estimator, so they are cross-validated, calibrated and
served like any other model. The flag depends on the snapshot date and is never
a model input, and the encoders of section 5.2 still take recorded values as
final.

The censored likelihood assumes that, given $x_i$, the censoring point carries
no information on $z_i$. Recorded sales violate this assumption: they
accumulate towards the lifetime sales, so $c_i$ grows with $y_i$. The bound
$z_i \ge \tilde c_i$ holds for every censored row, but the likelihood
$\Phi(-r_i)$ of a censored row increases with its location whatever its
recorded value, so the fit overstates the lifetime sales, by more the larger
the share of censored rows and the closer their recorded values are to the
final ones. Taking recorded sales as final has the opposite bias. Section 7.9
measures both.

In the default configuration the holdout (3 years) is longer than the
censoring window (2 years), so no development release is censored, and both
models equal their uncensored counterparts in `vgsales evaluate`. They differ
from them when the training years reach into the window, for example with
`split.holdout_years` shorter than the window or for a model refitted on every
year of an extract.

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

### 7.4 Champion and challenger on the holdout

Before a challenger $B$ replaces the served champion $A$, `vgsales challenge`
fits both on all development years and scores them on the holdout. For a
metric $m$ the observed difference is $\Delta = m(y, \hat y^B) - m(y,
\hat y^A)$, negative when the challenger has the lower loss. Its sampling
variation is estimated by a paired bootstrap over title groups
(`evaluation.bootstrap`). With $G$ titles in the holdout, each replicate draws
group multiplicities $(c_1, \dots, c_G) \sim \mathrm{Multinomial}(G; 1/G,
\dots, 1/G)$, includes every row of title $g$ exactly $c_g$ times and scores
both models on the same rows:

$$
\Delta^*_b = m(y^*_b, \hat y^{B*}_b) - m(y^*_b, \hat y^{A*}_b), \qquad
b = 1, \dots, B.
$$

Resampling titles rather than rows keeps the ports of a title together, whose
errors are correlated, as in the cluster bootstrap (Davison and Hinkley, 1997;
Field and Welsh, 2007); scoring both models on the same replicate keeps the
comparison paired. The report gives the percentile interval
$[\Delta^*_{(\gamma/2)}, \Delta^*_{(1-\gamma/2)}]$ at level
$1 - \gamma$ = `challenger.level` (0.95) from $B$ = `challenger.n_resamples`
(2000) replicates (Efron and Tibshirani, 1993), the bootstrap standard error,
and the share of replicates in which the challenger is better, for all
holdout rows and for the uncensored ones. The verdict on the first metric
names the challenger when the whole interval lies on its side, the champion
when it lies on the other side, and is inconclusive otherwise. The holdout is
one block of release years, so the interval describes the variation of titles
within those years, not from one block of years to the next.

### 7.5 Feature group ablation

SHAP and permutation importance (section 10) describe how a fitted model uses
its inputs. A drop-column ablation measures how well the model forecasts
without them once it is refitted, which is the question behind a decision to
collect an input; it is the cross-validated analogue of the
leave-one-covariate-out importance of Lei et al. (2018). With $F$ the
configured columns, $G \subset F$ a group and $m_k(S)$ the score on fold $k$ of
the model fitted with the columns $S$, `vgsales ablation` reports

$$
\Delta_k(G) = m_k(F \setminus G) - m_k(F)
$$

for every group of `ablation.groups` (platform, genre, studio, trend, season,
critic score, platform footprint, franchise), with the fold mean and standard deviation
of $\Delta_k$, the number of folds on which the ablation is worse, and
Holm-adjusted Wilcoxon tests against the full model. Every ablation refits the
whole pipeline on the same folds, encoders included. The effect of a group is
conditional on the others; correlated groups can stand in for each other, so
effects do not add up. The variant `launch_day` removes the critic score and
the platform footprint together (section 13, item 4), and its score
estimates the accuracy of a forecast made before reviews and ports are known.
CatBoost orders its rows by release year (section 6.3), so ablations of the
release year are rejected for it.

### 7.6 Monotonicity of fitted models

`vgsales monotone` measures how often an unconstrained boosting model
breaks the prior of section 6.7 and what the constraint costs in accuracy,
on the expanding-window folds of the development years only.

For a fitted model $\hat z$, the validation rows $x_1, \dots, x_n$ of a
fold, the column $j$ = `monotone.column` (the critic score) and a grid
$a_1 < \dots < a_G$ of $G$ = `monotone.n_grid` (20) quantiles of its
training values, the individual conditional expectation path of row $i$
(Goldstein et al., 2015) is $p_{il} = \hat z(x_i^{(j \leftarrow a_l)})$.
The columns of `monotone.fixed` are held at given values along the path; the
missingness indicator of the critic score is set to zero, so that every path
describes a release with a known score. With direction $d$ and step changes
$\Delta_{il} = p_{i,l+1} - p_{il}$, a step violates the constraint when
$d\,\Delta_{il} < -\tau$, with tolerance $\tau = 10^{-9}$. The report gives
the share of rows with at least one violating step, the share of violating
steps, the largest drop $\max_{i,l} \max(0, -d\,\Delta_{il})$ and the mean
over rows of the total drop $\sum_l \max(0, -d\,\Delta_{il})$, on the log
scale, where a drop of 0.1 is a fall of about 10% in $1 + y$.

The model with the constraints of `monotone.constraints` and the
unconstrained model are fitted on the same training rows and scored on the
same validation rows, and their per-fold differences of `monotone.metric`
are tested with the Wilcoxon signed-rank test as in section 7.3. Violations
in the unconstrained fit together with a difference near zero favour the
constraint, since it removes behaviour that contradicts the prior at no
measurable cost; a clear loss of accuracy indicates that the relation is
not monotone in the data or that the column interacts with others. Paths
vary one input at a time and can visit values that are rare for a given
release, and a path without violations on the grid may still decrease
between grid points.

### 7.7 Seed stability

The boosting models subsample rows and columns, CatBoost draws random
permutations, and the network depends on its initialisation, dropout masks
and batch order, so their scores are random given the data. `vgsales seeds`
refits each model of `stability.models` with $S$ = `stability.n_seeds` (5)
consecutive seeds starting at `seed`, on identical folds. With $m_{ks}$ the
score of fold $k$ under seed $s$ and $\bar m_s = K^{-1} \sum_k m_{ks}$, the
report gives the mean of $\bar m_s$ over seeds; its standard deviation
across seeds, the seed sd, which is the noise in the fold mean that section
7.3 compares between models; the mean over folds of the standard deviation
of $m_{ks}$ across seeds; and, for comparison, the standard deviation across
folds of the seed-averaged scores, which is the variation between blocks of
release years.

Each seed also fits the model on all development years and forecasts the
holdout. With $\hat z_{is}$ the forecast of row $i$ under seed $s$, the
report summarises the spread $d_i = \mathrm{sd}_s(\hat z_{is})$ over the
holdout rows by its mean, median, 90th percentile and maximum, next to the
mean and standard deviation of the holdout score across seeds. On the log
scale a spread of 0.05 is about 5% of $1 + \hat y$. A difference between two
models smaller than their seed sd is within the seed noise, and averaging
the forecasts of several seeds reduces that noise. Folds, preprocessing and
data are the same for every seed, so the spread is a lower bound on the
uncertainty of a score, not a confidence interval. The holdout is read to
measure the spread, not to select a model.

### 7.8 Model confidence sets

The signed-rank tests of section 7.3 pair fold scores, of which there are
five, and cannot reject at the 5% level. The folds hold hundreds of releases,
and the model confidence set (Hansen et al., 2011) uses them
(`evaluation.model_set`). It is a set of models that contains the best one with
probability at least $1 - \alpha$ asymptotically. Let $L_{im}$ be the loss of
model $m$ on out-of-fold row $i$, with mean $\bar L_m$. For a set of models
$\mathcal{M}$,

$$
\bar d_m = \bar L_m - \frac{1}{|\mathcal{M}|}
\sum_{l \in \mathcal{M}} \bar L_l, \qquad
t_m = \frac{\bar d_m}{\sqrt{\widehat{\operatorname{Var}}(\bar d_m)}}, \qquad
T_{\max} = \max_{m \in \mathcal{M}} t_m,
$$

and the hypothesis that all models of the set have the same expected loss is
rejected for large $T_{\max}$. The model with the largest $t_m$ is then removed
and the test is repeated on the others. The elimination runs to the last model,
and the p-value of a model is the largest p-value of the steps up to its
removal, 1 for the last one. A model belongs to the set at level $1 - \alpha$ if
and only if its p-value is at least $\alpha$.

The variances and the null distribution of $T_{\max}$ come from a bootstrap that
resamples title groups, as in section 7.4, because the releases of one title on
several consoles share its appeal. All models are scored on the same replicates,
and the replicates are centred at the observed $\bar d_m$. `vgsales evaluate`
reports the set of the point models for the squared or absolute errors of
`model_set.metric` (RMSLE), so the order of the models is that of the pooled
metric, and `vgsales intervals` the set of the interval methods for their
interval score on the log scale. Both use $1 - \alpha$ = 0.9 and
`model_set.n_resamples` (2,000) replicates.

A set with several models states that the data do not separate them, not that
they are equally good, and the choice among them can rest on cost and
simplicity. The bootstrap holds the fitted fold models and the release years
fixed. It leaves out the variation of the fits and the shocks shared by the
releases of one year, so the set is too small when the ranking changes from year
to year. The fold tests look at that variation with little power, and the two
are read together.

### 7.9 Treatments of incomplete sales

When the holdout covers the censoring window, every development release has
final sales, so the effect of a treatment of incomplete sales cannot be
measured on the folds as they stand, nor on the holdout, whose latest releases
are censored without a known outcome. `vgsales censoring`
(`evaluation.censored_cv`) censors the latest training years of each fold
artificially. Fold $k$ with last training year $T_k$ receives the snapshot
$s_k$, the first day of year $T_k + 1$. A training release with release date
$r_i > s_k - w$, with $w$ = `data.censoring_window_years`, is flagged as
censored, and its recorded sales are the share

$$
\pi(a_i) = 1 - 2^{-a_i / h}, \qquad a_i = s_k - r_i \text{ in years},
$$

of its final sales, a sales rate that decays with half-life $h$. Releases
outside the window keep their final sales, so the window is assumed to cover
the period in which sales accumulate, and the share at its edge, $\pi(w)$,
shows how well it does. The validation releases keep their final sales, so
every treatment is scored against the outcome it tries to predict.

Each fold is fitted four times with the same model of section 6.9: with the
final sales of every training release (`complete`, a reference that no
snapshot provides), with the recorded sales taken as final (`final`, the
treatment of the models that do not read the flags), without the censored
releases (`dropped`), and with the recorded sales as lower bounds
(`censored`). Without censored rows the model reduces to its uncensored
counterpart, so the four fits differ by the treatment of the censored rows
only. For every model of `censoring.models` (`tobit`, `xgboost_aft`) and every
half-life of `censoring.half_lives` (0.25, 0.5 and 1 year, for which
$\pi(2)$ is 0.996, 0.938 and 0.75), the report gives the metrics of section
7.1, the pooled mean log error $n^{-1} \sum_i (\hat z_i - z_i)$, whose sign
shows the direction of the bias of a treatment, signed-rank tests of every
treatment against `final` on the fold scores of `censoring.metric` (RMSLE), as
in section 7.3, and the model confidence set of the treatments (section 7.8).
It also lists, by fold, the snapshot, the number of censored training releases
and their mean and smallest recorded share.

The deterministic share is an assumption. Real sales accumulate at rates that
differ between releases, and a fixed share makes the recorded value
informative about the final one, against the assumption of the censored
likelihood: the bias of `censored` measured here is its bias under this
mechanism, not a property of the method in general. The comparison reads the
development years only.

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
the holdout is measured empirically by `vgsales bundle`. Sections 9.5 and 9.6
describe two variants that weaken the exchangeability requirement, by
category and by the attributes of the forecast batch, and section 9.7 a
variant whose width varies with the release under the same requirement.
Section 9.8 scores the quantiles that the methods define jointly rather
than one interval at a time. Sections 9.9 and 9.10 give full predictive
distributions, and section 9.11 corrects the level of split conformal
intervals after each release year from the coverage realized in it.

### 9.5 Mondrian conformal intervals

The guarantee of section 9.2 is marginal: it holds on average over releases,
not within a genre or a console generation, and a single quantile
over-covers stable groups and under-covers volatile ones. Mondrian conformal
prediction (Vovk et al., 2005) computes the quantile within each category
$\kappa(x)$ of a taxonomy, here the columns `intervals.mondrian_by` (genre by
default, or the console family or generation derived from the console):

$$
\hat q_g = s^{g}_{(k_g)}, \qquad k_g = \lceil (n_g + 1)(1 - \alpha) \rceil,
$$

over the $n_g$ calibration scores of category $g$. If calibration rows and new
rows are exchangeable within each category, coverage holds conditionally on
the category. Given its calibration rows, the coverage of a category follows
a $\mathrm{Beta}(k_g, n_g + 1 - k_g)$ distribution with standard deviation
close to $\sqrt{\alpha(1 - \alpha)/n_g}$, so a category receives its own
quantile only with at least `intervals.min_group_size` (50) calibration rows;
smaller and unseen categories receive the pooled quantile. `vgsales intervals`
reports the coverage of every method by console generation as well as by
release year and genre.

### 9.6 Weighted conformal intervals under covariate shift

Between the calibration years and the forecast years the distribution of the
attributes $x$ moves, for example to a new console generation, while the
conditional distribution of $z$ given $x$ may stay stable. Under such
covariate shift from $P_{cal}$ to $P_{new}$, Tibshirani et al. (2019) weight
the calibration scores by the likelihood ratio $w(x) = dP_{new}/dP_{cal}(x)$.
With

$$
p_i(x) = \frac{w(x_i)}{\sum_{j=1}^{n} w(x_j) + w(x)}, \qquad
p_{n+1}(x) = \frac{w(x)}{\sum_{j=1}^{n} w(x_j) + w(x)},
$$

the half-width $\hat q(x)$ is the $1 - \alpha$ quantile of
$\sum_i p_i(x)\, \delta_{s_i} + p_{n+1}(x)\, \delta_{+\infty}$, and coverage
holds when $w$ is the true ratio. The ratio is estimated by a logistic
regression that separates calibration rows from the rows of the forecast
batch, on one-hot console and genre and standardised numeric attributes
(`intervals.weighted_categorical` and `intervals.weighted_numeric`). Its
coefficients $\beta$ minimize the negative log-likelihood plus the penalty
$\lVert \beta \rVert^2 / (2 C_w)$, with $C_w$ = `intervals.weighted_C` (1) and
an unpenalized intercept, and the ratio is
$\hat w(x) = \hat P(C = 1 \mid x) / \hat P(C = 0 \mid x) \cdot n_{cal}/n_{new}$,
with probabilities clipped to $[0.01, 0.99]$. The release year is excluded,
because it separates the two sets by construction. Batches of fewer than
`intervals.weighted_min_batch` (10) rows receive equal weights. When
$p_{n+1}(x) > \alpha$ the quantile is infinite; such rows receive the largest
calibration score, which voids the guarantee for them. For every fold the
interval report gives the share of such rows and the Kish effective size of
the calibration weights, which shows how many calibration rows the weighted
quantile rests on.

### 9.7 Normalized conformal intervals

The intervals of sections 9.2 and 9.5 have the same width on the log scale
for every release of a category, although the residual spread of a sequel
in an established franchise and of a new title from a small publisher
differ. Normalized conformal prediction (Lei et al., 2018) divides the score
by a fitted scale. A point model $\hat\mu$ and a scale model
$\hat\sigma > 0$ are fitted on $\mathcal{D}_1$, the scores on
$\mathcal{D}_2$ are

$$
s_i = \frac{|z_i - \hat\mu(x_i)|}{\hat\sigma(x_i)},
$$

and with $\hat q$ their conformal quantile the interval is
$[\hat\mu(x) - \hat q\,\hat\sigma(x), \hat\mu(x) + \hat q\,\hat\sigma(x)]$.
Neither model depends on $\mathcal{D}_2$, so the marginal guarantee of
section 9.2 holds unchanged. The scale model only redistributes width
across releases: the closer $\hat\sigma$ follows the conditional spread of
the residuals, the closer coverage within groups of releases comes to the
nominal level. A constant factor in $\hat\sigma$ is absorbed by $\hat q$.

The scale model (`intervals.scale_model`, ridge regression by default) is a
registered regressor fitted on the absolute residuals
$r_i = |z_i - \hat\mu(x_i)|$ of $\mathcal{D}_1$, an estimate of the
conditional mean absolute deviation. In-sample residuals of a flexible point
model are small where it has fitted noise, so the residuals are cross-fitted:
$\mathcal{D}_1$ is divided into `intervals.scale_folds` (3) folds by title,
and each fold receives the residuals of a point model fitted on the other
folds. These folds are not temporal, because their residuals only estimate
the relative spread; the interval is centred on $\hat\mu$ fitted on all of
$\mathcal{D}_1$. A regression on absolute residuals is not constrained to be
positive, so the scale is floored,

$$
\hat\sigma(x) = \max\{\hat s(x),\; c\,\bar r\},
$$

with $\hat s$ the fitted scale model, $\bar r$ the mean absolute residual of
$\mathcal{D}_1$ and $c$ = `intervals.scale_floor` (0.05).

The floor keeps the scores finite, but a release at the floor has its residual
divided by a small number that says nothing about its spread, and an ordinary
residual of such a release can be among the largest scores. The quantile
$\hat q$ then describes the floor, and the intervals of all other releases are
wider than they need to be. With `intervals.scale_link: log` the scale model
$\hat g$ is fitted on the logarithm of the floored residuals,

$$
\hat g(x) \approx E\left[\log \max\{r, c\,\bar r\} \mid x\right], \qquad
\hat\sigma(x) = \max\{e^{\hat g(x)},\; c\,\bar r\},
$$

the log-linear variance model of Harvey (1976) when $\hat g$ is linear, which
the Gaussian distribution of section 9.9 also uses. The scale is positive by
construction. It estimates a geometric instead of an arithmetic mean of the
residuals, a factor that $\hat q$ absorbs when the standardized residuals have
the same distribution in every release. The floor now enters the target, where
it raises the smallest residuals, most of them from releases with a small
spread, so the fitted scale varies less than the true one. The guarantee holds
for either link, and neither gives better intervals in general. The default is
`identity`, the regression on the residuals themselves.

For every fold the interval report gives the ratio of the 90th to the 10th
percentile of $\hat\sigma$ over the validation rows, which measures how much the
width varies, the share of rows at the floor, and that share among the largest
tenth of the calibration scores, which shows whether $\hat q$ rests on the
floor. A scale just above the floor has the same effect without being counted.

`vgsales intervals --scale-links` compares the two links
(`evaluation.scale_links`). The normalized intervals and the conformal
distribution of section 9.22 are fitted with each link on the rows of every
fold, with the same point model, cross-fitting folds and calibration years, so
the results differ by the link only. The report gives the pooled coverage, width
and scores, the spread of the coverage over the bins of section 9.12 and the two
shares at the floor, the signed-rank test of the fold scores, and the model
confidence set of the two links by the interval score (section 7.8), whose
p-value is that of a bootstrap test of equal expected scores with titles
resampled. The link is chosen from this comparison on the development years.

### 9.8 Scores of the predictive distribution

Coverage and the interval score assess one level. The continuous ranked
probability score of a predictive distribution $F$ (Matheson and Winkler,
1976; Gneiting and Raftery, 2007),

$$
\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}
\left(F(x) - \mathbf{1}\{y \le x\}\right)^2 dx
= 2 \int_0^1 \rho_\tau\left(y - F^{-1}(\tau)\right) d\tau,
$$

assesses all levels at once, in the units of $y$, and reduces to the
absolute error for a point forecast. The quantile form is given by Laio and
Tamea (2007) and Gneiting and Ranjan (2011). When $F_i$ is known through
quantiles $q_{i1} \le \dots \le q_{iK}$ at levels
$\tau_1 < \dots < \tau_K$, `evaluation.probabilistic` replaces the integral
by the mean over the levels,

$$
\mathrm{CRPS}_K(F_i, y_i) = \frac{2}{K} \sum_{k=1}^{K}
\rho_{\tau_k}(y_i - q_{ik}),
$$

which converges to the CRPS on the grid $\tau_k = k / (K + 1)$ as $K$
grows. Every interval method of this section defines three quantiles of a
release: the bounds at $\alpha/2$ and $1 - \alpha/2$ and the point forecast,
taken as the median. Quantile regression estimates the median directly; for
the conformal methods it is the back-transformed forecast of a model fitted
with squared error on $z$, which is the median when the residuals are
symmetric on that scale. With $K = 3$,

$$
\mathrm{CRPS}_3 = \frac{2}{3}\left(\frac{1}{2}\,|y - \hat y|
+ \frac{\alpha}{2}\, S_\alpha(l, u; y)\right),
$$

the weighted interval score of Bracher et al. (2021) with one interval,
which adds the absolute error of the median to the interval score.
`vgsales intervals` reports it on both scales (`crps3_log` and `crps3`). It
is a proper score of the three quantiles, not the CRPS of a distribution,
and compares forecasts at the same levels only. For a Gaussian forecast
$N(\mu, \sigma^2)$ of $z$ the module also provides the closed form of
Gneiting et al. (2005),

$$
\mathrm{CRPS} = \sigma\left\{\omega\left[2\Phi(\omega) - 1\right]
+ 2\varphi(\omega) - \frac{1}{\sqrt{\pi}}\right\},
\qquad \omega = \frac{z - \mu}{\sigma}.
$$

The probability integral transform $u_i = F_i(y_i)$ is uniform on
$[0, 1]$ when the forecasts are probabilistically calibrated and $F_i$ is
continuous (Dawid, 1984; Gneiting, Balabdaoui and Raftery, 2007). For three
quantiles the PIT is known up to one of four bins, whose probabilities under
calibration are $\alpha/2$, $(1 - \alpha)/2$, $(1 - \alpha)/2$ and
$\alpha/2$. Quantiles are equivariant under $z \mapsto e^z - 1$, so the bins
are the same on both scales. The interval report gives the shares of the
pooled out-of-fold rows in each bin with Pearson's chi-square test of
uniformity. Excess mass in the outer bins indicates intervals that are too
narrow, and an imbalance between the two middle bins a biased median, which
coverage alone does not separate. The test treats rows as independent while
releases of one year share market shocks, so its p-values are approximate.

### 9.9 Gaussian predictive distribution

`models.gaussian` gives a full predictive distribution of $z$,

$$
z \mid x \sim N\left(\hat\mu(x), \hat\sigma(x)^2\right), \qquad
\hat\sigma(x) = \hat c\, \hat s(x),
$$

with the point model of section 9.2 and a scale model, both fitted on
$\mathcal{D}_1$. If the residual is $z - \mu(x) = \sigma(x)\,\eta$ with
$\eta$ independent of $x$, then $\log|z - \mu(x)| = \log\sigma(x) +
\log|\eta|$, and a regression of the log absolute residuals on the
features estimates $\log\sigma(x)$ up to the constant $E\log|\eta|$, the
two-step estimator of multiplicative heteroscedasticity of Harvey (1976).
The residuals are cross-fitted over title folds as in section 9.7 and
raised to the floor $c_0 \bar r$ before the logarithm is taken, so that

$$
\hat s(x) = \max\left\{\exp \hat g(x),\; c_0 \bar r\right\},
$$

with $\hat g$ the fitted scale model, cannot fall to zero. This is the log link
of section 9.7, which this distribution always uses. The factor is
the maximum likelihood estimate on the calibration years with the mean held
at $\hat\mu$,

$$
\hat c = \left(\frac{1}{n} \sum_{i \in \mathcal{D}_2} e_i^2\right)^{1/2},
\qquad e_i = \frac{z_i - \hat\mu(x_i)}{\hat s(x_i)},
$$

which absorbs the constant $\exp(-E\log|\eta|)$ and corrects the level of
the scale for a change in spread between $\mathcal{D}_1$ and the latest
years. The central interval $\hat\mu(x) \pm z_{1-\alpha/2}\,\hat\sigma(x)$
has no finite-sample guarantee; its coverage is nominal only when the
standardized residuals are Gaussian. The tail ratio, the conformal quantile
of the $|e_i|$ divided by $z_{1-\alpha/2}\,\hat c$, is reported for every
fold: above one, the calibration residuals have heavier tails than the
Gaussian and the interval undercovers. On the original scale $1 + y$ is
log-normal, with median $e^{\hat\mu(x)}$, so the point forecast is the one
of the other methods.

`vgsales intervals` scores the distribution by the closed-form CRPS of
section 9.8 on the log scale (`crps_log`) and by its continuous PIT
$u_i = \Phi((z_i - \hat\mu_i)/\hat\sigma_i)$ on ten equal bins, with the
one-sample Kolmogorov-Smirnov test of uniformity. A U-shaped histogram
indicates distributions that are too narrow, a hump distributions that are
too wide, and a slope a biased centre. Section 9.14 replaces the normal by a
Student-t distribution with estimated degrees of freedom.

### 9.10 Quantile regression on a grid

`models.quantile.QuantileGridRegressor` fits one LightGBM quantile model at
each level $\tau_k = k/(K + 1)$, $k = 1, \dots, K$, with $K$ =
`intervals.n_levels` (19), and rearranges the $K$ quantiles of each row as
in section 9.1. The grid contains the median and the bounds of the central
interval when $(K + 1)\alpha/2$ is an integer and $K$ is odd, which is
checked when the method is built. The quantile grid and the parametric
distributions of sections 9.9 and 9.14 are all scored by
$\mathrm{CRPS}_K$ on this grid (section 9.8), the Gaussian through its
quantiles $\hat\mu_i + \hat\sigma_i \Phi^{-1}(\tau_k)$ and the Student-t
through $\hat\mu_i + \hat\sigma_i F_{\hat\nu}^{-1}(\tau_k)$, so that
nonparametric and parametric distributions are compared at the same levels, on the log scale and in units, with
quantiles below zero sales raised to zero. The PIT is binned between
consecutive grid quantiles into $K + 1$ bins of expected share $1/(K + 1)$
and tested with Pearson's chi-square statistic with $K$ degrees of freedom.
The $K$ models are fitted independently, so the cost of a fit grows linearly
with $K$.

### 9.11 Adaptive conformal inference

The intervals of section 9.2 use the level $\alpha$ in every forecast year.
When the scores of the forecast years are larger than those of the
calibration years, coverage falls below $1 - \alpha$ and stays there for as
long as the shift persists. Adaptive conformal inference (Gibbs and Candès,
2021), implemented in `models.adaptive`, keeps a working level $\alpha_t$
for forecast year $t$ and corrects it from the coverage realized in that
year. With calibration scores $s_{t,(1)} \le \dots \le s_{t,(n_t)}$, the
half-width of year $t$ is $\hat q_t = s_{t,(k_t)}$ with
$k_t = \lceil (n_t + 1)(1 - \alpha_t) \rceil$, infinite when
$k_t > n_t$ and the empty set when $k_t < 1$. After the sales of year $t$
are observed, with $\mathrm{err}_t$ the share of its releases outside their
intervals,

$$
\alpha_{t+1} = \alpha_t + \gamma\,(\alpha - \mathrm{err}_t),
$$

so undercoverage in one year widens the intervals of the next. With
$\gamma = 0$ the level stays at $\alpha$ and the method is split conformal
prediction. Gibbs and Candès update after each observation; here the sales
of all releases of a year become known together, so $\mathrm{err}_t$ is
the miscoverage rate of the year. Their argument carries over: a level
below zero covers every release and a level above one none, so
$\alpha_t \in [-\gamma, 1 + \gamma]$ when $\alpha_1 \in [0, 1]$, and summing
the updates gives, for any sequence of data,

$$
\left| \frac{1}{T} \sum_{t=1}^{T} \mathrm{err}_t - \alpha \right|
\le \frac{\max\{\alpha_1, 1 - \alpha_1\} + \gamma}{\gamma T}.
$$

The bound concerns the mean of the yearly miscoverage rates, which weights
every year equally, holds without exchangeability, and says nothing about
a single year. Over the few years of this design it is loose.

The method is sequential, so it is evaluated over consecutive years rather
than on the folds of section 4.2 (`evaluation.adaptive`). For each of the
last `intervals.adaptive_years` (10) development years, the point model is
refitted on the earlier years and calibrated on their latest
`intervals.calibration_years`, as in section 9.2, and the absolute
residuals of the year are stored. The level recursion then runs over the
stored years for each step size in `intervals.adaptive_gammas` (0.1, 0.25
and 0.5) and for $\gamma = 0$, so every method shares the point forecasts
and calibration scores and differs only in its working level. `vgsales
intervals` reports, for each step size, the mean of the yearly coverages,
the pooled coverage, the deviation of the mean miscoverage from $\alpha$
next to its bound, the largest and the root mean square deviation of the
yearly coverage from $1 - \alpha$, the mean width of the bounded years and
the number of unbounded years, with the coverage and the working level of
every year. A large $\gamma$ reacts within a year to a shift but makes the
width fluctuate; a small one behaves like split conformal prediction over a
short horizon. Section 12.1 applies the same update to the served bundle
once the sales of release years after its fitting years are known.

### 9.12 Coverage across the range of the forecast

Coverage by release year, genre and console generation checks the interval
within groups defined by the inputs. A residual scale that grows or shrinks
with the size of a release shows instead across the range of the point
forecast. For each method, `vgsales intervals` sorts the pooled
out-of-fold rows by the method's own point forecast $\hat y_i$ and splits
them into $B$ = `intervals.forecast_bins` (5) bins of equal size, with ties
broken by row order so that every bin is filled. For bin $b$ it reports the
range of the forecasts, the coverage with its Wilson interval, the shares
below and above, and the mean width and interval score on the log scale.
With $O_{b1}$ and $O_{b0}$ the covered and missed rows of bin $b$, $n_b$ its
size and $\bar c$ the pooled coverage of the method, Pearson's statistic

$$
X^2 = \sum_{b=1}^{B} \left[
\frac{(O_{b1} - n_b \bar c)^2}{n_b \bar c}
+ \frac{(O_{b0} - n_b (1 - \bar c))^2}{n_b (1 - \bar c)}
\right]
$$

is referred to the $\chi^2_{B-1}$ distribution as a test of equal coverage
across the bins, and is reported with the spread between the largest and
the smallest bin coverage and the largest distance of a bin from
$1 - \alpha$. The bins are formed from the forecast, which is known before
release; bins of the observed sales would show undercoverage in both tails
by construction. When the scale depends on the forecast, a method of
constant width on the log scale, such as split conformal intervals,
over-covers the bins with small residuals and under-covers those with large
ones, while normalized intervals, conformalized quantile regression and the
predictive distributions should reduce the spread. The test treats rows as
independent, so under the dependence of releases within a year its p-value
is approximate.

### 9.13 Slate forecasts

Budgets are set for a slate of releases rather than for one title. For the
releases $i$ of a slate, the Gaussian distribution of section 9.9 gives
$z_i \sim N(\hat\mu_i, \hat\sigma_i^2)$. Releases of one year share market
conditions that the features do not describe, such as the installed base
of the platforms and the strength of competing releases, so their errors
are correlated and the uncertainty of the total
$S = \sum_i y_i$ is larger than independent forecasts imply. `models.slate`
decomposes the error of release $i$, released in year $t(i)$, into a
component shared by the releases of that year and an idiosyncratic one,

$$
z_i - \hat\mu_i = \tau_i\, \eta_{t(i)}
+ \left(\hat\sigma_i^2 - \tau_i^2\right)^{1/2} \varepsilon_i,
\qquad \tau_i = \min\{\tau, \hat\sigma_i\},
$$

with independent standard normal $\eta_t$ and $\varepsilon_i$. Every
release keeps its predictive distribution, and the year effect adds the
covariance $\tau_i \tau_j$ between releases of the same year; $\tau = 0$
gives independent releases. The variance $\tau^2$ is estimated from
out-of-sample residuals $r_i = z_i - \hat\mu(x_i)$ of the latest
`slate.year_effect_years` (8) training years, each year predicted by the
point model fitted on strictly earlier years that span at least
`slate.min_train_years` (5) years. If $r_i = \delta_t + e_i$ with
$E[\delta_t^2] = \tau^2$, $E[e_i \mid t] = 0$ and within-year variance
$\omega_t^2$, the mean residual of the $n_t$ rows of year $t$ satisfies
$E[\bar r_t^2] = \tau^2 + \omega_t^2 / n_t$, and with $s_t^2$ the sample
variance of the residuals of year $t$,

$$
\hat\tau^2 = \max\left\{0,\; \frac{1}{T} \sum_{t=1}^{T}
\left(\bar r_t^2 - \frac{s_t^2}{n_t}\right)\right\}
$$

over the $T$ years with at least two residuals is the moment estimator of
the between-group variance of a one-way random effects model (Searle et
al., 1992) with the group mean held at zero, unbiased before truncation.
The second moment is taken around zero, so a bias of the point model that
persists across years counts as shared error of the total. The total in
millions of units, $S = \sum_i \max\{e^{z_i} - 1, 0\}$, has no closed form;
it is drawn by Monte Carlo (`slate.n_draws`, 10,000 draws), and quantiles of
the draws give its central interval.

`vgsales slate` evaluates the slate forecasts on the expanding-window folds
(`evaluation.slate`). In each fold the Gaussian method and $\hat\tau^2$ are
fitted on the training rows, and the releases of the validation year form
one slate, forecast with independent releases and with the year effect
from the same random numbers, so that the two forecasts differ only through
$\tau$. Each forecast of a total is scored by the coverage of its central
interval, its width and interval score on the $\log(1 + S)$ scale, the CRPS
of the draws on that scale in the energy form of Gneiting and Raftery
(2007), the PIT of the observed total and the log ratio of the observed
total to the median forecast. The per-slate interval scores of the two
forecasts are compared with the paired Wilcoxon signed-rank test. There is
one slate per validation year, so coverage over five slates is a coarse
check, and the test has the resolution discussed in section 7.3.

### 9.14 Student-t predictive distribution

The tail ratio of section 9.9 and the outer bins of the PIT detect
standardized residuals with heavier tails than the normal. Unit sales keep a
heavy right tail after the log transform, and the root mean square estimate
of $\hat c$ is then inflated by the few largest residuals: the Gaussian
distribution is too wide near its centre and still too narrow in its tails.
`models.student_t` keeps the point model, the scale model and the
standardized calibration residuals $e_i$ of section 9.9 and replaces the
normal by a location-scale Student-t distribution,

$$
z \mid x = \hat\mu(x) + \hat c\, \hat s(x)\, T_\nu, \qquad T_\nu \sim t_\nu,
$$

with the factor and the degrees of freedom estimated jointly by maximum
likelihood on the calibration years, the location held at zero (Lange et
al., 1989),

$$
(\hat c, \hat\nu) = \arg\max_{c > 0,\; \nu \in [\nu_{\min}, \nu_{\max}]}
\sum_{i \in \mathcal{D}_2} \left[\log f_\nu(e_i / c) - \log c\right],
$$

where $f_\nu$ and $F_\nu$ are the density and the distribution function of
the standard t. The lower bound $\nu_{\min} = 1.5$ keeps the mean and the
CRPS finite, and the upper bound $\nu_{\max} = 200$ stands for the Gaussian
limit, which the estimate reaches when the residuals show no excess
kurtosis. The likelihood is maximized by L-BFGS-B from $\nu = 10$ and the
root mean square of the $e_i$. The factor is not the standard deviation of
the distribution, which is $\hat c\, \hat s(x) \sqrt{\nu / (\nu - 2)}$ for
$\nu > 2$. The central interval is
$\hat\mu(x) \pm t_{\hat\nu, 1-\alpha/2}\, \hat c\, \hat s(x)$ and, like the
Gaussian interval, has no finite-sample guarantee. With
$\hat\sigma(x) = \hat c\, \hat s(x)$, the CRPS has the closed form (Jordan
et al., 2019)

$$
\mathrm{CRPS} = \sigma \left\{ \omega\left[2F_\nu(\omega) - 1\right]
+ 2 f_\nu(\omega)\, \frac{\nu + \omega^2}{\nu - 1}
- \frac{2\sqrt{\nu}\, B\left(\frac{1}{2}, \nu - \frac{1}{2}\right)}
{(\nu - 1)\, B\left(\frac{1}{2}, \frac{\nu}{2}\right)^2} \right\},
\qquad \omega = \frac{z - \mu}{\sigma},
$$

with $B$ the beta function, and the continuous PIT is
$u_i = F_{\hat\nu}((z_i - \hat\mu_i) / \hat\sigma_i)$. `vgsales intervals`
scores the method like the Gaussian distribution, by the closed-form CRPS,
the continuous PIT and $\mathrm{CRPS}_K$ on the grid of section 9.10, and
reports for every fold the degrees of freedom and the tail ratio, here the
conformal quantile of the $|e_i|$ divided by $t_{\hat\nu, 1-\alpha/2}\,
\hat c$. The estimate of $\nu$ rests on the largest of the few hundred
residuals of a calibration set and is imprecise. Both parametric
distributions are symmetric on the log scale; section 9.18 corrects their
shape on the calibration years, and section 9.20 replaces the parametric
family by a mixture.

### 9.15 Quantile grid from the entity-embedding network

The quantile grid of section 9.10 fits $K$ boosters that share nothing.
`models.neural.quantile` feeds the embeddings and hidden layers of the
network of section 6.4 into an output layer $a(x) \in \mathbb{R}^K$ with
one unit per level of the same grid, and trains the network on the pinball
loss averaged over the grid,

$$
\mathcal{L}(\theta) = \frac{1}{nK} \sum_{i=1}^{n} \sum_{k=1}^{K}
\rho_{\tau_k}\left(z_i - \hat q_k(x_i)\right),
$$

the quantile regression loss of Koenker and Bassett (1978) for all levels
at once and, up to the factor 2, the $\mathrm{CRPS}_K$ of section 9.8 on
the log scale. The quantiles increase by construction,

$$
\hat q_1(x) = a_1(x), \qquad
\hat q_k(x) = \hat q_{k-1}(x) + \operatorname{softplus}\left(a_k(x)\right),
\quad k = 2, \dots, K,
$$

so that no rearrangement is needed. The biases of the output layer start at
the empirical quantiles of the training target, with
$\operatorname{softplus}^{-1}(d) = \log(e^d - 1)$ applied to their
increments, so that training starts from the unconditional distribution.
The number of epochs is selected by early stopping on the pinball loss of
the inner temporal fold, and the network is refitted on all training rows
as in section 6.4. The method is registered as `mlp_quantile_grid` (dl
extras), reads the median and the central interval from the grid, is scored
like the LightGBM grid and can set the quantities of section 9.17.

### 9.16 Finite-sample coverage by simulation

Coverage measured on release years mixes departures of an implementation
from its method with departures of the data from exchangeability.
`evaluation.simulation` separates the two by Monte Carlo on data whose
generating process is known. Each replication of the static design draws a
proper training set, a calibration set that holds the latest
`intervals.calibration_years` release years, and a test set from

$$
z = 1 + 0.8 x_1 - 0.4 x_2 + \sigma_g e^{h x_2} \varepsilon,
$$

with $x_1, x_2 \sim N(0, 1)$, a group $g$ drawn with probability $\pi_g$
and residual scale $\sigma_g$, heteroscedasticity $h$ and Student-t noise
$\varepsilon$ with $\nu$ degrees of freedom scaled to unit variance. The
`simulation` section sets three groups with $\sigma_g$ = 0.5, 1 and 2 and
$\pi_g$ = 0.5, 0.3 and 0.2, $h = 0.3$, $\nu = 5$, and 500 training, 400
calibration and 1,000 test rows. Split, Mondrian (by group) and normalized
conformal intervals are fitted around a least-squares point model on $x_1$,
$x_2$ and the group indicators, with the estimators of `models` and the
settings of the `intervals` section; the linear scale model of the
normalized method cannot represent the exponential scale exactly. The test
rows are scored as drawn (`exchangeable`) and with their residual scale
multiplied by $\lambda$ = `simulation.shift` (1.5) (`scale_shift`), which
breaks exchangeability between the calibration and the test rows and leaves
the point model unchanged.

For $n$ exchangeable calibration rows with continuous scores, the coverage
$C$ of the split conformal interval conditional on the calibration set
follows $\mathrm{Beta}(k, n + 1 - k)$ with
$k = \lceil (n + 1)(1 - \alpha) \rceil$ (Vovk, 2012), so that
$E[C] = k / (n + 1)$, which lies in
$[1 - \alpha, 1 - \alpha + 1 / (n + 1))$. The coverage $\hat C$ measured on
$m$ test rows is binomial given the calibration set, and across
replications

$$
\operatorname{Var}(\hat C) = \operatorname{Var}(C)
+ \frac{E[C (1 - C)]}{m}, \qquad
\operatorname{Var}(C) = \frac{a b}{(a + b)^2 (a + b + 1)}, \qquad
E[C (1 - C)] = \frac{a b}{(a + b)(a + b + 1)},
$$

with $a = k$ and $b = n + 1 - k$. The same holds for the normalized method,
whose scale model is fitted without the calibration rows, and within each
Mondrian group that receives its own quantile, with $n_g$ in place of $n$.
The conformal predictive distribution of section 9.22 is simulated with the
point and scale models of the normalized method. Its central interval lies
between the order statistics of ranks $k_l = \lfloor (n + 1)\alpha/2 \rfloor$
and $k_u = \lceil (n + 1)(1 - \alpha/2) \rceil$ of the signed scores, so the
formulas apply with $a = k_u - k_l$. Its randomized PIT values are pooled over
the replications in ten bins, which have equal shares on exchangeable rows.
The simulation reports the mean coverage over replications with its Monte
Carlo interval next to $k / (n + 1)$, and the spread across replications
next to its theoretical value.

The sequential design checks adaptive conformal inference (section 9.11)
over `simulation.n_steps` (20) release years of `simulation.n_per_year`
(100) rows, whose absolute residuals are $\sigma_t |\varepsilon|$. The
calibration set of year $t$ holds the residuals of the
`intervals.calibration_years` years before it. Under `exchangeable` the
scale is constant; under `scale_shift` it grows by the factor
$d$ = `simulation.drift` (1.05) per year, so the calibration residuals lag
behind the forecast year. Split conformal intervals and adaptive intervals
with the step sizes of `intervals.adaptive_gammas` run on the same
residuals. The bound of section 9.11 holds for every sequence, so the share
of replications within it must be one; it is reported as a check of the
implementation, next to the mean coverage and the root mean square
deviation of the yearly coverage. `vgsales simulate` runs both designs with
`simulation.n_replications` (500) replications and reads no extract.

### 9.17 Decision costs of predictive distributions

Proper scores rank predictive distributions over all levels at once. A
production run, an initial shipment or a marketing budget is set at one
quantity $q$, and what matters is its cost once the sales $y$ are known.
With a cost $c_u$ per unit of unmet demand and $c_o$ per unit produced and
not sold, the realized newsvendor cost is

$$
C(q, y) = c_u (y - q)^+ + c_o (q - y)^+
= (c_u + c_o)\, \rho_\tau(y - q), \qquad
\tau = \frac{c_u}{c_u + c_o},
$$

and its expectation under a predictive distribution $F$ of $y$ is
minimized by the quantile of $F$ at the critical fractile $\tau$ (Arrow et
al., 1951). The mean cost of a quantity rule is therefore a scaled quantile
score at level $\tau$, a consistent scoring function for the
$\tau$-quantile (Gneiting, 2011). Since $z$ increases with $y$, the
$\tau$-quantile of $y$ is $e^{Q_z(\tau \mid x)} - 1$, with $Q_z$ the
quantile function of the predictive distribution of $z$.

`evaluation.decisions` sets one quantity per validation release, fractile
and rule on every expanding-window fold:

- each distribution in `decisions.methods` (`gaussian`, `student_t`,
  `recalibrated`, `conformal_distribution`, `quantile_grid`,
  `mlp_quantile_grid`, `mlp_mixture` or `quantile_average`)
  orders $e^{Q_z(\tau \mid x)} - 1$. Between the levels of a grid the
  quantile is interpolated linearly on the log scale, and outside them it
  is held at the outermost level;
- `point` orders the point forecast $e^{\hat\mu(x)} - 1$ of
  `intervals.point_model`, fitted on all training years, whatever the
  costs;
- `point_markup` orders $e^{\hat\mu(x) + m_\tau} - 1$, with $m_\tau$ the
  $\lceil (n + 1)\tau \rceil$-th smallest signed residual
  $z_i - \hat\mu_1(x_i)$ of the $n$ calibration rows of the latest
  `intervals.calibration_years`, and $\hat\mu_1$ the point model fitted on
  the earlier training years. It is a one-sided split conformal quantile: a
  margin of constant log width that depends on the costs but not on the
  release.

Quantities below zero are raised to zero. The costs are
`decisions.underage_costs` (1, 3 and 9, the fractiles 0.5, 0.75 and 0.9)
and `decisions.overage_cost` (1), per million units. `vgsales decisions`
reports for every fractile and rule the mean cost per release, pooled over
the validation releases and averaged over the folds, the cost relative to
`point`, the in-stock rate, which is the share of releases with $q \ge y$
and equals $\tau$ in expectation for a calibrated distribution, and the
ratio of the total quantity to the total demand. The fold mean costs of
every rule are compared with those of `point` by the signed-rank test of
section 7.3. The comparison with `point` measures the value of using the
costs at all, and the comparison with `point_markup` the value of a
release-specific spread. The costs inherit the heavy tail of unit sales, so
a few large releases account for much of the pooled cost of every rule.
Section 9.21 compares the rules under every scoring function that is
consistent for the quantile at the fractile, of which the linear cost is
one.

### 9.18 Recalibration of the parametric distributions

The PIT histograms of sections 9.9 and 9.14 detect miscalibration of the
parametric distributions but do not correct it, and both families are
symmetric on the log scale, so a skewed residual distribution is
misrepresented whatever the weight of the tails. Recalibration (Kuleshov et
al., 2018), implemented in `models.recalibration`, keeps a base
distribution $F(\cdot \mid x)$ and changes the levels at which its
quantiles are read. The base distribution, `intervals.recalibration_base`
(`student_t`), is fitted as in section 9.9 or 9.14: the point and scale
models on $\mathcal{D}_1$, the scale factor and, for the Student-t, the
degrees of freedom on the calibration years $\mathcal{D}_2$. With
$u_i = F(z_i \mid x_i)$ the PIT values of the $n$ rows of $\mathcal{D}_2$
and $\hat R$ their empirical distribution function, the recalibrated
distribution function is $\hat R(F(z \mid x))$, and its quantile at level
$\tau$ is

$$
\tilde q_\tau(x) = F^{-1}\left(\hat Q_u(\tau) \mid x\right),
$$

with $\hat Q_u$ the empirical quantile function of the $u_i$, interpolated
linearly between order statistics and clipped to
$[1/(2n),\, 1 - 1/(2n)]$ so that every quantile is finite. When $F$ has the
right shape the $u_i$ are uniform and $\hat Q_u$ estimates the identity.
The map $\tau \mapsto \hat Q_u(\tau)$ is non-decreasing, so the
recalibrated quantiles do not cross. Kuleshov et al. fit the map by
isotonic regression of the empirical frequencies on the PIT values; these
frequencies are already monotone, so the isotonic fit is the empirical
distribution function itself.

The point and scale models are out of sample on $\mathcal{D}_2$, while the
scale factor and the degrees of freedom are estimated on the same rows as
the map. They set the spread of the $u_i$, and the map corrects the
remaining shape, such as skewness or tails heavier than the family allows.
Estimating the map on the rows that calibrate the distribution keeps the
two consistent; a map estimated on one fit and applied to a refitted
distribution would combine the sampling errors of two scale factors. The
correction is marginal over the calibration rows: a distribution that is
too wide for small releases and too narrow for large ones can have uniform
PIT values and keeps both errors. The map does not correct a change of
shape between the calibration years and the forecast years, and, like its
base distribution, the recalibrated distribution has no finite-sample
coverage guarantee.

The recalibrated distribution is known through its quantiles on the grid of
section 9.10, which holds the median and the bounds of the central
interval. It is registered as the interval method `recalibrated`, scored
like the quantile grid by $\mathrm{CRPS}_K$ and the binned PIT, and
available to `vgsales decisions` (section 9.17). For every fold `vgsales
intervals` reports the Kolmogorov-Smirnov distance of the calibration PIT
values from the uniform, which the map removes on those rows, and the
levels $\hat Q_u(\alpha/2)$ and $\hat Q_u(1 - \alpha/2)$ of the base
distribution at which the bounds of the central interval are read. Without
recalibration they are $\alpha/2$ and $1 - \alpha/2$. A shift of both in
the same direction corrects a biased median, levels moved apart or closer
together correct the width, and an asymmetric shift corrects a skewed
residual distribution.

### 9.19 Backtests of interval misses

Coverage by release year, genre, console generation and forecast bin
(sections 9.4 and 9.12) compares the share of misses with $\alpha$ within
groups of releases. Interval forecasts in market risk, value-at-risk
forecasts in particular, are backtested on two properties of the sequence
of misses in time (Christoffersen, 1998): unconditional coverage, a miss
rate equal to $\alpha$, and independence, a miss no more likely after a
miss than after a hit. Releases of one period share market conditions that
the features do not describe, so misses can cluster in time even when
their rate is right. `evaluation.backtest` orders the releases by release
month and, with $I_t = \mathbf{1}\{z_t \notin [l_t, u_t]\}$ the miss
indicator of release $t = 1, \dots, T$ and $x = \sum_t I_t$, computes the
proportion-of-failures statistic of Kupiec (1995), the likelihood ratio of
a miss probability $\alpha$ against $\hat\pi = x / T$,

$$
\mathrm{LR}_{uc} = -2 \log \frac{(1 - \alpha)^{T - x}\, \alpha^{x}}
{(1 - \hat\pi)^{T - x}\, \hat\pi^{x}} \;\sim\; \chi^2_1 .
$$

Christoffersen's test of independence takes a first-order Markov chain of
the misses as the alternative. With $n_{ij}$ the number of transitions from
$I_{t-1} = i$ to $I_t = j$, the miss probabilities
$\hat\pi_{01} = n_{01} / (n_{00} + n_{01})$ after a hit and
$\hat\pi_{11} = n_{11} / (n_{10} + n_{11})$ after a miss, and the pooled
rate $\hat\pi_2 = (n_{01} + n_{11}) / (T - 1)$,

$$
\mathrm{LR}_{ind} = -2 \log
\frac{(1 - \hat\pi_2)^{n_{00} + n_{10}}\, \hat\pi_2^{\,n_{01} + n_{11}}}
{(1 - \hat\pi_{01})^{n_{00}}\, \hat\pi_{01}^{\,n_{01}}\,
(1 - \hat\pi_{11})^{n_{10}}\, \hat\pi_{11}^{\,n_{11}}}
\;\sim\; \chi^2_1 .
$$

The joint test of conditional coverage replaces $\hat\pi_2$ by $\alpha$ in
the numerator, with $\mathrm{LR}_{cc} \sim \chi^2_2$. It is computed on the
$T - 1$ transitions, conditional on the first release, so it equals
$\mathrm{LR}_{ind}$ plus the proportion-of-failures statistic of the last
$T - 1$ releases. Terms with a zero count are zero ($0 \log 0 = 0$), and a
sequence in which no miss is followed by another release leaves
$\hat\pi_{11}$ undefined and its terms out.

The feature frame records the release year and month of a release but not
its day, so the releases of one month tie. They are put in a random order
drawn with the configured `seed`, the same for every method, rather than in
the order of the rows: the extract is sorted by sales, and that order would
place the misses of the best-selling releases of a month next to each
other. The releases of a month stay contiguous, so a shock shared by them
still produces a run of misses. `vgsales intervals` backtests the pooled
out-of-fold intervals of every method, and `vgsales bundle` the holdout
intervals of the bundle on all holdout rows and on the uncensored rows
(section 12.1). Both report $T$, $x$, the miss rate, the three statistics
with their p-values, and $\hat\pi_{01}$ and $\hat\pi_{11}$.

The distributions of the statistics are asymptotic. With a few hundred
releases and $\alpha = 0.1$ the independence test has little power against
weak clustering. On the pooled out-of-fold rows, the releases of one
validation year are forecast by the model of one fold, so a fold whose
model is biased produces a run of misses as well, and a rejection of
independence there can reflect a shift between years rather than shocks
shared within a month.

### 9.20 Mixture density network

The Gaussian and Student-t distributions are symmetric on the log scale, and
the network of section 9.15 gives quantiles on a grid but no density.
`models.neural.mixture` implements a mixture density network (Bishop,
1994): the embeddings and hidden layers of section 6.4 feed an output layer
with $3M$ units $(a, b, c)$, from which

$$
\pi_m(x) = \frac{e^{a_m(x)}}{\sum_{l=1}^{M} e^{a_l(x)}}, \qquad
\mu_m(x) = b_m(x), \qquad
\sigma_m(x) = \sigma_{\min} + \operatorname{softplus}\left(c_m(x)\right),
$$

define the predictive density of $z$,

$$
f(z \mid x) = \sum_{m=1}^{M} \frac{\pi_m(x)}{\sigma_m(x)}\,
\varphi\left(\frac{z - \mu_m(x)}{\sigma_m(x)}\right),
$$

with $M$ = `intervals.mixture_components` (3) and $\sigma_{\min}$ =
`intervals.mixture_min_scale` (0.01). The softmax keeps the weights on the
simplex, and the floor on the scales stops a component from collapsing
onto a few training points, where the likelihood is unbounded. The network
is trained on the negative log-likelihood
$-n^{-1} \sum_i \log f(z_i \mid x_i)$, computed as a log-sum-exp over the
components. The logarithmic score is proper (Gneiting and Raftery, 2007),
so the network estimates the conditional distribution rather than a point;
with $M = 1$ it is a heteroscedastic Gaussian regression. A mixture can be
skewed or bimodal, for example when a release either reaches a broad
market or stays a niche title. The biases of the output layer start at
equal weights, at means equal to the quantiles $(m - 1/2)/M$ of the
training target and at scales equal to its standard deviation, so that
training starts near the unconditional distribution. The number of epochs
is selected by early stopping on the negative log-likelihood of the inner
temporal fold, and the network is refitted on all training rows as in
section 6.4.

The quantile function of a mixture has no closed form. Because
$F(z \mid x) = \sum_m \pi_m \Phi((z - \mu_m)/\sigma_m)$ is a convex
combination of the component distribution functions, its quantile at level
$\tau$ lies between the smallest and the largest component quantile
$\mu_m + \sigma_m \Phi^{-1}(\tau)$: below the smallest every component
distribution function is below $\tau$, and at the largest every one has
reached it. `models.mixture` bisects $F$ on this bracket until it is
narrower than $10^{-10}$, which gives the quantiles on the grid of section
9.10. The method is registered as the interval method `mlp_mixture` (dl
extras, with the settings of `models.params.mlp`), reads the median and the
central interval from the grid, is scored like the quantile grid and can
set the quantities of section 9.17. For every fold `vgsales intervals`
reports the selected number of epochs, the validation negative
log-likelihood per row, the effective number of components
$1 / \sum_m \pi_m(x)^2$ averaged over the validation releases, and the
quartile skewness

$$
\frac{Q(3/4 \mid x) + Q(1/4 \mid x) - 2\,Q(1/2 \mid x)}
{Q(3/4 \mid x) - Q(1/4 \mid x)}
$$

averaged over the same releases, which is zero for a symmetric
distribution. The components are not identified, since permuting them
leaves the density unchanged, so only the mixture is interpreted. Unlike
the parametric distributions, the network is not calibrated on the latest
training years, and its predictive distribution carries no coverage
guarantee.

### 9.21 Murphy diagrams and forecast dominance

The mean cost of section 9.17 ranks the quantity rules under one scoring
function, the pinball loss in units. A scoring function $S(q, y)$ is
consistent for the $\tau$-quantile when its expectation under any
distribution of $y$ is minimized by the $\tau$-quantile. Under mild
conditions the consistent scoring functions are the generalized piecewise
linear functions

$$
S(q, y) = \left(\mathbf{1}\{y < q\} - \tau\right)\left(g(q) - g(y)\right),
$$

with $g$ non-decreasing (Gneiting, 2011). The pinball loss takes
$g(q) = q$, and the pinball loss on the log scale takes
$g(q) = \log(1 + q)$; the two can rank a pair of rules differently. Ehm et
al. (2016) show that every member of the class is a mixture
$S = \int S_{\tau, \theta}\, dH(\theta)$, with $H \ge 0$, of the elementary
scores

$$
S_{\tau, \theta}(q, y) = \left(\mathbf{1}\{y < q\} - \tau\right)
\left(\mathbf{1}\{\theta < q\} - \mathbf{1}\{\theta < y\}\right),
\qquad \theta \in \mathbb{R}.
$$

The elementary score is $1 - \tau$ when $y \le \theta < q$ and $\tau$ when
$q \le \theta < y$, and zero otherwise: the cost of the binary decision
whether to exceed the threshold $\theta$, with the cost ratio of the
fractile. With $H$ the Lebesgue measure the mixture is the pinball loss, so
the mean elementary score

$$
\bar S(\theta) = \frac{1}{n} \sum_{i=1}^{n} S_{\tau, \theta}(q_i, y_i)
$$

integrates over $\theta$ to the mean pinball loss, which is the mean cost
divided by $c_u + c_o$. The Murphy diagram plots $\bar S$ against
$\theta$ for each rule. When the curve of rule $A$ lies on or below that of
rule $B$ at every threshold, $A$ scores no worse than $B$ under every
consistent scoring function for the $\tau$-quantile on these releases: $A$
dominates $B$. When the curves cross, a scoring function that puts its
weight on the thresholds where one rule scores lower ranks that rule first,
and the choice depends on the range of quantities where the costs matter
most.

The elementary scores depend on $q$, $y$ and $\theta$ through their order
only, so for an increasing map $h$ the diagram of $h(q_i)$ and $h(y_i)$ at
$h(\theta)$ equals that of $q_i$ and $y_i$ at $\theta$. Dominance in units
and on the log scale is therefore the same statement; only the integral
depends on the scale. $\bar S$ is piecewise constant, with jumps at the
quantities and the observations, and zero below the smallest and from the
largest of them. `evaluation.murphy` evaluates dominance and the integral
exactly at these points and draws the diagram on `decisions.n_thresholds`
(200) thresholds spaced evenly in $\log(1 + \theta)$ between the smallest
and the largest quantity or demand. At every fractile, `vgsales decisions`
compares each rule with `point` on the pooled validation releases of the
folds: it reports the shares of the thresholds at which the rule scores
below and above `point`, whether either dominates the other, and the
largest excess of each curve over the other, and draws the diagrams when
matplotlib is installed. A rule that dominates `point` is preferable to it
for every cost structure in the class at that fractile, not only for the
linear cost. Dominance on one sample is an empirical statement, not a test.

### 9.22 Conformal predictive distributions

The parametric, recalibrated and quantile-based distributions of the preceding
sections carry no finite-sample guarantee, and the conformal intervals of
sections 9.2 to 9.7 guarantee the coverage of one central interval only. A
conformal predictive system (Vovk et al., 2019) gives a full predictive
distribution whose probability integral transform is uniform in finite
samples when the calibration and forecast releases are exchangeable.
`models.conformal_distribution` implements the split version (Vovk et al.,
2020). The point model $\hat\mu$ and the scale model
$\hat\sigma$ of section 9.7 are fitted on the proper training set
$\mathcal{D}_1$, and the calibration years $\mathcal{D}_2$ give the signed,
standardized residuals

$$
e_i = \frac{z_i - \hat\mu(x_i)}{\hat\sigma(x_i)}, \qquad
i \in \mathcal{D}_2,
$$

with $\hat\sigma \equiv 1$ when `intervals.conformal_distribution_scaled` is
false. Let $e_{(1)} \le \dots \le e_{(n)}$ be the sorted scores and $j$ the
number of them below the score of a new release. Under exchangeability and
with continuous scores, $j$ is uniform on $\{0, \dots, n\}$, so
$P(z \le \hat\mu(x) + \hat\sigma(x) e_{(k)}) = k / (n + 1)$. The quantile at
level $\tau$ is

$$
q_\tau(x) = \hat\mu(x) + \hat\sigma(x)\, e_{(k_\tau)}, \qquad
k_\tau = \begin{cases}
\lfloor (n + 1)\tau \rfloor, & \tau < 1/2, \\
\lceil (n + 1)\tau \rceil, & \tau \ge 1/2,
\end{cases}
$$

which rounds the rank outwards, so that each tail has at most its nominal
probability. The central interval $[q_{\alpha/2}, q_{1 - \alpha/2}]$ has
expected coverage $(k_{1 - \alpha/2} - k_{\alpha/2}) / (n + 1) \ge 1 - \alpha$.
A quantile is finite when $1 \le k_\tau \le n$, so the grid of $K$ levels
needs $n \ge K$ calibration rows. With $b$ calibration scores below the score
of a release, $c$ equal to it and $U$ uniform on $(0, 1)$, the randomized PIT
of the release,

$$
u = \frac{b + U (c + 1)}{n + 1},
$$

is exactly uniform under exchangeability, with or without ties.

The distribution takes the empirical shape of the calibration residuals, so
it is skewed when they are, and its median is the point forecast shifted by
the median score, which removes a median bias on the calibration years. The
guarantee is marginal over releases: the scale model changes how the spread
varies between releases, not the validity. It is also marginal over
calibration sets. Given one set, the distribution function deviates from the
identity by the error of the empirical distribution of $n$ scores, of order
$n^{-1/2}$. The difference from recalibration (section 9.18) is that no
parametric family is fitted first and that the ranks account for the finite
number of scores.

The method is registered as `conformal_distribution`, scored by
$\mathrm{CRPS}_K$, the binned PIT on the grid and the Kolmogorov-Smirnov test
of the randomized PIT, and available to `vgsales decisions` and `vgsales
events`. For every fold `vgsales intervals` reports the number of
calibration rows, the median score and the quartile skewness of the scores.
The coverage simulation of section 9.16 includes it, with its PIT shares on
exchangeable and on shifted rows.

### 9.23 Quantile averages of predictive distributions

The scores rank the predictive distributions, but a forecast need not use
only one. For $M$ distributions with quantile functions $q_m(\tau \mid x)$,
the quantile average (Lichtendahl et al., 2013),

$$
q_c(\tau \mid x) = \sum_{m=1}^{M} w_m\, q_m(\tau \mid x), \qquad
w_m \ge 0, \quad \sum_{m=1}^{M} w_m = 1,
$$

is computed by `models.quantile_average` at the levels of the common grid. As
a weighted average of non-decreasing functions of $\tau$ it does not cross.
The alternative is the linear pool $\sum_m w_m F_m$, which has the same mean
and a variance at least as large, because it adds the disagreement between
the component means to their average variance. A linear pool of calibrated
distributions is therefore overdispersed (Gneiting and Ranjan, 2013). The
pinball loss is convex in the quantile, so for every outcome

$$
\mathrm{CRPS}_K(q_c, z) \le \sum_{m=1}^{M} w_m\, \mathrm{CRPS}_K(q_m, z):
$$

the average never scores worse than its components do on average, although it
can score worse than the best of them.

The components are `intervals.average_components` (`student_t`,
`conformal_distribution` and `quantile_grid`). With
`intervals.average_weighting: mean` the weights are equal. With `stacked`,
the default, they minimize $\mathrm{CRPS}_K$ on out-of-fold quantiles
$\tilde q_{imk}$ of the latest `intervals.average_inner_folds` (3) training
years $\mathcal{O}$, one inner expanding-window fold per year with titles
purged,

$$
\hat w = \arg\min_{w \in \Delta_M} \sum_{i \in \mathcal{O}}
\sum_{k=1}^{K} \rho_{\tau_k}\left(z_i
- \sum_{m=1}^{M} w_m \tilde q_{imk}\right),
$$

with $\Delta_M$ the probability simplex. This is a quantile regression with
constrained coefficients common to all levels, hence a linear programme
(Koenker and Bassett, 1978). Its dual has $M$ constraints and one bounded
variable per row and level; it is solved with HiGHS and the weights are its
multipliers. The components are then refitted on all training rows. When
fewer than `intervals.average_min_train_years` (5) years precede the first
inner fold, the weights are equal. The weights are estimated on components
trained on fewer years than the final fit, and the average has no coverage
guarantee, even when a component has one. The method is registered as
`quantile_average`, and `vgsales intervals` reports the weights of every fold.

### 9.24 Scores of the tails

$\mathrm{CRPS}_K$ weights all levels equally, while the cost of a planning
error often lies in the upper tail. Restricting the evaluation to releases
with large sales is not an alternative: a score conditional on the outcome is
improper and rewards forecasts that are too high. Gneiting and Ranjan (2011)
weight the levels instead,

$$
\mathrm{CRPS}_K^{v}(F_i, z_i) = \frac{2}{K} \sum_{k=1}^{K} v(\tau_k)\,
\rho_{\tau_k}(z_i - q_{ik}),
$$

which is proper for every non-negative $v$. `vgsales intervals` reports
$v(\tau) = (1 - \tau)^2$ for the lower tail, $\tau(1 - \tau)$ for the centre
and $\tau^2$ for the upper tail, on both scales. Since
$(1 - \tau)^2 + 2\tau(1 - \tau) + \tau^2 = 1$, the lower score, twice the
central score and the upper score add up to $\mathrm{CRPS}_K$, and the report
gives their shares. Two distributions with a similar total can differ in the
part of the distribution where they earn it.

### 9.25 Event forecasts

A planning question is often about an event, such as whether a release will
sell more than one million units. Every predictive distribution answers it
for any volume $t \ge 0$ (`evaluation.events`),

$$
p_i(t) = P(y_i > t \mid x_i) = 1 - F_i\left(\log(1 + t)\right).
$$

$F_i$ is evaluated in closed form for the Gaussian, Student-t and mixture
distributions, through the recalibration map for the recalibrated
distribution, and from the rank of the threshold among the calibration scores
for the conformal distribution. Beyond the largest of its $n$ scores the
conformal distribution leaves the exceedance probability open between 0 and
$1 / (n + 1)$, and a tail model fitted to the largest scores
(`intervals.conformal_distribution_tail`, section 9.27) fills this range. For
quantiles on a grid the levels are
interpolated linearly between consecutive quantiles, and the tails beyond the
outermost levels are completed with exponential tails of $z$ that pass
through the two outermost quantiles,

$$
1 - F(z) = (1 - \tau_K)\, e^{-(z - q_K)/\beta}, \quad z > q_K, \qquad
\beta = \frac{q_K - q_{K-1}}
{\log\left((1 - \tau_{K-1}) / (1 - \tau_K)\right)},
$$

with the mirror image below $q_1$. An exponential tail of $z$ is a Pareto tail
of $1 + y$ with index $1/\beta$. Probabilities below $1 - \tau_K$ (0.05 on the
default grid) rest on this form and not on an estimated quantile.

With $o_i = \mathbf{1}\{y_i > t\}$, the forecasts are scored by the Brier
(1950) score $S(p) = n^{-1} \sum_i (p_i - o_i)^2$. Its integral over
$\log(1 + t)$, $t \ge 0$, is the CRPS of $z$ except for the part of $F_i$ below
zero sales, so the score at one volume is the contribution of that volume to
the CRPS. The reference `climatology` forecasts the
share of the training rows of the fold above $t$, which was known at the
time, and the skill is $1 - S(p) / S(p_{\text{clim}})$. The CORP approach
(Dimitriadis et al., 2021) estimates the event probability given the forecast
by isotonic regression of the $o_i$ on the $p_i$, which needs no choice of
bins. With $\hat p_i$ the fitted values and $r$ the event rate,

$$
S(p) = \underbrace{S(p) - S(\hat p)}_{\text{miscalibration}}
- \underbrace{\left(S(r) - S(\hat p)\right)}_{\text{discrimination}}
+ \underbrace{r(1 - r)}_{\text{uncertainty}} .
$$

The first two terms are non-negative. Both are biased upwards when events are
few, since the regression is fitted on the rows it scores. The reliability
diagram plots $\hat p_i$ against $p_i$ with a pointwise consistency band: the
range of the diagram, at level `events.band_level` (0.9), over
`events.n_resamples` (200) samples of outcomes drawn from the forecasts. The
draws are independent, so the band is too narrow when the releases of a year
share shocks.

`vgsales events` evaluates the distributions of `events.methods` at the
volumes of `events.thresholds` (0.1, 0.5 and 1 million units) on the
expanding-window folds. It reports the scores on the pooled validation
releases, the signed-rank tests of section 7.3 of the fold scores against
climatology and, when matplotlib is installed, the reliability diagrams. The
scores of different volumes are not comparable, because the uncertainty term
depends on the event rate; the skill at each volume is.

### 9.26 Miss rate bounds under right-censoring

The sales $c_i$ recorded for a release inside the censoring window (section 3)
are a lower bound of its lifetime sales, $y_i \ge c_i$. Dropping these releases
from the holdout discards the latest ones, and taking $c_i$ as final counts
releases as misses below the interval that may still enter it. Neither is
necessary to learn something about the coverage. Recorded sales above the upper
bound $u_i$ settle a miss, since later sales can only raise them, and every
other censored release leaves the outcome open. With $m$ settled misses, those
of uncensored releases included, and $o$ open releases among $n$, the miss rate
is partially identified (Manski, 2003; `evaluation.censoring`):

$$
\frac{m}{n} \le \frac{1}{n} \sum_{i=1}^{n}
\mathbf{1}\{y_i \notin [l_i, u_i]\} \le \frac{m + o}{n}.
$$

No assumption on the sales still to come enters the bounds, and they cannot be
narrowed without one. The shares below and above the interval are bounded in
the same way. Sampling error is added by the exact binomial limits of Clopper
and Pearson (1934), the lower limit for $m$ misses and the upper limit for
$m + o$, each at tail probability 0.025. The settled misses also give a valid
test: when the miss probability is at most $\alpha$, their number is
stochastically smaller than $\mathrm{Bin}(n, \alpha)$, so
$P(\mathrm{Bin}(n, \alpha) \ge m)$ is a p-value of that hypothesis whatever the
open releases go on to sell. The test is conservative: it can reject, but a
large p-value is no evidence of calibration.

`vgsales bundle` reports the bounds for all holdout rows and by release year,
next to the coverage of the uncensored rows, and `vgsales reconcile` (section
12.4) for the served forecasts. The bounds are wide for the latest years, where
most releases are open, and the limits treat the releases as independent
although those of one year share shocks.

### 9.27 Generalized Pareto tail of the conformal distribution

The conformal distribution (section 9.22) leaves the probability of exceeding
its largest score $e_{(n)}$ open between 0 and $1 / (n + 1)$, whereas a planning
question about a very large volume needs a number. For a wide class of
distributions the excess over a high threshold $u$ is approximately generalized
Pareto (Balkema and de Haan, 1974; Pickands, 1975),

$$
P(E - u > w \mid E > u) \approx S(w) =
\begin{cases}
(1 + \xi w / \beta)^{-1/\xi}, & \xi \ne 0, \\
e^{-w / \beta}, & \xi = 0,
\end{cases}
$$

which McNeil and Frey (2000) apply to the standardized residuals of a
forecasting model, as `models.tail` does. The scores are residuals of
$z = \log(1 + y)$ divided by a scale, so $\xi = 0$ is a power law of $1 + y$,
the form assumed beyond the outermost level of the quantile grids (section
9.25). A negative $\xi$ gives the sales a finite upper end point, and with a
positive $\xi$ their tail is heavier than any power law and no moment of them is
finite.

The threshold is the order statistic below the
$k = \max(10, \lfloor \gamma n \rfloor)$ largest calibration scores, with
$\gamma$ = `intervals.tail_share` (0.1). For a given $\xi$ the likelihood of the
$k$ excesses $w_i$ has a unique maximum in $\beta$, the solution of

$$
(1 + \xi) \sum_{i=1}^{k} \frac{w_i / \beta}{1 + \xi w_i / \beta} = k,
$$

and $\hat\xi$ maximizes the resulting profile log-likelihood $\ell_p(\xi)$ over
$[-1/2, 5]$; below $-1/2$ the maximum likelihood estimator is not regular
(Smith, 1985). The 95% confidence interval is the set of shapes with
$2(\ell_p(\hat\xi) - \ell_p(\xi)) \le \chi^2_{1, 0.95}$, cut at the bounds of
the search, and the statistic at $\xi = 0$ tests the exponential tail.

The distribution is completed beyond the largest score by

$$
P(E > e) = \frac{1}{n + 1}\,\frac{S(e - u)}{S(e_{(n)} - u)}, \qquad
e > e_{(n)},
$$

which lies in the open range for every $\hat\xi$ and $\hat\beta$, so the tail
model does not affect the finite-sample validity of section 9.22. The quantiles
on the grid do not depend on it. `intervals.conformal_distribution_tail` selects
the generalized Pareto tail (`pareto`, the default), the exponential tail fitted
to the same excesses (`exponential`) or the constant midpoint
$1 / (2(n + 1))$ (`null`).

`vgsales events` compares the two tails on the validation releases of the folds
(`evaluation.tails`). The numbers of validation scores above the 0.95, 0.99,
0.995 and 0.999 quantiles of each tail are compared with their expectation by
the exact binomial test, the backtest of McNeil and Frey (2000), and the
quantiles are scored by the pinball loss. For the releases whose score at a
volume exceeds the largest calibration score, the observed number of events is
compared with the sum of their probabilities under either tail and under the
constant. Each of these probabilities is below $1 / (n + 1)$, so the tail hardly
changes a Brier score, and this comparison shows what it does change.

With a few hundred calibration scores $k$ is a few tens, and the interval of
$\xi$ usually contains zero. The report also gives the share of the excesses
whose predicted scale $\hat\sigma(x)$ lies at its floor (section 9.7). An
ordinary residual divided by the floor is a large score, so when this share is
high the tail describes the scale model rather than the sales, and the log link
of the scale model is the remedy.

### 9.28 Conformal intervals over overlapping groups

Mondrian intervals (section 9.5) guarantee coverage within the categories of
one partition, while the questions asked of a forecast concern groups that
overlap: a release belongs to one genre, one console generation and one range
of the point forecast. `models.group_conformal` obtains coverage over every
group of such a collection by the method of Gibbs, Cherian and Candès (2023),
which fits the conformal threshold as a quantile regression of the scores on
group indicators.

Let $\Phi(x) \in \{0, 1\}^p$ hold an intercept and the indicators of the
groups of $x$, $s_i = |z_i - \hat z(x_i)|$ the scores of the calibration rows
$i = 1, \dots, n$, $\tau = 1 - \alpha$ and $\ell_\tau$ the pinball loss. For a
new row $x$ with an imputed score $S$, let $\hat\beta_S$ minimize

$$
\sum_{i=1}^{n} \ell_\tau\big(s_i - \Phi(x_i)^\top \beta\big)
+ \ell_\tau\big(S - \Phi(x)^\top \beta\big).
$$

The interval holds the values of $z$ whose score satisfies
$S \le \Phi(x)^\top \hat\beta_S$. If the calibration rows and the new row are
exchangeable, it covers $z$ with probability at least $1 - \alpha$
conditionally on $x \in G$ for every group $G$ whose indicator is a column of
$\Phi$, and marginally through the intercept. The set of such $S$ is
$(-\infty, \hat q(x)]$ with $\hat q(x) = \Phi(x)^\top \hat\beta$, where
$\hat\beta$ minimizes the objective with its last term replaced by
$-\tau \Phi(x)^\top \beta$, up to ties between minimizers. The coefficients
are the multipliers of the $p$ equality constraints of the dual linear program

$$
\max_{\eta} \sum_{i=1}^{n} \eta_i s_i
\quad \text{subject to} \quad
\sum_{i=1}^{n} \eta_i \Phi(x_i) = -\tau \Phi(x), \quad
\tau - 1 \le \eta_i \le \tau,
$$

solved once for every distinct pattern $\Phi(x)$ of the rows to predict, and
the interval is $\hat z(x) \pm \hat q(x)$ on the log scale. With the intercept
only, $\hat q$ is the split conformal quantile of section 9.2; with the
indicators of one partition, it is the Mondrian quantile of the category of
$x$. When the program is infeasible the threshold is infinite; the row then
receives the largest calibration score, as in the weighted method of section
9.6, and the guarantee does not apply to it.

The groups are the categories of the columns of `intervals.group_by` (genre
and console generation) and `intervals.group_forecast_bins` (3) ranges of the
point forecast, whose edges are quantiles of the point forecasts of the proper
training rows, so that they do not depend on the calibration rows. A group
receives an indicator when it holds at least `intervals.min_group_size` (50)
calibration rows and the $\lceil 1 / \alpha - 1 \rceil$ that its quantile
requires. The rows of smaller groups count towards the intercept only, so
their coverage is guaranteed marginally only. The method is registered as the
interval method `group_conformal`, and `vgsales intervals` reports by fold the
number of calibration rows, the number of groups with an indicator, the ratio
of the 90th to the 10th percentile of the thresholds of the validation rows and
the share of rows with an infinite threshold, next to the coverage by genre and
console generation and across the range of the forecast (section 9.12). The
guarantee rests on exchangeability across release years, like that of section
9.5, and the threshold of a rare combination of groups rests on the few
calibration rows that share it.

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
calibrates the interval method `intervals.bundle_method` (or
`--interval-method`) on the latest `intervals.calibration_years`, scores the
bundle once on the holdout, with the coverage of its intervals by release
year and the backtests of section 9.19 on all and on the uncensored holdout
rows, and saves the fitted pipeline with its
calibration, the categories seen in fitting and the release metadata needed
to compute the platform features of new requests. The served method is split
conformal (section 9.2, the default), Mondrian (section 9.5) or normalized
(section 9.7), with half-width on the log scale $\hat q$, $\hat q_g$ for a
category with its own quantile, or $\hat q\,\hat\sigma(x)$. Weighted
intervals depend on the forecast batch, the quantile-based methods have their
own point forecast, and the bundle does not offer intervals over overlapping
groups (section 9.28), so none of these is served. The FastAPI service
(`serving.api`) answers single and batch requests with a point forecast, an
interval and the calibration applied to it: the half-width, the Mondrian
category and whether it fell back to the pooled quantile, or the predicted
scale. Responses also list the categories not seen in fitting, and `/health`
returns the interval method, the working level and its history (below), the
fitting and calibration years, and the fingerprints and library versions of
section 12.3. Bundles are pickled with joblib, checked against a manifest
before they are read (section 12.5), and must be loaded with the library
versions that wrote them, which is why `make docker-bundle` fits the bundle
inside the service image.

Once the sales of release years after the fitting years are observed,
`vgsales bundle --update-level` applies the update of section 9.11 to a
saved bundle, one release year at a time in calendar order, with step size
$\gamma$ = `intervals.bundle_gamma` (0.25, or `--gamma`) and starting level
$\alpha_1 = \alpha$. The share $\mathrm{err}_t$ of the uncensored releases
of year $t$ outside the intervals served at the working level $\alpha_t$
gives $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \mathrm{err}_t)$.
Right-censored releases are left out, since their observed sales
understate the lifetime total and would count as misses below the
interval. The conformal quantile is recomputed at $\alpha_{t+1}$ from the
calibration scores stored in the bundle: the pooled and category quantiles
of a Mondrian bundle, and the quantile of the normalized scores of a
normalized bundle. The point model, the calibration rows and the set of
categories with their own quantile do not change, so the new sales enter
the interval only through the level. When the rank
$\lceil (n + 1)(1 - \alpha_{t+1}) \rceil$ falls outside $[1, n]$, the
method prescribes an unbounded or an empty interval; the bundle then serves
the largest or the smallest calibration score, keeps the unclipped level
for the next update and flags the step. A year is accepted only after the
fitting years and the latest update. Each update records the year, the
number of releases, $\alpha_t$, $\mathrm{err}_t$, $\gamma$, $\alpha_{t+1}$
and the new quantile; `/health` returns the working level, this history
and, while $\gamma$ is constant, the bound of section 9.11 for the updated
years, and `reports/bundle_levels_<name>.md` lists them. In a Mondrian
bundle one working level is shared by all categories, so the update
corrects the marginal coverage, not the coverage within a category.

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

### 12.3 Provenance

Every report and every bundle records two SHA-256 digests (`provenance`).
The data fingerprint is the digest of the bytes of the raw extract, which
can be compared with a checksum of the download with `sha256sum`. For a frame
that never touched the disk, such as the output of the synthetic generator,
it is the digest of the CSV serialisation without index and with `\n` line
endings, which equals the digest of the same frame written to a file in that
form. The configuration fingerprint is the digest of the configuration
serialised as canonical JSON (sorted keys, no whitespace), so comments and
key order in the YAML file leave it unchanged while any changed value
changes it. Tuned parameters applied with `--tuned` are recorded separately.
Reports show the first 12 hexadecimal digits of each digest; JSON files and
bundles keep the full digest. `vgsales index` reads the fingerprints of every
report in a directory and adds a note when the reports were computed from
more than one extract or configuration, or when a report carries no
fingerprint, since results computed from different inputs are not
comparable.

The same data and configuration can give different results under
different library versions, for example after a change in the default of
an estimator or in the tree construction of a boosting library. Every
report and bundle therefore also records its environment: the Python
version, the operating system and machine type, and the versions of the
installed core and optional libraries. The environment fingerprint is the
SHA-256 digest of that record as canonical JSON, and reports list the
versions in their header. `vgsales index` adds a note when the reports of a
directory were computed under more than one environment, and loading a
bundle under other versions of the libraries it recorded raises a warning
that lists them.

The service image installs fixed versions. `constraints/service.txt` pins the
direct and indirect dependencies of the core package and of the `serve` and
`gbm` extras for Python 3.12, resolved with uv (`make constraints`), and the
image is built under these constraints. `vgsales environment --constraints`
compares every distribution installed in an environment with its pin and fails
when one departs from it or has none, since an unpinned indirect dependency
could change between two builds. Continuous integration runs this check inside
the image (`make docker-check`) before it fits a bundle there. The base image is
fixed up to the patch version of Python only, and the environments of
development and of `make reproduce` are recorded, not pinned.

### 12.4 Outcomes of served forecasts

The holdout scores describe a bundle on the releases that the split selects. A
service forecasts the releases that someone asks about, with the attributes
known at the time, by a bundle whose level may have been updated. These
forecasts can be scored only if they are recorded when they are made. With
`vgsales serve --forecast-log`, or the variable `VGSALES_FORECAST_LOG` in the
service image, the service appends one JSON line per forecast
(`serving.forecast_log`): an identifier of the request, which the response
returns in its `X-Request-ID` header, the time in UTC, the validated request,
the forecast with its interval, the working level, and the model, creation
time, fitting years, number of level updates and fingerprints of the bundle. A
forecast that cannot be recorded is not returned, so the log holds every
forecast that a client received. It names planned releases and needs the access
rights of confidential data; logging is off by default.

`vgsales reconcile --log` joins the log with a later extract
(`evaluation.reconciliation`). A forecast is matched with the rows that share
its title key (section 4.3) and its console; the release date is not part of
the match, since releases move. Every forecast receives one status: absent from
the extract, listed without observed sales, ambiguous when several rows match,
in sample when its release year is not after the fitting years of the bundle,
late when it was made after the release date, superseded by a later forecast of
the same release, or scored. One forecast per release is scored, the last one
made up to the release date, so that releases requested often do not weigh more
than others. The report gives the point and interval scores on all scored rows
and on the uncensored ones, the coverage and the bounds of section 9.26 by
release year, the backtests of section 9.19 in order of release date, the
quartiles of the lead time, the share of releases that moved, and the scores by
bundle and level update.

The scored releases are not a random sample. Callers choose what to request,
and the extract tracks mostly larger titles, so the scores are conditional on
both and can differ from those of the holdout without a change in the model.

### 12.5 Integrity of bundle files

A bundle is a pickle, and unpickling runs code that the file names, so a
bundle must be checked before it is read. `ModelBundle.save` writes a manifest
next to the bundle, `<bundle>.manifest.json`, with the SHA-256 digest and the
size of its bytes, the creation time and the package version
(`serving.manifest`). `ModelBundle.load` recomputes the digest and the size
and refuses a file that has no manifest or differs from it before `joblib.load`
reads it, so a truncated, corrupted or modified file is never unpickled.

A digest does not detect the replacement of both files. When the environment
variable `VGSALES_BUNDLE_KEY` holds a secret key, the manifest also carries an
HMAC-SHA256 tag of its other fields under that key (Krawczyk et al., 1997), and
with the key set a bundle loads only with a valid tag. Without the key, a
signed manifest is checked by its digest only, with a warning. The key is read
from the environment so that it never enters a configuration file, a report or
the image: `make docker-bundle` signs the manifest when the key is set,
`make docker-run` mounts the manifest next to the bundle and passes the key to
the service, and continuous integration serves a bundle signed with a test
key. The tag rests on a shared secret, so anyone who holds the key can sign a
file, and a valid tag says that the file is the one that was saved, not that
the model in it is fit for use.

## 13. Assumptions and limitations

1. Selection. Only tracked titles are modelled, and tracking favours
   commercially visible releases. Forecasts apply to titles that VGChartz
   would track, and errors on small releases are not measured.
2. Measurement. Sales are third-party estimates, not audited publisher
   figures, and their error is not modelled.
3. Censoring. Lifetime sales of recent releases are understated. Censored
   rows are flagged and scored separately, the miss rate of the intervals is
   bounded without assumptions on their later sales (section 9.26), and the
   models of section 6.9 take their recorded sales as lower bounds. These
   models assume that the recorded sales carry no information on the final
   ones given the inputs, which cumulative sales violate, and section 7.9
   measures their bias under an assumed sales curve only. The sales
   themselves are not corrected by a model of the sales curve.
4. Pre-release information. The critic score and the multi-platform footprint
   are partly known before release only. The `launch_day` ablation (section
   7.5) measures the accuracy lost without them; a strict launch-day model
   would drop them or replace them by forecasts.
5. Non-stationarity. The market changes across console generations and with
   digital distribution. Temporal validation measures performance under the
   drift that occurred in the past; it does not guarantee it for future
   years. Recency weights (section 6.6) and weighted conformal intervals
   (section 9.6) adapt to gradual shifts in the attributes but not to a
   change in the relation between attributes and sales, and conformal
   coverage holds only under exchangeability, within categories for Mondrian
   intervals, or under covariate shift with a correctly estimated ratio for
   weighted intervals. Adaptive conformal inference (section 9.11) controls
   the miscoverage averaged over years for any sequence of data, but not the
   coverage of a given year, and reacts to a shift only after a year of
   undercoverage.
6. Dependence. Validation years are few and share training data, and rows of
   one year share market conditions, so tests across folds and coverage
   intervals by year understate the uncertainty. The bootstrap of section 7.4
   resamples titles within the holdout years and does not capture variation
   between blocks of years.
7. Retransformation. The smearing factor assumes errors on the log scale that
   are independent of the attributes. Under heteroscedastic errors it
   corrects the average bias of a slate of releases but not the bias of an
   individual forecast.
8. Predictive distributions. Most interval methods define three quantiles
   of a release, so $\mathrm{CRPS}_3$ and the PIT histogram (section 9.8)
   assess them at those levels only. The median of the conformal methods is
   the back-transformed conditional mean of $z$, which is a median only when
   the residuals are symmetric on the log scale. Normalized intervals
   (section 9.7) adapt the width to the release, but their guarantee
   remains marginal. The Gaussian distribution (section 9.9) assumes a
   symmetric, light-tailed error on the log scale, which the tail ratio and
   the continuous PIT check. The Student-t distribution (section 9.14)
   relaxes the tails but keeps the symmetry, and its degrees of freedom are
   imprecise with the residuals of two calibration years. The quantile
   grids (sections 9.10 and 9.15) describe the distribution at $K$ levels
   only, at a cost linear in $K$ for the boosting grid.
9. Randomness of the fit. The seed check of section 7.7 varies only the
   randomness inside the fit; differences between models are also subject to
   the choice of folds and to sampling variation of the releases, which it
   does not measure.
10. Franchise key. The franchise is inferred from titles by rules (section
    5.3), which miss some entries and merge some unrelated titles, and a
    franchise whose earlier entries were not tracked is encoded as new.
11. Combination weights. Stacked weights (section 6.8) rest on the
    forecasts of three recent years and vary between outer folds; when they
    do, equal weights are the more stable choice.
12. Slate totals. The slate forecast of section 9.13 assumes Gaussian
    errors on the log scale, a year effect of the same variance in every
    year, and no dependence other than the year effect. Ports of one title
    share the quality of the title, so the variance of a slate that holds
    several ports of a title is understated, and with few training years
    $\hat\tau^2$ is imprecise. The evaluation has one slate per validation
    year.
13. Level updates. An updated bundle (section 12.1) corrects its level only
    after a year of observed sales, so it reacts to a shift one year late at
    the earliest, and the releases of a year that are still accumulating
    sales do not enter its update. Its bound concerns the mean miscoverage
    over the updated years and is loose over the few years between two
    rebuilds of a bundle. Coverage across the range of the forecast
    (section 9.12) is checked on the folds, not after an update.
14. Decision costs. The newsvendor cost of section 9.17 is linear in the
    shortfall and the excess, with the same costs for every release, and
    ignores reorders after launch, salvage values and the difference between
    physical and digital sales. Recorded sales stand in for demand, although
    a stock-out limits sales to the quantity shipped, and quantities are
    scored at the configured fractiles only.
15. Simulation. The coverage simulation of section 9.16 checks the
    implementations on one generating process with independent rows.
    Agreement with the finite-sample theory there says nothing about how far
    real release years depart from exchangeability, which only the
    evaluation on release years measures.
16. Recalibration. The map of section 9.18 is estimated from the PIT values
    of the calibration years of one fit, a few hundred releases. It corrects
    the shape of the distribution marginally over those releases, not its
    dependence on the release, and assumes that the forecast years share
    the shape it corrects.
17. Backtests. The backtests of section 9.19 rely on asymptotic
    distributions, order the releases of one month at random, and have
    little power against weak clustering at $\alpha = 0.1$. On out-of-fold
    rows a run of misses can come from a shift between folds as well as
    from shocks shared within a period.
18. Mixture network. The likelihood of the mixture density network of
    section 9.20 has local optima and is unbounded without the scale floor,
    so the fit depends on the seed and the initialization of the output
    layer. The network is trained by early stopping on one inner fold and
    is not recalibrated on later years.
19. Forecast dominance. The Murphy diagrams of section 9.21 describe the
    pooled validation releases of the folds, and dominance on them is not
    tested. The class of scoring functions it covers keeps the assumptions
    of item 14: one fractile per decision and recorded sales as demand.
20. Conformal predictive distribution. The calibration of section 9.22 is
    marginal and needs exchangeable calibration and forecast years, so a
    change between years shifts its PIT as it shifts conformal coverage. The
    outermost grid quantiles rest on a few extreme scores: with $n$
    calibration rows the levels 0.05 and 0.95 are the scores of rank near
    $n/20$ from either end, and no finite quantile exists beyond
    $n / (n + 1)$.
21. Quantile average. The stacked weights of section 9.23 are fitted on
    three recent years and vary between outer folds, like those of item 11.
    The average is not recalibrated, so errors that its components share
    remain.
22. Event forecasts. Events at high volumes are rare, so the skill and the
    decomposition of section 9.25 rest on a few releases at the highest
    threshold, and probabilities beyond the outermost quantiles follow from
    the assumed form of the tail. Releases near the data snapshot are still
    accumulating sales, so an event can be recorded as absent because it has
    not occurred yet.
23. Model confidence set. The set of section 7.8 is valid in large samples
    and conditional on the folds. It does not account for shocks shared by
    the releases of one year, and the distribution of the maximum statistic
    is approximated less well when several models are nearly equal.
24. Tail model. The shape of the generalized Pareto tail of section 9.27 is
    estimated from a few tens of scores whose releases share market
    conditions, while its interval assumes independence. Probabilities
    beyond the largest score are extrapolations under either tail.
25. Served forecasts. The outcomes of section 12.4 describe the requested
    and tracked releases only, and a forecast is scored years after it was
    made, when its bundle may no longer be in use.
26. Overlapping groups. The intervals of section 9.28 guarantee coverage
    over the groups with an indicator only, under exchangeability across
    release years, and they are not served, so the bundle guarantees coverage
    within the categories of one partition at most.
27. Bundle integrity. The manifest of section 12.5 detects a changed bundle
    file. Without a key it does not detect the replacement of both files, and
    with a key it rests on the secrecy of that key.

## 14. Results

Results to be filled from a full run on the VGChartz extract:

| Analysis | Command | Report |
|---|---|---|
| Cross-validated model comparison, including forecast combinations and their weights and the model confidence set | `vgsales evaluate` | `reports/cv_comparison.md` |
| Naive and smeared retransformation | `vgsales evaluate --smearing` | `reports/cv_comparison.md` |
| Half-life of recency weights | `vgsales recency` | `reports/recency_selection.md` |
| Feature group ablation and launch-day variant | `vgsales ablation --model <name>` | `reports/ablation_<name>.md` |
| Monotone constraints on the critic score | `vgsales monotone` | `reports/monotone_comparison.md` |
| Treatments of incomplete sales on artificially censored folds | `vgsales censoring` | `reports/censoring_comparison.md` |
| Holdout score of the selected model | `vgsales train --model <name>` | `reports/holdout_<name>.md` |
| Challenger against the served model | `vgsales challenge --challenger <name>` | `reports/challenge_<champion>_vs_<name>.md` |
| Seed stability of the boosting models | `vgsales seeds` | `reports/seed_stability.md` |
| Interval methods, CRPS and PIT, including Mondrian, group, weighted and normalized intervals, Gaussian, Student-t, recalibrated and conformal distributions, LightGBM and network quantile grids, the mixture density network and the quantile average with its weights, quantile-weighted CRPS, adaptive conformal coverage by year, coverage across the range of the forecast, backtests of the interval misses, the model confidence set of the methods and the links of the scale model | `vgsales intervals --scale-links` | `reports/interval_comparison.md` |
| Slate totals with and without the year effect | `vgsales slate` | `reports/slate_forecasts.md` |
| Newsvendor costs of quantities set at critical fractiles, with Murphy diagrams against the point forecast | `vgsales decisions` | `reports/decision_costs.md` |
| Probabilities of exceeding fixed volumes, with Brier skill, decomposition and reliability diagrams, and the tail models of the conformal distribution | `vgsales events` | `reports/event_forecasts.md` |
| Serving bundle, holdout coverage, bounds on the miss rate under right-censoring and backtests | `vgsales bundle` | `reports/bundle_<name>.md` |
| SHAP and permutation importance | `vgsales explain --holdout` | `reports/shap_importance.md` |
| Monthly series forecasters | `vgsales series` | `reports/series_comparison.md` |
| Drift of the holdout years | `vgsales drift` | `reports/drift_report.md` |

`make reproduce` runs these commands in this order and writes
`reports/index.md`, which lists every report with its data source, package
version, creation time and fingerprints (section 12.3). Level updates of a
bundle (`vgsales bundle --update-level`, `reports/bundle_levels_<name>.md`)
are not part of it, since they need sales of release years after those of
the extract the bundle was fitted on, and neither are the outcomes of served
forecasts (`vgsales reconcile`, `reports/reconciliation.md`), which need a log
of the service. The coverage simulation of section 9.16 (`vgsales simulate`)
is also run apart: it reads no extract and writes `coverage_simulation.md` to
the `simulation` subdirectory of the report directory. The test suite and the
examples in `reports/examples/` use the synthetic generator, whose numbers
carry no information about the market.

## References

Akiba, T., Sano, S., Yanase, T., Ohta, T., and Koyama, M. (2019). Optuna: A
next-generation hyperparameter optimization framework. Proceedings of the
25th ACM SIGKDD International Conference on Knowledge Discovery and Data
Mining.

Arrow, K. J., Harris, T., and Marschak, J. (1951). Optimal inventory
policy. Econometrica, 19(3), 250-272.

Balkema, A. A. and de Haan, L. (1974). Residual life time at great age. Annals
of Probability, 2(5), 792-804.

Barnwal, A., Cho, H., and Hocking, T. (2022). Survival regression with
accelerated failure time model in XGBoost. Journal of Computational and
Graphical Statistics, 31(4).

Bates, J. M. and Granger, C. W. J. (1969). The combination of forecasts.
Operational Research Quarterly, 20(4), 451-468.

Bergstra, J., Bardenet, R., Bengio, Y., and Kégl, B. (2011). Algorithms for
hyper-parameter optimization. Advances in Neural Information Processing
Systems 24.

Bracher, J., Ray, E. L., Gneiting, T., and Reich, N. G. (2021). Evaluating
epidemic forecasts in an interval format. PLOS Computational Biology, 17(2),
e1008618.

Bishop, C. M. (1994). Mixture density networks. Technical Report
NCRG/94/004, Aston University.

Breiman, L. (1996). Stacked regressions. Machine Learning, 24(1), 49-64.

Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.

Brier, G. W. (1950). Verification of forecasts expressed in terms of
probability. Monthly Weather Review, 78(1), 1-3.

Chen, T. and Guestrin, C. (2016). XGBoost: A scalable tree boosting system.
Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
Discovery and Data Mining.

Chernozhukov, V., Fernández-Val, I., and Galichon, A. (2010). Quantile and
probability curves without crossing. Econometrica, 78(3), 1093-1125.

Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F.,
Schwenk, H., and Bengio, Y. (2014). Learning phrase representations using RNN
encoder-decoder for statistical machine translation. Proceedings of EMNLP
2014.

Christoffersen, P. F. (1998). Evaluating interval forecasts. International
Economic Review, 39(4), 841-862.

Clopper, C. J. and Pearson, E. S. (1934). The use of confidence or fiducial
limits illustrated in the case of the binomial. Biometrika, 26(4), 404-413.

Cramér, H. (1946). Mathematical Methods of Statistics. Princeton University
Press.

Davison, A. C. and Hinkley, D. V. (1997). Bootstrap Methods and their
Application. Cambridge University Press.

Dawid, A. P. (1984). Present position and potential developments: Some
personal views. Statistical theory: The prequential approach. Journal of the
Royal Statistical Society: Series A, 147(2), 278-292.

Demšar, J. (2006). Statistical comparisons of classifiers over multiple data
sets. Journal of Machine Learning Research, 7, 1-30.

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

Field, C. A. and Welsh, A. H. (2007). Bootstrapping clustered data. Journal
of the Royal Statistical Society: Series B, 69(3), 369-390.

Fisher, A., Rudin, C., and Dominici, F. (2019). All models are wrong, but many
are useful: Learning a variable's importance by studying an entire class of
prediction models simultaneously. Journal of Machine Learning Research,
20(177), 1-81.

Gibbs, I. and Candès, E. (2021). Adaptive conformal inference under
distribution shift. Advances in Neural Information Processing Systems 34.

Gibbs, I., Cherian, J. J., and Candès, E. J. (2023). Conformal prediction
with conditional guarantees. arXiv:2305.12616.

Gneiting, T. (2011). Quantiles as optimal point forecasts. International
Journal of Forecasting, 27(2), 197-207.

Gneiting, T., Balabdaoui, F., and Raftery, A. E. (2007). Probabilistic
forecasts, calibration and sharpness. Journal of the Royal Statistical
Society: Series B, 69(2), 243-268.

Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules,
prediction, and estimation. Journal of the American Statistical Association,
102(477), 359-378.

Gneiting, T., Raftery, A. E., Westveld, A. H., and Goldman, T. (2005).
Calibrated probabilistic forecasting using ensemble model output statistics
and minimum CRPS estimation. Monthly Weather Review, 133(5), 1098-1118.

Gneiting, T. and Ranjan, R. (2011). Comparing density forecasts using
threshold- and quantile-weighted scoring rules. Journal of Business and
Economic Statistics, 29(3), 411-422.

Gneiting, T. and Ranjan, R. (2013). Combining predictive distributions.
Electronic Journal of Statistics, 7, 1747-1782.

Goldstein, A., Kapelner, A., Bleich, J., and Pitkin, E. (2015). Peeking
inside the black box: Visualizing statistical learning with plots of
individual conditional expectation. Journal of Computational and Graphical
Statistics, 24(1), 44-65.

Golovin, D., Solnik, B., Moitra, S., Kochanski, G., Karro, J., and Sculley, D.
(2017). Google Vizier: A service for black-box optimization. Proceedings of
the 23rd ACM SIGKDD International Conference on Knowledge Discovery and Data
Mining.

Guo, C. and Berkhahn, F. (2016). Entity embeddings of categorical variables.
arXiv:1604.06737.

Hansen, P. R., Lunde, A., and Nason, J. M. (2011). The model confidence set.
Econometrica, 79(2), 453-497.

Harvey, A. C. (1976). Estimating regression models with multiplicative
heteroscedasticity. Econometrica, 44(3), 461-465.

Holm, S. (1979). A simple sequentially rejective multiple test procedure.
Scandinavian Journal of Statistics, 6(2), 65-70.

Hooker, G., Mentch, L., and Zhou, S. (2021). Unrestricted permutation forces
extrapolation: Variable importance requires at least one more model, or there
is no free variable importance. Statistics and Computing, 31(6).

Hyndman, R. J. and Koehler, A. B. (2006). Another look at measures of forecast
accuracy. International Journal of Forecasting, 22(4), 679-688.

Hyndman, R. J., Koehler, A. B., Ord, J. K., and Snyder, R. D. (2008).
Forecasting with Exponential Smoothing: The State Space Approach. Springer.

Jordan, A., Krüger, F., and Lerch, S. (2019). Evaluating probabilistic
forecasts with scoringRules. Journal of Statistical Software, 90(12), 1-37.

Kish, L. (1965). Survey Sampling. Wiley.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., and Liu,
T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree.
Advances in Neural Information Processing Systems 30.

Kolmogorov, A. N. (1933). Sulla determinazione empirica di una legge di
distribuzione. Giornale dell'Istituto Italiano degli Attuari, 4, 83-91.

Koenker, R. and Bassett, G. (1978). Regression quantiles. Econometrica,
46(1), 33-50.

Krawczyk, H., Bellare, M., and Canetti, R. (1997). HMAC: Keyed-hashing for
message authentication. RFC 2104, Internet Engineering Task Force.

Kuleshov, V., Fenner, N., and Ermon, S. (2018). Accurate uncertainties for
deep learning using calibrated regression. Proceedings of the 35th
International Conference on Machine Learning, PMLR 80, 2796-2804.

Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk
measurement models. Journal of Derivatives, 3(2), 73-84.

Laio, F. and Tamea, S. (2007). Verification tools for probabilistic forecasts
of continuous hydrological variables. Hydrology and Earth System Sciences,
11(4), 1267-1277.

Lange, K. L., Little, R. J. A., and Taylor, J. M. G. (1989). Robust
statistical modeling using the t distribution. Journal of the American
Statistical Association, 84(408), 881-896.

Lei, J., G'Sell, M., Rinaldo, A., Tibshirani, R. J., and Wasserman, L. (2018).
Distribution-free predictive inference for regression. Journal of the
American Statistical Association, 113(523), 1094-1111.

Lichtendahl, K. C., Grushka-Cockayne, Y., and Winkler, R. L. (2013). Is it
better to average probabilities or quantiles? Management Science, 59(7),
1594-1611.

Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization.
International Conference on Learning Representations.

Lundberg, S. M. and Lee, S.-I. (2017). A unified approach to interpreting
model predictions. Advances in Neural Information Processing Systems 30.

Manski, C. F. (2003). Partial Identification of Probability Distributions.
Springer.

Matheson, J. E. and Winkler, R. L. (1976). Scoring rules for continuous
probability distributions. Management Science, 22(10), 1087-1096.

McNeil, A. J. and Frey, R. (2000). Estimation of tail-related risk measures for
heteroscedastic financial time series: An extreme value approach. Journal of
Empirical Finance, 7(3-4), 271-300.

Nadeau, C. and Bengio, Y. (2003). Inference for the generalization error.
Machine Learning, 52(3), 239-281.

Olsen, R. J. (1978). Note on the uniqueness of the maximum likelihood
estimator for the Tobit model. Econometrica, 46(5), 1211-1215.

Pearson, K. (1900). On the criterion that a given system of deviations from
the probable in the case of a correlated system of variables is such that it
can be reasonably supposed to have arisen from random sampling. Philosophical
Magazine, 50(302), 157-175.

Pickands, J. (1975). Statistical inference using extreme order statistics.
Annals of Statistics, 3(1), 119-131.

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., and Gulin, A.
(2018). CatBoost: Unbiased boosting with categorical features. Advances in
Neural Information Processing Systems 31.

Romano, Y., Patterson, E., and Candès, E. (2019). Conformalized quantile
regression. Advances in Neural Information Processing Systems 32.

Searle, S. R., Casella, G., and McCulloch, C. E. (1992). Variance
Components. Wiley.

Siddiqi, N. (2006). Credit Risk Scorecards: Developing and Implementing
Intelligent Credit Scoring. Wiley.

Smirnov, N. (1948). Table for estimating the goodness of fit of empirical
distributions. Annals of Mathematical Statistics, 19(2), 279-281.

Smith, J. and Wallis, K. F. (2009). A simple explanation of the forecast
combination puzzle. Oxford Bulletin of Economics and Statistics, 71(3),
331-355.

Smith, R. L. (1985). Maximum likelihood estimation in a class of nonregular
cases. Biometrika, 72(1), 67-90.

Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., and
Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks
from overfitting. Journal of Machine Learning Research, 15, 1929-1958.

Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An
analysis and review. International Journal of Forecasting, 16(4), 437-450.

Tibshirani, R. J., Foygel Barber, R., Candès, E. J., and Ramdas, A. (2019).
Conformal prediction under covariate shift. Advances in Neural Information
Processing Systems 32.

Tobin, J. (1958). Estimation of relationships for limited dependent
variables. Econometrica, 26(1), 24-36.

Vovk, V. (2012). Conditional validity of inductive conformal predictors.
Proceedings of the Asian Conference on Machine Learning, PMLR 25, 475-490.

Vovk, V., Gammerman, A., and Shafer, G. (2005). Algorithmic Learning in a
Random World. Springer.

Vovk, V., Petej, I., Nouretdinov, I., Manokhin, V., and Gammerman, A. (2020).
Computationally efficient versions of conformal predictive distributions.
Neurocomputing, 397, 292-308.

Vovk, V., Shen, J., Manokhin, V., and Xie, M. (2019). Nonparametric predictive
distributions based on conformal prediction. Machine Learning, 108(3),
445-474.

Wilcoxon, F. (1945). Individual comparisons by ranking methods. Biometrics
Bulletin, 1(6), 80-83.

Wilson, E. B. (1927). Probable inference, the law of succession, and
statistical inference. Journal of the American Statistical Association,
22(158), 209-212.

Winters, P. R. (1960). Forecasting sales by exponentially weighted moving
averages. Management Science, 6(3), 324-342.

Wolpert, D. H. (1992). Stacked generalization. Neural Networks, 5(2),
241-259.
