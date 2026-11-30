# Drift report: holdout years 2020-2022 against development years 1998-2019

- Source: synthetic
- The data are synthetic. Scores describe the generator and carry no information about the market.
- Package version 0.1.0, generated 2026-11-30T06:40:36Z
- Development: 1222 rows released 1998 to 2019; holdout: 161 rows released 2020 to 2022, of which 36 right-censored
- Models are fitted on the log1p scale of total sales
- Bundle file: models/synthetic_ridge_bundle.joblib
- Reference: development years 1998-2019 (1222 rows); current batch: holdout years 2020-2022 (161 rows)

## Summary

2 of 12 monitored input columns are flagged: console (major), platform_age_years (major). Predicted sales: moderate.

## Method

The population stability index (PSI) compares the shares of the two samples over up to 10 reference quantile bins for numeric columns and over the 20 most frequent reference categories for categorical columns, with one bin for the remaining categories and one for missing values. E[PSI] is the approximate value of the index between two samples of these sizes drawn from one distribution. Numeric columns are tested with the two-sample Kolmogorov-Smirnov test (ks) on observed values, with the statistic D as effect size. Categorical columns, and numeric columns with at most 10 distinct reference values, are tested with the chi-square test of homogeneity (chi2) after merging categories with expected counts below 5, with Cramer's V as effect size. The p-values of the input columns are adjusted with the procedure of Holm (1979). A column is flagged as a moderate (major) shift when its PSI reaches 0.1 (0.25) and its adjusted p-value is below 0.05. Unseen cur is the share of observed current values whose category does not occur in the reference; the model encodes them like rare categories.

## Numeric inputs and predicted sales

| Column | Missing ref | Missing cur | Median ref | Median cur | PSI | E[PSI] | Bins | Test | Effect | p (Holm) | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| release_month | 0.0000 | 0.0000 | 7.0000 | 7.0000 | 0.0673 | 0.0633 | 10 | ks | 0.0598 | 1.0000 | stable |
| release_quarter | 0.0000 | 0.0000 | 3.0000 | 3.0000 | 0.0257 | 0.0211 | 4 | chi2 | 0.0510 | 1.0000 | stable |
| holiday_season | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0056 | 0.0070 | 2 | chi2 | 0.0233 | 1.0000 | stable |
| platform_age_years | 0.0000 | 0.0000 | 4.4025 | 7.4360 | 0.2929 | 0.0633 | 10 | ks | 0.2846 | < 0.0001 | major |
| n_platforms | 0.0000 | 0.0000 | 2.0000 | 2.0000 | 0.0604 | 0.0211 | 4 | chi2 | 0.0179 | 1.0000 | stable |
| is_port | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 1 | chi2 | 0.0000 | 1.0000 | stable |
| critic_score | 0.8494 | 0.8509 | 7.2000 | 7.5500 | 0.0587 | 0.0703 | 11 | ks | 0.1594 | 1.0000 | stable |
| critic_missing | 0.0000 | 0.0000 | 1.0000 | 1.0000 | 0.0000 | 0.0070 | 2 | chi2 | 0.0013 | 1.0000 | stable |
| prediction | 0.0000 | 0.0000 | 0.0937 | 0.0934 | 0.2113 | 0.0633 | 10 | ks | 0.1251 | 0.0211 | moderate |

## Categorical inputs

| Column | Missing ref | Missing cur | Unseen cur | PSI | E[PSI] | Bins | Cramer's V | dof | p (Holm) | Largest change | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| console | 0.0000 | 0.0000 | 0.2174 | 3.9984 | 0.0914 | 14 | 0.4851 | 12 | < 0.0001 | other: 0.000 to 0.217 | major |
| genre | 0.0000 | 0.0000 | 0.0000 | 0.0651 | 0.0773 | 12 | 0.0822 | 11 | 1.0000 | Adventure: 0.098 to 0.062 | stable |
| publisher | 0.0000 | 0.0000 | 0.0000 | 0.1095 | 0.1406 | 21 | 0.0871 | 13 | 1.0000 | Publisher 00: 0.237 to 0.280 | stable |
| developer | 0.0090 | 0.0186 | 0.0000 | 0.1951 | 0.1476 | 22 | 0.0915 | 12 | 1.0000 | Studio 043: 0.100 to 0.137 | stable |
