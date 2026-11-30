# Example reports

The reports in this directory were generated from the synthetic generator
(`vgsales.data.synthetic`), not from the VGChartz extract. They show the
format and content of each report; their numbers describe the generator and
carry no information about the market. Reports from the real data are
written to `reports/` by the commands without `--synthetic`.

## Drift

`drift_synthetic/` compares the holdout years with the development years,
including the predictions of a ridge bundle fitted on the development years:

```bash
vgsales bundle --synthetic 3000 --output models/synthetic_ridge_bundle.joblib
vgsales drift --synthetic 3000 --bundle models/synthetic_ridge_bundle.joblib \
    --report-dir reports/examples/drift_synthetic
```

The generator places each title on consoles that are on sale in its release
year, so the console mix and the platform age shift between the two windows
by construction.
