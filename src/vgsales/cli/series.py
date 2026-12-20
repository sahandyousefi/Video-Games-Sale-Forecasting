"""Command that compares the forecasters of the monthly series.

``vgsales series`` aggregates the tracked titles into monthly series by
segment and compares the configured series forecasters from rolling origins.
The GRU is skipped with a note when PyTorch is not installed.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

from vgsales import __version__
from vgsales.cli.common import Commands, report_directory
from vgsales.config import Config
from vgsales.data.loading import load_raw
from vgsales.data.synthetic import SyntheticSpec, make_synthetic
from vgsales.dataset import SeriesData, prepare_series
from vgsales.evaluation.reports import SYNTHETIC, write_series_report
from vgsales.evaluation.rolling import (
    paired_origin_tests,
    rolling_origin_evaluation,
    rolling_origins,
)
from vgsales.models.forecasting import SeriesForecaster, make_forecaster
from vgsales.provenance import file_digest, provenance


def _series_data(args: argparse.Namespace, config: Config) -> tuple[SeriesData, str]:
    if args.synthetic is not None:
        raw = make_synthetic(SyntheticSpec(n_titles=args.synthetic), seed=config.seed)
        return prepare_series(raw, config), SYNTHETIC
    path = Path(args.data or config.data.raw_path)
    series = prepare_series(load_raw(path), config, fingerprint=file_digest(path))
    return series, str(path)


def _forecasters(
    args: argparse.Namespace, config: Config
) -> tuple[dict[str, SeriesForecaster], list[str]]:
    series = config.series
    names = list(args.models or series.models)
    skipped = []
    if "gru" in names and importlib.util.find_spec("torch") is None:
        if args.models:
            raise ImportError('the GRU needs PyTorch: pip install "vgsales[dl]"')
        names.remove("gru")
        skipped.append("gru")
        print('skipped gru: PyTorch is not installed (pip install "vgsales[dl]")')
    forecasters = {}
    for name in names:
        params = series.params_for(name)
        if name == "gru":
            params.setdefault("random_state", config.seed)
        forecasters[name] = make_forecaster(name, series.horizon, **params)
    return forecasters, skipped


def _series(args: argparse.Namespace, config: Config) -> int:
    forecasters, skipped = _forecasters(args, config)
    data, source = _series_data(args, config)
    summary = data.summary()
    print(f"vgsales {__version__}; source: {source}")
    if source == SYNTHETIC:
        print("synthetic data: scores describe the generator, not the market")
    print(
        f"series: {summary['n_segments']} segments, {summary['first_month']} to "
        f"{summary['last_month']} ({summary['n_months']} months, "
        f"{summary['n_titles']} tracked titles)"
    )
    series = config.series
    origins = rolling_origins(
        data.sales.index,
        series.horizon,
        series.n_origins,
        series.origin_step,
        series.min_history,
    )
    result = rolling_origin_evaluation(
        data.sales, forecasters, origins, series.horizon, series.season
    )
    reference = series.reference if series.reference in forecasters else None
    reference = reference or next(iter(forecasters))
    print(
        f"\nrolling origins: {', '.join(o.strftime('%Y-%m') for o in origins)}; "
        f"horizon {series.horizon} months"
    )
    print(f"\nscores (skill against {reference}):")
    table = result.summary(reference).sort_values("rmsle")
    print(table.to_string(float_format="{:.4f}".format))
    if len(forecasters) > 1 and len(origins) > 1:
        paired = paired_origin_tests(result, reference)
        print(f"\npaired signed-rank tests of per-origin rmsle against {reference}:")
        columns = ["n_better", "n_origins", "median_diff", "p_value", "p_holm"]
        print(paired.loc[:, columns].to_string(float_format="{:.4f}".format))
    directory = report_directory(args, config, source)
    if directory is not None:
        metadata = {
            "source": source,
            "version": __version__,
            "config": config.to_dict(),
            **provenance(data.fingerprint, config),
            "series": summary,
        }
        if skipped:
            metadata["skipped_models"] = skipped
        paths = write_series_report(result, directory, reference, metadata)
        print("\nwrote " + ", ".join(str(path) for path in paths))
    return 0


def add_series(commands: Commands, options: argparse.ArgumentParser) -> None:
    """Add ``vgsales series`` to the command line."""
    parser = commands.add_parser(
        "series",
        parents=[options],
        help="compare monthly series forecasters from rolling origins",
    )
    parser.add_argument(
        "--models", nargs="+", help="forecasters to compare (default: series.models)"
    )
    parser.set_defaults(handler=_series)
