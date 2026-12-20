"""Command-line interface, one module per group of commands.

======================  ================================================
:mod:`.models`          evaluate, train, challenge
:mod:`.selection`       recency, ablation, seeds, monotone
:mod:`.tuning`          tune
:mod:`.series`          series
:mod:`.intervals`       intervals
:mod:`.distributions`   slate, decisions, events
:mod:`.simulation`      simulate
:mod:`.explain`         explain
:mod:`.serving`         bundle, serve
:mod:`.monitoring`      drift, reconcile
:mod:`.records`         index, environment
======================  ================================================

Each module documents its commands, implements them and defines the functions
``add_*`` that add them to the argument parser, which :mod:`.app` assembles.
Options, inputs and output shared by the commands are in :mod:`.common`.

Commands that score or fit models read the extract from ``data.raw_path`` unless
``--data`` or ``--synthetic`` is given, and write JSON and markdown reports to
``output.report_dir``. Every report, saved model and bundle records the
SHA-256 fingerprints of the extract and of the configuration, and the
Python and library versions of the run with their fingerprint
(:mod:`vgsales.provenance`). Scores computed on synthetic data describe the
generator, not the market; they are labelled as such and written only to an
explicit ``--report-dir``. For the same reason, parameters tuned on synthetic
data are saved only to an explicit ``--output-dir``.

When the ``tracking`` section enables MLflow, ``evaluate`` logs a parent run
with one nested run per model, ``tune`` and ``bundle`` log one run each, and
``train`` logs its run with the holdout scores and the fitted model, which it
registers as a new version of ``tracking.registered_model``. Every run is
tagged with the command and the data source, so that runs on synthetic data
can be filtered out, and with the fingerprints of the extract, the
configuration and the environment.
"""

from vgsales.cli.app import main
from vgsales.cli.common import build_model

__all__ = ["build_model", "main"]
