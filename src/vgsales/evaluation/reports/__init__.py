"""JSON and markdown reports of the analyses, one module per analysis.

Every report carries the metadata needed to reproduce it: the package
version, the data source, the configuration, the SHA-256 fingerprints of the
extract and of the configuration, the Python and library versions of the run
with their fingerprint (:mod:`vgsales.provenance`) and the sizes and year
ranges of the development and holdout sets. JSON files hold all metrics at full
precision, with undefined values (for example the spread of a single fold)
written as ``null``. Markdown files hold the tables meant for reading.

The module of an analysis defines its file names and the functions
``*_markdown`` and ``*_record``, which render the two formats, and
``write_*_report``, which writes both files. The interval report is the longest
and is assembled from the sections of :mod:`.coverage`, :mod:`.diagnostics`,
:mod:`.calibration`, :mod:`.adaptive`, :mod:`.scale_links` and
:mod:`.model_set`. Metadata lines, table helpers and file output are in
:mod:`.common`. The public names of all modules are exported here.
"""

from vgsales.evaluation.reports.ablation import (
    ablation_markdown,
    ablation_stem,
    write_ablation_report,
)
from vgsales.evaluation.reports.adaptive import adaptive_pivot, adaptive_record
from vgsales.evaluation.reports.bundle import (
    bundle_markdown,
    level_markdown,
    write_bundle_report,
    write_level_report,
)
from vgsales.evaluation.reports.calibration import pit_summary
from vgsales.evaluation.reports.censoring import (
    CENSORING_JSON,
    CENSORING_MARKDOWN,
    censoring_markdown,
    censoring_record,
    write_censoring_report,
)
from vgsales.evaluation.reports.challenge import (
    challenge_markdown,
    challenge_record,
    challenge_stem,
    write_challenge_report,
)
from vgsales.evaluation.reports.common import (
    SYNTHETIC,
    environment_line,
    fingerprint_line,
    markdown_table,
    to_jsonable,
)
from vgsales.evaluation.reports.coverage import coverage_pivot
from vgsales.evaluation.reports.cross_validation import (
    CV_JSON,
    CV_MARKDOWN,
    cv_markdown,
    cv_record,
    paired_tests,
    write_cv_report,
)
from vgsales.evaluation.reports.decisions import (
    DECISION_JSON,
    DECISION_MARKDOWN,
    decision_markdown,
    decision_record,
    write_decision_report,
)
from vgsales.evaluation.reports.diagnostics import (
    DIAGNOSTIC_SECTIONS,
    diagnostic_sections,
    diagnostic_table,
)
from vgsales.evaluation.reports.drift import (
    DRIFT_JSON,
    DRIFT_MARKDOWN,
    drift_markdown,
    drift_record,
    write_drift_report,
)
from vgsales.evaluation.reports.events import (
    EVENT_JSON,
    EVENT_MARKDOWN,
    event_markdown,
    event_record,
    write_event_report,
)
from vgsales.evaluation.reports.holdout import write_holdout_report
from vgsales.evaluation.reports.importance import (
    SHAP_JSON,
    SHAP_MARKDOWN,
    shap_markdown,
    shap_record,
    write_shap_report,
)
from vgsales.evaluation.reports.intervals import (
    INTERVALS_JSON,
    INTERVALS_MARKDOWN,
    interval_markdown,
    interval_record,
    write_interval_report,
)
from vgsales.evaluation.reports.model_set import model_set_record
from vgsales.evaluation.reports.monotone import (
    MONOTONE_JSON,
    MONOTONE_MARKDOWN,
    monotone_markdown,
    write_monotone_report,
)
from vgsales.evaluation.reports.recency import (
    RECENCY_JSON,
    RECENCY_MARKDOWN,
    recency_markdown,
    recency_record,
    write_recency_report,
)
from vgsales.evaluation.reports.reconciliation import (
    RECONCILIATION_JSON,
    RECONCILIATION_MARKDOWN,
    reconciliation_markdown,
    reconciliation_record,
    write_reconciliation_report,
)
from vgsales.evaluation.reports.scale_links import scale_link_record
from vgsales.evaluation.reports.series import (
    SERIES_JSON,
    SERIES_MARKDOWN,
    series_markdown,
    series_record,
    write_series_report,
)
from vgsales.evaluation.reports.simulation import (
    SIMULATION_JSON,
    SIMULATION_MARKDOWN,
    SIMULATION_SOURCE,
    simulation_markdown,
    simulation_record,
    write_simulation_report,
)
from vgsales.evaluation.reports.slate import (
    SLATE_JSON,
    SLATE_MARKDOWN,
    slate_markdown,
    slate_record,
    write_slate_report,
)
from vgsales.evaluation.reports.stability import (
    STABILITY_JSON,
    STABILITY_MARKDOWN,
    stability_markdown,
    write_stability_report,
)
from vgsales.evaluation.reports.tuning import (
    TOP_TRIALS,
    tuning_markdown,
    tuning_record,
    write_tuning_report,
)

__all__ = [
    "CENSORING_JSON",
    "CENSORING_MARKDOWN",
    "CV_JSON",
    "CV_MARKDOWN",
    "DECISION_JSON",
    "DECISION_MARKDOWN",
    "DIAGNOSTIC_SECTIONS",
    "DRIFT_JSON",
    "DRIFT_MARKDOWN",
    "EVENT_JSON",
    "EVENT_MARKDOWN",
    "INTERVALS_JSON",
    "INTERVALS_MARKDOWN",
    "MONOTONE_JSON",
    "MONOTONE_MARKDOWN",
    "RECENCY_JSON",
    "RECENCY_MARKDOWN",
    "RECONCILIATION_JSON",
    "RECONCILIATION_MARKDOWN",
    "SERIES_JSON",
    "SERIES_MARKDOWN",
    "SHAP_JSON",
    "SHAP_MARKDOWN",
    "SIMULATION_JSON",
    "SIMULATION_MARKDOWN",
    "SIMULATION_SOURCE",
    "SLATE_JSON",
    "SLATE_MARKDOWN",
    "STABILITY_JSON",
    "STABILITY_MARKDOWN",
    "SYNTHETIC",
    "TOP_TRIALS",
    "ablation_markdown",
    "ablation_stem",
    "adaptive_pivot",
    "adaptive_record",
    "bundle_markdown",
    "censoring_markdown",
    "censoring_record",
    "challenge_markdown",
    "challenge_record",
    "challenge_stem",
    "coverage_pivot",
    "cv_markdown",
    "cv_record",
    "decision_markdown",
    "decision_record",
    "diagnostic_sections",
    "diagnostic_table",
    "drift_markdown",
    "drift_record",
    "environment_line",
    "event_markdown",
    "event_record",
    "fingerprint_line",
    "interval_markdown",
    "interval_record",
    "level_markdown",
    "markdown_table",
    "model_set_record",
    "monotone_markdown",
    "paired_tests",
    "pit_summary",
    "recency_markdown",
    "recency_record",
    "reconciliation_markdown",
    "reconciliation_record",
    "scale_link_record",
    "series_markdown",
    "series_record",
    "shap_markdown",
    "shap_record",
    "simulation_markdown",
    "simulation_record",
    "slate_markdown",
    "slate_record",
    "stability_markdown",
    "to_jsonable",
    "tuning_markdown",
    "tuning_record",
    "write_ablation_report",
    "write_bundle_report",
    "write_censoring_report",
    "write_challenge_report",
    "write_cv_report",
    "write_decision_report",
    "write_drift_report",
    "write_event_report",
    "write_holdout_report",
    "write_interval_report",
    "write_level_report",
    "write_monotone_report",
    "write_recency_report",
    "write_reconciliation_report",
    "write_series_report",
    "write_shap_report",
    "write_simulation_report",
    "write_slate_report",
    "write_stability_report",
    "write_tuning_report",
]
