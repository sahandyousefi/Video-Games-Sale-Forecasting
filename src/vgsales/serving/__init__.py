"""Model bundle and prediction service."""

from vgsales.serving.bundle import (
    FeatureMetadata,
    InvalidRequest,
    ModelBundle,
    fit_bundle,
)

__all__ = ["FeatureMetadata", "InvalidRequest", "ModelBundle", "fit_bundle"]
